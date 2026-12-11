"""Frame-width study. Run one CASE and METHOD per process, then run 'tables'.

python -m tests.unit.refine.study_sharp standard rendered
The JSON file checkpoints each result. The table times the fit. JSON also records total time,
including input preparation, coupled covariance and the direction scan.
Both ten-ring cases use the truth-derived start and calibration prepared by study_index.py in
/private/tmp/anri-index-study. The coarse unit-slope comparison reuses its archived fit if present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from anri import utils
from anri.fwd.render import _phase_jax
from anri.maths.utils import float64
from anri.refine import block, catalogue, reading, report, solve
from anri.refine import map as refmap
from tests.unit.refine import study_bed, study_index
from tests.unit.refine.bed import _map_inputs, _render_window, expected_cells

CASES = {
    "standard": (7, 0.05),
    "sharp": (7, 0.05),
    "quarter": (7, 0.25),
    "half": (7, 0.5),
    "index-half": (11, 0.5),
    "index-fine": (11, 0.05),
}
OUT = Path("/private/tmp/anri-refine-sharp.json")
WORK = Path("/private/tmp/anri-sharp-inputs")
INDEX = Path("/private/tmp/anri-index-study")


def log(message):
    print(f"{perf_counter() - BEGIN:8.2f}s {message}", flush=True)


def inputs(case):
    n, step = CASES[case]
    angle = 90 if n == 7 else 180
    bed = _map_inputs(0, n, 400, (-angle, angle), step, rings=5 if n == 7 else 10, dty_step=1.0 if n == 7 else 0.5)
    options: dict = {"rel_width": 0.025, "reach": 6, "etacut": 0, "merge": 0.25, "min_mass": 1e-7, "batch": 32}
    if case == "sharp":
        bed["entries"]["sig_rot"] = np.zeros_like(bed["entries"]["sig_rot"])
    bed["window"] = _render_window(bed, step) if n == 7 else study_index.RENDER_WINDOW
    saved = WORK / f"{case}.npz"
    cells = None
    if n == 11:
        options = study_index.OPTIONS
        if case == "index-half":
            start = study_index.initial(INDEX, "truth")
            bed.update(start["scan"], geom=start["geom"])
            cells = start["chunks"]
        else:
            # Fine-frame truth would otherwise require hundreds of frames per peak at
            # grazing eta. Keep a documented angular sector of the original full turn.
            keep = (bed["omega"][0] >= -30) & (bed["omega"][0] < 30)
            for key in ("omega", "dty"):
                bed[key] = bed[key][:, keep]
            bed["window"] = (11, 9, 9)
            cells = study_bed.poisson(expected_cells(bed), 0)
            # Generate the photons in the simulator geometry; fit with the same indexed
            # calibration and intensity scale as the archived coarse-frame comparison.
            indexed = study_index.initial(INDEX, "truth")
            bed = {**bed, "geom": indexed["geom"], "hkls": indexed["scan"]["hkls"], "f2": indexed["scan"]["f2"]}
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    if case == "standard" and not saved.exists():
        archive = Path("/private/tmp/anri-inner-study/solver-bed-7.npz")
        if archive.exists():
            saved = archive
    if saved.exists():
        with np.load(saved) as z:
            return (
                bed,
                start,
                {k: z[k] for k in z if not k.startswith("data_")},
                z["data_stats"],
                z["data_var"],
                options,
            )
    log(f"Building catalogue for {case}")
    system = catalogue.assemble(
        start["ubi"],
        start,
        bed["hkls"],
        bed["f2"],
        bed["omega"],
        bed["dty"],
        bed["geom"],
        bed["det_shape"],
        bed["window"],
        **options,
    )
    if cells is None:
        cells = study_bed.poisson(expected_cells(bed), 0)
    log("Reading complete Poisson counts")
    stats, var = reading.map_statistics(cells, bed["geom"], system, len(bed["omega"]), options["reach"], 512)
    np.savez(saved, **system, data_stats=stats, data_var=var)
    return bed, start, system, stats, var, options


def scan_direction(fit, frozen, stats, start, bed, system):
    """Scan the largest population component of the last proposed mean step at the returned fit."""
    op, _, metric = frozen
    state = np.asarray(fit["render_mean"])
    direction = np.asarray(fit["last_mean_step"])
    k = int(np.argmax(np.linalg.norm(direction, axis=(1, 2))))
    # Re-render just the moving voxel's lit entries; the rest of the accepted model is constant.
    use = np.flatnonzero(system["pop"][system["src"]] == k)
    sub = {name: system[name][use] for name in ("row", "src")}
    plan = solve._render_plan(sub, bed["omega"], bed["dty"], 32)
    src = {name: jnp.asarray(system[name]) for name in ("pop", "branch", "refl", "g0")}
    ent, h, f = _phase_jax(start, bed["hkls"], bed["f2"])
    x = np.asarray(fit["x"])
    identity = jnp.tile(jnp.eye(3), (len(x), 1, 1))
    primal = {name: v for name, v in op.items() if name not in ("response", "metric_offset")}
    result = []
    for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0):
        trial = state.copy()
        trial[k] += fraction * direction[k]
        ubi, a = block._nodes(trial, identity, start["ubi"], jnp.arange(len(x)), jnp.ones(len(x)), len(x))
        support = fit["support_ubi"]
        values = solve._render_lit(
            plan, src, {**ent, "ubi": ubi}, h, f, bed["geom"], bed["window"], bed["det_shape"], support
        )
        model = {
            **primal,
            **{key: primal[key].at[use].set(value) for key, value in zip(("mass", "mean", "cov"), values)},
        }
        z = jnp.asarray(x).at[k, 1:10].add(fraction * x[k, 0] * direction[k].ravel())
        forward = refmap._rendered_value if fit.get("response") == "rendered" else refmap.forward
        diff = forward(z, a, model, 256) - stats
        result.append([fraction, float(jnp.sum(diff * solve._mv(metric, diff)))])
    return {"population": k, "delta_mean": direction[k], "fraction_chi2": result}


def run(case, method, seconds, first_solve=False):
    bed, start, system, stats, var, options = inputs(case)
    if case != "standard":
        jax.clear_caches()
    tic = perf_counter()
    archived = case == "index-half" and method == "unit" and (INDEX / "truth_cov.npz").exists()
    if archived:
        # The original comparison already spent seven full iterations on these same counts.
        with np.load(INDEX / "truth_solution.npz") as saved:
            fit = dict(saved)
        with np.load(INDEX / "truth_frozen.npz") as previous:
            fit["last_mean_step"] = fit["render_mean"] - (np.eye(3) + previous["anchor"][:, :9].reshape(-1, 3, 3))
        fit.update(
            status=str(fit["status"]),
            converged=bool(fit["converged"]),
            accepted=len(fit["changes_sd"]),
            rejected=0,
            trials=[],
            support_ubi=None,
        )
        timing = json.loads((INDEX / "truth_timings.json").read_text())
        fit_seconds = timing["catalogue"] + timing["reading"] + sum(timing["outer"])
        covfile = np.load(INDEX / "truth_cov.npz")
        cov = dict(covfile)
        covfile.close()
        # Its saved operator precedes the final update. Re-render the final state for chi2 and the scan.
        ident = jnp.tile(jnp.eye(3), (len(fit["x"]), 1, 1))
        u, a = block._nodes(
            fit["render_mean"], ident, start["ubi"], jnp.arange(len(ident)), jnp.ones(len(ident)), len(ident)
        )
        ent, h, f = _phase_jax(start, bed["hkls"], bed["f2"])
        plan = solve._render_plan(system, bed["omega"], bed["dty"], 32)
        src = {k: jnp.asarray(system[k]) for k in ("pop", "g0", "branch", "refl")}
        values = solve._render_lit(plan, src, {**ent, "ubi": u}, h, f, bed["geom"], bed["window"], bed["det_shape"])
        op = {**refmap._arrays(system), **dict(zip(("mass", "mean", "cov"), values))}
        w = solve.whiteners(var, stats, op["centre"], op["wcov"])
        diff = solve._mv(w, refmap.forward(fit["x"], a, op, 256) - stats)
        fit["chi2"] = [float(jnp.vdot(diff, diff))]
        frozen = op, a, w.swapaxes(1, 2) @ w
    else:
        fit, frozen = solve._fit_catalogue(
            system,
            start,
            bed,
            bed["geom"],
            stats,
            var,
            None,
            begin=tic,
            report=log,
            reach=options["reach"],
            epsilon=0.1,
            tolerance=None,
            batch=32,
            chunk=256,
            block_size=512,
            delay=10,
            max_iter=2000,
            max_outer=50 if method == "rendered" or CASES[case][0] == 7 else 7,
            response=method,
            deadline=tic if first_solve else (None if seconds is None else BEGIN + seconds),
        )
        fit_seconds = perf_counter() - tic
        if first_solve:
            data = json.loads(OUT.read_text())
            check = {
                "trajectory_preconditioner": "undamped group factors",
                "check_preconditioner": "group factors include the Levenberg penalty",
                "pcg": fit["pcg"][0],
                "first_full_change_sd": fit["changes_sd"][0],
                "seconds": perf_counter() - BEGIN,
            }
            data[case][method]["first_solve_recheck"] = check
            temp = OUT.with_suffix(".tmp")
            temp.write_text(json.dumps(study_index.clean(data), indent=1, allow_nan=False))
            temp.replace(OUT)
            log(str(check))
            return
        log(f"{fit['status']}, evaluating coupled covariance")
        cov = report.covariance(*frozen)
    x = np.asarray(fit["x"])
    good = ~np.asarray(fit["flagged"]) & np.isfinite(np.asarray(fit["effective_strain"])).all(axis=(1, 2))
    loc = np.flatnonzero(good)
    ids = (16 * loc[:, None] + np.arange(16)).ravel()
    output = {
        "status": fit["status"],
        "converged": fit["converged"],
        "accepted": fit["accepted"],
        "rejected": fit["rejected"],
        "fit_s": fit_seconds,
        "valid": int(good.sum()),
        "total": len(x),
        "rank": int(cov["rank"]),
        "dimension": x.size,
        "chi2": fit["chi2"],
        "steps": fit["trials"],
        "changes_sd": fit["changes_sd"],
        "omega_range": bed["omega"][0, [0, -1]],
        "support": bed["window"],
        "archived_fit_and_covariance": archived,
        "catalogue_options": options,
        "lit_entries": len(system["src"]),
        "windows": len(system["centre"]),
        "frame_deg": CASES[case][1],
        "dty_step_um": float(np.diff(bed["dty"][:, 0]).mean()),
    }
    if len(loc):
        sub = {"matrix": cov["matrix"][np.ix_(ids, ids)], "null": cov["null"][ids]}
        sd = report.region_means({"x": x[loc]}, loc, sub)["mean_sd"] * study_index.UNITS
        rot = Rotation.from_matrix(np.asarray(fit["polar_rotation"])[loc] @ bed["true_rotation"][loc].swapaxes(1, 2))
        err = rot.as_rotvec(degrees=True)
        strain = study_bed.strains_microstrain(np.asarray(fit["effective_strain"])[loc] - bed["true_strain"][loc])
        for name, values, sigmas in (
            ("rotation", np.linalg.norm(err, axis=1), np.linalg.norm(sd[:, :3], axis=1)),
            ("xy", np.linalg.norm(err[:, :2], axis=1), np.linalg.norm(sd[:, :2], axis=1)),
            ("z", err[:, 2], sd[:, 2]),
            ("strain", strain, sd[:, 3:]),
        ):
            output[name] = [np.sqrt(np.mean(values**2)), np.max(np.abs(values)), np.sqrt(np.mean(sigmas**2))]
    if not fit["converged"]:
        output["scan"] = scan_direction(fit, frozen, stats, start, bed, system)
    output["seconds"] = perf_counter() - BEGIN
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    result.setdefault(case, {})[method] = study_index.clean(output)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1, allow_nan=False))
    tmp.replace(OUT)
    tables(result)


def tables(data):
    print("Errors and predicted SD across unflagged populations. Rotations in degrees, strain in microstrain.")
    print(f"{'case':<12} {'response':<9} {'stop':<22} {'A/R':>6} {'valid':>6} "
          f"{'rotation RMS/max/SD':>25} {'z RMS/max/SD':>25} {'xy RMS/max/SD':>25} "
          f"{'strain RMS/max/SD':>25} {'fit s':>7}")
    scans = []
    for case in CASES:
        for method in ("unit", "rendered"):
            row = data.get(case, {}).get(method)
            if row is None:
                continue
            fields = [
                "/".join("inf" if v is None else f"{v:.4g}" for v in row.get(k, []))
                for k in ("rotation", "z", "xy", "strain")
            ]
            steps = f"{row['accepted']}/{row['rejected']}"
            valid = f"{row['valid']}/{row['total']}"
            print(f"{case:<12} {method:<9} {row['status']:<22} {steps:>6} {valid:>6} "
                  + " ".join(f"{field:>25}" for field in fields) + f" {row['fit_s']:7.1f}")
            if "scan" in row:
                scans.append((case, method, row["scan"]))
    if "index-half" in data or "index-fine" in data:
        print("Ten rings and half-step dty for both n=11 cases. The 0.5 degree scan uses a full turn,"
              " the 0.05 degree scan uses [-30, 30) degrees.")
        if data.get("index-half", {}).get("unit", {}).get("archived_fit_and_covariance"):
            print("The 0.5 degree unit-slope time includes the archived catalogue, reading and seven fit iterations.")
        for case in ("index-half", "index-fine"):
            check = data.get(case, {}).get("rendered", {}).get("first_solve_recheck")
            if check:
                print(f"{case} first solve with damped group factors: {check['pcg']['iterations']} PCG iterations,"
                      f" full change {check['first_full_change_sd']:.4g} SD.")
    if scans:
        print("\nTrue chi2 along one population's last proposed mean step, with the other populations held fixed.")
        print(f"{'case':<12} {'response':<9} {'pop':>4} " + " ".join(f"{a:>12g}" for a, _ in scans[0][2]["fraction_chi2"]))
        for case, method, scan in scans:
            print(f"{case:<12} {method:<9} {scan['population']:4d} "
                  + " ".join(f"{v:12.2f}" for _, v in scan["fraction_chi2"]))
    if all(len(data.get(case, {})) == 2 for case in CASES):
        print()
        for i, case in enumerate(CASES):
            for j, method in enumerate(("unit", "rendered")):
                row = data[case][method]
                print(
                    f"{2 * i + j + 1:2d}. {case} {method}: {row['status']}, final change "
                    f"{row['changes_sd'][-1]:.3g} sd, final chi2 {row['chi2'][-1]:.7g}."
                )


if __name__ == "__main__":
    utils.setup(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASES, "tables"])
    parser.add_argument("method", choices=("rendered", "unit"), nargs="?", default="rendered")
    parser.add_argument(
        "--seconds", type=float, help="fit deadline from launch, reserving time before the next iteration"
    )
    parser.add_argument("--first-solve", action="store_true", help="recheck the first linear solve of a saved study")
    args = parser.parse_args()
    BEGIN = perf_counter()
    WORK.mkdir(exist_ok=True)
    if args.case == "tables":
        tables(json.loads(OUT.read_text()))
    else:
        with float64():
            seconds = args.seconds
            if seconds is None and CASES[args.case][0] == 11:
                # Leave time for the partner run and final covariance and scan.
                seconds = 150 if args.method == "unit" else 400
            run(args.case, args.method, seconds, args.first_solve)
