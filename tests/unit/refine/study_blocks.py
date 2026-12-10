"""Block means on the coupled disk benchmark (f7e4c39).

Run ``python -m tests.unit.refine.study_blocks --work DIR`` for the tables and plotting JSON.
The replay and analysis can also run separately with --part replay/analysis and --n.
With a newer outer solver, run replay using the f7e4c39 sources on PYTHONPATH, then
analyse those frozen responses with the current report module. The 21-grid replay is
checked against the saved seed-zero physical readouts before its covariance is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg, sparse
from scipy.spatial.transform import Rotation

from anri import utils
from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import reading, report, solve
from tests.unit.refine import study_bed, study_solver

SAVED = Path("/private/tmp/anri-refine-n21.json")
INPUTS = Path("/private/tmp/anri-inner-study")
OUTPUT = Path("/private/tmp/anri-refine-blocks.json")
PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))
COMPONENTS = ("rx", "ry", "rz", "xx", "yy", "zz", "yz", "xz", "xy")
TARGET = 1e-4


def replay(n, directory, seeds=1):
    """Recover integrated moments and final window responses using the original bed replay."""
    inputs = INPUTS if (INPUTS / f"solver-bed-{n}.npz").exists() else directory
    bed, system, data = study_solver.inputs(n, inputs)
    batch = json.loads(SAVED.read_text())["render_batch"] if n == 21 else 32
    if seeds > 1:
        cells = list(study_bed.expected_cells(bed))
    for seed in range(seeds):
        readings = (
            data[:2]
            if seed == 0
            else reading.map_statistics(study_bed.poisson(cells, seed), bed["geom"], system, len(bed["dty"]), 6, 4096)
        )
        fit, frozen = study_solver.fit(bed, system, readings, 256 << 20, batch=batch)
        store_fit(n, seed, directory, bed, fit, frozen)


def store_fit(n, seed, directory, bed, fit, frozen):
    if n == 21:
        saved = json.loads(SAVED.read_text())
        np.testing.assert_array_equal(bed["pos"], saved["position_um"])
        np.testing.assert_array_equal(bed["grain"], saved["grain"])
        strain = study_bed.strains_microstrain(fit["effective_strain"])
        rotation = Rotation.from_matrix(np.asarray(fit["polar_rotation"])).as_rotvec(degrees=True)
        study_bed.log(
            f"saved fit replay max difference {np.max(abs(strain - saved['strain_microstrain'])):.4g} "
            f"microstrain, {np.max(abs(rotation - saved['rotation_deg'])):.4g} degrees"
        )
        np.testing.assert_allclose(strain, saved["strain_microstrain"], rtol=0, atol=0.01)
        np.testing.assert_allclose(rotation, saved["rotation_deg"], rtol=0, atol=1e-6)
    operator, anchor, metric = frozen
    np.savez(
        directory / f"fit-{n}-{seed}.npz",
        x=fit["x"],
        pos=bed["pos"],
        grain=bed["grain"],
        density=bed["entries"]["density"],
        true_rotation=bed["true_rotation"],
        true_strain=bed["true_strain"],
        anchor=anchor,
        metric=metric,
        **operator,
    )


def bed_covariance(operator, anchor, metric):
    if len(anchor) < 100:
        return report.covariance(operator, anchor, metric)
    # The 317-voxel seed has a positive-definite normal. Accumulate into a single
    # Fortran-order buffer (196 MiB); Cholesky and its inverse overwrite it in place.
    dim = 16 * len(anchor)
    gram = np.zeros((dim, dim), order="F")
    for lo, a in report._responses(operator, anchor, np.asarray(operator["nbr"])):
        weight = sparse.block_diag(metric[lo : lo + a.shape[0] // 5], format="csr")
        local = (a.T @ (weight @ a)).tocoo()
        gram[local.row, local.col] += local.data
    scale = np.sqrt(gram.diagonal())
    gram /= scale[:, None]
    gram /= scale
    potrf, potri = linalg.get_lapack_funcs(("potrf", "potri"), (gram,))
    chol, status = potrf(gram, lower=True, clean=False, overwrite_a=True)
    if status:
        raise ArithmeticError(f"Cholesky failed at pivot {status}; use the rank-revealing dense covariance")
    inverse, status = potri(chol, lower=True, overwrite_c=True)
    if status:
        raise ArithmeticError(f"singular triangular factor at {status}")
    inverse /= scale[:, None]
    inverse /= scale
    for i in range(dim):
        inverse[:i, i] = inverse[i, :i]
    return {"matrix": inverse, "rank": dim}


def checks(n, x, system, anchor, metric, cov, directory, pos, grain, levels):
    # The exact/probe paths only use forward, its adjoint and the grouped
    # preconditioner. The dense inverse is used afterwards as the reference.
    cap = 256 << 20
    indices = refmap._pair_indices(np.asarray(system["nbr"]), cap, 256)
    if indices is None:
        raise ValueError("the small-bed pair cache exceeds its working budget")
    cache = refmap._pair_cache(system, anchor, *indices)
    path = INPUTS / f"solver-bed-{n}.npz"
    with np.load(path if path.exists() else directory / path.name) as scan:
        plan_system = {k: scan[k] for k in ("centre", "pop", "src", "win")}
        w = solve.whiteners(scan["data_var"], scan["data_stats"], system["centre"], system["wcov"])
    domains = solve._domain_plan(plan_system, indices, len(x), cap)
    if domains is None:
        raise ValueError("the small-bed grouped preconditioner exceeds its working budget")
    members, (ids, row, col), slots, tiles = domains
    root = solve._inverse_blocks(*solve._domain_factor(cache, metric, members, slots, jax.device_put(tiles)), ids)
    normal = jax.tree_util.Partial(study_solver.cached_normal, cache=cache, metric=metric)
    pre = jax.tree_util.Partial(solve._apply_domains, factors=(row, col, root))

    def adjoint(cache, w, z):
        return jax.linear_transpose(lambda v: refmap._cached_forward(v, cache), jnp.zeros(x.shape))(
            solve._mv(w.swapaxes(1, 2), z)
        )[0]

    rng = np.random.default_rng(42)
    c = rng.normal(size=(8, *x.shape))
    c[4:] = 0  # Four local physical contrasts plus four dense moment contrasts.
    jac = np.asarray(report.readout_jacobian(x))
    for j in range(4):
        k = j * len(x) // 4
        c[4 + j, k] = jac[k, j + 3]
    pred = report.contrast_variance(c, normal, pre, rtol=1e-6)
    flat = c.reshape(len(c), -1)
    exact = np.sum((flat @ cov["matrix"]) * flat, axis=1)
    relative = np.max(np.abs(np.asarray(pred) / exact - 1))
    probe = report.probe_diagonal(
        {"x": x}, normal, pre, jax.tree_util.Partial(adjoint, cache, w), w.shape[:2], probes=64, seed=31, rtol=1e-6
    )
    marginals = np.stack(
        [np.diag(j @ cov["matrix"][16 * i : 16 * (i + 1), 16 * i : 16 * (i + 1)] @ j.T) for i, j in enumerate(jac)]
    )
    probe_rms = np.sqrt(np.mean((probe["variance"] / marginals - 1) ** 2))
    # On a map large enough to have shape-dependent weak modes, compare the
    # entire 9x9 grain covariance, including small rotation/strain cross terms.
    whole = max(levels)
    mixed = report.block_means(
        {"x": x},
        pos,
        grain,
        [whole],
        (normal, pre),
        rtol=1e-6,
        voxel_probes=64,
        whitened_transpose=jax.tree_util.Partial(adjoint, cache, w),
        data_shape=w.shape[:2],
        seed=31,
    )
    one = mixed[1]
    np.testing.assert_allclose(one["mean_sd"][one["membership"]] ** 2, probe["variance"], rtol=1e-10)
    sd = levels[whole]["mean_sd"]
    discrepancy = np.max(
        np.abs(mixed[whole]["mean_cov"] - levels[whole]["mean_cov"]) / (sd[:, :, None] * sd[:, None, :])
    )
    if discrepancy > 1e-5:
        raise ArithmeticError(f"n={n} grain covariance error {discrepancy:g} in units of marginal SD products")
    if relative > 1e-5 or probe_rms > 3 * probe["relative_se_bound"]:
        raise ArithmeticError(f"n={n} variance check failed: exact {relative:g}, sign probes {probe_rms:g}")
    return {
        "contrast_max_relative_error": float(relative),
        "probe_rms_relative_error": float(probe_rms),
        "grain_covariance_max_error_in_sd_products": float(discrepancy),
        "probes": probe["probes"],
        "probe_relative_se_bound": float(probe["relative_se_bound"]),
        "population_count": len(x),
        "rank": cov["rank"],
    }


def measure(n, seed, directory):
    study_bed.log(f"n={n} seed={seed}, coupled inverse and physical block contrasts")
    with np.load(directory / f"fit-{n}-{seed}.npz") as f:
        x, pos, grain, density, anchor, metric = (f[k] for k in ("x", "pos", "grain", "density", "anchor", "metric"))
        truth = np.column_stack(
            (Rotation.from_matrix(f["true_rotation"]).as_rotvec(), f["true_strain"][:, PACK[0], PACK[1]])
        )
        system = refmap._arrays(f)
    cov = bed_covariance(system, anchor, metric)
    if cov["rank"] != x.size:
        raise ArithmeticError(f"bed is rank deficient ({cov['rank']}/{x.size})")
    whole = 1 << (n - 1).bit_length()
    levels = report.block_means({"x": x}, pos, grain, whole, cov)
    validation = (
        checks(n, x, system, anchor, metric, cov, directory, pos, grain, levels) if n < 21 and seed == 0 else None
    )
    resolution = report.resolution_map(levels, TARGET)
    voxel = {
        "seed": seed,
        "position_um": pos.tolist(),
        "grain": grain.tolist(),
        "volume": x[:, 0].tolist(),
        "truth": truth.tolist(),
        "resolution": [int(b) if np.isfinite(b) else None for b in resolution],
        "blocks": {},
    }
    units = np.array([180 / np.pi] * 3 + [1e6] * 6)
    rows = []
    # One population per bed voxel. Use exactly the same material for the
    # interior slope at all three widths: the descendants of complete 4x4s.
    interior = levels[4]["count"][levels[4]["membership"]] == 16
    for b, level in levels.items():
        member, group = level["membership"], level["labels"]
        truth_mean = np.zeros_like(level["mean"])
        np.add.at(truth_mean, member, truth * density[:, None])
        truth_mean /= np.bincount(member, weights=density)[:, None]
        err = (level["mean"] - truth_mean) * units
        sd = level["mean_sd"] * units
        voxel["blocks"][str(b)] = {
            "mean": level["mean"][member].tolist(),
            "sd": level["mean_sd"][member].tolist(),
            "membership": member.tolist(),
        }
        if b not in (1, 2, 4, whole):
            continue
        inside = np.bincount(member, weights=interior) == level["count"]
        for g in np.unique(group):
            ix = group == g
            full = ix & inside
            for name, sl in (("rotation", slice(0, 3)), ("strain", slice(3, 9))):
                rows.append(
                    {
                        "b": b,
                        "grain": int(g),
                        "quantity": name,
                        "count": int(ix.sum()),
                        "variance": float(np.mean(sd[ix, sl] ** 2)),
                        "interior_variance": float(np.mean(sd[full, sl] ** 2)) if full.any() else None,
                        "interior_count": int(full.sum()),
                        "mse": float(np.mean(err[ix, sl] ** 2)),
                    }
                )
    if n == 21:
        saved = np.asarray(json.loads(SAVED.read_text())["predicted_sd"])[:, 3:]
        sd = np.array(voxel["blocks"]["1"]["sd"])[:, 3:] * 1e6
        voxel["saved_strain_sd_max_relative_difference"] = float(np.max(np.abs(sd / saved - 1)))
        np.testing.assert_allclose(sd, saved, rtol=1e-4)
    return rows, voxel, validation


def collect(n, seeds, directory):
    runs = [measure(n, seed, directory) for seed in range(seeds)]
    rows = []
    for matches in zip(*(run[0] for run in runs)):
        info = {k: matches[0][k] for k in ("grain", "quantity", "b", "count", "interior_count")}
        interior = [r["interior_variance"] for r in matches]
        info["interior_variance"] = float(np.mean(interior)) if interior[0] is not None else None
        sd = float(np.sqrt(np.mean([r["variance"] for r in matches])))
        error = float(np.sqrt(np.mean([r["mse"] for r in matches])))
        rows.append(dict(info, sd=sd, error=error, error_over_sd=error / sd))
    for row in rows:
        series = [r for r in rows if (r["grain"], r["quantity"]) == (row["grain"], row["quantity"]) and r["b"] <= 4]
        row["variance_exponent"] = float(
            np.polyfit(np.log([r["b"] for r in series]), np.log([r["sd"] ** 2 for r in series]), 1)[0]
        )
        interior = [r["interior_variance"] for r in series]
        row["interior_exponent"] = (
            float(np.polyfit(np.log([1, 2, 4]), np.log(interior), 1)[0]) if None not in interior else None
        )
    return {
        "seeds": seeds,
        "rows": rows,
        "maps": [run[1] for run in runs],
        "check": runs[0][2],
        "scan": {"rings": 5, "dty_step_um": 1, "omega_step_deg": 0.05, "turn_deg": 180 if n == 7 else 360},
    }


def tables(result):
    for n in (21, 7):
        dataset = result.get(str(n))
        if dataset is None:
            continue
        for quantity, unit in (("strain", "microstrain"), ("rotation", "degrees")):
            print(
                f"n={n} {quantity} ({unit}), {dataset['seeds']} noise seeds; RMS SD/error (error over SD)", flush=True
            )
            print(
                "grain          b=1                  b=2                  b=4                  grain        slope  interior"
            )
            rows = [r for r in dataset["rows"] if r["quantity"] == quantity]
            for g in sorted({r["grain"] for r in rows}):
                row = [r for r in rows if r["grain"] == g]
                print(
                    g,
                    *(f"{r['sd']:.4g}/{r['error']:.4g} ({r['error_over_sd']:.2f})".rjust(20) for r in row),
                    f"{row[0]['variance_exponent']:8.3f}",
                    "   --" if row[0]["interior_exponent"] is None else f"{row[0]['interior_exponent']:8.3f}",
                )
    if not all(str(n) in result for n in (7, 11, 21)):
        return
    main, small = result["21"], result["7"]
    var = np.array([r["variance_exponent"] for r in main["rows"] if r["b"] == 1 and r["quantity"] == "strain"])
    small_var = [r["variance_exponent"] for r in small["rows"] if r["b"] == 1 and r["quantity"] == "strain"]
    resolution = main["maps"][0]["resolution"]
    bins = {str(b): resolution.count(b) for b in sorted({x for x in resolution if x is not None})}
    grain = [r for r in main["rows"] if r["b"] > 4 and r["quantity"] == "strain"]
    interiors = [r["interior_exponent"] for r in grain if r["interior_exponent"] is not None]
    summary = [
        "The seed-zero 317-voxel replay matches the saved readouts; five rings, full turn, 1 um pitch.",
        (
            f"Maximum relative discrepancy from the saved 1-voxel strain SDs: "
            f"{main['maps'][0]['saved_strain_sd_max_relative_difference']:.2g}."
        ),
        (
            f"Whole-grain RMS strain SD ranges from {min(r['sd'] for r in grain):.2f} to "
            f"{max(r['sd'] for r in grain):.2f} microstrain."
        ),
        (
            f"Whole-grain RMS strain error ranges from {min(r['error'] for r in grain):.2f} to "
            f"{max(r['error'] for r in grain):.2f} microstrain."
        ),
        f"Variance slopes over b=1,2,4 are {var.min():.2f} to {var.max():.2f} on this realization, versus -3.",
        f"On matched complete 4x4 interiors, {len(interiors)} grains have strain slopes from {min(interiors):.2f} to {max(interiors):.2f}.",
        f"First width below 100 microstrain in all six components: {bins}; unresolved {resolution.count(None)}.",
        f"Eight half-turn noise seeds on 29 voxels give strain slopes {min(small_var):.2f} to {max(small_var):.2f}.",
        "Maximum relative PCG contrast error versus dense (n=7/11): "
        + " / ".join(f"{result[str(n)]['check']['contrast_max_relative_error']:.2g}" for n in (7, 11))
        + ".",
        "64 sign probes, relative RMS variance error (n=7/11): "
        + " / ".join(f"{result[str(n)]['check']['probe_rms_relative_error']:.1%}" for n in (7, 11))
        + "; per-component relative SE bound 17.7%.",
    ]
    for i, line in enumerate(summary, 1):
        print(f"{i}. {line}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work",
        type=Path,
        default=Path(gettempdir()) / "anri-block-study",
        help="directory for the replayed frozen systems",
    )
    parser.add_argument("--n", type=int, choices=[7, 11, 21], help="one disk (default: all three)")
    parser.add_argument("--seeds", type=int, help="noise realizations (default: eight for n=7, one otherwise)")
    parser.add_argument("--part", choices=["all", "replay", "analysis", "tables"], default="all")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    utils.setup(4)
    study_bed.BEGIN = perf_counter()
    if args.part == "tables":
        tables(json.loads(OUTPUT.read_text()))
    else:
        with float64():
            for n in [args.n] if args.n else [21, 7, 11]:
                seeds = args.seeds if args.seeds is not None else (8 if n == 7 else 1)
                if seeds < 1 or (n != 7 and seeds != 1):
                    parser.error("use one seed for n=11/21 and a positive seed count for n=7")
                have_fits = all((args.work / f"fit-{n}-{seed}.npz").exists() for seed in range(seeds))
                if args.part == "replay" or (args.part == "all" and not have_fits):
                    replay(n, args.work, seeds)
                if args.part in ("all", "analysis"):
                    dataset = collect(n, seeds, args.work)
                    result = (
                        json.loads(OUTPUT.read_text())
                        if OUTPUT.exists()
                        else {
                            "components": COMPONENTS,
                            "units": ["rad"] * 3 + ["strain"] * 6,
                            "target_strain_sd": TARGET,
                            "origin": "minimum x and y of each map",
                            "table_units": {"rotation": "degree", "strain": "microstrain"},
                            "resolution": "first dyadic voxel width meeting target, null if none",
                            "uncertainty": "linearised inverse normal under the independent-window working weights",
                        }
                    )
                    result[str(n)] = dataset
                    result["reference_revision"] = "f7e4c39"
                    tmp = OUTPUT.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
                    tmp.replace(OUTPUT)
                    study_bed.log(f"saved n={n}, peak {study_bed.peak_gib():.2f} GiB")
            if args.part in ("all", "analysis"):
                tables(result)
