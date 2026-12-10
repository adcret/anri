"""Index the complete-count bed and compare two starts on its one sparse scan.

Run with python -m tests.unit.refine.study_index ACTION --work DIRECTORY.
Use prepare, index, truth, indexed, sd-truth, sd-indexed and tables in order. Separate processes bound
the lifetime of JAX executables. The indexer never reads the truth archive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from anri import utils
from anri.geom.detector import detector_from_basis
from anri.index import stages
from anri.io import imaged11, params, provenance
from anri.maths.utils import float64, fwhm_to_sigma
from tests.gonio import ROLES
from tests.unit.refine.bed import small_map


def log(msg):
    print(f"{perf_counter() - BEGIN:8.2f}s {msg}", flush=True)


def prepare(work):
    sparse = work / "bed_sparse.h5"
    log("Rendering complete counts, n=11, ten rings, full turn, 0.5 degree frames, 0.5 um rows")
    bed = small_map(sparse, n=11, rings=10, dty_step=0.5, ostep=0.5)
    geo = bed["geom"]
    log(f"Rendered {bed['photons']} photons, support {bed['window']}, capture {bed['stats']['captured_min'].min():.6f}")
    # Separate evaluation-only arrays from the instrument description the indexer receives.
    np.savez(
        work / "truth.npz",
        **{
            k: bed[k] for k in ("pos", "reference_ubi", "grain", "true_rotation", "true_strain", "hkls", "f2", "window")
        },
        sig_rot=bed["entries"]["sig_rot"],
    )
    imaged11.write_dataset(str(sparse), str(work), "bed", "scan", y0=geo["y0"])
    det = detector_from_basis(geo["s_step_lab"], geo["f_step_lab"], geo["det_origin_lab"], bed["det_shape"])
    detector = params.detector_table(det, bed["det_shape"], "simulation")
    detector["psf"] = {"core": params.quantity(geo["sig_psf"], "px")}
    tables = {
        "beam": {
            "wavelength": params.quantity(geo["wavelength"], "angstrom"),
            "bandwidth": params.quantity(geo["sig_wavelength"] / geo["wavelength"] / fwhm_to_sigma(1.0), "1"),
            "profile": "gaussian",
            "fwhm": params.quantity(geo["sig_beam"] / fwhm_to_sigma(1.0), "um"),
            "polarisation": params.quantity(geo["pol_factor"], "1"),
        },
        "optics": {"synthetic": {"convergence": params.quantity([geo["sig_ky"], geo["sig_kz"]], "rad")}},
        "detector": {"synthetic": detector},
        "gonio": {**ROLES, "offsets": {"dty": params.quantity(-geo["y0"], "um")}},
        "phases": {"Fe": str(Path(__file__).resolve().parents[2] / "data/cif/Fe_fcc.cif")},
    }
    (work / "geometry.toml").write_text(params.dumps_tables(tables))


def index(work):
    # The search uses the full fundamental zone. Only the fit histogram coarsens the native rows.
    timings = {}

    def timed(stage, *args, **kwargs):
        name = stage.__name__.removeprefix("stage_")
        log(f"Starting {name}")
        begin = perf_counter()
        path = stage(*args, out=str(work / f"bed_{name}.h5"), log=log, **kwargs)
        timings[name] = perf_counter() - begin
        (work / "index_times.json").write_text(json.dumps(timings, indent=2))
        return path

    histogram = timed(
        stages.stage_histogram,
        str(work),
        "bed",
        "scan",
        **ROLES,
        parfile=str(work / "geometry.toml"),
        rings=10,
        gridstep=2,
        bins=(0.5, 0.5),
        fit_factor=(4, 4),
        tth_tol=0.16,
    )
    search = timed(stages.stage_search, histogram, grid=3.0, lit=0.3)
    filtered = timed(stages.stage_filter, search, min_comp=0.35, keep=48, censor=0.0, max_iter=20, rtol=1e-3)
    fit = timed(
        stages.stage_fit,
        filtered,
        cand=96,
        censor=0.0,
        max_iter=24,
        rtol=1e-3,
        refine_to=0.3,
        levels=1,
        price_rounds=1,
        beam=1.0,
        absorption=False,
        block_gb=0.02,
    )
    timed(stages.stage_populations, fit, min_frac=0.1, occupied=0.2)


# Keep all original measurements. Limit angular acceptance and integration support
# equally for the two fits. Retain the independent PCG and outer stopping tests.
OPTIONS: dict = {"rel_width": 0.015, "reach": 4.0, "etacut": 0.35, "merge": 1.0, "batch": 32, "min_mass": 1e-6}
RENDER_WINDOW = (5, 9, 9)


def initial(work, label):
    from anri.refine.start import from_index

    pop = work / "bed_populations.h5"
    start = from_index(pop, window=RENDER_WINDOW)
    scan = start["scan"]
    # The simulation sets the strongest low-ring intensity to 400 photons times
    # 0.5 um. This known exposure sets volume units equally for both starts.
    low = np.sum(scan["hkls"] ** 2, axis=1) <= 12
    scan["f2"] *= 200 / scan["f2"][low].max()
    if label == "truth":
        with np.load(work / "truth.npz") as t:
            n = len(t["pos"])
            start.update(
                ubi=t["reference_ubi"],
                pos=t["pos"],
                density=np.ones(n),
                sig_rot=t["sig_rot"],
                voxel=np.arange(n),
                population=np.zeros(n, int),
                fraction=np.ones(n),
                seen=np.ones(n),
            )
    return start


def fit_map(work, label):
    from unittest.mock import patch

    from anri.refine import solve

    start = initial(work, label)
    log(f"{label} start, {len(start['ubi'])} populations, renderer support {RENDER_WINDOW}, {OPTIONS}")
    # The public driver returns the fit. Observe its worker's return to save the
    # exact last solved operator for report.covariance, also after PCG failure.
    # Run the original worker once with the driver's original inputs.
    worker = solve._fit_catalogue

    def save_linearisation(*args, **kwargs):
        fit, frozen = worker(*args, **kwargs)
        operator, anchor, precision = frozen
        np.savez(work / f"{label}_frozen.npz", **operator, anchor=anchor, precision=precision)
        return fit, frozen

    with patch.object(solve, "_fit_catalogue", save_linearisation):
        res = solve.refine_map(
            None,
            None,
            start,
            start["scan"],
            start["geom"],
            chunks=start["chunks"],
            log=log,
            epsilon=0.1,
            max_outer=7,
            max_iter=2000,
            **OPTIONS,
        )
    np.savez(
        work / f"{label}_solution.npz",
        **{
            k: res[k]
            for k in (
                "x",
                "flagged",
                "render_mean",
                "polar_rotation",
                "effective_strain",
                "status",
                "converged",
                "changes_sd",
                "null_directions",
            )
        },
    )
    (work / f"{label}_timings.json").write_text(json.dumps(res["timings"]))
    log(f"{label} {res['status']}, {sum(np.asarray(res['flagged']))} flagged")


def uncertainty(work, label):
    """Propagate the last solved linearisation through the coupled readout."""
    from anri.refine import report

    with np.load(work / f"{label}_frozen.npz") as saved:
        operator = {k: saved[k] for k in saved.files if k not in ("anchor", "precision")}
        n = len(saved["anchor"])
        log(f"{label} coupled covariance for {16 * n} moment coordinates")
        cov = report.covariance(operator, saved["anchor"], saved["precision"])
    np.savez(work / f"{label}_cov.npz", **{k: cov[k] for k in ("matrix", "null", "rank")})
    log(f"{label} coupled rank {cov['rank']}/{16 * n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "index", "truth", "indexed", "sd-truth", "sd-indexed", "tables"))
    parser.add_argument("--work", type=Path, default=Path("/private/tmp/anri-index-study"))
    parser.add_argument("--out", type=Path, default=Path("/private/tmp/anri-refine-index.json"))
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if args.action == "prepare":
        with float64():
            prepare(args.work)
    elif args.action == "index":
        index(args.work)
    elif args.action.startswith("sd-"):
        uncertainty(args.work, args.action[3:])
    elif args.action == "tables":
        tables(args.work, args.out)
    else:
        fit_map(args.work, args.action)


PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))
UNITS = np.array([180 / np.pi] * 3 + [1e6] * 6)


def change_reference(q):
    """Linear maps on the 16 integrated moments, from indexed to grain reference.

    If g_index = Q g_grain, then F_grain = F_index Q, C_grain = Q.T C_index Q.
    Apply that change to each unit column, including the volume column in D.
    """
    eye = np.eye(16)
    volume = eye[:, 0, None, None] * np.eye(3)
    first = eye[:, 1:10].reshape(16, 3, 3) + volume
    metric = np.zeros_like(first)
    metric[:, PACK[0], PACK[1]] = eye[:, 10:]
    metric[:, PACK[1], PACK[0]] = eye[:, 10:]
    d = first @ q[:, None] - volume
    # E already subtracts V I. Q is a rotation.
    e = q.transpose(0, 2, 1)[:, None] @ metric @ q[:, None]
    columns = np.concatenate(
        (np.broadcast_to(eye[:, :1], (len(q), 16, 1)), d.reshape(len(q), 16, 9), e[:, :, PACK[0], PACK[1]]), axis=2
    )
    return columns.swapaxes(1, 2)


def errors(y, truth):
    from scipy.spatial.transform import Rotation

    r = Rotation.from_rotvec(y[..., :3], degrees=True) * Rotation.from_rotvec(truth[..., :3], degrees=True).inv()
    return np.concatenate((r.as_rotvec(degrees=True), y[..., 3:] - truth[..., 3:]), axis=-1)


def match(start, truth):
    from scipy.spatial.transform import Rotation

    from anri.crystal import orientation, structure

    positions = {tuple(p): i for i, p in enumerate(truth["pos"])}
    ids = np.asarray([positions.get(tuple(p), -1) for p in start["pos"]])
    has = ids >= 0
    q = np.tile(np.eye(3), (len(ids), 1, 1))
    angle = np.full(len(ids), np.nan)
    b = structure.B_matrix(start["lattice"])
    ops = orientation.laue_rotations(structure.symmetry_matrices(start["space_group"]), b)
    grain_u = np.linalg.inv(truth["reference_ubi"][ids[has]]) @ np.linalg.inv(b)
    true_u = truth["true_rotation"][ids[has]] @ grain_u
    indexed_u = np.linalg.inv(start["ubi"][has]) @ np.linalg.inv(b)
    with float64():
        aligned, mis = orientation.closest_equivalent(true_u, indexed_u, ops)
    angle[has] = np.degrees(np.asarray(mis))
    q[has] = Rotation.from_matrix(np.asarray(aligned) @ grain_u.swapaxes(1, 2)).as_matrix()
    return ids, q, angle


def measurements(work, label, truth, truth_y):
    from scipy import sparse
    from scipy.spatial.transform import Rotation

    from anri.refine import report

    start = initial(work, label)
    ids, q, angle = match(start, truth)
    with np.load(work / f"{label}_solution.npz") as fit:
        x = fit["x"]
        flags = fit["flagged"]
        rotations, strains = fit["polar_rotation"], fit["effective_strain"]
        local_nulls = fit["null_directions"]
        valid = ~flags & np.isfinite(strains).all(axis=(1, 2)) & np.isfinite(rotations).all(axis=(1, 2)) & (x[:, 0] > 0)
        status = {
            "status": str(fit["status"]),
            "converged": bool(fit["converged"]),
            "change_sd": fit["changes_sd"],
            "flagged": int(flags.sum()),
            "invalid_readout": int((~valid).sum()),
            "population_count": len(x),
        }
    with np.load(work / f"{label}_cov.npz") as cov:
        status.update(rank=int(cov["rank"]), dimension=x.size)
        tr = sparse.block_diag(change_reference(q), format="csr")
        matrix = (tr @ cov["matrix"]) @ tr.T
        null = tr @ cov["null"]
        if null.shape[1]:
            null = np.linalg.qr(null)[0]
    all_x = (tr @ x.ravel()).reshape(x.shape)
    all_y = np.full((len(x), 9), np.nan)
    all_sd = np.full_like(all_y, np.nan)
    has_rotation = np.isfinite(rotations).all(axis=(1, 2))
    if has_rotation.any():
        all_y[has_rotation, :3] = Rotation.from_matrix(rotations[has_rotation] @ q[has_rotation]).as_rotvec(
            degrees=True
        )
    all_y[:, 3:] = (q.swapaxes(1, 2) @ strains @ q)[:, PACK[0], PACK[1]] * 1e6

    def region(indices, labels):
        flat = (16 * indices[:, None] + np.arange(16)).ravel()
        c = {"matrix": matrix[np.ix_(flat, flat)], "null": null[flat]}
        r = report.region_means({"x": all_x[indices]}, labels, c)
        return r["labels"], r["mean"] * UNITS, r["mean_sd"] * UNITS

    keep = np.flatnonzero(valid)
    if len(keep):
        _, all_y[keep], all_sd[keep] = region(keep, keep)
    pops = []
    for i, position in enumerate(start["pos"]):
        pops.append(
            {
                "position_um": position,
                "truth_voxel": ids[i],
                "grain": int(truth["grain"][ids[i]]) if ids[i] >= 0 else None,
                "population": start["population"][i],
                "index_fraction": start["fraction"][i],
                "sig_rot_deg": np.degrees(start["sig_rot"][i]),
                "initial_error_deg": angle[i],
                "volume": x[i, 0],
                "flagged": flags[i],
                "local_null_directions": local_nulls[i],
                "valid": valid[i],
                "fitted": all_y[i],
                "predicted_sd": all_sd[i],
            }
        )
    vox = np.full_like(truth_y, np.nan)
    sd = np.full_like(truth_y, np.nan)
    keep = np.flatnonzero(valid & (ids >= 0))
    if len(keep):
        row, values, uncertainties = region(keep, ids[keep])
        vox[row], sd[row] = values, uncertainties
    status["voxels_with_nonestimable_components"] = int(np.isinf(sd).any(axis=1).sum())
    group = truth["grain"]
    rows = {}
    for g in [*np.unique(group), "all"]:
        subset = np.ones(len(group), bool) if g == "all" else group == g
        sel = subset & np.isfinite(vox).all(axis=1)
        if not sel.any():
            rows[str(g)] = {"matched_valid": 0, "truth_voxels": int(subset.sum())}
            continue
        ii = keep[subset[ids[keep]]]
        _, mean, msd = region(ii, np.zeros(len(ii), int))
        main = np.flatnonzero((start["population"] == 0) & (ids >= 0) & subset[ids])
        initial_rot = Rotation.from_matrix(q[main]).as_rotvec(degrees=True)
        initial_error = errors(np.column_stack((initial_rot, np.zeros((len(main), 6)))), truth_y[ids[main]])
        err = errors(vox[sel], truth_y[sel])
        # Each truth voxel has unit volume. Retain the effect of missing voxels
        # on the full-grain mean as well as comparison on the recovered support.
        matched_truth = np.mean(truth_y[sel], axis=0)
        rows[str(g)] = {
            "matched_valid": int(sel.sum()),
            "truth_voxels": int(subset.sum()),
            "initial_main_rms": rms(initial_error),
            "voxel_rms": rms(err),
            "voxel_pred_sd": rms(sd[sel]),
            "fitted_mean": mean[0],
            "truth_mean": truth_y[subset].mean(axis=0),
            "mean_error": errors(mean[0], matched_truth),
            "mean_pred_sd": msd[0],
            "full_grain_mean_error": errors(mean[0], truth_y[subset].mean(axis=0)),
        }
    status["timings_s"] = json.loads((work / f"{label}_timings.json").read_text())
    return {"status": status, "populations": pops, "grain": rows}, vox, sd


def rms(a):
    return [np.sqrt(np.mean(np.sum(a[:, :3] ** 2, axis=1))), np.sqrt(np.mean(a[:, 3:] ** 2))]


def clean(value):
    """Represent unavailable/nonestimable numbers as JSON null, preserving the status fields."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def tables(work, out):
    from scipy.spatial.transform import Rotation

    with np.load(work / "truth.npz") as t:
        truth = dict(t)
    true_y = np.column_stack(
        (
            Rotation.from_matrix(truth["true_rotation"]).as_rotvec(degrees=True),
            truth["true_strain"][:, PACK[0], PACK[1]] * 1e6,
        )
    )
    result = {
        "units": [
            "rotvec_x_deg",
            "rotvec_y_deg",
            "rotvec_z_deg",
            "xx_microstrain",
            "yy_microstrain",
            "zz_microstrain",
            "yz_microstrain",
            "xz_microstrain",
            "xy_microstrain",
        ],
        "reference": "unstrained grain mean, nearest crystal symmetry equivalent; unmatched entries use their indexed reference",
        "mean_weight": "valid fitted populations weighted by fitted volume; truth has unit volume per voxel",
        "uncertainty": "conditional on the last solved linearisation and independent-window Poisson weights",
        "settings": {**OPTIONS, "render_window": RENDER_WINDOW, "max_outer": 7, "max_iter": 2000},
        "nonfinite": "null",
        "sparse": str(work / "bed_sparse.h5"),
        "index_seconds": json.loads((work / "index_times.json").read_text()),
        "fits": {},
        "voxels": [],
    }
    start = initial(work, "indexed")
    # Verify the handoff independently of the fit. Ring files may list the
    # symmetry-equivalent reflections in a different order than the simulator.
    by_hkl = {tuple(h): weight for h, weight in zip(truth["hkls"], truth["f2"])}
    scan = start["scan"]
    if set(by_hkl) != {tuple(h) for h in scan["hkls"]}:
        raise ValueError("the indexer's and renderer's reflection tables differ")
    reference_f2 = np.array([by_hkl[tuple(h)] for h in scan["hkls"]])
    result["max_relative_f2_difference"] = np.max(np.abs(scan["f2"] / reference_f2 - 1))
    ds = imaged11.read_dataset(start["dataset_file"])
    with h5py.File(start["sparsefile"]) as recorded:
        for key in ("omega", "dty"):
            delta = (
                np.max(np.abs(scan[key][i] - recorded[f"{group}/measurement/{ds[key + 'motor']}"][()]))
                for i, group in enumerate(ds["scans"])
            )
            result[f"max_{key}_motor_difference"] = max(delta)
    result["index_stages"] = {}
    for path in provenance.chain(str(work / "bed_populations.h5")):
        p = provenance.read_provenance(path)
        result["index_stages"][p["stage"]] = {
            "path": path,
            "id": p["id"],
            "options": p["options"],
            "results": p["results"],
        }
    ids, _, angle = match(start, truth)
    main = start["population"] == 0
    matched = main & (ids >= 0)
    main_angle = np.full(len(true_y), np.nan)
    main_angle[ids[matched]] = angle[matched]
    _, sizes = np.unique(start["voxel"], return_counts=True)
    multiplicities, counts_by_size = np.unique(sizes, return_counts=True)
    index_summary = {
        "missing": int(np.isnan(main_angle).sum()),
        "spurious": int((main & (ids < 0)).sum()),
        "counts": {str(k): int(n) for k, n in zip(multiplicities, counts_by_size)},
        "main_misorientation_deg": np.percentile(angle[matched], [50, 90, 100]),
        "sig_rot_all_deg": np.percentile(np.degrees(start["sig_rot"]), [0, 50, 90, 100]),
    }
    result["index"] = index_summary
    for i, pos in enumerate(truth["pos"]):
        result["voxels"].append(
            {
                "position_um": pos,
                "grain": truth["grain"][i],
                "truth": true_y[i],
                "index_misorientation_deg": main_angle[i],
            }
        )
    for label in ("truth", "indexed"):
        res, y, sd = measurements(work, label, truth, true_y)
        result["fits"][label] = res
        for i, voxel in enumerate(result["voxels"]):
            voxel[label + "_start"] = {"fitted": y[i], "predicted_sd": sd[i]}
        print(
            f"\n{label} start. Rotation [deg] / strain [microstrain]. "
            "Mean errors compare the matched voxel support; SDs use the coupled normal."
        )
        print("grain valid/truth   main start RMS    voxel RMS       voxel pred       mean error       mean pred")
        for g, r in res["grain"].items():
            print(g, f"{r['matched_valid']}/{r['truth_voxels']}", end="  ")
            if r["matched_valid"]:
                for key in ("initial_main_rms", "voxel_rms", "voxel_pred_sd", "mean_error", "mean_pred_sd"):
                    v = r[key] if len(r[key]) == 2 else rms(np.asarray(r[key])[None])
                    print(f"{v[0]:.5g}/{v[1]:.5g}", end="   ")
            print()
    paired = {label: np.stack([v[label + "_start"]["fitted"] for v in result["voxels"]]) for label in result["fits"]}
    common = np.isfinite(paired["truth"]).all(axis=1) & np.isfinite(paired["indexed"]).all(axis=1)
    result["paired_voxel_comparison"] = {
        "voxels": int(common.sum()),
        "rms": {key: rms(errors(values[common], true_y[common])) for key, values in paired.items() if common.any()},
    }
    out.write_text(json.dumps(clean(result), indent=1, allow_nan=False) + "\n")
    print("\nSummary")
    print("1. One complete-count realization, n=11, ten rings, full turn, 0.5 um rows, 0.5 degree frames.")
    print("2. Indexer stage seconds", {k: round(v, 2) for k, v in result["index_seconds"].items()})
    print("3. Occupied voxel counts by number of populations", index_summary["counts"])
    print("4. Missing and spurious voxels", index_summary["missing"], index_summary["spurious"])
    print("5. Main index angle median / p90 / max [deg]", index_summary["main_misorientation_deg"])
    print("6. Indexed sig_rot min / median / p90 / max [deg]", index_summary["sig_rot_all_deg"], "truth 0.02")
    for number, (label, res) in enumerate(result["fits"].items(), 7):
        overall = res["grain"]["all"]
        metrics = [
            " / ".join(f"{value:.5g}" for value in overall.get(key, ())) for key in ("voxel_rms", "voxel_pred_sd")
        ]
        print(
            f"{number}. {label} {res['status']['status']}, {res['status']['flagged']} flagged,",
            f"voxel RMS {metrics[0]}, predicted {metrics[1]}",
        )
    multi_ids = np.unique(start["voxel"])[sizes > 1]
    multi = [
        (p["position_um"].tolist(), int(p["population"]), round(float(p["volume"]), 5), bool(p["flagged"]))
        for p, v in zip(result["fits"]["indexed"]["populations"], start["voxel"])
        if v in multi_ids
    ]
    print("9. Multiple populations (position, slot, volume, flag)", multi)
    print("10. Coupled ranks", {k: (r["status"]["rank"], r["status"]["dimension"]) for k, r in result["fits"].items()})
    print("11. RMS on voxels valid for both fits", clean(result["paired_voxel_comparison"]))
    print("12. Numerical limits and plotting file", OPTIONS, RENDER_WINDOW, out)


if __name__ == "__main__":
    utils.setup(4)
    BEGIN = perf_counter()
    main()
