"""Index the complete-count bed and compare two starts on its one sparse scan.

Run with python -m tests.unit.refine.study_index ACTION --work DIRECTORY.
Use prepare, index, truth, indexed, sd-truth, sd-indexed and tables in order. Separate processes bound
the lifetime of JAX executables. The indexer never reads the truth archive.

For the fine-frame study use --fine-n 7 or 11 for prepare and index (optionally --full-turn
at preparation). Each fit command then uses the saved scan settings. The additional fits are
true-spread, double-spread and cut. Run fine-tables with --work pointing to the parent of n7/n11.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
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
    print(
        f"{datetime.now().astimezone().isoformat(timespec='seconds')} {perf_counter() - BEGIN:8.2f}s {msg}", flush=True
    )


def prepare(work, fine_n=None, full_turn=False):
    sparse = work / "bed_sparse.h5"
    n, rings, step = (11, 10, 0.5) if fine_n is None else (fine_n, 5, 0.05)
    angle = 180 if fine_n is None or full_turn else 90
    log(f"Rendering n={n}, {rings} rings, omega ±{angle} deg, {step} deg frames, 0.5 um rows")
    bed = small_map(sparse, n=n, rings=rings, dty_step=0.5, ostep=step, omega_range=(-angle, angle))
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
    (work / "scan.json").write_text(
        json.dumps(
            clean(
                {
                    "n": n,
                    "rings": rings,
                    "frame_deg": step,
                    "omega_range_deg": [-angle, angle],
                    "dty_step_um": 0.5,
                    "window": bed["window"],
                    "photons": bed["photons"],
                    "captured_min": bed["stats"]["captured_min"].min(),
                }
            )
        )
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


def index(work, rings=10, gridstep=2):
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
        rings=rings,
        gridstep=gridstep,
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
FINE_CASES = ("truth", "indexed", "true-spread", "double-spread", "cut", "main", "main-true-spread")


def fine_scan(work):
    path = work / "scan.json"
    if path.exists():
        scan = json.loads(path.read_text())
        if scan["frame_deg"] == 0.05:
            return scan
    return None


def initial(work, label):
    from anri.refine.start import from_index

    pop = work / "bed_populations.h5"
    fine = fine_scan(work)
    window = tuple(fine["window"]) if fine else RENDER_WINDOW
    if fine and "refine_frames" in fine:  # phantoms rendered with window classes (study_phantom)
        window = (fine["refine_frames"], *window[1:])
    start = from_index(pop, window=window)
    scan = start["scan"]
    # The simulation sets the strongest low-ring intensity to 400 photons times the dty step.
    # This known exposure sets volume units equally for all starts.
    low = np.sum(scan["hkls"] ** 2, axis=1) <= 12
    scan["f2"] *= 400 * (fine["dty_step_um"] if fine else 0.5) / scan["f2"][low].max()
    if fine and fine.get("cut"):
        # The phantom's file was thresholded: model the recording (rec-expected), as the simulator rendered it.
        scan.update(cut=fine["cut"], pixels_in_spot=fine["pixels_in_spot"], min_value=1e-3,
                    max_frames=fine.get("max_frames"))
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
    elif label in ("true-spread", "main-true-spread"):
        with np.load(work / "truth.npz") as t:
            spread = np.unique(t["sig_rot"])
            if len(spread) != 1:
                raise ValueError("the true-spread control requires a common phantom spread")
            start["sig_rot"] = np.full(len(start["ubi"]), spread[0])
    elif label == "double-spread":
        start["sig_rot"] *= 2
    if label.startswith("drop-"):
        # Diagnostic: the indexed start without the listed populations (indices into the populations file).
        drop = [int(i) for i in label[5:].split("-")]
        keep = np.setdiff1d(np.arange(len(start["ubi"])), drop)
        for key in ("ubi", "pos", "density", "sig_rot", "voxel", "population", "fraction", "seen"):
            if key in start:
                start[key] = start[key][keep]
    if label in ("main", "main-true-spread"):
        # Oracle ablation on these beds: the matched truth has one population at
        # every occupied position and the main indexed slot contains that population.
        keep = start["population"] == 0
        for key in ("ubi", "pos", "density", "sig_rot", "voxel", "population", "fraction", "seen"):
            start[key] = start[key][keep]
    return start


def paired_cut(work, start):
    from shutil import copyfile

    from anri.refine.start import _chunks
    from tests.unit.refine.bed import _finish_row

    scan = start["scan"]
    path = work / "cut_sparse.h5"
    copyfile(start["sparsefile"], path)
    photons = 0
    with h5py.File(path, "r+") as data:
        for i, (omega, dty) in enumerate(zip(scan["omega"], scan["dty"])):
            _, count = _finish_row(data, i, 1, omega, dty, scan["det_shape"], 1, 3)
            photons += count
    scan.update(cut=1, pixels_in_spot=3, min_value=1e-3)
    # This synthetic dataset has neither a monitor nor a spatial distortion file.
    ds = imaged11.read_dataset(start["dataset_file"])
    start["open_chunks"] = lambda: _chunks(ds, str(path), None, {})
    start["chunks"] = start["open_chunks"]()
    log(f"Same Poisson exposures after cut=1 and pixels_in_spot=3: {photons} photons")
    return photons


def fit_map(work, label, seconds=None, rebuild_after=0):
    from unittest.mock import patch

    from anri.refine import solve

    start = initial(work, label)
    fine = fine_scan(work)
    photons = paired_cut(work, start) if label == "cut" else None
    log(f"{label} start, {len(start['ubi'])} populations, renderer support {start['scan']['window']}, {OPTIONS}")
    # The public driver returns the fit. Observe its worker's return to save the
    # exact last solved operator for report.covariance, also after PCG failure.
    # Run the original worker once with the driver's original inputs.
    worker = solve._fit_catalogue

    def save_linearisation(*args, **kwargs):
        if seconds is not None:
            kwargs["deadline"] = kwargs["begin"] + seconds
        fit, frozen = worker(*args, **kwargs)
        operator, anchor, precision = frozen
        np.savez(work / f"{label}_frozen.npz", **operator, anchor=anchor, precision=precision)
        return fit, frozen

    begin = perf_counter()
    with patch.object(solve, "_fit_catalogue", save_linearisation):
        res = solve.refine_map(
            None,
            None,
            start,
            start["scan"],
            start["geom"],
            chunks=start["open_chunks"] if rebuild_after else start["chunks"],
            rebuild_after=rebuild_after,
            log=log,
            epsilon=0.1,
            max_outer=50 if fine else 7,
            max_iter=2000,
            response="rendered",
            block_size=512 if fine else 4096,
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
                "last_mean_step",
                "last_step",
            )
        },
    )
    if fine:
        history = {k: res[k] for k in ("changes", "changes_sd", "chi2", "trials", "damping", "accepted", "rejected", "pcg")}
        if "passes" in res:
            history.update(passes=res["passes"], accepted=sum(p["accepted"] for p in res["passes"]),
                           rejected=sum(p["rejected"] for p in res["passes"]), rebuild_after=rebuild_after)
        history.update(
            fit_s=perf_counter() - begin,
            deadline_s=seconds,
            windows=len(res["wrow"]),
            lit=len(res["src"]),
            photons=fine["photons"] if photons is None else photons,
            deficit_evaluations=len(res["timings"]["deficit"]),
            max_deficit_fraction=np.max(res["deficit_fraction"]),
        )
        (work / f"{label}_history.json").write_text(json.dumps(clean(history), allow_nan=False))
        np.savez(
            work / f"{label}_windows.npz",
            row=res["wrow"],
            branch=res["wbranch"],
            residual=res["residual"],
            lit_row=res["row"],
            lit_src=res["src"],
        )
    (work / f"{label}_timings.json").write_text(json.dumps(res["timings"]))
    log(f"{label} {res['status']}, {sum(np.asarray(res['flagged']))} flagged")


def uncertainty(work, label):
    """Propagate the last solved linearisation through the coupled readout."""
    from anri.refine import report

    tick = perf_counter()
    with np.load(work / f"{label}_frozen.npz") as saved:
        operator = {k: saved[k] for k in saved.files if k not in ("anchor", "precision")}
        n = len(saved["anchor"])
        log(f"{label} coupled covariance for {16 * n} moment coordinates")
        if "response" in operator:
            response, mass = operator["response"], operator["mass"]
            used = np.unique(operator["nbr"][operator["nbr"] >= 0])
            bad = used[(mass[used] > 0) & ~np.isfinite(response[used]).all(axis=(1, 2))]
            if len(bad):
                src = operator["src"][bad]
                failure = {
                    "reason": "Nonfinite rendered derivatives on positive-mass neighbours",
                    "lit_entries": bad,
                    "sources": src,
                    "population_indices": operator["pop"][src],
                    "mass": mass[bad],
                    "nonfinite_derivatives": int((~np.isfinite(response[bad])).sum()),
                    "nonfinite_primal_values": {
                        k: int((~np.isfinite(operator[k])).sum()) for k in ("mass", "mean", "cov")
                    },
                }
                np.savez(work / f"{label}_cov.npz", error=json.dumps(clean(failure)), seconds=perf_counter() - tick)
                log(f"{label} SD unavailable: {len(bad)} positive-mass neighbours with nonfinite derivatives")
                return
        cov = report.covariance(operator, saved["anchor"], saved["precision"])
    np.savez(
        work / f"{label}_cov.npz", seconds=perf_counter() - tick, **{k: cov[k] for k in ("matrix", "null", "rank")}
    )
    log(f"{label} coupled rank {cov['rank']}/{16 * n}")


def support_capture(work, label):
    """Unweighted capture of the in-scan Gaussian over the actual starting row/source pairs."""
    import jax

    from anri.fwd.render import _phase_jax, _render_peaks
    from anri.refine import catalogue, solve

    start = initial(work, label)
    scan = start["scan"]
    sources = jax.device_put(catalogue.sources(start["ubi"], scan["hkls"]))
    with np.load(work / f"{label}_windows.npz") as w:
        if "lit_row" in w:
            lit = {"row": w["lit_row"], "src": w["lit_src"]}
        else:
            with np.load(work / f"{label}_frozen.npz") as op:
                # Early checkpoints kept window rows. Neighbours are always in that same row.
                src, neighbours = op["src"], op["nbr"]
                win, slot = np.nonzero(neighbours >= 0)
                row = np.full(len(src), -1, np.int32)
                row[neighbours[win, slot]] = w["row"][win]
                if np.any(row < 0):
                    raise ValueError("the saved windows do not cover every lit entry")
                lit = {"row": row, "src": src}
    with float64():
        rows, _, row_ids, ids, take = solve._render_plan(lit, scan["omega"], scan["dty"], OPTIONS["batch"])
        ent, h, f = _phase_jax(start, scan["hkls"], scan["f2"])

        def capture(batch):
            r, s = batch
            row = jax.tree_util.tree_map(lambda x: x[r], rows)
            captured, in_range = _render_peaks(
                sources["pop"][s],
                sources["refl"][s],
                sources["branch"][s],
                ent,
                h,
                f,
                start["geom"],
                row,
                scan["window"],
                scan["det_shape"],
                None,
            )[3:5]
            return captured / in_range

        fractions = np.asarray(jax.lax.map(capture, (row_ids, ids)).ravel()[take])
    summary = {
        "min_p10_median": np.percentile(fractions, [0, 10, 50]),
        "fraction_below_99pct": np.mean(fractions < 0.99),
    }
    (work / f"{label}_capture.json").write_text(json.dumps(clean(summary), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("prepare", "index", "tables", "fine-tables", *FINE_CASES, *("sd-" + case for case in FINE_CASES),
                 "drop-24", "drop-26"),
    )
    parser.add_argument("--work", type=Path, default=Path("/private/tmp/anri-index-study"))
    parser.add_argument("--out", type=Path, default=Path("/private/tmp/anri-refine-index.json"))
    parser.add_argument("--fine-n", type=int, choices=(7, 11), help="five rings and 0.05 degree frames")
    parser.add_argument("--full-turn", action="store_true")
    parser.add_argument("--rebuild-after", type=int, default=0, help="check the measurement catalogue every N steps")
    parser.add_argument(
        "--seconds", type=float, help="fit deadline including catalogue construction and sparse reading"
    )
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if args.action == "prepare":
        with float64():
            prepare(args.work, args.fine_n, args.full_turn)
    elif args.action == "index":
        index(args.work, 5 if args.fine_n else 10)
    elif args.action.startswith("sd-"):
        uncertainty(args.work, args.action[3:])
        if fine_scan(args.work):
            if args.action[3:] in ("indexed", "true-spread", "double-spread"):
                support_capture(args.work, args.action[3:])
            fine_tables(args.work.parent)
    elif args.action == "fine-tables":
        fine_tables(args.work)
    elif args.action == "tables":
        tables(args.work, args.out)
    else:
        fit_map(args.work, args.action, args.seconds, args.rebuild_after)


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
    tr = sparse.block_diag(change_reference(q), format="csr")
    matrix = null = volumes = None
    with np.load(work / f"{label}_cov.npz") as cov:
        status.update(rank=int(cov["rank"]) if "rank" in cov else None, dimension=x.size)
        if "seconds" in cov:
            status["covariance_s"] = float(cov["seconds"])
        if "error" in cov:
            status["covariance_failure"] = json.loads(str(cov["error"]))
        else:
            volumes = report.volume_report(x, {"matrix": cov["matrix"], "null": cov["null"]})
            status["empty"] = int(volumes["empty"].sum())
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
        if matrix is None:
            groups = np.unique(labels)
            members = [indices[labels == group] for group in groups]
            mean = np.stack([np.average(all_y[j], weights=x[j, 0], axis=0) for j in members])
            return groups, mean, np.full_like(mean, np.nan)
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
                "start_rotvec_deg": Rotation.from_matrix(q[i]).as_rotvec(degrees=True),
                "volume": x[i, 0],
                "volume_sd": None if volumes is None else volumes["volume_sd"][i],
                "empty": None if volumes is None else volumes["empty"][i],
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


def scan_results(work):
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
        "all_matched_population_misorientation_deg": np.percentile(angle[ids >= 0], [50, 90, 100]),
        "sig_rot_all_deg": np.percentile(np.degrees(start["sig_rot"]), [0, 50, 90, 100]),
        "true_sig_rot_deg": np.unique(np.degrees(truth["sig_rot"])),
    }
    result["index"] = index_summary
    counts_at_truth = np.bincount(ids[ids >= 0], minlength=len(true_y))
    for i, pos in enumerate(truth["pos"]):
        result["voxels"].append(
            {
                "position_um": pos,
                "grain": truth["grain"][i],
                "reference_ubi": truth["reference_ubi"][i],
                "truth": true_y[i],
                "truth_sig_rot_deg": np.degrees(truth["sig_rot"][i]),
                "indexed_population_count": int(counts_at_truth[i]),
                "index_misorientation_deg": main_angle[i],
            }
        )
    return result, truth, true_y


def tables(work, out):
    result, truth, true_y = scan_results(work)
    index_summary = result["index"]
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
    start = initial(work, "indexed")
    voxel_ids, sizes = np.unique(start["voxel"], return_counts=True)
    multi_ids = voxel_ids[sizes > 1]
    multi = [
        (p["position_um"].tolist(), int(p["population"]), round(float(p["volume"]), 5), bool(p["flagged"]))
        for p, v in zip(result["fits"]["indexed"]["populations"], start["voxel"])
        if v in multi_ids
    ]
    print("9. Multiple populations (position, slot, volume, flag)", multi)
    print("10. Coupled ranks", {k: (r["status"]["rank"], r["status"]["dimension"]) for k, r in result["fits"].items()})
    print("11. RMS on voxels valid for both fits", clean(result["paired_voxel_comparison"]))
    print("12. Numerical limits and plotting file", OPTIONS, RENDER_WINDOW, out)


def shared_chi2(work, fits):
    """Compare final whitened residuals on identical windows across the three spread settings."""
    labels = ("indexed", "true-spread", "double-spread")
    if not all(label in fits for label in labels):
        return
    windows = {}
    for label in labels:
        with np.load(work / f"{label}_windows.npz") as w, np.load(work / f"{label}_frozen.npz") as op:
            # Width is a fixed function of the centre. Exact coordinate equality also fixes its metric.
            keys = zip(w["row"], w["branch"], map(tuple, op["centre"]))
            windows[label] = dict(zip(keys, np.sum(w["residual"] ** 2, axis=1)))
            if len(windows[label]) != len(op["centre"]):
                raise ValueError("duplicate window in the spread comparison")
    common = set.intersection(*(set(rows) for rows in windows.values()))
    for label in labels:
        fits[label]["common_spread_windows"] = len(common)
        fits[label]["common_spread_chi2"] = sum(windows[label][key] for key in sorted(common))


def fine_fit(work, label, truth, true_y, voxels):
    """Score matched voxels and save their plot coordinates in the grain reference."""
    fit, y, sd = measurements(work, label, truth, true_y)
    history = json.loads((work / f"{label}_history.json").read_text())
    valid = np.isfinite(y).all(axis=1)
    error = np.full_like(y, np.nan)
    if valid.any():
        error[valid] = errors(y[valid], true_y[valid])
    angle = np.linalg.norm(error[:, :3], axis=1)
    main = {p["truth_voxel"]: p for p in fit["populations"] if p["population"] == 0}
    for i, voxel in enumerate(voxels):
        p = main.get(i, {})
        voxel[label] = {
            "start_error_deg": p.get("initial_error_deg"),
            "start_rotvec_deg": p.get("start_rotvec_deg"),
            "fitted": y[i],
            "error": error[i],
            "fitted_error_deg": angle[i],
            "predicted_sd": sd[i],
        }
    err_rms, sd_rms = (rms(a[valid]) if valid.any() else [np.nan, np.nan] for a in (error, sd))
    maxes = [angle[valid].max(), np.abs(error[valid, 3:]).max()] if valid.any() else [np.nan, np.nan]
    sigma = np.asarray(sd_rms)
    ratio = np.divide(err_rms, sigma, out=np.full(2, np.nan), where=np.isfinite(sigma) & (sigma > 0))
    metrics = np.column_stack((err_rms, maxes, sd_rms, ratio))
    fit.update(history=history, final_chi2=history["chi2"][-1], rotation=metrics[0], strain=metrics[1])
    accepted_steps = np.flatnonzero(np.diff(history["chi2"]) < 0)
    fit["last_accepted_change_sd"] = history["changes_sd"][accepted_steps[-1]] if len(accepted_steps) else None
    single = valid & np.array([v["indexed_population_count"] == 1 for v in voxels])
    fit["singly_indexed_voxels"] = {
        "count": int(single.sum()),
        "rms_error": rms(error[single]) if single.any() else None,
        "rms_sd": rms(sd[single]) if single.any() else None,
    }
    capture = work / f"{label}_capture.json"
    if capture.exists():
        fit["start_render_capture"] = json.loads(capture.read_text())
    # The RMS ratio can be dominated by one poorly determined voxel. Also keep
    # the RMS of individual error/SD ratios on estimable readouts.
    for name, difference, sigma in (
        ("angle", angle, np.linalg.norm(sd[:, :3], axis=1)),
        ("strain_component", error[:, 3:], sd[:, 3:]),
    ):
        use = np.isfinite(difference) & np.isfinite(sigma) & (sigma > 0)
        fit[name + "_standardized_rms"] = np.sqrt(np.mean((difference[use] / sigma[use]) ** 2)) if use.any() else None
        fit[name + "_standardized_count"] = int(use.sum())
        rms_error, rms_sd = (np.sqrt(np.mean(a[use] ** 2)) if use.any() else np.nan for a in (difference, sigma))
        fit[name + "_estimable"] = {
            "count": int(use.sum()),
            "matched_finite_estimates": int(np.isfinite(difference).sum()),
            "rms_error": rms_error,
            "rms_sd": rms_sd,
            "ratio": rms_error / rms_sd,
        }
    return fit


def fit_lines(work, label, fit):
    lines = []
    s = fit["status"]
    history = fit["history"]
    metrics = (fit["rotation"], fit["strain"])
    counts = fit["grain"]["all"]
    last = fit["last_accepted_change_sd"]
    fields = " ".join("/".join(f"{v:.5g}" for v in m) for m in metrics)
    lines.append(
        f"{work.name} {label} {s['status']} {counts['matched_valid']}/{counts['truth_voxels']} "
        f"{s['flagged']}/{s['population_count']} {history['accepted']}/{history['rejected']} "
        f"{last if last is None else format(last, '.5g')} {fit['final_chi2']:.9g} {fields} {history['fit_s']:.2f}"
    )
    lines.append(f"  chi2 history {history['chi2']}\n  full change in SD {history['changes_sd']}")
    lines.append(
        f"  singly indexed voxels {fit['singly_indexed_voxels']['count']}, rotation/strain RMS "
        f"{fit['singly_indexed_voxels']['rms_error']}"
    )
    if "start_render_capture" in fit:
        lines.append(f"  starting in-scan peak fraction inside the render support: {fit['start_render_capture']}")
    for measurement in ("angle", "strain_component"):
        e = fit[measurement + "_estimable"]
        lines.append(
            f"  {measurement} estimable {e['count']}/{e['matched_finite_estimates']}, "
            f"RMS error/SD/ratio {e['rms_error']:.5g}/{e['rms_sd']:.5g}/{e['ratio']:.5g}"
        )
    if "covariance_failure" in s:
        failure = s["covariance_failure"]
        lines.append(
            f"  SD unavailable: {failure['reason']}, {failure['nonfinite_derivatives']} derivatives "
            f"in {len(failure['lit_entries'])} entries of sources {np.unique(failure['sources'])}"
        )
    return lines


def fine_tables(root):
    """One row per fit and plot coordinates for every voxel, including missing estimates."""
    runs = {}
    details = []
    lines = [
        (
            "Rotation in degrees, strain in microstrain. Rotation errors are geodesic angles. "
            "Strain errors pool the six tensor components. SD is RMS predicted uncertainty. "
            "Ratios divide RMS error by RMS SD on the same matched voxels."
        ),
        (
            "n case stop valid/truth flags/pop A/R last_accepted_change_sd chi2 rot_RMS/max/SD/ratio "
            "strain_RMS/max/SD/ratio fit_s"
        ),
    ]
    for work in (root / "n7", root / "n11"):
        if not (work / "bed_populations.h5").exists():
            continue
        data, truth, true_y = scan_results(work)
        scan = fine_scan(work)
        data["scan"] = scan
        data["scan"].update(seed=0, fluence=400, recording="Poisson", truth_voxel_um=1.0)
        revision_file = root / "source" / "revision"
        if revision_file.is_file():
            data["library_revision"] = revision_file.read_text().strip()
        data["settings"].update(
            render_window=scan["window"], response="rendered", max_outer=50, epsilon=0.1, block_size=512
        )
        data["rotation_error"] = "principal rotation vector of Rfit @ Rtruth.T, degrees"
        data["spread_comparison"] = "same complete counts, indexed references and simulator support"
        data["cut_comparison"] = "same indexed populations, same Poisson draw segmented with cut=1 and pixels_in_spot=3"
        data["index_total_s"] = sum(data["index_seconds"].values())
        data["metric_order"] = ["rms_error", "max_error", "rms_sd", "rms_error_over_rms_sd"]
        idx = data["index"]
        details.append(
            f"{work.name} index {data['index_total_s']:.2f} s, misorientation p50/p90/max "
            f"main {idx['main_misorientation_deg']}, all {idx['all_matched_population_misorientation_deg']}, "
            f"sig_rot min/p50/p90/max {idx['sig_rot_all_deg']}, "
            f"true {idx['true_sig_rot_deg']}, missing {idx['missing']}, spurious {idx['spurious']}"
        )
        for label in FINE_CASES:
            if not (work / f"{label}_cov.npz").exists():
                continue
            fit = fine_fit(work, label, truth, true_y, data["voxels"])
            data["fits"][label] = fit
            summary, *history = fit_lines(work, label, fit)
            lines.append(summary)
            details.extend([f"{work.name} {label}", *history])
        shared_chi2(work, data["fits"])
        for label, fit in data["fits"].items():
            if "common_spread_chi2" in fit:
                details.append(
                    f"  {label} shared-window chi2 {fit['common_spread_chi2']:.9g} "
                    f"({fit['common_spread_windows']} of {fit['history']['windows']} windows)"
                )
        runs[work.name] = data
    for name, value in (
        ("index.json", json.dumps(clean(runs), indent=1, allow_nan=False)),
        ("tables.log", "\n".join([*lines, "", *details])),
    ):
        temp = root / (name + ".tmp")
        temp.write_text(value + "\n")
        temp.replace(root / name)
    log("Wrote " + ", ".join(f"{key} {list(data['fits'])}" for key, data in runs.items()))


if __name__ == "__main__":
    utils.setup(2)
    BEGIN = perf_counter()
    main()
