"""Study convergence on fixed-window beds. Run as python -m tests.unit.refine.study_weak.

Use 'fit N RESPONSE FACTOR DATA EPSILON', then 'analyse LABEL' and 'tables'. For
example, 'fit 7 rendered 1 poisson 0.1' writes 'n7-rendered-1x-poisson-e0.1'.
Run 'analyse n7-rendered-1x-poisson-e0.1' for both spectra. FACTOR is
one or five, DATA is poisson or expected. Smaller epsilons continue the preceding
fit with its integrated moments and integration support. All writes are in WORK.

For H=A.T W A, H v=lambda v and unit v, z=sqrt(lambda) v.T (x-xtrue).
For the linearised fit with noise covariance S and observation bias b, the mode
has variance v.T A.T W S W A v/lambda and mean v.T A.T W b/sqrt(lambda).
The unit-variance reference requires the correct precision on the measured space.
The fit uses variances from the data, a floor, and independent-window weights.
A single draw has sampling scatter even when the precision is exact. Comparing
starts on identical data cancels the draw. A mean-component step threshold does
not bound the remaining error in all coupled modes. The full normal uses 16 P
columns and at most 5 L independent scalar window features before shared noise.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import signal
from datetime import datetime
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

import jax
import numpy as np
from scipy import linalg, sparse

from anri import utils
from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import report, solve
from tests.unit.refine import study_bed, study_solver

WORK = Path("/private/tmp/anri-weak")
INPUTS = Path("/private/tmp/anri-inner-study")
PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))


def log(message):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with (WORK / "run.log").open("a") as f:
        print(stamp, message, file=f)
    print(stamp, message, flush=True)


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False) + "\n")
    temp.replace(path)


def memory_guard():
    while True:
        rss = study_bed.peak_gib() * 2**30
        if rss >= 4.85e9:
            log(f"study memory guard at {rss / 1e9:.2f} GB")
            os._exit(75)
        sleep(0.5)


def moments(mean, volume):
    d = mean - np.eye(3)
    dt = d.swapaxes(1, 2)
    e = d + dt + dt @ d
    return volume[:, None] * np.column_stack((np.ones(len(d)), d.reshape(-1, 9), e[:, PACK[0], PACK[1]]))


def name(n, response, factor, data, epsilon):
    return f"n{n}-{response}-{factor}x-{data}-e{epsilon:g}"


def archive_unit(path):
    """Recover the exact operator and estimate that gave the original 560/2041 observation."""
    meta = json.loads(Path("/private/tmp/anri-refine-n21.json").read_text())
    with np.load(path) as old:
        x = old["x"]
        g = old["grain"]
        np.testing.assert_array_equal(g, meta["grain"])
        physical = np.asarray(report._readouts(x))
        np.testing.assert_allclose(physical[:, 3:] * 1e6, meta["strain_microstrain"], rtol=0, atol=0.01)
        rotation, strain = old["true_rotation"], old["true_strain"]
        true_f = rotation @ np.linalg.inv(np.eye(3) + strain)
        truth = moments(true_f, old["density"])
        start = np.zeros_like(x)
        start[:, 0] = 1
        label = name(21, "unit", 1, "poisson", 0.1)
        values = {
            k: old[k] for k in ("g0", "pop", "src", "mass", "mean", "cov", "nbr", "centre", "wcov", "metric", "anchor")
        }
        np.savez(
            WORK / (label + ".npz"),
            x=x,
            truth=truth,
            grain=g,
            x_start=start,
            support=[],
            damping=0.0,
            state=np.eye(3) + (x[:, 1:10] / x[:, :1]).reshape(-1, 3, 3),
            **values,
        )
    history = [
        {
            "step": i + 1,
            "proposed_sd": v,
            "seconds": seconds,
            "damping": 0.0,
            "pcg_iterations": info["iterations"],
            "chi2": None,
            "chi2_before": None,
        }
        for i, (v, seconds, info) in enumerate(zip(meta["changes_sd"], meta["timings"]["outer"], meta["pcg"]))
    ]
    atomic_json(
        WORK / (label + ".json"),
        {
            "n": 21,
            "response": "unit",
            "factor": 1,
            "data": "poisson",
            "epsilon": 0.1,
            "parent": None,
            "status": meta["status"],
            "history": history,
            "source": str(path),
            "note": "Historical run: chi2 was not recorded. Physical readouts verified against saved n21 JSON.",
        },
    )
    log(f"{label} archived fit validated against the published bed readouts")


def resume_fit(checkpoint):
    """Restore the three private states missing from the solver's mean-only warm start.

    This is a private in-memory copy, guarded against changes to the initialisation
    being instrumented. The solver's iterations and stopping tests are unmodified.
    Rebuild the preconditioner at the resumed linearisation.
    """
    source = inspect.getsource(solve._fit_catalogue)
    for old, new in (
        ("x = x.at[:, 1:].set(anchor)", "x = jnp.asarray(resume_x)"),
        ("support_ubi = None", "support_ubi = resume_support"),
        ("strength = 0.01", "strength = resume_strength"),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"Cannot identify unique initialisation {old!r}")
        source = source.replace(old, new)
    support = checkpoint["support"]
    namespace = dict(
        vars(solve),
        resume_x=checkpoint["x"],
        resume_support=None if not support.size else support,
        resume_strength=float(checkpoint["damping"]),
    )
    exec(compile(source, "<weak-study warm start>", "exec"), namespace)  # noqa: S102 -- local solver source only
    return namespace["_fit_catalogue"]


def fit(n, response, factor, data, epsilon):
    label = name(n, response, factor, data, epsilon)
    log(f"{label} preparation; CPU only, one process, 5 GB memory limit")
    root = INPUTS if (INPUTS / f"solver-bed-{n}.npz").exists() else WORK
    study_bed.log = log
    bed, system, readings = study_solver.inputs(n, root)
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    volume = bed["entries"]["density"]
    true_f = np.linalg.solve(bed["entries"]["ubi"], bed["reference_ubi"])
    truth = moments(true_f, volume)
    # The indexed start has identity rotation and zero direct strain. For the
    # second start, e_start=e_true+5*(0-e_true). F_start=R_start/(I+e_start).
    initial = np.linalg.inv(np.eye(3) + (1 - factor) * bed["true_strain"])
    x_start = moments(initial, np.ones_like(volume))
    run = solve._fit_catalogue
    initial_arg = None if factor == 1 else initial
    current_damping = 0.01 if response == "rendered" else 0.0
    parent = None
    if epsilon < 0.1:
        parent = name(n, response, factor, data, round(epsilon * 10, 4))
        with np.load(WORK / (parent + ".npz")) as saved:
            run = resume_fit(saved)
            initial_arg = saved["state"]
            current_damping = saved["damping"].item()
    cap = 5400 if n == 21 else 1500
    begin = perf_counter()
    strengths = []

    def progress(msg):
        nonlocal current_damping
        # Snapshot the accepted moments before the next proposal. The public log
        # callback runs on the host. This adds one small transfer per outer step.
        started = re.fullmatch(r"Outer (\d+) started at chi2 (\S+)", msg)
        if started:
            frame = inspect.currentframe().f_back
            current_damping = float(frame.f_locals["strength"]) if response == "rendered" else 0.0
            path = WORK / f"{label}-step{int(started[1]):03d}.npy"
            np.save(path, np.asarray(frame.f_locals["x"]))
            del frame
        match = re.search(r"damping (\S+)$", msg)
        if match:
            strengths.append(current_damping)
        log(f"{label} {msg}")

    stats, var = readings[:2] if data == "poisson" else readings[2:]
    result, frozen = run(
        system,
        start,
        bed,
        bed["geom"],
        stats,
        var,
        None,
        begin=begin,
        report=progress,
        reach=6,
        epsilon=epsilon,
        tolerance=None,
        batch=128 if n == 21 else 32,
        chunk=256,
        block_size=4096,
        delay=10,
        max_iter=2000,
        max_outer=250,
        response=response,
        initial_mean=initial_arg,
        deadline=begin + cap,
    )
    operator, anchor, metric = frozen
    trials = np.asarray(result["trials"])
    history = []
    for i, (pcg, seconds) in enumerate(zip(result["pcg"], result["timings"]["outer"])):
        these = trials[trials[:, 0] == i + 1]
        history.append(
            {
                "step": i + 1,
                "chi2_before": float(result["chi2"][i]),
                "chi2": float(result["chi2"][min(i + 1, len(result["chi2"]) - 1)]),
                "proposed_sd": float(result["changes_sd"][i]),
                "damping": strengths[i] if i < len(strengths) else current_damping,
                "pcg_iterations": pcg["iterations"],
                "pcg_converged": pcg["converged"],
                "seconds": seconds,
                "trials": [[a, v if np.isfinite(v) else None] for _, a, v in these],
            }
        )
    log(f"{label} {result['status']}, {len(history)} steps, peak {study_bed.peak_gib():.3f} GiB")
    meta = {
        "n": n,
        "response": response,
        "factor": factor,
        "data": data,
        "epsilon": epsilon,
        "parent": parent,
        "status": result["status"],
        "seconds": perf_counter() - begin,
        "history": history,
        "flagged": int(np.sum(result["flagged"])),
        "accepted": result["accepted"],
        "rejected": result["rejected"],
        "peak_gib": study_bed.peak_gib(),
        "windows": len(stats),
        "populations": len(volume),
        "fixed_support": result["fixed_render_support"],
        "solver_source_sha256": hashlib.sha256(inspect.getsource(solve._fit_catalogue).encode()).hexdigest(),
        "max_outer": 250,
        "fit_wall_budget_seconds": cap,
    }
    atomic_json(WORK / (label + ".json"), meta)
    np.savez(
        WORK / (label + ".npz"),
        x=result["x"],
        x_start=x_start,
        truth=truth,
        grain=bed["grain"],
        state=result["render_mean"],
        support=[] if result["support_ubi"] is None else result["support_ubi"],
        damping=current_damping,
        anchor=anchor,
        metric=metric,
        **operator,
    )


def eigensystem(operator, anchor, metric, residual, noise):
    """Use report.covariance's sparse response blocks and Jacobi rank decision.

    Return eigenvectors in Jacobi-equilibrated coordinates y=s*x, where
    s=sqrt(diag(A.T W A)). Equilibration is part of the coordinate definition,
    never a prior. It keeps V's units from separating the eigenvalue decades.
    Sign convention: the largest absolute coordinate has positive loading.
    """
    dim = 16 * len(anchor)
    h = np.zeros((dim, dim), order="F")
    rhs = np.zeros((dim, 2))
    obs = np.stack((residual, noise), axis=-1)
    for lo, design in report._responses(operator, anchor, np.asarray(operator["nbr"])):
        count = design.shape[0] // 5
        local_metric = metric[lo : lo + count]
        weight = sparse.block_diag(local_metric, format="csr")
        local = (design.T @ (weight @ design)).tocoo()
        h[local.row, local.col] += local.data
        rhs += design.T @ (local_metric @ obs[lo : lo + count]).reshape(-1, 2)
    scale = np.sqrt(np.where(h.diagonal() > 0, h.diagonal(), 1))
    h /= scale[:, None]
    h /= scale
    for i in range(dim):
        h[i + 1 :, i] = 0.5 * (h[i + 1 :, i] + h[i, i + 1 :])
    eig, axes = linalg.eigh(h, lower=True, overwrite_a=True, driver="evd", check_finite=False)
    tol = dim * np.finfo(float).eps * eig[-1]
    if eig[0] < -tol:
        raise ArithmeticError("Indefinite equilibrated normal")
    rank = int(np.sum(eig > tol))
    if rank != dim:
        del axes, h
        singular, axes, tol = report._whitened_svd(operator, anchor, np.asarray(operator["nbr"]), metric, scale)
        keep = np.flatnonzero(singular > tol)[::-1]
        eig, axes = singular[keep] ** 2, axes[:, keep]
    # Avoid an abs(axes) temporary of the size of the dense normal.
    for lo in range(0, len(eig), 64):
        tile = axes[:, lo : lo + 64]
        tile *= np.sign(tile[np.argmax(np.abs(tile), axis=0), np.arange(tile.shape[1])])
    return scale, eig, axes, (axes.T @ (rhs / scale[:, None])) / np.sqrt(eig[:, None]), rank


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def noise_agreement(error, predicted, sd):
    a, b = error.ravel(), predicted.ravel()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "fit_noise_cosine": float(a @ b / den) if den else None,
        "error_minus_linear_noise_ratio": rms(a - b) / rms(sd),
    }


def max_change(z, decade):
    i = int(np.argmax(np.abs(z)))
    return {
        "max_sd": float(abs(z[i])),
        "rms_sd": rms(z),
        "joint_sd": float(np.linalg.norm(z)),
        "mode": i,
        "count_above_point_one": int(np.sum(abs(z) > 0.1)),
        "decade": int(decade[i]),
        "weakest_decade_max_sd": float(np.max(abs(z[decade == decade.min()]))),
        "max_sd_by_decade": {int(d): float(np.max(abs(z[decade == d]))) for d in np.unique(decade)},
    }


def decade_table(decade, z_start, z_fit, scores=None):
    rows = []
    for d in np.unique(decade):
        take = decade == d
        a, b = z_start[take], z_fit[take]
        corr = np.corrcoef(a, b)[0, 1] if len(a) > 1 and min(a.std(), b.std()) > 0 else None
        row = {"decade": int(d), "count": len(a), "rms_z_fit": rms(b), "rms_z_start": rms(a), "fit_start_corr": corr}
        if scores is not None:
            row.update(
                rms_linear_noise=rms(scores[take, 1]), max_remaining_linear_step=float(max(abs(scores[take, 0])))
            )
        rows.append(row)
    return rows


def integrated_modes(scale, axes, roots, x, start, truth, label):
    """Recover the ordinary Euclidean spectrum in x as a second coordinate check.

    B = diag(scale) U sqrt(Lambda) gives H_x=B B.T. The SVD of B avoids
    squaring its condition number again when V and the moment columns have
    very different units. Only positive estimable singular values enter B.
    """
    b = np.array(axes, order="F", copy=True)
    b *= scale[:, None]
    b *= roots
    left, singular, right = linalg.svd(b, full_matrices=False, overwrite_a=True, check_finite=False)
    del b, right
    # Keep descending order in the contiguous backing array. Sorting the result
    # vectors below is cheap, while copying the entire 5072-square basis is not.
    signs = np.empty(len(singular))
    for lo in range(0, len(singular), 64):
        tile = left[:, lo : lo + 64]
        signs[lo : lo + 64] = np.sign(tile[np.argmax(np.abs(tile), axis=0), np.arange(tile.shape[1])])
    left *= signs
    lam = singular[::-1] ** 2
    z_fit = ((left.T @ (x - truth).ravel()) * singular)[::-1]
    z_start = ((left.T @ (start - truth).ravel()) * singular)[::-1]
    indices = np.floor(np.log10(lam)).astype(int)
    np.save(WORK / (label + "-integrated-axes.npy"), left)
    return {
        "coordinate": "ordinary integrated x=(V,D,E); eigenvalues and z in ascending order",
        "lambda": lam.tolist(),
        "z_fit": z_fit.tolist(),
        "z_start": z_start.tolist(),
        "decades": decade_table(indices, z_start, z_fit),
        "comparisons": {},
    }


def trajectory(label, x, scale, axes, roots):
    """Compare every saved iterate of a continuation with its last endpoint in one basis."""
    chain = []
    prefix = label
    while prefix:
        chain.append(prefix)
        prefix = json.loads((WORK / (prefix + ".json")).read_text())["parent"]
    points, deltas = [], []
    for prefix in reversed(chain):
        for path in sorted(WORK.glob(prefix + "-step*.npy")):
            step = int(path.stem.split("-step")[-1])
            points.append({"case": prefix, "before_proposal": step})
            deltas.append((np.load(path) - x).ravel())
        with np.load(WORK / (prefix + ".npz")) as f:
            points.append({"case": prefix, "endpoint": True})
            deltas.append((f["x"] - x).ravel())
    distances = np.max(abs(roots[:, None] * (axes.T @ (scale[:, None] * np.stack(deltas, axis=1)))), axis=0)
    for point, distance in zip(points, distances):
        point["max_mode_sd"] = float(distance)
    first = np.flatnonzero(np.maximum.accumulate(distances[::-1])[::-1] <= 0.1)[0]
    return {"first_observed_staying_within_point_one": points[first], "observations": points}


def describe(label):
    log(f"{label} assembling joint normal, gradient and realized noise score")
    meta = json.loads((WORK / (label + ".json")).read_text())
    n = meta["n"]
    with np.load(WORK / (label + ".npz")) as file:
        x, start, truth, grain, anchor, metric = (
            file[k] for k in ("x", "x_start", "truth", "grain", "anchor", "metric")
        )
        operator = refmap._arrays(file)
    jac = np.asarray(report.readout_jacobian(x))
    errors = np.asarray(report._readouts(x)) - np.asarray(report._readouts(truth))
    primal = {k: v for k, v in operator.items() if k not in ("response", "metric_offset")}
    prediction = np.asarray(refmap.forward(x, anchor, primal, 256))
    with np.load((INPUTS if (INPUTS / f"solver-bed-{n}.npz").exists() else WORK) / f"solver-bed-{n}.npz") as raw:
        expected = raw["data_expected"]
        data = raw["data_stats"] if meta["data"] == "poisson" else expected
    residual = data - prediction
    replay_chi2 = float(np.einsum("wi,wij,wj->", residual, metric, residual))
    scale, lam, axes, scores, normal_rank = eigensystem(operator, anchor, metric, residual, data - expected)
    del operator, primal
    roots = np.sqrt(lam)

    def project(delta):
        return (axes.T @ (scale * delta.ravel())) * roots

    z_fit, z_start = project(x - truth), project(start - truth)
    # Physical marginal variances require only 16 consecutive rows of the inverse factor.
    read_sd = np.empty_like(errors)
    read_noise = np.empty_like(errors)
    decade = np.floor(np.log10(lam)).astype(int)
    strain_mode_var = np.zeros((int(grain.max()) + 1, len(lam)))
    for k, j in enumerate(jac):
        block = slice(16 * k, 16 * k + 16)
        factor = (j / scale[block]) @ axes[block] / roots
        read_sd[k] = np.linalg.norm(factor, axis=1)
        read_noise[k] = factor @ scores[:, 1]
        strain_mode_var[grain[k]] += (factor[3:] ** 2).sum(axis=0)
    if "source" in meta:
        # The old table used independent central differences for these marginal SDs.
        original = json.loads(Path("/private/tmp/anri-refine-n21.json").read_text())
        old_sd = np.array(original["predicted_sd"])[:, 3:]
        meta["archived_strain_sd_max_relative_difference"] = float(np.max(abs(read_sd[:, 3:] * 1e6 / old_sd - 1)))
        np.testing.assert_allclose(read_sd[:, 3:] * 1e6, old_sd, rtol=1e-4)
        meta["archived_anchor_max_D_over_V_lag"] = float(np.max(abs(x[:, 1:10] / x[:, :1] - anchor[:, :9])))
    bins = decade_table(decade, z_start, z_fit, scores)
    grains = {}
    for g in np.unique(grain):
        group = grain == g
        grains[int(g)] = {}
        for quantity, sl, unit in [("rotation", slice(0, 3), 180 / np.pi), ("strain", slice(3, 9), 1e6)]:
            error, sd, noise = (rms(a[group, sl]) * unit for a in (errors, read_sd, read_noise))
            grains[int(g)][quantity] = {"error": error, "sd": sd, "ratio": error / sd, "linear_noise_ratio": noise / sd}
            grains[int(g)][quantity].update(
                noise_agreement(errors[group, sl], read_noise[group, sl], read_sd[group, sl])
            )
        weights = strain_mode_var[g] / strain_mode_var[g].sum()
        grains[int(g)]["strain"]["variance_fraction_by_decade"] = {
            int(d): float(weights[decade == d].sum()) for d in np.unique(decade)
        }
    # Save the coordinate scale and the convention so signs and projections can be reproduced.
    result = dict(
        **meta,
        rank=len(lam),
        scaled_normal_rank=normal_rank,
        scale=scale.tolist(),
        coordinate="y=sqrt(diag(A.T W A))*x, x=(V, D row-major, E xx yy zz yz xz xy) population-major",
        sign="largest absolute loading positive",
        eigenvalue=lam.tolist(),
        z_fit=z_fit.tolist(),
        z_start=z_start.tolist(),
        z_noise=scores[:, 1].tolist(),
        z_newton=scores[:, 0].tolist(),
        decades=bins,
        grains=grains,
        comparisons={},
        grain_per_voxel=grain.tolist(),
        strain_error_microstrain=(1e6 * errors[:, 3:]).tolist(),
        strain_sd_microstrain=(1e6 * read_sd[:, 3:]).tolist(),
        max_remaining_linear_step_sd=float(np.max(abs(scores[:, 0]))),
        recomputed_chi2=replay_chi2,
    )
    result["lambda"] = result.pop("eigenvalue")
    result["max_mode_distance_before_each_step_from_returned_fit"] = [
        float(np.max(abs(project(np.load(path) - x)))) for path in sorted(WORK.glob(label + "-step*.npy"))
    ]
    if meta["epsilon"] == 0.001:
        result["trajectory_to_tight_endpoint"] = trajectory(label, x, scale, axes, roots)
    # Keep one reference basis per trajectory for cross-start and continuation comparisons.
    # np.save writes an F-contiguous eigenbasis without a second dense copy.
    np.save(WORK / (label + "-axes.npy"), axes)
    result["integrated"] = integrated_modes(scale, axes, roots, x, start, truth, label)
    result["basis_energy_relative_difference"] = float(
        abs(np.linalg.norm(z_fit) - np.linalg.norm(result["integrated"]["z_fit"])) / max(np.linalg.norm(z_fit), 1)
    )
    atomic_json(WORK / (label + "-modes.json"), result)
    log(
        f"{label} rank {len(lam)}/{x.size}, weakest decade RMS {bins[0]['rms_z_fit']:.4g}, "
        f"max remaining linear step {result['max_remaining_linear_step_sd']:.4g} sd"
    )


def comparisons(doc, labels):
    n = doc["n"]
    label = name(n, doc["response"], doc["factor"], doc["data"], doc["epsilon"])
    axes = np.load(WORK / (label + "-axes.npy"), mmap_mode="r")
    lam = np.array(doc["lambda"])
    decade = np.floor(np.log10(lam)).astype(int)
    raw = doc["integrated"]
    raw_axes = np.load(WORK / (label + "-integrated-axes.npy"), mmap_mode="r")
    raw_lam = np.array(raw["lambda"])
    raw_decade = np.floor(np.log10(raw_lam)).astype(int)
    with np.load(WORK / (label + ".npz")) as saved:
        x = saved["x"]
    for other in labels:
        if other == label or not other.startswith(f"n{n}-{doc['response']}-") or f"-{doc['data']}-" not in other:
            continue
        with np.load(WORK / (other + ".npz")) as saved:
            delta = (x - saved["x"]).ravel()
        z = np.sqrt(lam) * (axes.T @ (np.array(doc["scale"]) * delta))
        doc["comparisons"][other] = max_change(z, decade)
        raw["comparisons"][other] = max_change(np.sqrt(raw_lam) * (raw_axes.T @ delta)[::-1], raw_decade)


def floor_share(label):
    """Split the fitted working variance into measured within-window noise and floor.

    For readout differential J, let K = W A H^-1 J.T. Its reported variance
    is diag(K.T (S_plugin + Floor) K). Both terms in this decomposition can
    be evaluated exactly with the existing window blocks. The actual Poisson
    sandwich would additionally use cross-window covariance. Calculate a third
    comparison using expected rather than plug-in *within-window* covariance.
    """
    path = WORK / (label + "-modes.json")
    doc = json.loads(path.read_text())
    with np.load(WORK / (label + ".npz")) as f:
        operator = refmap._arrays(f)
        anchor, metric, x, grain, truth = (f[k] for k in ("anchor", "metric", "x", "grain", "truth"))
    if "source" in doc:
        doc["archived_anchor_max_D_over_V_lag"] = float(np.max(abs(x[:, 1:10] / x[:, :1] - anchor[:, :9])))
        doc["note"] = "The historical operator precedes its final update. Its log omits chi2."
    n = doc["n"]
    root = INPUTS if (INPUTS / f"solver-bed-{n}.npz").exists() else WORK
    with np.load(root / f"solver-bed-{n}.npz") as f:
        expected = f["data_evar"]
        plug = f["data_var"] if doc["data"] == "poisson" else expected
        counts = f["data_stats" if doc["data"] == "poisson" else "data_expected"][:, 0]
    live = counts > 0
    c0 = np.median(plug[live, 0, 0] / counts[live])
    t = np.sqrt(np.asarray(operator["wcov"])[:, 0, 0]) / np.linalg.norm(np.asarray(operator["centre"]), axis=1)
    floor_sd = c0 * np.column_stack((np.ones_like(t), t, t, t, 2 * t * t))
    axes = np.load(WORK / (label + "-axes.npy"), mmap_mode="r")
    scale, lam = np.array(doc["scale"]), np.array(doc["lambda"])
    jac = np.asarray(report.readout_jacobian(x)) / scale.reshape(-1, 1, 16)
    modes = sparse.block_diag(list(jac), format="csr") @ axes
    modes /= np.sqrt(lam)
    working = np.einsum("ij,ij->i", modes, modes)
    projected_noise = (modes @ np.asarray(doc["z_noise"])).reshape(-1, 9)
    errors = np.asarray(report._readouts(x)) - np.asarray(report._readouts(truth))
    modes /= np.sqrt(lam)
    action = axes @ modes.T
    action /= scale[:, None]
    del modes
    within = np.zeros((3, len(working)))
    log(f"{label} propagating plug-in and expected within-window variances for all {len(working)} readouts")
    for lo, a in report._responses(operator, anchor, np.asarray(operator["nbr"])):
        hi = lo + a.shape[0] // 5
        k = metric[lo:hi] @ (a @ action).reshape(hi - lo, 5, -1)
        for i, var in enumerate((plug, expected)):
            within[i] += np.einsum("wir,wir->r", k, var[lo:hi] @ k)
        floor_k = k * floor_sd[lo:hi, :, None]
        within[2] += np.einsum("wir,wir->r", floor_k, floor_k)
    doc["floor_split_max_relative_closure_error"] = float(np.max(abs((within[0] + within[2]) / working - 1)))
    pieces = np.stack((working, *within)).reshape(4, len(x), 9)
    for g in np.unique(grain):
        for key, sl in (("strain", slice(3, 9)), ("rotation", slice(0, 3))):
            full, sample, poisson, floor = pieces[:, grain == g, sl].sum(axis=(1, 2))
            doc["grains"][str(g)][key].update(
                noise_agreement(
                    errors[grain == g, sl], projected_noise[grain == g, sl], np.sqrt(pieces[0, grain == g, sl])
                )
            )
            doc["grains"][str(g)][key].update(
                working_variance_floor_fraction=float(floor / full),
                plug_in_within_window_sd_ratio=float(np.sqrt(sample / full)),
                expected_within_window_sd_ratio=float(np.sqrt(poisson / full)),
            )
    atomic_json(path, doc)
    log(
        f"{label} grain 0 strain: floor fraction "
        f"{doc['grains']['0']['strain']['working_variance_floor_fraction']:.5f} of reported variance"
    )


def tables():
    cases = {p.name[:-11]: json.loads(p.read_text()) for p in sorted(WORK.glob("n*-modes.json"))}
    labels = sorted(cases)
    lines = [
        "RMS z by log10(lambda) decade in equilibrated coordinates; correlations use largest loading positive.",
        "Grains 0..4, strain RMS in microstrain and rotation component RMS in degrees.",
        "z_noise is the actual seed-zero minus expected data projected through the final weighted linear solve.",
    ]
    for label, doc in cases.items():
        doc["axes_file"] = label + "-axes.npy"
        doc["axes_order"] = "columns, same ascending order as lambda"
        doc["integrated"]["axes_file"] = label + "-integrated-axes.npy"
        doc["integrated"]["axes_order"] = "columns, descending; reverse columns to match lambda"
        comparisons(doc, labels)
        lines += [
            "",
            (
                f"{label}  {doc['status']}  steps={len(doc['history'])}  rank={doc['rank']}  "
                f"max final frozen correction={doc['max_remaining_linear_step_sd']:.4g} mode SD"
            ),
            "decade  modes  RMS_fit  RMS_start  corr(fit,start)  RMS_noise  max_frozen_step",
        ]
        for b in doc["decades"]:
            corr = b["fit_start_corr"]
            c = "--" if corr is None else f"{corr:.3f}"
            lines.append(
                f"{b['decade']:4d} {b['count']:7d}  {b['rms_z_fit']:7.3f} {b['rms_z_start']:9.3f} "
                f"{c:>12s} {b['rms_linear_noise']:12.3f} {b['max_remaining_linear_step']:9.4g}"
            )
        lines.append("grain  strain_err  strain_sd  ratio  noise/sd    rot_err  rot_sd  ratio  noise/sd")
        for g, row in doc["grains"].items():
            lines.append(
                g
                + " "
                + "   ".join(
                    f"{q['error']:.5g}  {q['sd']:.5g}  {q['ratio']:.3f}  {q['linear_noise_ratio']:.3f}"
                    for q in (row["strain"], row["rotation"])
                )
            )
        if "working_variance_floor_fraction" in doc["grains"]["0"]["strain"]:
            lines.append("grain | fraction of working variance from the count floor (strain, rotation)")
            for g, row in doc["grains"].items():
                lines.append(
                    f"{g}  {row['strain']['working_variance_floor_fraction']:.4f}  "
                    f"{row['rotation']['working_variance_floor_fraction']:.4f}"
                )
        for k, v in doc["comparisons"].items():
            lines.append(f"  vs {k}: max {v['max_sd']:.6g} SD; {v['count_above_point_one']} modes >0.1 SD")
        if "trajectory_to_tight_endpoint" in doc:
            point = doc["trajectory_to_tight_endpoint"]["first_observed_staying_within_point_one"]
            state = f"before proposal {point['before_proposal']}" if "before_proposal" in point else "endpoint"
            lines.append(f"  All saved states from {point['case']} {state} are within 0.1 mode SD of this endpoint.")
        lines.append(
            "ordinary integrated coordinates, decade=count:RMS "
            + " ".join(f"{b['decade']}={b['count']}:{b['rms_z_fit']:.3f}" for b in doc["integrated"]["decades"])
        )
    atomic_json(
        WORK / "weak.json",
        {
            "bed": {
                "phantom_seed": 0,
                "poisson_seed": 0,
                "rings": 5,
                "fluence": 400,
                "omega_step_deg": 0.05,
                "omega_range_deg": {"7": [-90, 90], "11": [-180, 180], "21": [-180, 180]},
                "window_rel_width": 0.025,
                "reach": 6,
                "source": "tests.unit.refine.study_solver.inputs",
            },
            "start": "Same fixed reference for both fits. Unit volume and identity rotation; direct strain (1-factor)*truth.",
            "units": "Rotation component RMS in degrees; strain component RMS in microstrain.",
            "noise": "Working SD from inverse frozen normal. z_noise is the single observed fluctuation with weights held fixed.",
            "cases": cases,
        },
    )
    (WORK / "tables.log").write_text("\n".join(lines) + "\n")
    log(f"wrote weak.json and tables.log for {len(cases)} cases")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="task", required=True)
    f = cmd.add_parser("fit")
    f.add_argument("n", type=int, choices=[7, 11, 21])
    f.add_argument("response", choices=["rendered", "unit"])
    f.add_argument("factor", type=int, choices=[1, 5])
    f.add_argument("data", choices=["poisson", "expected"])
    f.add_argument("epsilon", type=float, choices=[0.1, 0.01, 0.001])
    cmd.add_parser("analyse").add_argument("label")
    cmd.add_parser("floor-share").add_argument("label")
    cmd.add_parser("archive-unit").add_argument("path", type=Path)
    cmd.add_parser("tables")
    args = p.parse_args()
    WORK.mkdir(exist_ok=True)
    # The launcher sets these before imports as well. Limit time independently
    # of the solver's own deadline in case a single dispatch never finishes.
    signal.alarm(5700 if getattr(args, "n", None) == 21 else 1650)
    Thread(target=memory_guard, daemon=True).start()
    jax.config.update("jax_platforms", "cpu")
    utils.setup(2, cache_dir=str(WORK / "jax"))
    with float64():
        if args.task == "fit":
            fit(args.n, args.response, args.factor, args.data, args.epsilon)
        elif args.task == "analyse":
            describe(args.label)
        elif args.task == "floor-share":
            floor_share(args.label)
        elif args.task == "archive-unit":
            archive_unit(args.path)
        else:
            tables()


if __name__ == "__main__":
    main()
