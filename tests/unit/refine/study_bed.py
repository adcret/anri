"""Accuracy of the fixed-window map fit. Run with python -m tests.unit.refine.study_bed --n 7 (or 11, 21)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg, sparse
from scipy.spatial.transform import Rotation

from anri import utils
from anri.fwd.render import _phase_jax, make_row, render_peaks
from anri.geom.detector import det_to_lab
from anri.maths.utils import float64
from anri.refine import catalogue, moments, rays, reading, solve
from anri.refine import map as refmap
from tests.unit.refine.bed import _map_inputs, _render_window, expected_cells


def log(message):
    print(f"{perf_counter() - BEGIN:8.2f}s {message}", flush=True)


def save(path, n, result):
    """Checkpoint completed runs in a plotting file shared by the independent study invocations."""
    if path is None:
        return
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(str(n), {}).update(result)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    temporary.replace(path)


def peak_gib():
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**30 if sys.platform == "darwin" else 2**20)


def poisson(chunks, seed):
    rng = np.random.default_rng(seed)
    for *fields, lam in chunks:
        counts = rng.poisson(lam)
        keep = counts > 0
        yield tuple(x[keep] for x in (*fields, counts))


def strains_microstrain(tensors):
    return 1e6 * np.asarray(tensors)[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]


def readouts(physical, bed):
    """Rotation-vector error about truth in fixed sample axes and six strain component errors."""
    r = np.asarray(physical["polar_rotation"]) @ bed["true_rotation"].swapaxes(1, 2)
    e = np.asarray(physical["effective_strain"]) - bed["true_strain"]
    return np.column_stack((Rotation.from_matrix(r).as_rotvec(degrees=True), strains_microstrain(e)))


def groups(bed):
    g = bed["grain"]
    return [(str(i), g == i) for i in np.unique(g)] + [("all", np.ones(len(g), bool))]


def rms(errors):
    """Angle RMS in degrees and component RMS in microstrain (last axis stores 3 + 6 components)."""
    return np.sqrt(np.mean(np.sum(errors[..., :3] ** 2, axis=-1))), np.sqrt(np.mean(errors[..., 3:] ** 2))


def make_catalogue(bed, width, reach):
    log(f"assemble width={width} reach={reach}")
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    tick = perf_counter()
    sysmap = catalogue.assemble(
        start["ubi"],
        start,
        bed["hkls"],
        bed["f2"],
        bed["omega"],
        bed["dty"],
        bed["geom"],
        bed["det_shape"],
        bed["window"],
        1e-7,
        32,
        width,
        reach,
        etacut=0,
    )
    log(
        f"assembly {perf_counter() - tick:.3f}s lit={len(sysmap['src'])} nbr={sysmap['nbr'].shape} "
        f"peak={peak_gib():.3f} GiB"
    )
    return sysmap


def fit(bed, system, cells, reach, epsilon=0.1, initial=None, max_iter=2000):
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    result, frozen = solve._fit_catalogue(
        system,
        start,
        bed,
        bed["geom"],
        None,
        None,
        cells,
        begin=perf_counter(),
        report=log,
        reach=reach,
        epsilon=epsilon,
        tolerance=None,
        batch=32,
        chunk=256,
        block_size=4096,
        delay=10,
        max_iter=max_iter,
        max_outer=50,
        initial_mean=initial,
    )
    jax.block_until_ready(result["residual"])
    log(f"{result['status']}; {np.count_nonzero(result['flagged'])} flagged; peak={peak_gib():.3f} GiB")
    return result, frozen


@jax.jit
def pair_blocks(operator, anchor, ids, entries):
    return refmap._pairs(operator, anchor, ids, entries)


def coupled_normal(frozen):
    """Assemble a diagnostic sparse normal in row chunks, retaining cross terms between all neighbours."""
    operator, anchor, metric = frozen
    n = len(anchor)
    if n <= 64:
        return np.asarray(solve._small_gram(operator, anchor, metric, min(256, 2**18 // (80 * n))))
    nbr = np.asarray(operator["nbr"])
    normal = sparse.csc_matrix((16 * n, 16 * n))
    for lo in range(0, len(nbr), 128):
        hi = min(lo + 128, len(nbr))
        local, slot = np.nonzero(nbr[lo:hi] >= 0)
        windows = (lo + local).astype(np.int32)
        blocks, columns = [], []
        for live, ids in catalogue._batches(np.arange(len(local)), 1024):
            k, pair = pair_blocks(operator, anchor, windows[ids], nbr[windows[ids], slot[ids]])
            blocks.append(np.asarray(pair)[: len(live)])
            columns.append(np.asarray(k)[: len(live)])
        if not blocks:
            continue
        a = sparse.bsr_matrix(
            (
                np.concatenate(blocks),
                np.concatenate(columns),
                np.r_[0, np.cumsum(np.bincount(local, minlength=hi - lo))],
            ),
            shape=(5 * (hi - lo), 16 * n),
        ).tocsr()
        weight = sparse.block_diag(np.asarray(metric[lo:hi]), format="csr")
        normal += (a.T @ (weight @ a)).tocsc()
    return normal.toarray()


def predicted(result, frozen, bed):
    """Centred differences of rays._physical, propagated through the coupled inverse normal."""
    tick = perf_counter()
    x = np.asarray(result["x"])
    n = len(x)
    normal = coupled_normal(frozen)
    # Equilibrate before Cholesky. A deficient normal is a finding; do not silently drop a mode.
    scale = np.sqrt(np.diag(normal))
    chol = linalg.cho_factor(normal / scale[:, None] / scale[None, :], lower=True)
    # dx ~ eps^(1/3) balances the centred difference's O(dx^2) and O(eps/dx).
    delta = np.cbrt(np.finfo(float).eps) * np.maximum(1, np.abs(x))
    perturbed = np.concatenate(
        [x[:, None, :] + sign * np.eye(16)[None, :, :] * delta[:, None, :] for sign in (1, -1)], axis=1
    ).reshape(-1, 16)
    phys = solve._read_physical(perturbed, np.ones_like(perturbed, bool))
    truth = {key: np.repeat(bed[key], 32, axis=0) for key in ("true_rotation", "true_strain")}
    values = readouts(phys, truth).reshape(n, 32, 9)
    jac = (values[:, :16] - values[:, 16:]) / (2 * delta[:, :, None])
    variance = []
    for k in range(n):
        rhs = np.zeros((16 * n, 9))
        ix = slice(16 * k, 16 * k + 16)
        rhs[ix] = jac[k] / scale[ix, None]
        solution = linalg.solve_triangular(chol[0], rhs, lower=True, check_finite=False)
        variance.append(np.sum(solution**2, axis=0))
    log(f"coupled inverse and physical readout {perf_counter() - tick:.3f}s")
    return np.sqrt(variance)


def noise_table(bed, expected, seeds, predictions):
    start = readouts(
        {
            "polar_rotation": np.broadcast_to(np.eye(3), bed["true_rotation"].shape),
            "effective_strain": np.zeros_like(bed["true_strain"]),
        },
        bed,
    )
    seeds = np.stack(seeds)
    # Per-population, per-component sample SD, before pooling. A single seed has no empirical SD.
    spread = seeds.std(axis=0, ddof=1) if len(seeds) > 1 else np.full_like(start, np.nan)
    bias = seeds.mean(axis=0) if len(seeds) > 1 else np.full_like(start, np.nan)
    prediction = np.sqrt(np.mean(np.square(predictions), axis=0))
    print(
        "grain | rotation [deg]: start noiseless seed_bias scatter pred total pred/scatter | "
        "strain [microstrain]: start noiseless seed_bias scatter pred total pred/scatter"
    )
    table, components = {}, {}
    for label, ix in groups(bed):
        columns = np.array([rms(a[ix]) for a in (start, expected, bias, spread, prediction)] + [rms(seeds[:, ix])])
        for_print = np.vstack((columns, columns[4] / columns[3])).T
        print(label, " | ".join(" ".join(f"{v:.5g}" for v in group) for group in for_print))
        table[label] = {
            unit: {
                key: float(v) if np.isfinite(v) else None
                for key, v in zip(("start", "noiseless", "seed_bias", "scatter", "predicted", "total", "ratio"), values)
            }
            for unit, values in zip(("rotation_deg", "strain_microstrain"), for_print)
        }
        pred = np.sqrt(np.mean(prediction[ix] ** 2, axis=0))
        components[label] = {"predicted": pred.tolist(), "scatter": None, "ratio": None}
        if len(seeds) > 1:
            sd = np.sqrt(np.mean(spread[ix] ** 2, axis=0))
            components[label].update(scatter=sd.tolist(), ratio=(pred / sd).tolist())
    if len(seeds) > 1:
        print("predicted / scatter | rot x y z | strain xx yy zz yz xz xy")
        for label, values in components.items():
            print(label, *(f"{v:.4f}" for v in values["ratio"]))
    sys.stdout.flush()
    return {"accuracy": table, "components": components}


def bias_line(name, errors):
    r, e = rms(errors)
    return (name, r, np.linalg.norm(errors[:, :3], axis=1).max(), e, np.abs(errors[:, 3:]).max())


@partial(jax.jit, static_argnames=("window", "shape"))
def direct_pairs(ent, hkls, f2, geom, row, motor, window, shape, pop, refl, branch, ref, centre, cov, anchor, reach):
    """rf-direct-anchor at one pair per batch lane, through the bed's own truncated window."""
    fr, px, light, _ = render_peaks(pop, refl, branch, ent, hkls, f2, geom, row, window, shape)
    g, v = moments.rendered_cells(fr, px, light, motor, shape[1], geom)
    slow, fast = jnp.divmod(px, shape[1])
    ray = jax.vmap(jax.vmap(det_to_lab, (0, 0, None, None, None)), (0, 0, None, None, None))(
        slow, fast, geom["det_trans"], geom["beam_cen_shift"], geom["x_distance_shift"]
    )
    v = jnp.where(reading.branch_of(ray, geom) == branch[:, None], v, 0)

    def target(g, v, c, cov):
        d = g - c
        d2 = jnp.sum(d * jnp.linalg.solve(cov, d.T).T, axis=-1)
        return moments.window_statistics(g, v, c, jnp.where(d2 <= reach**2, jnp.exp(-d2 / 2), 0))

    t = jax.vmap(target)(g, v, centre, cov)
    a = rays._design(ref, t[:, 0], centre)
    return a.at[:, :, 0].set(t - solve._mv(a[:, :, 1:], anchor))


@jax.jit
def dense_step(gram, rhs, x, inv, epsilon):
    dx, info = solve.pcg(
        lambda v: (gram @ v.ravel()).reshape(v.shape), rhs, lambda v: solve._mv(inv, v), jnp.zeros_like(x), epsilon
    )
    return x + dx, info


def direct_fit(bed, system, cells, reach, epsilon):
    """Small-system reference, summing cell blocks at the same pairs and with the same PCG as the Gaussian fit."""
    refs = bed["reference_ubi"]
    n = len(refs)
    data, var = reading.map_statistics(cells, bed["geom"], system, len(bed["omega"]), reach, 4096)
    w = np.asarray(solve.whiteners(var, data, system["centre"], system["wcov"]))
    metric = w.swapaxes(1, 2) @ w
    weight = sparse.block_diag(metric, format="csr")
    win, slot = np.nonzero(system["nbr"] >= 0)
    s = system["src"][system["nbr"][win, slot]]
    k = system["pop"][s]
    rows = [make_row(o, y) for o, y in zip(bed["omega"], bed["dty"])]
    ent, h, f = _phase_jax(bed["entries"], bed["hkls"], bed["f2"])
    state = eye = np.broadcast_to(np.eye(3), (n, 3, 3))
    x = jnp.zeros((n, 16)).at[:, 0].set(1)
    for it in range(50):
        ubi, anchor = solve.block._nodes(state, eye, refs, jnp.arange(n), jnp.ones(n), n)
        blocks = np.empty((len(win), 5, 16))
        for r, row in enumerate(rows):
            for live, ids in catalogue._batches(np.flatnonzero(system["wrow"][win] == r), 32):
                sources = s[ids]
                windows = win[ids]
                values = direct_pairs(
                    {**ent, "ubi": ubi},
                    h,
                    f,
                    bed["geom"],
                    row,
                    bed["omega"][r],
                    bed["window"],
                    bed["det_shape"],
                    k[ids],
                    system["refl"][sources],
                    system["branch"][sources],
                    system["g0"][sources],
                    system["centre"][windows],
                    system["wcov"][windows],
                    np.asarray(anchor)[k[ids]],
                    reach,
                )
                blocks[live] = np.asarray(values)[: len(live)]
        a = sparse.bsr_matrix(
            (blocks, k, np.r_[0, np.cumsum(np.bincount(win, minlength=len(data)))]), shape=(5 * len(data), 16 * n)
        ).tocsr()
        normal = (a.T @ weight @ a).toarray()
        rhs = a.T @ (weight @ (data.ravel() - a @ np.asarray(x).ravel()))
        local = np.zeros((n, 16, 16))
        np.add.at(local, k, blocks.swapaxes(1, 2) @ (metric[win] @ blocks))
        inv, nulls, *_ = solve._preconditioner(jnp.asarray(local))
        x, info = dense_step(normal, rhs.reshape(n, 16), x, inv, epsilon)
        state, invalid, change, change_sd = solve._update_mean(x, state, inv)
        if not info["converged"] or np.any(nulls) or np.any(invalid):
            raise RuntimeError("direct solve failed")
        log(f"direct {it + 1}, change {float(change):.4g} ({float(change_sd):.4g} sd), PCG {int(info['iterations'])}")
        if change_sd <= epsilon:
            return solve._read_physical(x, jnp.ones_like(x, bool))
    raise RuntimeError("direct outer iteration limit")


def bias_study(bed, cells, system, variants):
    epsilon = 0.1
    lines = []
    catalogues = {(0.025, 6): system}
    for label, width, reach in [
        ("baseline", 0.025, 4),
        ("truth_sig0", 0.025, 4),
        ("matched_sig0", 0.025, 4),
        ("width_x2", 0.05, 4),
        ("width_x4", 0.1, 4),
        ("reach_6", 0.025, 6),
        ("direct", 0.025, 4),
        ("truth_start", 0.025, 4),
    ]:
        if variants and label not in variants:
            continue
        log(f"noiseless variant {label}, epsilon={epsilon}")
        data = cells
        model = bed
        if label in ("truth_sig0", "matched_sig0"):
            sharp = {**bed, "entries": {**bed["entries"], "sig_rot": np.zeros_like(bed["entries"]["sig_rot"])}}
            data = expected_cells(sharp)
            if label == "matched_sig0":
                model = sharp
        if model is not bed:
            sysmap = make_catalogue(model, width, reach)
        else:
            if (width, reach) not in catalogues:
                catalogues[width, reach] = make_catalogue(bed, width, reach)
            sysmap = catalogues[width, reach]
        if label == "direct":
            result = direct_fit(bed, sysmap, data, reach, epsilon)
        else:
            initial = np.linalg.solve(bed["entries"]["ubi"], bed["reference_ubi"]) if label == "truth_start" else None
            result, _ = fit(model, sysmap, data, reach, epsilon, initial)
        if "status" in result and (not result["converged"] or np.any(result["flagged"])):
            log(f"{label} unfinished: {result['status']}; {np.count_nonzero(result['flagged'])} flagged")
            lines.append((label + " (unfinished)", *(np.nan,) * 4))
            continue
        line = bias_line(label, readouts(result, bed))
        log("bias " + " ".join(str(v) for v in line))
        lines.append(line)
    print("variant | rotation RMS/max deg | strain RMS/max microstrain")
    for label, *values in lines:
        print(label, *(f"{v:.6g}" for v in values))
    sys.stdout.flush()
    return {name: [float(v) if np.isfinite(v) else None for v in values] for name, *values in lines}


def stored_chunks(files):
    for sweep in files:
        sweep.seek(0)
        with np.load(sweep) as arrays:
            yield tuple(arrays[key] for key in arrays.files)


def memory_guard():
    """Report CPU time and enforce study limits while the main thread waits for device work."""
    from time import process_time, sleep

    last = BEGIN
    while True:
        sleep(1)
        now = perf_counter()
        if now - last >= 30:
            log(f"monitor CPU {process_time():.1f}s, peak RSS {peak_gib():.3f} GiB")
            last = now
        if peak_gib() * 2**30 >= 6e9 or now - BEGIN >= 720:
            log(f"scale limit reached, elapsed {now-BEGIN:.1f}s, peak RSS {peak_gib():.3f} GiB")
            os._exit(75)


def run(n, part, stack, variants, probe_steps, output):
    angle = 90 if n == 7 else 180
    log(f"n={n}, phantom seed 0, omega {-angle}..{angle}, step 0.05")
    bed = _map_inputs(0, n, 400, (-angle, angle), 0.05)
    bed["window"] = _render_window(bed, 0.05)
    log(f"render truth: {len(bed['grain'])} populations, support {bed['window']}")
    tick = perf_counter()
    if n == 7:
        cells = list(expected_cells(bed))

        def replay():
            return iter(cells)
    else:
        files = []
        for chunk in expected_cells(bed):
            sweep = stack.enter_context(TemporaryFile())  # noqa: SIM115 - ExitStack closes all sweeps together.
            np.savez(sweep, *chunk)
            files.append(sweep)

        def replay():
            return stored_chunks(files)

    photons = 0.0
    size = 0
    for *_, lam in replay():
        photons += lam.sum()
        size += len(lam)
    render_seconds = perf_counter() - tick
    log(f"truth render {render_seconds:.3f}s, expected photons {photons:.6f}, cells {size}, peak={peak_gib():.3f} GiB")
    tick = perf_counter()
    system = make_catalogue(bed, 0.025, 6)
    cost: dict = {
        "truth_render_s": render_seconds,
        "catalogue_s": perf_counter() - tick,
        "populations": len(bed["grain"]),
        "lit_entries": len(system["row"]),
        "windows": len(system["wrow"]),
        "neighbour_slots": system["nbr"].shape[1],
        "neighbour_pairs": int(np.count_nonzero(system["nbr"] >= 0)),
        "expected_photons": photons,
        "cells": size,
        "fits": {},
    }
    configuration = {
        "phantom_seed": 0,
        "omega_range_deg": [-angle, angle],
        "omega_step_deg": 0.05,
        "rel_width": 0.025,
        "merge": 0.25,
        "reach": 6,
        "fluence": 400,
        "epsilon": 0.1,
    }
    if part != "bias":
        save(output, n, {"configuration": configuration, "cost": cost})

    def record(label, result, photons):
        cost["fits"][label] = {
            **result["timings"],
            "pcg": [item["iterations"] for item in result["pcg"]],
            "delayed_energy_squared": [item["estimate_squared"] for item in result["pcg"]],
            "photons": photons,
            "status": result["status"],
            "peak_gib": peak_gib(),
        }
        times = result["timings"]
        log(
            f"{label} cost: read/whiten {times['reading']:.3f}s, outer {sum(times['outer']):.3f}s, "
            f"PCG {cost['fits'][label]['pcg']}, peak {peak_gib():.3f} GiB"
        )
        save(output, n, {"cost": cost})

    if part != "bias":
        seeds, predictions, rotations, strains = [], [], [], []
        if n == 7:
            log("noiseless")
            baseline, _ = fit(bed, system, replay(), 6)
            record("expected", baseline, photons)
        for seed in range(8 if n == 7 else 1):
            log(f"Poisson seed {seed}")
            counts = list(poisson(replay(), seed))
            measured = int(sum(c[-1].sum() for c in counts))
            log(f"{measured} photons")
            result, frozen = fit(bed, system, counts, 6, max_iter=probe_steps or 2000)
            label = f"seed_{seed}"
            record(label, result, measured)
            if probe_steps and result["status"] == "PCG iteration limit":
                log(
                    f"PCG timing probe ended after {result['pcg'][-1]['iterations']} iterations; "
                    f"energy estimate {np.sqrt(result['pcg'][-1]['estimate_squared']):.5g}, target 0.1"
                )
                return
            if not result["converged"] or np.any(result["flagged"]):
                raise RuntimeError("Poisson fit: " + result["status"])
            seeds.append(readouts(result, bed))
            if seed == 0:
                # The full-turn fit may finish before a scale budget expires on its noiseless control.
                by_grain = {grain: list(rms(seeds[-1][ix])) for grain, ix in groups(bed)}
                save(output, n, {"cost": cost, "seed_0_rms": by_grain["all"], "seed_0_rms_by_grain": by_grain})
            log(f"seed {seed} rotation/strain RMS {rms(seeds[-1])}")
            rotations.append(Rotation.from_matrix(np.asarray(result["polar_rotation"])).as_rotvec(degrees=True))
            strains.append(strains_microstrain(result["effective_strain"]).tolist())
            tick = perf_counter()
            predictions.append(predicted(result, frozen, bed))
            cost["fits"][label]["coupled_sd_s"] = perf_counter() - tick
        if n != 7:
            log("noiseless")
            baseline, _ = fit(bed, system, replay(), 6)
            record("expected", baseline, photons)
        if not baseline["converged"] or np.any(baseline["flagged"]):
            raise RuntimeError("noiseless fit: " + baseline["status"])
        tables = noise_table(bed, readouts(baseline, bed), seeds, predictions)
        if n == 7:
            tables.update(
                position_um=bed["pos"].tolist(),
                grain=bed["grain"].tolist(),
                seeds=list(range(len(seeds))),
                rotation_deg=np.asarray(rotations).tolist(),
                strain_microstrain=strains,
                truth_rotation_deg=Rotation.from_matrix(bed["true_rotation"]).as_rotvec(degrees=True).tolist(),
                truth_strain_microstrain=strains_microstrain(bed["true_strain"]).tolist(),
                rotation_error_frame="log(R_fit @ R_truth.T), degrees, sample axes",
                components_order=["rx", "ry", "rz", "xx", "yy", "zz", "yz", "xz", "xy"],
                errors=np.asarray(seeds).tolist(),
                predicted_sd=np.asarray(predictions).tolist(),
            )
        save(output, n, {**tables, "cost": cost})
    if n == 7 and part != "noise":
        save(output, n, {"bias_control_columns": ["rotation_rms_deg", "rotation_max_deg",
                                                  "strain_rms_microstrain", "strain_max_microstrain"],
                         "bias_controls": bias_study(bed, cells, system, variants)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(7, 11, 21), default=7)
    parser.add_argument("--part", choices=("all", "noise", "bias"), default="all")
    parser.add_argument("--variants", nargs="+", help="select individual noiseless controls")
    parser.add_argument("--probe-steps", type=int, help="cap PCG for a scale timing probe; omit for a full solve")
    parser.add_argument("--output", type=Path, help="checkpoint tables and per-population results as JSON")
    args = parser.parse_args()
    utils.setup(2)
    BEGIN = perf_counter()
    if args.n == 21:
        from threading import Thread

        Thread(target=memory_guard, daemon=True).start()
    with float64(), ExitStack() as stack:
        run(args.n, args.part, stack, args.variants, args.probe_steps, args.output)
