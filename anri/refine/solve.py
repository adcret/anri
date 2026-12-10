"""Whitened least squares and fixed-window outer refinement of a population map."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.fwd.render import _phase_jax, make_row, render_peaks, window_origins
from anri.maths.utils import float64
from anri.refine import block, catalogue, moments, rays, reading, recording
from anri.refine import map as refmap


@jax.jit
def _whiten(var: jax.Array, stats: jax.Array, centre: jax.Array, wcov: jax.Array) -> tuple:
    counts = stats[:, 0]
    c0 = jnp.nanmedian(jnp.where(counts > 0, var[:, 0, 0] / jnp.where(counts > 0, counts, 1), jnp.nan))
    # With no recorded photons there is no empirical calibration of one count. Use unit count weight.
    c0 = jnp.where(jnp.isfinite(c0) & (c0 > 0), c0, 1.0)
    t = jnp.sqrt(wcov[:, 0, 0]) / jnp.linalg.norm(centre, axis=1)
    floor_sd = c0 * jnp.stack((jnp.ones_like(t), t, t, t, 2 * t**2), axis=1)
    idx = jnp.arange(5)
    sigma = var.at[:, idx, idx].add(floor_sd**2)
    sd = jnp.sqrt(sigma[:, idx, idx])
    lam, u = jnp.linalg.eigh(sigma / sd[:, :, None] / sd[:, None, :])
    keep = (lam >= 1e-12 * lam[:, -1:]) & (lam > 0)
    w = jnp.where(keep, jax.lax.rsqrt(jnp.where(keep, lam, 1)), 0)[:, :, None] * u.swapaxes(1, 2) / sd[:, None, :]

    # Congruence by sd preserves an inverse, but not a Moore-Penrose inverse on a proper subspace.
    # Restrict the whitener to the Euclidean range of the retained covariance, span(diag(sd) U_keep).
    def project() -> jax.Array:
        q, _ = jnp.linalg.qr((sd[:, :, None] * u)[:, :, ::-1])
        q = q * keep[:, None, ::-1]
        return (w @ q) @ q.swapaxes(1, 2)

    return jax.lax.cond(jnp.all(keep), lambda: w, project), (~keep).sum(axis=1)


def whiteners(var: ArrayLike, stats: ArrayLike, centre: ArrayLike, wcov: ArrayLike) -> jax.Array:
    """Return one float64 whitener per window, with a one-count floor and a Jacobi-scaled rank cut.

    The metric is the pseudoinverse of the retained covariance. An entirely empty scan uses a
    unit weight per count. :func:`refine_map` also reports the discarded feature counts.
    """
    with float64():
        return _whiten(*(jnp.asarray(a, jnp.float64) for a in (var, stats, centre, wcov)))[0]


def pcg(
    apply_normal: Callable, rhs: ArrayLike, precondition: Callable, x0: ArrayLike, epsilon: float = 0.1,
    delay: int = 10, max_iter: int = 2000,
) -> tuple:  # fmt: skip
    """Solve symmetric normal equations with a fixed-shape delayed energy-decrement test (:eq:`rf-stop`).

    Both operators act on arrays of the shape of x0. The newest iterate is returned. Its most recent
    complete group of ``delay`` decrements bounds the squared energy error of the iterate that began
    that group from below. This is an estimate, and does not certify an upper bound. An exactly zero
    residual needs no look-ahead. A curvature breakdown or an exhausted iteration budget is reported.
    """
    if delay < 1 or max_iter < 1:
        raise ValueError("delay and max_iter must be positive")
    with float64():
        x = jnp.asarray(x0, jnp.float64)
        r = jnp.asarray(rhs, jnp.float64) - apply_normal(x)
        z = precondition(r)
        rz = jnp.vdot(r, z)
        zero = jnp.all(r == 0)
        # Re-sum a short ring each step: subtracting early, large decrements from a running
        # sum would lose the tiny decrements that actually decide convergence.
        hist = jnp.full((delay,), jnp.inf, x.dtype)
        initial = (jnp.int32(0), x, r, z, rz, hist, jnp.where(zero, 0.0, jnp.inf), zero, ~zero & (rz > 0))

        def condition(state: tuple) -> jax.Array:
            it, *_, done, live = state
            return (it < max_iter) & live & ~done

        def step(state: tuple) -> tuple:
            it, x, r, p, rz, hist, _, _, _ = state
            ap = apply_normal(p)
            pap = jnp.vdot(p, ap)
            valid = (pap > 0) & jnp.isfinite(pap)
            alpha = jnp.where(valid, rz / jnp.where(valid, pap, 1), 0)
            x = x + alpha * p
            r = r - alpha * ap
            z = precondition(r)
            new_rz = jnp.vdot(r, z)
            hist = hist.at[it % delay].set(alpha * rz)
            exact = jnp.all(r == 0)
            estimate = jnp.where(exact, 0.0, hist.sum())
            live = valid & jnp.isfinite(new_rz) & (new_rz > 0)
            done = valid & (exact | ((new_rz >= 0) & (estimate <= epsilon**2)))
            return it + 1, x, r, z + (new_rz / rz) * p, new_rz, hist, estimate, done, live

        it, x, _, _, rz, _, estimate, done, _ = jax.lax.while_loop(condition, step, initial)
        return x, {"iterations": it, "estimate_squared": estimate, "rz": rz, "converged": done & (it < max_iter)}


def _mv(matrix: jax.Array, vector: jax.Array) -> jax.Array:
    return (matrix @ vector[..., None])[..., 0]


@jax.jit
def _preconditioner(normal: jax.Array) -> tuple:
    eig, u = jnp.linalg.eigh(normal)
    keep = (eig >= 1e-12 * eig[:, -1:]) & (eig > 0)
    inverse = jnp.where(keep, 1 / jnp.where(keep, eig, 1), 0)
    return (u * inverse[:, None, :]) @ u.swapaxes(1, 2), (~keep).sum(axis=1), eig, u[:, :, 0]


@partial(jax.jit, static_argnames="chunk")
def _small_gram(system: dict, anchor: jax.Array, metric: jax.Array, chunk: int) -> jax.Array:
    """Accumulate the exact small normal matrix, keeping just one chunk of window responses."""
    n = len(anchor)
    batches = refmap._chunks(len(metric), chunk)
    index = jnp.arange(chunk)

    def accumulate(gram: jax.Array, batch: jax.Array) -> tuple:
        window, neighbours = refmap._window_chunk(system, batch, chunk)

        def add(response: jax.Array, entries: jax.Array) -> tuple:
            k, pair = refmap._pairs(system, anchor, window, entries)
            return response.at[index, k].add(pair), None

        response = jax.lax.scan(add, jnp.zeros((chunk, n, 5, 16), anchor.dtype), neighbours)[0]
        a = response.transpose(0, 2, 1, 3).reshape(chunk, 5, n * 16)
        flat = a.reshape(-1, n * 16)
        return gram + flat.T @ (metric[window] @ a).reshape(flat.shape), None

    return jax.lax.scan(accumulate, jnp.zeros((n * 16, n * 16), anchor.dtype), batches)[0]


@partial(jax.jit, static_argnames=("chunk", "delay", "max_iter"))
def _solve_frozen(
    system: dict, anchor: jax.Array, metric: jax.Array, rhs: jax.Array, x: jax.Array, inverse: jax.Array,
    epsilon: float, chunk: int, delay: int, max_iter: int,
) -> tuple:  # fmt: skip
    # On a laptop-size block, repeated evaluation of the same Gaussian solves dominates CG.
    # Cache only the contracted normal if it fits in 8 MiB. At map scale both applications
    # stream windows, with no quadratic-in-populations storage. Both use the same pair blocks.
    if x.size**2 <= 2**20:
        gram = _small_gram(system, anchor, metric, min(chunk, max(1, 2**18 // (5 * x.size))))

        def normal(v: jax.Array) -> jax.Array:
            return (gram @ v.ravel()).reshape(v.shape)
    else:
        # A window permutation cancels in A.T M A. Pack similar row lengths together once
        # outside PCG, so wholly padded slots skip the Gaussian solves for a whole chunk.
        order = jnp.argsort(jnp.sum(system["nbr"] >= 0, axis=1))
        system = {**system, **{k: system[k][order] for k in ("centre", "wcov", "nbr")}}
        metric = metric[order]

        def normal(v: jax.Array) -> jax.Array:
            y = refmap.forward(v, anchor, system, chunk)
            return refmap.transpose(_mv(metric, y), anchor, system, len(x), chunk)

    dx, info = pcg(normal, rhs, lambda r: _mv(inverse, r), jnp.zeros_like(x), epsilon, delay, max_iter)
    return x + dx, info


@partial(jax.jit, static_argnames="chunk")
def _rhs(system: dict, anchor: jax.Array, metric: jax.Array, stats: jax.Array,
         x: jax.Array, chunk: int) -> jax.Array:  # fmt: skip
    predicted = refmap.forward(x, anchor, system, chunk)
    return refmap.transpose(_mv(metric, stats - predicted), anchor, system, len(x), chunk)


def _render_plan(system: dict, omega: np.ndarray, dty: np.ndarray, batch: int) -> tuple:
    """Partition sorted lit entries into single-row batches; remember how to undo final-batch padding."""
    rows = [make_row(o, y) for o, y in zip(omega, dty)]
    motors = jax.tree_util.tree_map(lambda *v: np.stack(v), *rows)
    bounds = np.searchsorted(system["row"], np.arange(len(rows) + 1))
    row_ids, sources, take = [], [], []
    for row, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        for live, padded in catalogue._batches(system["src"][lo:hi], batch):
            take.append(len(sources) * batch + np.arange(len(live), dtype=np.int32))
            sources.append(padded)
            row_ids.append(row)
    return jax.device_put((motors, omega, np.asarray(row_ids, np.int32), np.stack(sources), np.concatenate(take)))


@partial(jax.jit, static_argnames=("window", "det_shape"))
def _render_lit(plan: tuple, source: dict, entries: dict, hkls: jax.Array, f2: jax.Array,
                geom: dict, window: tuple, det_shape: tuple, support_ubi: jax.Array | None = None) -> tuple:  # fmt: skip
    """Re-render only the original row/source pairs. All intermediates with a pixel axis are batch-local."""
    rows, omega, row_ids, ids, take = plan

    def render(args: tuple) -> tuple:
        r, s = args
        row = jax.tree_util.tree_map(lambda a: a[r], rows)
        ids = source["pop"][s], source["refl"][s], source["branch"][s]
        args = hkls, f2, geom, row, window, det_shape
        origins = None
        if support_ubi is not None:
            origins = window_origins(*ids, {**entries, "ubi": support_ubi}, *args)
        fr, px, light, _ = render_peaks(*ids, entries, *args, origins=origins)
        return moments.rendered_sources(fr, px, light, omega[r], det_shape[1], geom, source["g0"][s])

    outputs = jax.lax.map(render, (row_ids, ids))
    return tuple(a.reshape((-1,) + a.shape[2:])[take] for a in outputs)


@jax.jit
def _update_mean(x: jax.Array, previous: jax.Array, inverse: jax.Array) -> tuple:
    volume = x[:, 0]
    scale = jnp.where(volume > 0, volume, 1)[:, None]
    d = x[:, 1:10] / scale
    mean = jnp.eye(3) + d.reshape(-1, 3, 3)
    valid = (volume > 0) & jnp.isfinite(mean).all(axis=(1, 2)) & (jnp.linalg.det(mean) > 0)
    updated = jnp.where(valid[:, None, None], mean, previous)
    # Differential of D/V: (dD - (D/V) dV)/V. Include the volume cross covariance.
    variance = (
        jnp.diagonal(inverse, axis1=1, axis2=2)[:, 1:10] - 2 * d * inverse[:, 0, 1:10] + d**2 * inverse[:, :1, 0]
    ) / scale**2
    change = jnp.abs(updated - previous).reshape(-1, 9)
    sd = jnp.sqrt(jnp.maximum(variance, 0))
    ratio = change / jnp.where(change == 0, 1.0, sd)
    return updated, ~valid, change.max(), ratio.max()


_read_physical = jax.jit(jax.vmap(rays._physical))


def refine_map(
    stats: ArrayLike | None, var: ArrayLike | None, start: dict, scan: dict, geom: dict, *,
    rel_width: float, reach: float = 6, merge: float = 0.25, tolerance: float | None = None, epsilon: float = 0.1,
    max_outer: int = 50,
    min_mass: float = 1e-7, etacut: float = 0.2, batch: int = 32, chunk: int = 256,
    block_size: int = 4096, delay: int = 10, max_iter: int = 2000, chunks: Iterable | None = None,
    log: Callable | None = None,
) -> dict:  # fmt: skip
    """Refine one renderer node per indexed population against complete or recording-corrected statistics.

    Supply ``start`` renderer entries with the indexed reference UBIs in ``ubi``, positions, and optional
    intrinsic spread or optical depth. Initial volumes are one. ``scan`` supplies hkls, f2, omega, dty,
    window and det_shape, as for :func:`anri.refine.catalogue.assemble`. Arrays stats and var must match
    that catalogue's window order. Alternatively pass both as None and supply a one-pass sparse cell
    iterable via chunks, including raw counts for monitor-normalised data as for reading.map_statistics.
    For censored counts set scan's cut and pixels_in_spot. At every outer step the current
    volumes and UBIs predict the missing light, added to the readings before weighting. Optional
    min_value, max_frames, mask, transmission and monitor_scale follow recording.deficit_statistics.

    Each change in a component of the mean reciprocal deformation must be within epsilon times its
    local standard deviation under the weights, estimated from the inverse preconditioner block.
    A supplied tolerance also caps its absolute change. For complete counts, if only that cap remains
    to be met, the final iterations integrate on fixed raw renderer cells (:eq:`rf-map-operator`). Nonpositive
    volumes and improper means retain the previous renderer mean. The physical readouts use the local
    block rank, which cannot diagnose dependencies between populations. The returned deficit, missing
    count fraction and residual W (A x - stats - deficit) use the last solved linearisation and window order.
    Timings are wall seconds, including compilation and device work.
    """
    if not (np.isfinite(epsilon) and epsilon > 0) or (
        tolerance is not None and not (np.isfinite(tolerance) and tolerance > 0)
    ):
        raise ValueError("epsilon and tolerance must be finite and positive")
    if min(max_outer, max_iter, delay, block_size, chunk, batch) < 1 or not np.isfinite(reach) or reach < 0:
        raise ValueError("iteration and batch sizes must be positive and reach finite and nonnegative")
    if (stats is None) != (var is None) or (chunks is None) == (stats is None):
        raise ValueError("supply either stats and var, or a sparse cell iterable")
    refs = np.asarray(start["ubi"], np.float64)
    if not len(refs):
        raise ValueError("at least one indexed population is required")
    n = len(refs)
    entries = {**start, "ubi": refs, "density": np.ones(n)}

    def report(message: str) -> None:
        if log is not None:
            log(message)

    report("Building the fixed catalogue")
    begin = perf_counter()
    system = catalogue.assemble(refs, entries, scan["hkls"], scan["f2"], scan["omega"], scan["dty"], geom,
                                tuple(scan["det_shape"]), tuple(scan["window"]),
                                min_mass, batch, rel_width, reach, etacut, merge)
    fit, _ = _fit_catalogue(system, entries, scan, geom, stats, var, chunks, begin=begin, report=report,
                            reach=reach, epsilon=epsilon, tolerance=tolerance, batch=batch, chunk=chunk,
                            block_size=block_size, delay=delay, max_iter=max_iter, max_outer=max_outer)
    return fit


def _fit_catalogue(
    system: dict, entries: dict, scan: dict, geom: dict, stats: ArrayLike | None, var: ArrayLike | None,
    chunks: Iterable | None, *, begin: float, report: Callable, reach: float, epsilon: float, tolerance: float | None,
    batch: int, chunk: int, block_size: int, delay: int, max_iter: int, max_outer: int,
    initial_mean: ArrayLike | None = None,
) -> tuple:  # fmt: skip
    """Fit fixed windows. Also return the last linearisation for small-system uncertainty studies."""
    refs = entries["ubi"]
    n = len(refs)
    omega, dty = (np.asarray(scan[k], np.float64) for k in ("omega", "dty"))
    window, shape = (tuple(scan[k]) for k in ("window", "det_shape"))
    timings: dict = {"outer": []}
    length = len(system["centre"])
    if length == 0:
        raise ValueError("no lit measurement windows in the scan")
    with float64():
        plan = _render_plan(system, omega, dty, batch)
        sources = jax.device_put({k: system[k] for k in ("g0", "pop", "refl", "branch")})
        operator = refmap._arrays(system)
        ent, h, f = _phase_jax(entries, scan["hkls"], scan["f2"])
        geo = jax.device_put(geom)
        timings["catalogue"] = perf_counter() - begin
        report(f"Catalogue {timings['catalogue']:.3f} s, {len(system['src'])} lit entries, {length} windows, "
               f"{system['nbr'].shape[1]} neighbour slots")

        begin = perf_counter()
        if chunks is not None:
            stats, var = reading.map_statistics(chunks, geom, system, len(omega), reach, block_size)
        if stats is None or var is None or np.shape(stats) != (length, 5) or np.shape(var) != (length, 5, 5):
            raise ValueError("stats and var must match the fixed catalogue's windows")
        data = jnp.asarray(stats, jnp.float64)
        w, feature_nulls = _whiten(jnp.asarray(var, jnp.float64), data, operator["centre"], operator["wcov"])
        metric = w.swapaxes(1, 2) @ w
        metric.block_until_ready()
        timings["reading"] = perf_counter() - begin
        report(f"Reading and whitening {timings['reading']:.3f} s")

        identity = jnp.broadcast_to(jnp.eye(3), (n, 3, 3))
        state = identity if initial_mean is None else jnp.asarray(initial_mean, jnp.float64)
        group, share = jnp.arange(n, dtype=jnp.int32), jnp.ones(n)
        x = jnp.zeros((n, 16)).at[:, 0].set(1)
        changes, changes_sd, history = [], [], []
        cut, pixels = scan.get("cut", 0), scan.get("pixels_in_spot", 1)
        if not np.isfinite(cut) or cut < 0 or not isinstance(pixels, (int, np.integer)) or pixels > 3:
            raise ValueError("supply a finite nonnegative cut and an integer group size of at most 3")
        censored = cut >= 1 or pixels > 1
        polish = tolerance is not None and not censored
        recording_options = {k: scan[k] for k in ("min_value", "max_frames", "transmission", "monitor_scale", "mask")
                             if k in scan}
        corrected = data
        loss = np.broadcast_to(np.float64(0), (length, 5))
        fraction = np.zeros(length)
        support_ubi = None
        timings["deficit"] = []
        status = "outer iteration limit"
        for step in range(1, max_outer + 1):
            report(f"Outer {step} started")
            begin = perf_counter()
            ubi, anchor = block._nodes(state, identity, refs, group, share, n)
            if step == 1 and initial_mean is not None:
                x = x.at[:, 1:].set(anchor)
            # assemble already rendered this exact start at unit volume.
            if step > 1 or initial_mean is not None:
                # With an absolute cap use one kernel shape before and after fixing the raw cells.
                support = ubi if polish and support_ubi is None else support_ubi
                mass, mean, cov = _render_lit(plan, sources, {**ent, "ubi": ubi}, h, f, geo, window, shape, support)
                operator.update(mass=mass, mean=mean, cov=cov)
            volume = x[:, 0]
            if censored:
                tick = perf_counter()
                loss, fraction = recording.deficit_statistics(
                    {**entries, "ubi": ubi, "density": volume}, scan["hkls"], scan["f2"], omega, dty, geom,
                    shape, window, system, reach, cut, pixels, batch=batch, block_size=block_size, **recording_options,
                )
                corrected = data + loss
                timings["deficit"].append(perf_counter() - tick)
            normal = refmap.normal_blocks(anchor, operator, n, metric, chunk)
            inverse, nulls, eigenvalues, weakest = _preconditioner(normal)
            rhs = _rhs(operator, anchor, metric, corrected, x, chunk)
            x, info = _solve_frozen(operator, anchor, metric, rhs, x, inverse, epsilon, chunk, delay, max_iter)
            state, invalid, change, change_sd = _update_mean(x, state, inverse)
            if censored:
                # The deficit also changes with volume. Check this extra renderer coordinate
                # in its own local sd and stop if a proposed density cannot emit physical light.
                dv = jnp.abs(x[:, 0] - volume)
                change_sd = jnp.maximum(change_sd, (dv / jnp.where(dv == 0, 1, jnp.sqrt(inverse[:, 0, 0]))).max())
                info = {**info, "invalid_renderer": invalid.any()}
            change, change_sd, info = jax.device_get((change, change_sd, info))
            changes.append(float(change))
            changes_sd.append(float(change_sd))
            history.append({k: v.item() for k, v in info.items()})
            elapsed = perf_counter() - begin
            timings["outer"].append(elapsed)
            report(f"Outer {step} {elapsed:.3f} s, change {change:.4g} ({change_sd:.4g} sd), PCG {info['iterations']}, "
                   f"delayed energy {info['estimate_squared']:.4g}, converged {info['converged']}")
            if not info["converged"]:
                status = "PCG iteration limit" if info["iterations"] >= max_iter else "PCG breakdown"
                break
            if info.get("invalid_renderer", False):
                status = "invalid recording model"
                break
            if change_sd <= epsilon and (tolerance is None or change <= tolerance):
                status = "converged"
                break
            if polish and change_sd <= epsilon and support_ubi is None:
                support_ubi = ubi
                report("Fixing raw integration cells for the absolute tolerance")

        determined = nulls == 0
        physical = _read_physical(x, jnp.broadcast_to(determined[:, None], x.shape))
        residual = _mv(w, refmap.forward(x, anchor, operator, chunk) - corrected)
        return {
            **physical, "x": x, "render_mean": state, "locally_determined": determined,
            "flagged": invalid | ~determined, "null_directions": nulls, "discarded_features": feature_nulls,
            "normal_eigenvalues": eigenvalues, "weakest_direction": weakest,
            "row": system["row"], "src": system["src"], "win": system["win"], "wrow": system["wrow"],
            "wbranch": system["wbranch"], "residual": residual, "deficit": loss, "deficit_fraction": fraction,
            "changes": np.asarray(changes), "changes_sd": np.asarray(changes_sd), "pcg": history, "timings": timings,
            "fixed_render_support": support_ubi is not None, "converged": status == "converged", "status": status,
        }, (operator, anchor, metric)
