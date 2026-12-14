"""Whitened least squares and fixed-window outer refinement of a population map."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import partial
from time import perf_counter
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import polar
from jax.typing import ArrayLike
from scipy import sparse

from anri.fwd.render import _phase_jax, _row_arrays, window_origins
from anri.maths.utils import float64
from anri.refine import block, catalogue, precond, rays, reading, recording
from anri.refine import map as refmap


@partial(jax.jit, static_argnames="floor")
def _whiten(var: jax.Array, stats: jax.Array, centre: jax.Array, wcov: jax.Array, floor: bool = True) -> tuple:
    counts = stats[:, 0]
    c0 = jnp.nanmedian(jnp.where(counts > 0, var[:, 0, 0] / jnp.where(counts > 0, counts, 1), jnp.nan))
    # With no recorded photons there is no empirical calibration of one count. Use unit count weight.
    c0 = jnp.where(jnp.isfinite(c0) & (c0 > 0), c0, 1.0)
    if not floor:
        # rf-box-cov's weights in use: no floor; a combination with no variance in the start's light gets weight zero.
        c0 = jnp.zeros_like(c0)
    if len(stats) <= _SLAB:
        return _whiten_batch(var, centre, wcov, c0)

    # The count floor and decision to apply QR are global. Revisit all
    # batches only when a rank loss requires the projection everywhere.
    def batches(project: bool) -> tuple:
        def one(i: jax.Array) -> tuple:
            part = tuple(jax.lax.dynamic_slice_in_dim(x, i, _SLAB) for x in (var, centre, wcov))
            return _whiten_batch(*part, c0, project)

        return _slabs(one, len(stats))

    values = batches(False)
    return jax.lax.cond(jnp.any(values[1]), lambda: batches(True), lambda: values)


_SLAB = 32768


def _slabs(one: Callable, n: int) -> tuple:
    """Map over full slabs, overlapping the last one and discarding the overlap."""
    starts = jnp.minimum(jnp.arange(0, n, _SLAB), n - _SLAB)
    values = jax.lax.map(one, starts)

    def join(x: jax.Array) -> jax.Array:
        return jnp.concatenate((x[:-1].reshape(-1, *x.shape[2:]), x[-1, -((n - 1) % _SLAB + 1):]))

    return tuple(map(join, values))


def _whiten_batch(var: jax.Array, centre: jax.Array, wcov: jax.Array, c0: jax.Array,
                  projection: bool | None = None) -> tuple:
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

    result = jax.lax.cond(jnp.all(keep), lambda: w, project) if projection is None else project() if projection else w
    return result, (~keep).sum(axis=1), sigma[:, 0, 0]


def whiteners(var: ArrayLike, stats: ArrayLike, centre: ArrayLike, wcov: ArrayLike) -> jax.Array:
    """Return one float64 whitener per window, with a one-count floor and a Jacobi-scaled rank cut.

    The metric is the pseudoinverse of the retained covariance. An entirely empty scan uses a
    unit weight per count. :func:`refine_map` also reports the discarded feature counts.
    """
    with float64():
        return _whiten(*(jnp.asarray(a, jnp.float64) for a in (var, stats, centre, wcov)))[0]


def _blocks(array: jax.Array | np.ndarray, size: int) -> Iterator[tuple]:
    """Take fixed-size contiguous blocks, copying only the live end of the last one."""
    size = min(size, len(array))
    for lo in range(0, len(array), size):
        stop = min(lo + size, len(array))
        if isinstance(array, jax.Array):
            block = jax.lax.dynamic_slice_in_dim(array, jnp.int64(lo), size)
        else:
            block = array[stop - size:stop]
        yield slice(lo, stop), block


def _noise_whitener(w: jax.Array, var: ArrayLike) -> jax.Array | np.ndarray:
    """Bound the final covariance workspace while the full linearisation is live."""
    if len(w) <= _SLAB:
        return _noise_batch(w, jnp.asarray(var, jnp.float64))
    values = reading._sample_buffer(w.shape)
    data = var if isinstance(var, jax.Array) else np.asarray(var)
    for (sl, weight), (_, covariance) in zip(_blocks(w, _SLAB), _blocks(data, _SLAB)):
        result = _noise_batch(weight, jnp.asarray(covariance, jnp.float64))
        values[sl] = np.asarray(result)[-(sl.stop - sl.start):]
    return values


@jax.jit
def _noise_batch(w: jax.Array, var: jax.Array) -> jax.Array:
    """Per-window U = (w V w^T)^(1/2) w, so that U^T U = W V W (:eq:`rf-sandwich-floor`)."""
    c = w @ var @ w.swapaxes(1, 2)
    lam, u = jnp.linalg.eigh((c + c.swapaxes(1, 2)) * 0.5)
    return (u * jnp.sqrt(jnp.maximum(lam, 0))[:, None, :]) @ u.swapaxes(1, 2) @ w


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
        # rf-stop: a tiny residual can have a square below the exponent
        # range before the delayed window fills. Scale the dots together.
        shift = 2.0**512
        scale = jnp.where(rz < 1 / shift, shift, 1.)
        rz = jax.lax.cond(scale > 1, lambda: jnp.vdot(scale * r, z), lambda: rz)
        initial = (jnp.int32(0), x, r, z, rz, scale, hist, jnp.where(zero, 0.0, jnp.inf), zero, ~zero & (rz > 0))

        def condition(state: tuple) -> jax.Array:
            it, *_, done, live = state
            return (it < max_iter) & live & ~done

        def step(state: tuple) -> tuple:
            it, x, r, p, rz, scale, hist, _, _, _ = state
            ap = apply_normal(p)
            pap = jnp.vdot(scale * p, ap)
            valid = (pap > 0) & jnp.isfinite(pap)
            alpha = jnp.where(valid, rz / jnp.where(valid, pap, 1), 0)
            x = x + alpha * p
            r = r - alpha * ap
            z = precondition(r)
            new_rz = jnp.vdot(scale * r, z)
            hist = hist.at[it % delay].set(alpha * rz / scale)
            exact = jnp.all(r == 0)
            estimate = jnp.where(exact, 0.0, hist.sum())
            live = valid & jnp.isfinite(new_rz) & (new_rz > 0)
            done = valid & (exact | ((new_rz >= 0) & (estimate <= epsilon**2)))
            adjust = jnp.where((scale == 1) & (new_rz < 1 / shift), shift, 1.)
            return it + 1, x, r, z + (new_rz / rz) * p, new_rz * adjust, scale * adjust, hist, estimate, done, live

        it, x, _, _, rz, scale, _, estimate, done, _ = jax.lax.while_loop(condition, step, initial)
        return x, {"iterations": it, "estimate_squared": estimate, "rz": rz / scale, "converged": done & (it < max_iter)}


def _mv(matrix: jax.Array, vector: jax.Array) -> jax.Array:
    return (matrix @ vector[..., None])[..., 0]


@jax.jit
def _misfit(whitener: jax.Array, prediction: jax.Array, data: jax.Array, deficit: jax.Array) -> tuple:
    residual = _mv(whitener, prediction - (data + deficit))
    return residual, jnp.vdot(residual, residual)


@jax.jit
def _preconditioner(normal: jax.Array, x: jax.Array | None = None) -> tuple:
    eig, u = jnp.linalg.eigh(normal)
    keep = (eig >= 1e-12 * eig[:, -1:]) & (eig > 0)
    inverse = jnp.where(keep, 1 / jnp.where(keep, eig, 1), 0)
    fields = (u * inverse[:, None, :]) @ u.swapaxes(1, 2), (~keep).sum(axis=1), eig, u[:, :, 0]
    if x is None:
        return fields
    volume = x[:, :1]
    d = x[:, 1:10] / jnp.where(volume > 0, volume, 1)
    # Differential of D/V on each eigenvector. A pseudoinverse alone would give a
    # falsely small error on a coordinate with a component in the discarded space.
    components = u[:, 1:10] - d[:, :, None] * u[:, :1]
    null = jnp.linalg.norm(components * ~keep[:, None], axis=2)
    known = null <= 16 * jnp.finfo(x.dtype).eps * jnp.sqrt(1 + d**2)
    sd = jnp.sqrt(jnp.sum(components**2 * inverse[:, None], axis=2)) / jnp.where(volume > 0, volume, 1)
    return *fields, jnp.where(known & (volume > 0), sd, jnp.inf).reshape(-1, 3, 3)


@partial(jax.jit, static_argnames="chunk")
def _small_gram(system: dict, anchor: jax.Array, metric: jax.Array, chunk: int) -> jax.Array:
    """Accumulate the exact small normal matrix, keeping just one chunk of window responses."""
    return refmap._stream(system, anchor, chunk, metric=metric, gram=True)


@partial(jax.jit, static_argnames=("chunk", "delay", "max_iter"))
def _solve_frozen(
    system: dict, anchor: jax.Array, metric: jax.Array, rhs: jax.Array, x: jax.Array, inverse: jax.Array,
    epsilon: float, chunk: int, delay: int, max_iter: int, damping: tuple | None = None,
) -> tuple:  # fmt: skip
    free = True if damping is None else (x[:, :1] > 0) | (rhs[:, :1] > 0)

    def normal(v: jax.Array) -> jax.Array:
        gram = refmap._stream(system, anchor, chunk, x=v, metric=metric)
        return gram if damping is None else free * (gram + _damp(v, damping))

    dx, info = pcg(normal, free * rhs, lambda r: free * _mv(inverse, r), jnp.zeros_like(x), epsilon, delay, max_iter)
    # The undamped quadratic model's decrease at dx; for an undamped solve it is |dx|_H^2 (rf-outer-stop).
    predicted = refmap.forward(dx, anchor, system, chunk)
    return x + dx, {**info, "linear_gain": 2 * jnp.vdot(rhs, dx) - jnp.vdot(predicted, _mv(metric, predicted))}


_LINEAR = np.r_[0, 10:16]  # volume and the six metric coordinates


def _damp(v: jax.Array, damping: tuple) -> jax.Array:
    """Levenberg penalty (:eq:`rf-damping`): on the intensive mean increment, and on volume and metric."""
    d, diagonal, linear = damping
    delta = diagonal * (v[:, 1:10] - v[:, :1] * d)
    out = jnp.zeros_like(v).at[:, 0].set(-jnp.sum(delta * d, axis=1)).at[:, 1:10].set(delta)
    return out.at[:, _LINEAR].add(linear * v[:, _LINEAR])


def _damp_blocks(gram: jax.Array, members: jax.Array, damping: tuple) -> jax.Array:
    """Add the same mean penalty to the principal blocks used only for preconditioning."""
    ids = jnp.maximum(members, 0)
    d, diagonal, linear = damping
    linear = jnp.where(members[..., None] >= 0, linear[ids], 0)
    lin = 16 * jnp.arange(members.shape[1])[:, None] + jnp.asarray(_LINEAR)
    gram = gram.at[:, lin, lin].add(linear)
    diagonal = jnp.where(members[..., None] >= 0, diagonal[ids], 0)
    cross = -diagonal * d[ids]
    vol = 16 * jnp.arange(members.shape[1])
    first = vol[:, None] + jnp.arange(1, 10)
    gram = gram.at[:, vol, vol].add(-jnp.sum(cross * d[ids], axis=-1))
    gram = gram.at[:, first, first].add(diagonal)
    gram = gram.at[:, vol[:, None], first].add(cross)
    return gram.at[:, first, vol[:, None]].add(cross)


@jax.jit
def _damped_inverse(normal: jax.Array, damping: tuple) -> jax.Array:
    return _preconditioner(_damp_blocks(normal, jnp.arange(len(normal))[:, None], damping))[0]


@partial(jax.jit, static_argnames="chunk")
def _rhs(system: dict, anchor: jax.Array, metric: jax.Array, stats: jax.Array,
         x: jax.Array, chunk: int) -> jax.Array:  # fmt: skip
    predicted = refmap.forward(x, anchor, system, chunk)
    return refmap.transpose(_mv(metric, stats - predicted), anchor, system, len(x), chunk)


def _render_plan(system: dict, omega: np.ndarray, dty: np.ndarray, batch: int) -> tuple:
    """Partition sorted lit entries into single-row batches; remember how to undo final-batch padding."""
    motors = _row_arrays(omega, dty)
    row = np.asarray(system["row"], np.int32)
    row_ids, sources, take = catalogue._pack_rows(row, system["src"], batch)
    return jax.device_put((motors, omega, row_ids, sources, take))


@partial(jax.jit, static_argnames=("window", "det_shape", "derivative"))
def _render_lit(plan: tuple, source: dict, entries: dict, hkls: jax.Array, f2: jax.Array,
                geom: dict, window: tuple, det_shape: tuple, support_ubi: jax.Array | None = None,
                derivative: bool = False) -> tuple:  # fmt: skip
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
        if derivative:
            # hkl_to_k_omega uses the lattice only through inv(ubi) @ hkl. Perturb each
            # batch member's hkl by ubi @ da to move its sample vector by exactly da.
            pop, refl, branch = ids
            local = entries
            if "extinction" in entries:
                ext, strength, gaussian = entries["extinction"]
                local = {**entries, "extinction": (ext[refl], strength[refl], gaussian)}

            def statistic(da: jax.Array) -> tuple:
                vectors = hkls[refl] + entries["ubi"][pop] @ da
                values = catalogue._render_read(pop, jnp.arange(len(s)), branch, local, vectors, f2[refl],
                                                geom, row, window, det_shape, omega[r], source["g0"][s], origins)
                m, c, cov = values
                packed = cov[:, refmap._PACK[0], refmap._PACK[1]]
                return jnp.column_stack((m, c, packed)), values

            tangent, values = jax.jacfwd(statistic, has_aux=True)(jnp.zeros(3, hkls.dtype))
            return *values, tangent
        return catalogue._render_read(*ids, entries, *args, omega[r], source["g0"][s], origins)

    # Scatter directly into the final arrays. Mapping then gathering can
    # briefly require two copies of all 30 derivatives per lit entry.
    shapes = ((), (3,), (3, 3)) + (((10, 3),) if derivative else ())
    empty = tuple(jnp.zeros((len(take), *shape), hkls.dtype) for shape in shapes)
    dest = jnp.full(ids.size, len(take), jnp.int32).at[take].set(jnp.arange(len(take), dtype=jnp.int32))

    def store(out: tuple, args: tuple) -> tuple:
        r, s, index = args
        values = render((r, s))
        return tuple(a.at[index].set(v, mode="drop") for a, v in zip(out, values)), None

    return jax.lax.scan(store, empty, (row_ids, ids, dest.reshape(ids.shape)))[0]


@partial(jax.jit, static_argnames=("chunk", "delay", "max_iter"))
def _starting_volume(op: dict, anchor: jax.Array, indices: tuple | None, stats: jax.Array, count_var: jax.Array,
                     epsilon: float, chunk: int, delay: int, max_iter: int) -> tuple:  # fmt: skip
    """Solve the count-only normal equations at the initial templates using row sums for scaling."""
    if indices is not None:
        # Only the count-volume entry of each pair is needed here (rf-map-operator).
        def pair(ids: tuple) -> tuple:
            k, _, column, _, _ = refmap._pair_terms(op, anchor, *ids)
            return k, column[:, 0]

        pop, weight0 = jax.lax.map(pair, indices)
        window = indices[0].ravel()
    one = jnp.ones(len(anchor))

    def counts(v: jax.Array) -> jax.Array:
        if indices is None:
            return refmap._forward(jnp.column_stack((v, jnp.zeros_like(anchor))), anchor, op, chunk)[:, 0]
        return jax.ops.segment_sum((weight0 * v[pop]).ravel(), window, len(stats))

    def adjoint(z: jax.Array) -> jax.Array:
        if indices is None:
            return refmap.transpose(jnp.zeros_like(stats).at[:, 0].set(z), anchor, op, len(one), chunk)[:, 0]
        return jax.linear_transpose(counts, one)(z)[0]

    weight = 1 / count_var

    def normal(v: jax.Array) -> jax.Array:
        return adjoint(weight * counts(v))

    scale = normal(one)
    v, info = pcg(normal, adjoint(weight * stats[:, 0]), lambda z: z / jnp.where(scale > 0, scale, 1),
                  one, epsilon, delay, max_iter)
    return jnp.where(info["converged"], jnp.maximum(v, 0), one), info["converged"]


@jax.jit
def _intensive_step(x: jax.Array, direction: jax.Array, alpha: float, template: jax.Array) -> jax.Array:
    """Take the integrated tangent in volume and intensive coordinates (rf-intensive-step)."""
    volume, dv = x[:, :1], direction[:, :1]
    new_volume = jnp.maximum(volume + alpha * dv, 0)
    scale = jnp.where(volume > 0, volume, 1)
    u = jnp.where(volume > 0, x[:, 1:] / scale, template)
    du = (direction[:, 1:] - u * dv) / scale
    return jnp.column_stack((new_volume, new_volume * jnp.where(volume > 0, u + alpha * du, template)))


@jax.jit
def _determined(dx: jax.Array, inverse: jax.Array, normal: jax.Array, nulls: jax.Array) -> jax.Array:
    """Project each population's step onto the range of its own normal block (:eq:`rf-local-null`)."""
    projected = _mv(inverse @ normal, dx)
    return jnp.where((nulls > 0)[:, None], projected, dx)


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


@jax.jit
def _rebuild_bases(refs: jax.Array, mean: jax.Array) -> tuple:
    """Recenter windows by the fitted rotation and render sources at the full reciprocal deformation."""
    rotation, _ = jax.vmap(partial(polar, method="svd"))(mean)
    return refs @ rotation.swapaxes(1, 2), refs @ jnp.linalg.inv(mean)


def _same_measurement(old: dict, new: dict, epsilon: float) -> bool:
    """Compare physical memberships and neighbours independently of the window numbering."""
    for key in ("row", "src"):
        if not np.array_equal(old[key], new[key]):
            return False
    if len(old["centre"]) != len(new["centre"]):
        return False
    _, first = np.unique(old["win"], return_index=True)
    order = new["win"][first]
    if not np.array_equal(order[old["win"]], new["win"]):
        return False
    # catalogue.windows uses isotropic SD proportional to the centre length.
    for lo in range(0, len(order), 4096):
        sl = slice(lo, lo + 4096)
        idx = np.arange(lo, min(lo + 4096, len(order)))
        if not np.array_equal(catalogue._dense_rows(old, idx), catalogue._dense_rows(new, order[sl])):
            return False
        distance = np.linalg.norm(old["centre"][sl] - new["centre"][order[sl]], axis=1)
        if np.any(distance > epsilon * np.sqrt(old["wcov"][sl, 0, 0])):
            return False
    return True


def refine_map(
    stats: ArrayLike | None, var: ArrayLike | None, start: dict, scan: dict, geom: dict, *,
    rel_width: float, reach: float = 6, merge: float = 0.25, tolerance: float | None = None, epsilon: float = 0.1,
    max_outer: int = 50,
    min_mass: float = 1e-7, etacut: float = 0.2, batch: int = 1024, chunk: int = 256,
    block_size: int = 4096, delay: int = 10, max_iter: int = 2000, chunks: Iterable | Callable[[], Iterable] | None = None,
    log: Callable | None = None, cache_bytes: int = 256 << 20, pair_bytes: int = 0, response: str = "rendered",
    return_linearisation: bool = False, rebuild_after: int = 0, probes: int = 0, bound_cut: bool = False,
    preconditioner: str = "block",
) -> dict:  # fmt: skip
    """Refine one renderer node per indexed population against fixed window statistics.

    Supply ``start`` renderer entries with the indexed reference UBIs in ``ubi``, positions, and optional
    intrinsic spread or optical depth. A fresh complete-count rendered fit initialises volume from
    the count windows. Other fits start at unit volume. ``scan`` supplies hkls, f2, omega, dty,
    window and det_shape, as for :func:`anri.refine.catalogue.assemble`. Arrays stats and var must match
    that catalogue's window order. Alternatively pass both as None and supply a one-pass sparse cell
    iterable via chunks, including raw counts for monitor-normalised data as for reading.map_statistics.
    For censored counts set scan's cut and pixels_in_spot. With bound_cut, fit the recorded
    statistics directly, using the same count initialisation and trials as for complete counts.
    Return cut_bound in unwhitened feature units and the separate group_bound (:eq:`rf-box-cut`).
    By default at every outer step the current
    volumes and UBIs predict the missing light, added to the readings before weighting. Optional
    min_value, max_frames, mask, transmission and monitor_scale follow recording.deficit_statistics.

    The default rendered response (:eq:`rf-response`) uses forward-mode derivatives at fixed integration
    origins, Levenberg damping and backtracking. It stops when the undamped Gauss-Newton step's predicted
    gain in chi2, plus the inner solve's estimate of its own remaining error, is at most epsilon squared
    (:eq:`rf-outer-stop`). The unit response instead requires each change in a component of the mean
    reciprocal deformation to be within epsilon times its local standard deviation under the weights.
    A supplied tolerance also caps its absolute change. In the default correction the direction conditions on the current deficit,
    and trial objectives include the new deficit. Select response="unit" for the previous undamped
    unit-slope comparison. The physical readouts use the local
    block rank, which cannot diagnose dependencies between populations. The returned local_mean_sd
    describes each mean component in those same local blocks. The deficit, missing count fraction
    and whitened residual use the returned state in the original window order.
    Timings are wall seconds, including compilation and device work.
    ``cache_bytes`` budgets the frozen pair coefficients, window normalisations and grouped
    Cholesky factors. Index arrays, source projections and kernel workspace are additional.
    Zero selects the streaming operator with population-block preconditioning.
    Positive ``pair_bytes`` sets the device residency limit for the CSR neighbour list
    and enables fused rendered products on supported NVIDIA GPUs when the cache does
    not fit. Pages and workspaces are additional. Zero keeps the original operator.
    With return_linearisation, the additional linearisation field holds the final operator,
    anchor, undamped metric, whitener, population-block inverse and optional pair cache, and
    the noise whitener U with U^T U = W V W for the sandwich covariance (:eq:`rf-sandwich-floor`). With positive
    ``probes`` and sparse cells, ``noise_samples`` holds that many data-space samples with the statistics' full
    covariance, shared photons included (:eq:`rf-cell-probes`); otherwise it is None.
    With positive rebuild_after, pass a callable chunks() opening the original sparse cells.
    Check the catalogue after this many outer steps and at convergence. Re-read changed
    measurements, retaining integrated moments in the indexed reference. Max_outer covers
    all passes. Pass histories have separate objectives (:eq:`rf-rebuild`).
    """
    if not (np.isfinite(epsilon) and epsilon > 0) or (
        tolerance is not None and not (np.isfinite(tolerance) and tolerance > 0)
    ):
        raise ValueError("epsilon and tolerance must be finite and positive")
    if min(max_outer, max_iter, delay, block_size, chunk, batch) < 1 or not np.isfinite(reach) or reach < 0:
        raise ValueError("iteration and batch sizes must be positive and reach finite and nonnegative")
    if (stats is None) != (var is None) or (chunks is None) == (stats is None):
        raise ValueError("supply either stats and var, or a sparse cell iterable")
    if not isinstance(rebuild_after, (int, np.integer)) or rebuild_after < 0 or (rebuild_after and not callable(chunks)):
        raise ValueError("rebuild_after must be nonnegative and requires a fresh sparse cell reader")
    refs = np.asarray(start["ubi"], np.float64)
    if not len(refs):
        raise ValueError("at least one indexed population is required")
    n = len(refs)
    entries = {**start, "ubi": refs, "density": np.ones(n)}

    def report(message: str) -> None:
        if log is not None:
            log(message)

    def build(centre_ubi: ArrayLike, render_ubi: ArrayLike) -> dict:
        return catalogue.assemble(centre_ubi, {**entries, "ubi": render_ubi}, scan["hkls"], scan["f2"], scan["omega"], scan["dty"],
                                  geom, tuple(scan["det_shape"]), tuple(scan["window"]), min_mass, batch,
                                  rel_width, reach, etacut, merge)

    report("Building the fixed catalogue")
    begin = perf_counter()
    system = build(refs, refs)
    g0 = system["g0"]
    remaining = max_outer
    limit = min(rebuild_after or remaining, remaining)
    passes = []
    initial_x = initial_mean = initial_metric = None
    while True:
        cells = cast(Callable[[], Iterable], chunks)() if callable(chunks) else chunks
        fit = _fit_catalogue(system, entries, scan, geom, stats, var, cells,
                                begin=begin, report=report, reach=reach, epsilon=epsilon, tolerance=tolerance,
                                batch=batch, chunk=chunk, block_size=block_size, delay=delay, max_iter=max_iter,
                                max_outer=limit, initial_x=initial_x, initial_mean=initial_mean,
                                initial_metric=initial_metric, cache_bytes=cache_bytes, pair_bytes=pair_bytes,
                                response=response, return_linearisation=return_linearisation, probes=probes,
                                bound_cut=bound_cut, preconditioner=preconditioner)[0]
        if not rebuild_after:
            break
        record = {k: fit[k] for k in ("changes_sd", "chi2", "trials", "damping", "accepted", "rejected")}
        record.update(windows=len(system["centre"]), lit=len(system["src"]), outer_seconds=fit["timings"]["outer"])
        passes.append(record)
        remaining -= len(fit["changes"])
        if fit["status"] not in ("converged", "outer iteration limit"):
            break
        begin = perf_counter()
        with float64():
            proposed = build(*_rebuild_bases(jnp.asarray(refs), fit["render_mean"]))
        same = _same_measurement(system, proposed, epsilon)
        report(f"Catalogue check {len(passes)}: {len(proposed['src'])} lit, {len(proposed['centre'])} windows, "
               f"{'stable' if same else 'changed'}")
        if same and fit["converged"]:
            break
        if remaining == 0:
            fit.update(converged=False, status="catalogue iteration limit" if not same else "outer iteration limit")
            break
        if not same:
            system = {**proposed, "g0": g0}
        limit = remaining if same else min(rebuild_after, remaining)
        initial_x = fit["x"]
        initial_mean, initial_metric = fit["render_mean"], fit["template_metric"]
        del fit, proposed
    if bound_cut:
        bound = recording.cut_bound(system, scan, geom, reach)
        group_bound = np.inf if scan.get("pixels_in_spot", 1) > 1 else 0.0
        fit.update(cut_bound=bound, group_bound=group_bound)
        report(f"Maximum absolute cut bias bounds (count, three first moments, metric) {bound.max(axis=0)}, "
               f"additional group bound {group_bound}")
    if passes:
        fit.update(passes=passes, accepted=sum(p["accepted"] for p in passes), rejected=sum(p["rejected"] for p in passes))
    return fit


def _fit_catalogue(
    system: dict, entries: dict, scan: dict, geom: dict, stats: ArrayLike | None, var: ArrayLike | None,
    chunks: Iterable | None, *, begin: float, report: Callable, reach: float, epsilon: float, tolerance: float | None,
    batch: int, chunk: int, block_size: int, delay: int, max_iter: int, max_outer: int,
    initial_mean: ArrayLike | None = None, cache_bytes: int = 256 << 20, pair_bytes: int = 0, response: str = "rendered",
    deadline: float | None = None, return_linearisation: bool = False, initial_x: ArrayLike | None = None,
    initial_metric: ArrayLike | None = None, probes: int = 0, trace: Callable | None = None,
    bound_cut: bool = False, preconditioner: str = "block", anneal: tuple = (), weights: str = "data",
) -> tuple:  # fmt: skip
    """Fit fixed windows. Also return the last linearisation for small-system uncertainty studies.

    ``trace``, for studies, is called once per evaluated trial with a dict of the terms of :eq:`rf-outer-split`
    (each a float), the strength, the step fraction, whether the patches are held, and the raw and projected
    steps' norms in whitened units. It costs one more render per trial whose patches moved.
    """
    refs = entries["ubi"]
    n = len(refs)
    omega, dty = (np.asarray(scan[k], np.float64) for k in ("omega", "dty"))
    window, shape = (tuple(scan[k]) for k in ("window", "det_shape"))
    timings: dict = {"outer": []}
    length = len(system["centre"])
    if length == 0:
        raise ValueError("no lit measurement windows in the scan")
    if not isinstance(cache_bytes, (int, np.integer)) or cache_bytes < 0:
        raise ValueError("cache_bytes must be a nonnegative integer")
    if not isinstance(pair_bytes, (int, np.integer)) or pair_bytes < 0:
        raise ValueError("pair_bytes must be a nonnegative integer")
    if response not in ("unit", "rendered"):
        raise ValueError("response must be rendered or unit")
    if preconditioner not in ("block", "domain", "patch"):
        raise ValueError("preconditioner must be block, domain or patch")
    exact = response == "rendered"
    with float64():
        plan = _render_plan(system, omega, dty, batch)
        operator = refmap._arrays(system, chunk, pair_bytes)
        sources = {**jax.device_put({k: system[k] for k in ("refl", "branch")}),
                   "g0": operator["g0"], "pop": operator["pop"]}
        ent, h, f = _phase_jax(entries, scan["hkls"], scan["f2"])
        geo = catalogue._geometry(geom)
        timings["catalogue"] = perf_counter() - begin
        slots = catalogue._width(system)
        report(f"Catalogue {timings['catalogue']:.3f} s, {len(system['src'])} lit entries, {length} windows, "
               f"{slots} neighbour slots")

        begin = perf_counter()
        samples = None
        if chunks is not None:
            read = reading.map_statistics(chunks, geom, system, len(omega), reach, block_size, probes=probes)
            stats, var = read[:2]
            samples = read[2] if probes else None
        if stats is None or var is None or np.shape(stats) != (length, 5) or np.shape(var) != (length, 5, 5):
            raise ValueError("stats and var must match the fixed catalogue's windows")
        data = jnp.asarray(stats, jnp.float64)
        if weights not in ("data", "model"):
            raise ValueError("weights must be 'data' or 'model'")
        # base_var: the counting noise each stage's model terms are added to (the data's plug-in until the model's
        # light replaces it below with weights="model").
        base_var = raw_var = jnp.asarray(var, jnp.float64)

        def model_variance(a: float, e: float) -> jax.Array:
            # Experimental continuation through the weights: each window's model uncertainty from an orientation
            # error a (rad) across the ring and a strain error e along it, for the first stages only.
            t0 = data[:, 0]
            ch = operator["centre"] / jnp.linalg.norm(operator["centre"], axis=1, keepdims=True)
            radial = ch[:, :, None] * ch[:, None, :]
            add = jnp.zeros_like(raw_var).at[:, 1:4, 1:4].set(
                t0[:, None, None] ** 2 * (a**2 * (jnp.eye(3) - radial) + e**2 * radial))
            cross = 2 * e**2 * t0[:, None] ** 2 * ch
            return base_var + add.at[:, 4, 4].set(4 * e**2 * t0**2).at[:, 1:4, 4].set(cross).at[:, 4, 1:4].set(cross)

        stage, stage_end = 0, 0
        if anneal:
            a0, e0, stage_end = anneal[0]
            report(f"Weight continuation stage 1 of {len(anneal) + 1}: a {a0:g} rad, e {e0:g}, {stage_end} steps")
            raw_var = model_variance(a0, e0)
        w, feature_nulls, count_var = _whiten(raw_var, data, operator["centre"], operator["wcov"])
        metric = w.swapaxes(1, 2) @ w
        metric.block_until_ready()
        timings["reading"] = perf_counter() - begin
        report(f"Reading and whitening {timings['reading']:.3f} s")

        identity = jnp.broadcast_to(jnp.eye(3), (n, 3, 3))
        state = identity if initial_mean is None else jnp.asarray(initial_mean, jnp.float64)
        group, share = jnp.arange(n, dtype=jnp.int32), jnp.ones(n)
        x = jnp.zeros((n, 16)).at[:, 0].set(1)
        if initial_x is not None:
            x = jnp.asarray(initial_x, jnp.float64)
            state = jnp.where((x[:, 0] > 0)[:, None, None],
                              identity + (x[:, 1:10] / jnp.where(x[:, :1] > 0, x[:, :1], 1)).reshape(n, 3, 3), state)
        changes, changes_sd, history = [], [], []
        cut, pixels = scan.get("cut", 0), scan.get("pixels_in_spot", 1)
        if not np.isfinite(cut) or cut < 0 or not isinstance(pixels, (int, np.integer)) or pixels > 3:
            raise ValueError("supply a finite nonnegative cut and an integer group size of at most 3")
        censored = not bound_cut and (cut >= 1 or pixels > 1)
        polish = tolerance is not None and not censored
        recording_options = {k: scan[k] for k in ("min_value", "max_frames", "transmission", "monitor_scale", "mask")
                             if k in scan}
        loss = jnp.zeros_like(data)
        fraction = np.zeros(length)
        support_ubi = None
        timings["deficit"] = []
        status = "outer iteration limit"
        first_step = perf_counter()
        coefficients = 21 if exact else 6
        indices = refmap._pair_indices(system["nbr"], cache_bytes, chunk, coefficients, system.get("ptr"))
        domains = None if indices is None else _domain_plan(system, indices, n, cache_bytes, coefficients,
                                                            np.asarray(entries["pos"]) if preconditioner == "patch" else None)
        if domains is not None:
            members, triangle, slots, tiles = domains
            members, triangle, tiles = jax.device_put((members, triangle, tiles))
        if indices is None:
            buckets = refmap._pair_plan(system) if pair_bytes and exact else None
            if buckets:
                operator["buckets"] = buckets
                layout = "paged" if "load" in operator else "resident"
                report(f"PCG fuses rendered responses in {len(buckets)} width buckets with {layout} indices")
            else:
                report("PCG streams window responses with one block per population")
        else:
            blocks = f"{len(members)} blocks of up to {members.shape[1]} populations" if domains is not None else (
                "one block per population"
            )
            report(f"PCG caches {indices[0].size} padded pair responses with {blocks}")
        pair_indices = None if indices is None else jax.device_put(indices)
        factors = None
        ubi, anchor = block._nodes(state, identity, refs, group, share, n)
        if initial_mean is not None and initial_x is None:
            x = x.at[:, 1:].set(anchor)
        if exact and not censored and initial_x is None and initial_mean is None:
            count_indices = pair_indices
            if bound_cut and pair_indices is None and pair_bytes:
                # Reserve three int32 indices per pair (window, entry, population)
                # beside the resident neighbours and one float64 weight in the cache.
                available = pair_bytes - system["nbr"].nbytes
                budget = min(cache_bytes, available // 12 * 8)
                count_indices = refmap._pair_indices(system["nbr"], budget, 8192, 1, system.get("ptr"))
                if count_indices is not None:
                    report(f"Initial count solve caches {count_indices[0].size} padded scalar weights")
            volumes, ok = _starting_volume(operator, anchor, count_indices, data, count_var, epsilon,
                                           chunk, delay, max_iter)
            del count_indices
            x = x.at[:, 0].set(volumes)
            report("Starting volumes from the count windows" if bool(ok) else "Count solve incomplete; starting at unit volume")
        if weights == "model":
            # rf-box-cov: the weights from the cells' expected light, the start's populations (indexed UBIs, starting
            # volumes) rendered once at pixel level through the recording model, cut and group rule included, and
            # fixed for the fit like the windows.
            tick = perf_counter()
            _, _, model_var = recording.deficit_statistics(
                {**entries, "ubi": ubi, "density": x[:, 0]}, scan["hkls"], scan["f2"], omega, dty, geom,
                shape, window, system, reach, cut, pixels, block_size=block_size, variance=True, **recording_options,
            )
            base_var = jnp.asarray(model_var, jnp.float64)
            stage_var = base_var if not anneal else model_variance(*anneal[0][:2])
            w, feature_nulls, count_var = _whiten(stage_var, data, operator["centre"], operator["wcov"], False)
            metric = w.swapaxes(1, 2) @ w
            dark = int(jnp.sum(base_var[:, 0, 0] <= 0))
            ratio = np.nanmedian(np.where(np.asarray(var)[:, 0, 0] > 0, np.asarray(base_var[:, 0, 0])
                                          / np.where(np.asarray(var)[:, 0, 0] > 0, np.asarray(var)[:, 0, 0], 1), np.nan))
            report(f"Model weights from the start's light {perf_counter() - tick:.1f} s: {dark} of {length} windows "
                   f"dark in the start (weight zero), median count variance model/data {ratio:.3g}")
        template_metric = anchor[:, 9:] if initial_metric is None else jnp.asarray(initial_metric)
        accepted, rejected = 0, 0
        chi2, trials, damping_history = [], [], []
        render_seconds = 0.0
        # Per outer step: seconds in evaluate (each ends on the host: exact) and from the inner solve's start to its
        # result on the host (with the previous step's linearisation, still queued on the device: no sync added).
        spent = [0.0]
        timings.update(render=[], inner=[])

        rendered_keys = ("mass", "mean", "cov", "response")
        if exact:
            # From here all moments come from the trial, including the first one.
            for key in rendered_keys[:3]:
                del operator[key]

        def render(u: jax.Array, tangent: bool, patch: jax.Array | None = None) -> dict:
            support = u if (exact or polish) and support_ubi is None else support_ubi
            values = _render_lit(plan, sources, {**ent, "ubi": u}, h, f, geo, window, shape,
                                 support if patch is None else patch, exact and tangent)
            return dict(zip(rendered_keys, values))

        def evaluate(z: jax.Array, mean_state: jax.Array, *, initial: bool = False, tangent: bool = True,
                     patch: jax.Array | None = None) -> tuple:
            nonlocal render_seconds
            render_start = perf_counter()
            u, a = block._nodes(mean_state, identity, refs, group, share, n)
            op = dict(operator)
            if exact or not initial or initial_mean is not None or initial_x is not None:
                op.update(render(u, tangent, patch))
                if exact and tangent:
                    intensive_e = jnp.where(z[:, :1] > 0, z[:, 10:] / jnp.where(z[:, :1] > 0, z[:, :1], 1), template_metric)
                    op.update(metric_offset=intensive_e - a[:, 9:], boundary=z[:, 0] == 0)
            deficit, missing = loss, fraction
            if censored:
                tick = perf_counter()
                deficit, missing = recording.deficit_statistics(
                    {**entries, "ubi": u, "density": z[:, 0]}, scan["hkls"], scan["f2"], omega, dty, geom,
                    shape, window, system, reach, cut, pixels, block_size=block_size, **recording_options,
                )
                timings["deficit"].append(perf_counter() - tick)
            # At the rendered mean the D correction vanishes. Evaluate the true constant
            # and the free metric contribution without multiplying any tangent columns.
            primal = {k: v for k, v in op.items() if k not in ("response", "metric_offset", "boundary")}
            prediction = refmap._rendered_value(z, a, primal, chunk) if exact else refmap.forward(z, a, primal, chunk)
            residual, chi = _misfit(w, prediction, data, deficit)
            objective = float(chi)
            render_seconds = perf_counter() - render_start
            spent[0] += render_seconds
            return u, a, op, deficit, missing, residual, objective

        symbol: dict = {}

        def linearise(op: dict, a: jax.Array) -> tuple:
            if pair_indices is None:
                cache = None
                normal = refmap.normal_blocks(a, op, n, metric, chunk)
            else:
                cache = refmap._pair_cache(op, a, *pair_indices)
                normal = refmap._cached_blocks(cache, metric, n, pair_indices[0].shape[1])
                if preconditioner == "domain":
                    # rf-domain-precond: rebuilt with each linearisation, since the blocks change with it.
                    symbol["arrays"] = precond.plan(system, cache, metric, normal, pair_indices, {**ent, "ubi": refs},
                                                    h, geo, log=report)
            if preconditioner == "domain" and cache is None:
                raise ValueError("the domain preconditioner needs the pair cache: raise cache_bytes")
            return cache, normal, *_preconditioner(normal, x)

        ubi, anchor, operator, loss, fraction, residual, objective = evaluate(x, state, initial=True)
        chi2.append(objective)
        state_invalid = jnp.zeros(n, bool)
        cache, normal, inverse, nulls, eigenvalues, weakest, mean_sd = linearise(operator, anchor)
        strength = 0.01
        mean_scale = jnp.zeros((n, 9), x.dtype)
        previous_strength = strength
        for step in range(1, max_outer + 1):
            if anneal and stage < len(anneal) and step > stage_end:
                stage += 1
                if stage < len(anneal):
                    a1, e1, length_ = anneal[stage]
                    stage_end += length_
                    stage_var = model_variance(a1, e1)
                    report(f"Weight continuation stage {stage + 1} of {len(anneal) + 1}: a {a1:g} rad, e {e1:g}")
                else:
                    stage_var = base_var
                    report(f"Weight continuation stage {stage + 1} of {len(anneal) + 1}: counting noise only")
                w, feature_nulls, count_var = _whiten(stage_var, data, operator["centre"], operator["wcov"],
                                                      weights == "data")
                metric = w.swapaxes(1, 2) @ w
                ubi, anchor, operator, loss, fraction, residual, objective = evaluate(x, state)
                cache, normal, inverse, nulls, eigenvalues, weakest, mean_sd = linearise(operator, anchor)
                strength, previous_strength, mean_scale = 0.01, 0.01, jnp.zeros((n, 9), x.dtype)
            damping_history.append(strength if exact else 0.)
            report(f"Outer {step} started at chi2 {objective:.9g}")
            begin = first_step if step == 1 else perf_counter()
            render_mark = spent[0]
            corrected = data + loss
            damping = None
            if exact:
                v2 = x[:, :1] ** 2
                mean_scale = jnp.maximum(mean_scale, v2 * jnp.diagonal(normal, axis1=1, axis2=2)[:, 1:10])
                # rf-damping: volume and metric enter linearly, but a step across zero volume or along a nearly
                # flat direction leaves the region where the rendered model is linear in the intensive mean.
                linear = strength * jnp.diagonal(normal, axis1=1, axis2=2)[:, _LINEAR]
                damping = (anchor[:, :9], jnp.where(v2 > 0, strength * mean_scale / jnp.where(v2 > 0, v2, 1), 0), linear)
            pcg_inverse = _damped_inverse(normal, damping) if damping is not None and domains is None else inverse
            # rf-outer-stop adds the inner solve's remaining error to the step's gain: solve to epsilon / 2,
            # so that error costs at most a quarter of the outer test.
            inner = epsilon / 2 if exact else epsilon
            inner_start = perf_counter()
            if cache is None:
                rhs = _rhs(operator, anchor, metric, corrected, x, chunk)
                proposal, info = _solve_frozen(operator, anchor, metric, rhs, x, pcg_inverse, inner, chunk, delay,
                                               max_iter, damping)
            else:
                if (step == 1 or exact) and domains is not None and preconditioner != "domain":
                    ids, row, col = triangle
                    lower, scale = _domain_factor(cache, metric, members, slots, tiles, damping)
                    factors = (row, col, _inverse_blocks(lower, scale, ids))
                proposal, info = _solve_cached(cache, metric, corrected, x, pcg_inverse, factors, inner, delay,
                                               max_iter, damping, symbol.get("arrays"))
            # rf-local-null: a population's locally undetermined directions are undetermined for the whole map,
            # carry no gain, and are moved only by the preconditioner. Keep each step in its own block's range.
            raw_direction = proposal - x
            direction = _determined(raw_direction, inverse, normal, nulls)
            proposal = x + direction
            if exact:
                template_metric = operator["metric_offset"] + anchor[:, 9:]
                template = jnp.column_stack((anchor[:, :9], template_metric))
                proposal = _intensive_step(x, direction, 1., template)
            next_state, invalid, change, change_sd = _update_mean(proposal, state, inverse)
            if exact:
                invalid &= proposal[:, 0] != 0
                # Experimental: a population whose own step leaves the valid set (a tiny volume divides its
                # intensive step) is held for this step, not allowed to void the whole map's step.
                frozen = int(jax.device_get(invalid.sum()))
                if frozen:
                    direction = jnp.where(invalid[:, None], 0.0, direction)
                    proposal = _intensive_step(x, direction, 1., template)
                    next_state, invalid, change, change_sd = _update_mean(proposal, state, inverse)
                    invalid &= proposal[:, 0] != 0
                    report(f"Outer {step}: {frozen} populations held (their step leaves the valid set)")
            mean_step = next_state - state
            if censored or exact:
                dv = jnp.abs(proposal[:, 0] - x[:, 0])
                change_sd = jnp.maximum(change_sd, (dv / jnp.where(dv == 0, 1, jnp.sqrt(inverse[:, 0, 0]))).max())
            change, change_sd, info, invalid_trial = jax.device_get((change, change_sd, info, invalid.any()))
            timings["inner"].append(perf_counter() - inner_start)
            changes.append(float(change))
            changes_sd.append(float(change_sd))
            history.append({k: v.item() for k, v in info.items()})
            if not info["converged"]:
                status = "PCG iteration limit" if info["iterations"] >= max_iter else "PCG breakdown"
                timings["outer"].append(perf_counter() - begin)
                timings["render"].append(spent[0] - render_mark)
                report(f"Outer {step} stopped at {status} after {info['iterations']} linear iterations")
                break
            if exact:
                # rf-outer-stop: the undamped quadratic gain plus the inner solve's remaining error, in noise units.
                gain = float(info["linear_gain"]) + float(info["estimate_squared"])
                small = gain <= epsilon**2 and (tolerance is None or change <= tolerance) and not invalid_trial
            else:
                small = change_sd <= epsilon and (tolerance is None or change <= tolerance)
            final = exact and small and strength == 0
            old = objective
            alpha = 1.0
            check_patch = exact and not censored and support_ubi is None
            testing_patch = False
            if exact and trace is None:
                # The step is on the host. No linear action remains until a
                # trial is accepted. A trace alone needs both operators.
                for key in rendered_keys:
                    del operator[key]
            while True:
                if deadline is not None and perf_counter() + render_seconds >= deadline:
                    status = "study time limit"
                    break
                trial = proposal
                if alpha != 1:
                    trial = _intensive_step(x, direction, alpha, template) if exact else x + alpha * direction
                    next_state, invalid, *_ = _update_mean(trial, state, inverse)
                    if exact:
                        invalid &= trial[:, 0] != 0
                    invalid_trial = bool(invalid.any())
                value = np.inf
                if not invalid_trial or (not exact and not censored):
                    # Most full steps are accepted. Backtracking needs just the
                    # objective; form the three rendered tangents only on descent.
                    tangent = censored or (alpha == 1 and not testing_patch)
                    candidate = evaluate(trial, next_state, tangent=tangent)
                    if exact and not tangent and candidate[-1] < old:
                        del candidate
                        candidate = evaluate(trial, next_state)
                    value = candidate[-1]
                    if trace is not None and np.isfinite(value):
                        def linear(d: jax.Array, a: jax.Array = anchor, op: dict = operator, c: dict | None = cache,
                                   w: jax.Array = w) -> jax.Array:
                            return _mv(w, refmap.forward(d, a, op, chunk) if c is None else refmap._cached_forward(d, c))

                        trace(_split_terms(trial, trial - x, raw_direction, direction, candidate, residual, objective, ubi,
                                           step, alpha, strength if exact else 0.0, support_ubi is not None, linear,
                                           lambda z, m, patch: evaluate(z, m, tangent=False, patch=patch), next_state))
                trials.append((step, alpha, value))
                if np.isfinite(value) and (not exact or value < old):
                    x, state = trial, next_state
                    state_invalid = invalid
                    ubi, anchor, operator, loss, fraction, residual, objective = candidate
                    del candidate
                    accepted += 1
                    if testing_patch:
                        report("Fixing the accepted raw integration cells after the moving patch lost descent")
                    break
                if not invalid_trial or (not exact and not censored):
                    del candidate
                rejected += 1
                if testing_patch:
                    support_ubi = None
                    testing_patch = False
                elif check_patch and not invalid_trial:
                    check_patch = False
                    testing_patch = True
                    support_ubi = ubi
                    report(f"Outer {step} rejected fraction {alpha:g}, chi2 {value:.9g}; retrying in the accepted patch")
                    continue
                # The full proposed step, not an arbitrarily short line-search step, must pass. An undamped step
                # whose predicted gain passes is converged even if the patch's roughness rejects its trial.
                if final or (small and abs(value - old) <= 64 * np.finfo(float).eps * max(1, old)):
                    break
                if not exact or alpha <= np.sqrt(np.finfo(float).eps):
                    status = "line search failed" if exact else "invalid renderer"
                    break
                report(f"Outer {step} rejected fraction {alpha:g}, chi2 {value:.9g}")
                alpha *= 0.5
            if exact and "response" not in operator:
                # A stationary or failed step can reject every trial.
                operator.update(render(ubi, True))
            chi2.append(objective)
            elapsed = perf_counter() - begin
            timings["outer"].append(elapsed)
            timings["render"].append(spent[0] - render_mark)
            report(f"Outer {step} {elapsed:.3f} s (render {timings['render'][-1]:.3f} s, inner {timings['inner'][-1]:.3f} s), "
                   f"chi2 {objective:.9g}, fraction {alpha:g}, "
                   f"full change {change_sd:.4g} sd, predicted gain {float(info['linear_gain']):.4g}, "
                   f"PCG {info['iterations']}, damping {strength if exact else 0:.3g}")
            if status in ("line search failed", "invalid renderer", "study time limit"):
                break
            # The returned operator and covariance use the accepted physical coordinates.
            cache, normal, inverse, nulls, eigenvalues, weakest, mean_sd = linearise(operator, anchor)
            if small and anneal and stage < len(anneal):
                small = False  # a continuation stage runs its steps; only the last stage may stop
            if small:
                if not exact or strength == 0:
                    status = "converged"
                    break
                previous_strength = strength
                strength = 0
            elif exact:
                ratio = (old - objective) / max(float(info["linear_gain"]), np.finfo(float).tiny)
                if alpha < 1 or ratio < 0.25:
                    strength = strength * 4 if strength else previous_strength
                elif ratio > 0.75:
                    strength *= 0.25
            if not censored and support_ubi is None and ((exact and change_sd <= 1) or (polish and change_sd <= epsilon)):
                support_ubi = ubi
                report("Fixing the accepted raw integration cells for the final iterations")

        determined = nulls == 0
        known = jnp.broadcast_to(determined[:, None], x.shape)
        if exact:
            # At zero the only nonzero column is the template amplitude.
            known = known.at[:, 0].set(determined | ((x[:, 0] == 0) & (normal[:, 0, 0] > 0)))
        physical = _read_physical(x, known)
        fit: dict = {
            **physical, "x": x, "render_mean": state, "locally_determined": determined,
            "flagged": state_invalid | ~determined, "null_directions": nulls, "discarded_features": feature_nulls,
            "local_mean_sd": mean_sd, "template_metric": operator.get("metric_offset", 0) + anchor[:, 9:],
            "normal_eigenvalues": eigenvalues, "weakest_direction": weakest,
            "row": system["row"], "src": system["src"], "win": system["win"], "wrow": system["wrow"],
            "wbranch": system["wbranch"], "residual": residual, "deficit": loss, "deficit_fraction": fraction,
            "changes": np.asarray(changes), "changes_sd": np.asarray(changes_sd), "pcg": history, "timings": timings,
            "chi2": np.asarray(chi2), "trials": np.asarray(trials).reshape(-1, 3),
            "damping": np.asarray(damping_history),
            "accepted": accepted, "rejected": rejected, "response": response,
            "last_mean_step": mean_step, "last_step": direction,
            "fixed_render_support": support_ubi is not None, "support_ubi": support_ubi,
            "converged": status == "converged", "status": status,
        }
        if "load" in operator:
            # Finish the last local blocks before releasing the callback's owner.
            normal.block_until_ready()
            del operator["spans"], operator["load"]
            operator["nbr"] = system["nbr"]
        buckets = operator.pop("buckets", None)
        if return_linearisation:
            fit["linearisation"] = {"operator": operator, "anchor": anchor, "metric": metric, "whitener": w,
                                    "noise_whitener": _noise_whitener(w, var),
                                    "noise_samples": samples,
                                    "inverse": inverse, "cache": cache}
            if pair_bytes:
                fit["linearisation"].update(pair_bytes=pair_bytes, buckets=buckets)
        return fit, (operator, anchor, metric)


def _split_terms(trial: jax.Array, d: jax.Array, raw: jax.Array, projected: jax.Array, candidate: tuple, residual: jax.Array,
                 objective: float, patch: jax.Array, step: int, alpha: float, strength: float, held: bool,
                 linear: Callable, render: Callable, mean_state: jax.Array) -> dict:
    """Return the four terms of :eq:`rf-outer-split` for one trial, from whitened residual vectors (a study's trace)."""
    rho = -residual  # W^(1/2) (T - f) at x on the linearisation's patches P
    gd = linear(d)
    bracket = float(2 * jnp.vdot(rho, gd) - jnp.vdot(gd, gd))
    on_p = candidate if held else render(trial, mean_state, patch)  # the trial on P
    rho_trial = -on_p[5]
    q = (rho - rho_trial) - gd
    remainder = float(-2 * jnp.vdot(q, rho - gd))
    square = float(jnp.vdot(q, q))
    jump = float(candidate[-1] - on_p[-1])
    return {"step": step, "fraction": alpha, "strength": strength, "patches_held": held,
            "change": float(candidate[-1] - objective), "linear_gain": bracket, "remainder": remainder,
            "remainder_squared": square, "patch_jump": jump,
            "identity_error": float(candidate[-1] - objective + bracket - remainder - square - jump),
            "raw_step_G": float(jnp.linalg.norm(linear(raw))), "projected_step_G": float(jnp.linalg.norm(linear(projected))),
            "tried_step_G": float(jnp.linalg.norm(gd)), "x": np.asarray(trial), "objective": float(candidate[-1])}


def _domain_plan(system: dict, indices: tuple, n: int, cap: int, coefficients: int = 6,
                 pos: np.ndarray | None = None) -> tuple | None:
    """Group populations joined by coincident catalogue windows, splitting large components for storage."""
    cap -= 8 * (coefficients * indices[0].size + 2 * len(system["centre"]))
    if cap < 8 * 32 * 33:  # smallest coupled factor and its column scales
        return None
    pop = system["pop"][system["src"]]
    win = system["win"]
    rep = np.zeros(len(system["centre"]), np.int32)
    rep[win] = pop
    graph = sparse.csr_matrix((np.ones(len(win), bool), (pop, rep[win])), shape=(n, n))
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    width = min(128, int(np.max(sizes)))
    while width > 1 and np.sum((sizes + width - 1) // width) * (16 * width) * (16 * width + 1) * 8 > cap:
        width //= 2
    if width <= 1:
        return None
    # In a split component each population still gets its own 16 coordinates.
    first = np.r_[0, np.cumsum(sizes[:-1])]
    start = np.r_[0, np.cumsum(((sizes + width - 1) // width)[:-1])]
    if pos is None:
        order = np.argsort(labels, kind="stable")
    else:
        # Compact square patches of about `width` voxels each, in place of runs of consecutive populations.
        side = max(1, int(np.sqrt(width)))
        ij = np.stack([np.unique(np.round(pos[:, a], 6), return_inverse=True)[1] for a in (0, 1)], axis=1)
        patch = (ij[:, 0] // side) * (ij[:, 1].max() // side + 1) + ij[:, 1] // side
        order = np.lexsort((ij[:, 1] % side, ij[:, 0] % side, patch, labels))
    rank = np.empty(n, np.int32)
    rank[order] = np.arange(n) - first[labels[order]]
    group = start[labels] + rank // width
    local = rank % width
    member = np.full((group.max() + 1, width), -1, np.int32)
    member[group, local] = np.arange(n)

    window, entry = (a.ravel() for a in indices)
    live = np.flatnonzero(entry >= 0)
    key = group[pop[entry[live]]].astype(np.int64) * len(rep) + window[live]
    perm = np.argsort(key, kind="stable")
    unique, offsets, counts = np.unique(key[perm], return_index=True, return_counts=True)
    domain, row = np.divmod(unique, len(rep))
    # Tile the occupied (domain, window) rows. Each row points into the same flat permutation.
    slots = int(np.max(counts))
    # Bound a tile of expanded 5 x 16 pair responses, including an unusually crowded window.
    if slots * 5 * 16 * 8 > cap:
        return None
    tile = min(32, len(row), max(1, min(2**14, cap // (5 * 16 * 8)) // slots))
    row_counts = np.bincount(domain, minlength=len(member))
    padded = ((row_counts + tile - 1) // tile) * tile
    slot = np.arange(len(row)) + np.r_[0, np.cumsum((padded - row_counts)[:-1])][domain]
    tiles = np.zeros((3, padded.sum()), np.int32)
    tiles[:, slot] = row, offsets, counts
    domain_ids = np.repeat(np.arange(len(member), dtype=np.int32), padded // tile)
    pair_order = np.append(live[perm].astype(np.int32), np.int32(-1))
    plan = pair_order, local, domain_ids, tiles.reshape(3, -1, tile)
    i, j = np.tril_indices(width)
    b, slot = np.nonzero(member[:, i] >= 0)
    i, j = i[slot], j[slot]
    triangle = ((b * width + i) * width + j).astype(np.int32), member[b, i], member[b, j]
    return member, triangle, slots, plan


@partial(jax.jit, static_argnames="slots")
def _domain_factor(cache: dict, metric: jax.Array, members: jax.Array, slots: int, plan: tuple,
                   damping: tuple | None = None) -> tuple:  # fmt: skip
    """Factor principal blocks of a frozen normal (:eq:`rf-block-precond`).

    For each disjoint column set b, its principal block is A_b.T M A_b. Assemble the same-window
    cross terms before taking this Gram. In local column units add a roundoff-sized positive
    diagonal so a dark or dependent column also admits Cholesky. For the resulting factor L and
    column scaling S, the inverse in the original units is F.T F with F = inv(L) S. Its quadratic
    form sums the squared norms of F applied to each restricted vector, positive for every
    nonzero vector. Only PCG uses these factors. For a damped step include the current
    mean penalty and refactor. The reported uncertainty uses the undamped normal.
    """
    perm, local, domain_ids, tiles = plan
    width = members.shape[1]
    dim = 16 * width
    lane = jnp.arange(slots)

    def add(gram: jax.Array, tile: tuple) -> tuple:
        domain, row, offset, count = tile
        pair = perm[jnp.where(lane < count[:, None], offset[:, None] + lane, len(perm) - 1)]
        k, design = refmap._cached_design(cache, pair)
        a = jnp.zeros((len(row), width, 5, 16), metric.dtype)
        a = a.at[jnp.arange(len(row))[:, None], local[k]].add(design)
        a = a.transpose(0, 2, 1, 3).reshape(len(row), 5, dim)
        flat = a.reshape(-1, dim)
        return gram.at[domain].add(flat.T @ (metric[row] @ a).reshape(flat.shape)), None

    gram = jax.lax.scan(add, jnp.zeros((len(members), dim, dim), metric.dtype), (domain_ids, *tiles))[0]
    if damping is not None:
        gram = _damp_blocks(gram, members, damping)
    diag = jnp.diagonal(gram, axis1=1, axis2=2)
    scale = jax.lax.rsqrt(jnp.where(diag > 0, diag, 1))
    gram = scale[:, :, None] * gram * scale[:, None, :]
    idx = jnp.arange(dim)
    gram = gram.at[:, idx, idx].add(jnp.where(diag > 0, dim * jnp.finfo(metric.dtype).eps, 1.0))
    lower = jnp.linalg.cholesky(gram)
    # A failed numerical factorisation falls back to positive diagonal scaling on that domain.
    finite = jnp.all(jnp.isfinite(jnp.diagonal(lower, axis1=1, axis2=2)), axis=1)
    return jnp.where(finite[:, None, None], lower, jnp.eye(dim, dtype=gram.dtype)), scale


@jax.jit
def _inverse_blocks(lower: jax.Array, scale: jax.Array, ids: jax.Array) -> jax.Array:
    """Keep the occupied 16-by-16 blocks of F = inv(L) diag(scale), so M = F.T F."""
    groups, dim = scale.shape
    width = dim // 16
    diagonal = jnp.eye(dim, dtype=scale.dtype) * scale[:, None, :]
    root = jax.lax.linalg.triangular_solve(lower, diagonal, left_side=True, lower=True)
    blocks = root.reshape(groups, width, 16, width, 16).transpose(0, 1, 3, 2, 4)
    return blocks.reshape(-1, 16, 16)[ids]


def _apply_domains(r: jax.Array, factors: tuple) -> jax.Array:
    row, col, root = factors
    y = jax.ops.segment_sum(_mv(root, r[col]), row, len(r))
    return jax.ops.segment_sum(_mv(root.swapaxes(1, 2), y[row]), col, len(r))


@partial(jax.jit, static_argnames=("delay", "max_iter"))
def _solve_cached(
    cache: dict,
    metric: jax.Array,
    stats: jax.Array,
    x: jax.Array,
    inverse: jax.Array,
    factors: tuple | None,
    epsilon: float,
    delay: int,
    max_iter: int,
    damping: tuple | None = None,
    symbol: dict | None = None,
) -> tuple:
    def forward(v: jax.Array) -> jax.Array:
        return refmap._cached_forward(v, cache)

    transpose = jax.linear_transpose(forward, x)

    def weighted_adjoint(y: jax.Array) -> jax.Array:
        return transpose(_mv(metric, y))[0]

    rhs = weighted_adjoint(stats - forward(x))
    free = True if damping is None else (x[:, :1] > 0) | (rhs[:, :1] > 0)

    def precondition(r: jax.Array) -> jax.Array:
        if symbol is not None:
            return free * precond.apply(r, symbol)
        return free * (_mv(inverse, r) if factors is None else _apply_domains(r, factors))

    def normal(v: jax.Array) -> jax.Array:
        gram = weighted_adjoint(forward(v))
        return gram if damping is None else free * (gram + _damp(v, damping))

    dx, info = pcg(
        normal, free * rhs, precondition, jnp.zeros_like(x), epsilon, delay, max_iter
    )
    predicted = forward(dx)
    return x + dx, {**info, "linear_gain": 2 * jnp.vdot(rhs, dx) - jnp.vdot(predicted, _mv(metric, predicted))}
