"""Research iteration for fixed windows and a stationary dty in each uniformly sampled row.

Coordinates per population are V, mean reciprocal deformation M (row major), and the independent
central metric D (xx yy zz yz xz xy). See :eq:`rf-central-moments`. No shared deformation parameters.
This is a small-problem reference solve. Its normal matrix is dense.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd import render
from anri.maths.rotation import skew
from anri.maths.utils import float64, inv3

from . import boxes, model, moments, reading, solve


def _rounded(mu: jax.Array, cov: jax.Array, frame: jax.Array, h: jax.Array, extra: jax.Array) -> tuple:
    """Return rounded moments in slow, fast, omega and the series check (:eq:`rf-rounded-coordinates`)."""
    step = jnp.array([1.0, 1.0, h], dtype=mu.dtype)
    offset = mu[2] - frame
    phase = jnp.asarray(mu).at[2].set(offset - 360 * jnp.round(offset / 360)) / step
    phase = phase - jnp.round(phase)
    variance = jnp.diag(cov) / step**2
    valid = jnp.all(2 * jnp.pi**2 * variance * 65**2 >= 64)
    series = boxes._harmonics(phase, 1.0, variance.at[2].add(extra / h**2), 64, jnp)
    shift = boxes._mean(series, 1.0, jnp)
    spread, slope = boxes._variance_slope(series, 1.0, shift, jnp)
    linear = 1 - slope
    residual = jnp.maximum(spread - slope**2 * variance, 0)
    return mu - shift * step, jnp.outer(linear, linear) * cov + jnp.diag(residual * step**2), valid


def _weighted_reading(read: Callable, point: jax.Array, cov: jax.Array) -> tuple:
    """Through second order, read the light divided by the factor of each cell (:eq:`rf-read-curvature`)."""
    g, v = read(point)
    J, dv = jax.jacfwd(read)(point)
    hg, hv = jax.jacfwd(jax.jacfwd(read))(point)
    scale = v + 0.5 * jnp.sum(hv * cov)
    mean = g + 0.5 * jnp.sum(hg * cov, axis=(-2, -1)) + J @ cov @ dv / v
    return scale, mean, J @ cov @ J.T


def _source(g: jax.Array, row: tuple, geom: dict, h: jax.Array, extra: jax.Array) -> tuple:
    """Read one source at the row's actual scattering position, with the renderer's instrument kernel."""
    pos, sign, dty, frame, f2 = row
    eye = jnp.eye(3, dtype=g.dtype)
    mu, shape, valid = render._peak_shape(eye, pos, g, sign, None, {"dty_mid": dty}, geom)
    ss, ff, oo, sf, so, fo = shape
    cov = jnp.array([[ss, sf, so], [sf, ff, fo], [so, fo, oo]])
    point, rounded, resolved = _rounded(mu, cov, frame, h, extra)

    def read(x: jax.Array) -> tuple:
        light, lp = moments._cell(x[0], x[1], x[2], boxes._det(geom), geom["frame"], geom["k_in_lab"],
                                  geom["wavelength"], geom["pol_factor"])
        return light, 1 / lp

    scale, light, kernel = _weighted_reading(read, point, rounded)
    lp0 = render._peak_factors(eye, g, sign, geom)
    weight = f2 * boxes._beam(g, pos, sign, dty, geom) * lp0 * scale
    return jnp.where(valid & resolved & (scale > 0), weight, jnp.nan), light, kernel


def _value(u: jax.Array, c: jax.Array, prec: jax.Array, response: tuple) -> jax.Array:
    """Return one pair's five statistics in the central coordinates (:eq:`rf-central-gaussian`)."""
    weight, light, kernel = response
    b = light - c
    a = jnp.eye(3, dtype=c.dtype) + kernel @ prec
    B = inv3(a)
    y = B @ b
    mass = weight * u[0] * jnp.exp(-0.5 * (b @ prec @ y)) / jnp.sqrt(jnp.linalg.det(a))
    n2 = c @ c
    metric = y @ (2 * c + y) + jnp.sum(B * kernel.T) + u[4]
    return mass * jnp.concatenate([jnp.ones(1, c.dtype), y / jnp.sqrt(n2), (metric / n2)[None]])


def _pair(u: jax.Array, g0: jax.Array, c: jax.Array, prec: jax.Array, response: tuple, tangent: tuple) -> tuple:
    """Return the contribution and its [5, 16] derivative, reusing the source's derivatives in g."""
    def moved(z: jax.Array) -> tuple:
        dg = z[1:4] - u[1:4]
        source = tuple(a + b @ dg for a, b in zip(response, tangent))
        val = _value(z, c, prec, source)
        return val, val

    projected, value = jax.jacfwd(moved, has_aux=True)(u)
    project = jax.jacfwd(model.reduce_unknowns)(jnp.zeros(model.N_UNKNOWNS, u.dtype), g0)
    return value, projected @ project


@jax.jit
def _sources(x: jax.Array, inputs: tuple, geom: dict, h: jax.Array, extra: jax.Array) -> tuple:
    """Evaluate the instrument and its derivative once per source, in bounded batches."""
    def source(g: jax.Array, row: tuple) -> tuple:
        y = _source(g, row, geom, h, extra)
        return y, y

    def batch(args: tuple) -> tuple:
        pop, g0, rows = args
        u = jax.vmap(model.reduce_unknowns)(x[pop], g0)
        tangent, response = jax.vmap(jax.jacfwd(source, has_aux=True))(u[:, 1:4], rows)
        return u, response, tangent

    result = jax.lax.map(batch, inputs)
    return jax.tree_util.tree_map(lambda a: a.reshape((-1,) + a.shape[2:]), result)


@jax.jit
def _residual(sources: tuple, pairs: tuple, data: tuple, L: jax.Array) -> tuple:
    """Re-evaluate the joint whitened residual, including every simultaneous move."""
    u, response, _ = sources
    c, prec, _, _, stats = data

    def step(total: jax.Array, ids: tuple) -> tuple:
        i, j, live = ids
        p = jax.vmap(_value)(u[j], c[i], prec[i], tuple(a[j] for a in response))
        return total.at[i].add(jnp.where(live[:, None], p, 0.0)), None

    predicted = jax.lax.scan(step, jnp.zeros_like(stats), pairs)[0]
    residual = jnp.einsum("wij,wj->wi", L, stats - predicted)
    return jnp.vdot(residual, residual), residual


def _groups(i: np.ndarray, j: np.ndarray, budget: int) -> list:
    """Pack receivers sharing a set of sources. Pad both axes and cap the number of blocks per batch."""
    result = []
    for windows, ids in solve._window_lists(i, j):
        k = ids.shape[1]
        ids.sort(axis=1)
        # Exact byte equality of the sorted source IDs, including -1 padding.
        key = ids.view(np.dtype((np.void, k * ids.itemsize))).ravel()
        _, first, owner, counts = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        order = np.argsort(owner, kind="stable")
        # A long run can be split into several products. Windows are still separate measurements.
        width = min(k, 32)
        starts = np.cumsum(counts) - counts
        runs = (counts + width - 1) // width
        groups = np.repeat(np.arange(len(counts)), runs)
        offset = (np.arange(len(groups)) - np.repeat(np.cumsum(runs) - runs, runs)) * width
        part = offset[:, None] + np.arange(width)
        at = np.minimum(starts[groups, None] + part, len(windows) - 1)
        receivers = np.where(part < counts[groups, None], windows[order[at]], -1)
        sources = ids[first[groups]]
        batch = min(512, max(1, budget // (model.N_UNKNOWNS * k) ** 2))
        batch = min(batch, 1 << (len(groups) - 1).bit_length())

        def pack(a: np.ndarray, batch: int = batch) -> jax.Array:
            p = np.pad(a, ((0, -len(a) % batch), (0, 0)), constant_values=-1)
            return jnp.asarray(p.reshape(-1, batch, a.shape[1]))

        result.append((pack(receivers), pack(sources)))
    return result


@partial(jax.jit, donate_argnums=(0,))
def _accumulate(normal: tuple, group: tuple, sources: tuple, data: tuple, L: jax.Array, residual: jax.Array) -> tuple:
    """Accumulate J^T W J and J^T L^T r from each group, including repeated population columns."""
    c, prec, pop, g0, _ = data
    u, response, tangent = sources
    n = model.N_UNKNOWNS

    def product(windows: jax.Array, ids: jax.Array) -> tuple:
        i, j = jnp.maximum(windows, 0), jnp.maximum(ids, 0)
        resp, deriv = (tuple(a[j] for a in values) for values in (response, tangent))
        by_source = jax.vmap(_pair, (0, 0, None, None, 0, 0))
        _, jac = jax.vmap(by_source, (None, None, 0, 0, None, None))(u[j], g0[j], c[i], prec[i], resp, deriv)
        live = (windows[:, None] >= 0) & (ids[None, :] >= 0)
        wj = jnp.einsum("wab,wkbn->wakn", L[i], jac)
        jac = jnp.where(live[:, None, :, None], wj, 0.0).reshape(len(i) * 5, len(j) * n)
        index = (n * pop[j, None] + jnp.arange(n)).ravel()
        observed = residual[i].reshape((len(i) * 5, *residual.shape[2:]))
        return index, jac.T @ jac, jac.T @ observed

    def step(state: tuple, chunk: tuple) -> tuple:
        a, b = state
        idx, block, rhs = jax.vmap(product)(*chunk)
        idx = jnp.where(jnp.repeat(chunk[1] >= 0, n, axis=1), idx, len(b))
        a = a.at[idx[:, :, None], idx[:, None, :]].add(block, mode="drop")
        b = b.at[idx].add(rhs, mode="drop")
        return (a, b), None

    return jax.lax.scan(step, normal, group)[0]


def _normal(n: int, groups: list, sources: tuple, data: tuple, L: jax.Array, residual: jax.Array) -> tuple:
    """Build the full normal equations of a small map, without coupling populations in the parametrisation."""
    size = n * model.N_UNKNOWNS
    result = jnp.zeros((size, size), residual.dtype), jnp.zeros((size, *residual.shape[2:]), residual.dtype)
    for group in groups:
        result = _accumulate(result, group, sources, data, L, residual)
    return result


def _check_scan(scan: dict, geom: dict) -> float:
    """Check that the measured frame ranges tile the uniform grid assumed in the analytic kernel."""
    dty, omega = np.asarray(scan["dty"], float), np.asarray(scan["omega"], float)
    if omega.ndim != 2 or dty.shape != omega.shape or not len(omega) or omega.shape[1] < 2:
        raise ValueError("expected dty and omega shaped (rows, frames), with at least two frames")
    if not (np.isfinite(omega).all() and np.isfinite(dty).all()):
        raise ValueError("the analytic kernel requires finite frame positions")
    if np.any(np.ptp(dty, axis=1) != 0):
        raise ValueError("the research iteration requires stationary dty within each row")
    om = np.sort(omega, axis=1)
    h = (om[0, -1] - om[0, 0]) / (om.shape[1] - 1)
    tol = 8 * np.spacing(np.max(np.abs(om)))
    if h <= 0 or np.max(np.abs(np.diff(om, axis=1) - h)) > tol:
        raise ValueError("the frame series requires uniform omega steps")
    if "omega_range" in scan:
        edges = np.sort(np.asarray(scan["omega_range"], float), axis=-1)
        full = omega[..., None] + h * np.array([-0.5, 0.5])
        if edges.shape != full.shape or not np.all(np.abs(edges - full) <= tol):
            raise ValueError("the analytic kernel requires complete, centred frames")
    if "flux" in scan:
        flux = np.asarray(scan["flux"], float)
        if flux.shape != omega.shape or not np.all(np.isfinite(flux) & (flux > 0)):
            raise ValueError("the analytic kernel requires positive finite exposure in every frame")
    if "mask" in scan or any(key in geom for key in ("sensor", "psf_mix", "spatial", "detector_mask")):
        raise ValueError("the analytic kernel requires an unmasked, uniform detector and a single Gaussian PSF")
    return float(h)


def _prepare(b: dict, pos: np.ndarray, scan: dict, geom: dict, stats: np.ndarray, *, reach: float,
             budget: int = 1 << 22, batch: int = 8192) -> dict:  # fmt: skip
    """Prepare fixed geometry and groups for all iterations, keeping pair and source batches bounded."""
    h = _check_scan(scan, geom)
    dty = np.asarray(scan["dty"], float)
    om = np.asarray(scan["omega"], float)
    if len(stats) == 0 or not np.isfinite(stats).all():
        raise ValueError("expected finite statistics for at least one window")
    box, row = b["wbox"], b["wrow"]
    pop, g0 = b["pop"][box], b["g0"][box]
    first = om.min(axis=1)[row]
    frame = first + h * np.rint((b["omega"][box] - first) / h)
    f2 = np.asarray(scan["f2"], float)[b["hkl"][box]]
    inputs = pop, g0, (np.asarray(pos, float)[pop], b["sign"][box], dty[row, 0], frame, f2)
    data = b["wcentre"], np.linalg.inv(b["wwcov"]), pop, g0, stats
    i, j = model.pairs(b, reach)
    # The small GPU shapes are substantially more expensive to compile than the tiled batch.
    size = batch if jax.default_backend() == "gpu" else min(batch, 1 << (len(pop) - 1).bit_length())
    idx = np.minimum(np.arange(len(pop) + (-len(pop) % size)), len(pop) - 1).reshape(-1, size)
    size = min(65536, 1 << (len(i) - 1).bit_length())
    pad = -len(i) % size
    pairs = (np.pad(i, (0, pad)), np.pad(j, (0, pad)), np.arange(len(i) + pad) < len(i))
    with float64():
        return {
            "inputs": jax.tree_util.tree_map(lambda a: jnp.asarray(a[idx]), inputs),
            "geom": jax.device_put(geom), "h": h,
            "data": tuple(jnp.asarray(a) for a in data), "n_pairs": len(i),
            "groups": _groups(i, j, budget),
            "pairs": tuple(jnp.asarray(a.reshape(-1, size)) for a in pairs),
        }


def _volumes(plan: dict, x: np.ndarray, stats: np.ndarray, var: np.ndarray, probes: np.ndarray | None = None,
             *, expected: np.ndarray | None = None) -> dict:  # fmt: skip
    """Check all volume columns at fixed means (:eq:`rf-conditional-volume`). Does not select populations."""
    sd = np.sqrt(var[:, 0, 0] + solve._count_scale(var, stats if expected is None else expected)**2)
    L = np.zeros_like(var)
    L[:, 0, 0] = 1 / sd
    data = np.zeros((*stats.shape, 1 + (0 if probes is None else probes.shape[-1])))
    data[:, 0, 0] = stats[:, 0] / sd
    if probes is not None:
        data[:, 0, 1:] = probes[:, 0] / sd[:, None]
    with float64():
        sources = _sources(jnp.asarray(x), plan["inputs"], plan["geom"], plan["h"], 0.0)
        H, rhs = _normal(len(x), plan["groups"], sources, plan["data"], jnp.asarray(L), jnp.asarray(data))
        n = model.N_UNKNOWNS
        return _positive_volumes(np.asarray(H[::n, ::n]), np.asarray(rhs[::n]))


def _correlation(N: np.ndarray) -> tuple:
    """Check all columns together before solving a volume problem."""
    if not np.isfinite(N).all():
        raise ValueError("nonfinite count response")
    scale = np.sqrt(np.diag(N))
    if np.any(scale == 0):
        return None, scale, 0.
    C = (N + N.T) / (2 * scale[:, None] * scale[None, :])
    eig = np.linalg.eigvalsh(C)
    if eig[0] <= len(C) * np.finfo(float).eps * eig[-1]:
        return None, scale, eig[0]
    return C, scale, eig[0]


def _positive_volumes(N: np.ndarray, B: np.ndarray) -> dict:
    """Solve the scaled quadratic of :eq:`rf-conditional-volume` on the nonnegative orthant."""
    from scipy.optimize import nnls

    if not np.isfinite(B).all():
        raise ValueError("nonfinite count response")
    C, scale, smallest = _correlation(N)
    if C is None:
        return {"identified": False, "min_eigenvalue": smallest}
    b = B[:, 0]
    root = np.linalg.cholesky(C)
    v, _ = nnls(root.T, np.linalg.solve(root, b / scale))
    signed = np.linalg.solve(C, B / scale[:, None]) / scale[:, None]
    return {"identified": True, "min_eigenvalue": smallest, "signed": signed[:, 0], "probes": signed[:, 1:],
            "volume": v / scale, "gradient": N @ (v / scale) - b}


@jax.jit
def _secant(scale: jax.Array, eigenvalues: jax.Array, vectors: jax.Array | tuple, rhs: jax.Array,
            steps: jax.Array, changes: jax.Array, rescale: bool | None = None) -> jax.Array:  # fmt: skip
    """Apply the inverse updates in :eq:`rf-secant` to the current undamped inverse."""
    dots = jnp.einsum("ij,ij->i", steps, changes)
    rho = jnp.where(dots > 0, 1 / jnp.where(dots > 0, dots, 1), 0)

    def project(z: jax.Array, pair: tuple) -> tuple:
        s, y, inv = pair
        alpha = (s @ z) * inv
        return z - alpha * y, alpha

    def lift(u: jax.Array, pair: tuple) -> tuple:
        s, y, inv, alpha = pair
        return u + s * (alpha - (y @ u) * inv), None

    z, coefficients = jax.lax.scan(project, rhs, (steps, changes, rho), reverse=True)
    blocks = vectors if isinstance(vectors, tuple) else (vectors,)
    start, values = 0, []
    denom = jnp.zeros((), rhs.dtype)
    for axes in blocks:
        stop = start + len(axes)
        values.append(axes @ ((axes.T @ (z[start:stop] / scale[start:stop])) / eigenvalues[start:stop]))
        if rescale is not None:
            change = axes.T @ (changes[-1, start:stop] / scale[start:stop])
            denom = denom + jnp.sum(change**2 / eigenvalues[start:stop])
        start = stop
    u = jnp.concatenate(values) / scale
    factor = jnp.ones((), rhs.dtype)
    if rescale is not None:
        # Match the most recent displacement in the current metric, before all secant updates.
        ratio = (steps[-1] @ changes[-1]) / jnp.where(denom > 0, denom, 1)
        factor = jnp.where(rescale & (denom > 0) & (ratio > 0) & (ratio < 1), ratio, factor)
    return jax.lax.scan(lift, factor * u, (steps, changes, rho, coefficients))[0]


@partial(jax.jit, static_argnames=("local",))
def _fraction_step(x: jax.Array, h: jax.Array, b: jax.Array, local: bool = False) -> jax.Array:
    """One predictor at a fixed spread using :eq:`rf-profile-fractions` on a resolved profile normal."""
    volume = x[:, 0]
    width = x.shape[1]
    normal = 0.5 * (h + h.T)
    bound = (normal[::width, ::width] @ volume) / volume
    dv = jnp.clip(b[::width] / bound, -volume / 2, volume / 2)
    cols = jnp.arange(x.size).reshape(x.shape)[:, 1:].ravel()
    rest = b[cols] - normal[cols, ::width] @ dv
    a = normal[cols[:, None], cols]
    if local:
        # Scale the trial by each population's light fraction (rf-profile-share-start).
        idx = jnp.arange(len(volume))
        blocks = a.reshape(len(volume), width - 1, len(volume), width - 1)[idx, :, idx, :]
        share = jnp.diag(normal)[::width] / bound
        y = jnp.linalg.solve(blocks, rest.reshape(len(volume), -1, 1))[..., 0]
        y = (y * share[:, None]).ravel()
        cost = y @ (a @ y)
        shape = y * jnp.minimum(1.0, (rest @ y) / jnp.where(cost > 0, cost, 1.0))
    else:
        shape = jnp.linalg.solve(a, rest)
    return jnp.concatenate((dv[:, None], shape.reshape(len(x), width - 1)), axis=1)


def _volume_step(step: jax.Array, volume: jax.Array, scale: jax.Array, eigenvalues: jax.Array,
                 vectors: jax.Array, b: jax.Array) -> tuple:  # fmt: skip
    """Limit a trial's relative volume changes by :eq:`rf-profile-volume-step`. b is in the scaled eigenbasis."""
    def too_large(state: tuple) -> jax.Array:
        p, damp = state
        changes = p.reshape(len(volume), -1)[:, 0]
        return jnp.isfinite(damp) & jnp.any(2 * jnp.abs(changes) > volume)

    def shorter(state: tuple) -> tuple:
        first = jnp.where(eigenvalues[0] > 0, jnp.minimum(1., eigenvalues[0]), 1.)
        twice = 2 * state[1]
        damp = jnp.where(state[1] < 1, jnp.minimum(1., twice), twice)
        damp = jnp.where(state[1] == 0, first, damp)
        return (vectors @ (b / (eigenvalues + damp))) / scale, damp

    return jax.lax.while_loop(too_large, shorter, (step, jnp.zeros((), step.dtype)))


@jax.jit
def _direction(scale: jax.Array, eigenvalues: jax.Array, vectors: jax.Array, rhs: jax.Array,
               previous: jax.Array, delta: jax.Array, memory: tuple, volume: jax.Array | None,
               rescale: bool = False, measured: bool = False, inverse: tuple | None = None) -> tuple:  # fmt: skip
    """Keep accepted secants on device. Report the unmodified tangent projection separately."""
    steps, changes = memory
    steps = jnp.concatenate((steps[1:], delta.reshape(1, -1)))
    changes = jnp.concatenate((changes[1:], (previous - rhs)[None]))
    base = (scale, eigenvalues, vectors) if inverse is None else inverse
    step = _secant(*base, rhs, steps, changes, rescale if volume is not None else None)
    b = vectors.T @ (rhs / scale)
    damp = jnp.zeros((), step.dtype)
    if volume is not None:
        # Check the model before a costly profile trial. The actual decrease is checked separately.
        curvature = jnp.sum(eigenvalues * (vectors.T @ (scale * step))**2)
        normal = (vectors @ (b / eigenvalues)) / scale
        step = jnp.where(measured | (2 * curvature <= 3 * (rhs @ step)), step, normal)
        step, damp = _volume_step(step, volume, scale, eigenvalues, vectors, b)
    diagnostics = jnp.stack([eigenvalues[0], eigenvalues[-1], jnp.sum(b**2 / eigenvalues), rhs @ step, damp])
    return step.reshape(delta.shape), diagnostics, (steps, changes)


def _shorter(fraction: float, descent: float, before: float, after: float) -> float:
    """Shorten a rejected trial using twice the objective at both points (:eq:`rf-profile-shorter`)."""
    change = after - before
    predicted = fraction * descent
    denominator = change + 2 * predicted
    if change == 0 or not np.isfinite(denominator) or denominator <= 0:
        return fraction / 2
    return fraction * max(1 / 16, min(1 / 2, predicted / denominator))


def _initial_variance(stats: np.ndarray, var: np.ndarray, centre: np.ndarray, g: np.ndarray,
                      axis: np.ndarray, h: float) -> np.ndarray:  # fmt: skip
    """Include the uncertainty in a uniform frame phase in the starting weights (:eq:`rf-phase-start`)."""
    turn = np.cross(axis, g) * (stats[:, 0] / np.linalg.norm(centre, axis=1))[:, None]
    result = var.copy()
    result[:, 1:4, 1:4] += (np.radians(h) ** 2 / 12) * turn[:, :, None] * turn[:, None, :]
    return result


def _start(density: np.ndarray) -> np.ndarray:
    """Return an unstrained initial estimate in the indexed coordinates."""
    x = np.zeros((len(density), model.N_UNKNOWNS))
    x[:, 0] = density
    x[:, 1:10] = np.eye(3).ravel()
    return x


def _fit(plan: dict, x: np.ndarray, whitener: np.ndarray, *, tol: float, max_steps: int, extra: float = 0.0,
         log: Callable = lambda msg: None, callback: Callable | None = None) -> dict:  # fmt: skip
    """Fit the fixed-window statistics, checking every joint step (:eq:`rf-joint-step`).

    tol is the maximum norm of the residual projected on the undamped tangent. extra (deg^2)
    is an explicit mean-error variance for initialisation only. Infinity gives the period
    average (:eq:`rf-phase-start`). A nonzero value is reported.
    x is in :eq:`rf-central-moments` coordinates. No eigenvalue is discarded. The last
    history column gives the accepted step fraction, zero at the initial point.
    The last 16 steps are used for :eq:`rf-secant`, 32 vectors independent of map size.
    """
    if not extra >= 0:
        raise ValueError("use a nonnegative variance")
    with float64():
        L = jnp.asarray(whitener, dtype=jnp.float64)

        def evaluate(z: np.ndarray) -> tuple:
            sources = _sources(jnp.asarray(z), plan["inputs"], plan["geom"], plan["h"], float(extra))
            chi, r = _residual(sources, plan["pairs"], plan["data"], L)
            return float(chi), r, sources

        def normal(sources: tuple, residual: jax.Array) -> tuple:
            return _normal(len(x), plan["groups"], sources, plan["data"], L, residual)

        result = _minimise(x, evaluate, normal, tol, max_steps, log, callback)
        result["extra"] = extra
        result["chi2"] = result.pop("twice_cost")
        return result


def _minimise(x: np.ndarray, evaluate: Callable, normal: Callable, tol: float, max_steps: int, log: Callable,
              callback: Callable | None, feasible: Callable | None = None,
              constrain: Callable | None = None, n_stats: int | None = None,
              keep_factors: bool = False, screen: bool = False, fraction_start: bool = False,
              measured: bool = False, local_start: bool = False, secants: int = 16,
              inverse: tuple | None = None, propose: Callable | None = None) -> dict:  # fmt: skip
    """Use one joint rank, secant, line search and stopping test for both research comparisons."""
    def valid(z: np.ndarray) -> bool:
        return bool(np.all(z[:, 0] > 0) and np.isfinite(z).all() and (feasible is None or feasible(z)))

    if not valid(x):
        raise ValueError("expected finite admissible initial parameters and positive volumes")
    if not np.isfinite(tol) or tol <= 0 or max_steps < 0:
        raise ValueError("use a positive tolerance and a nonnegative step budget")
    if secants < 1:
        raise ValueError("a secant history must have positive length")
    history, constraints = [], []
    rescale = False
    evaluations = 1
    final = {}
    fraction = 0.0
    delta = np.zeros_like(x)
    with float64():
        previous = jnp.zeros(x.size, jnp.float64)
        memory = (jnp.zeros((secants, x.size), jnp.float64),) * 2
        chi, residual, sources = evaluate(x)
        if not np.isfinite(chi):
            raise ValueError("nonfinite initial objective, check the crossing, instrument and recorded support")
        size = residual.size if n_stats is None else n_stats
        reason = "step limit"
        for iteration in range(max_steps + 1):
            H, b = normal(sources, residual)
            predictor = (fraction_start or local_start) and iteration == 0
            d, lam, U = solve._eigen(H.copy() if predictor else H)
            volume = x[:, 0] if screen and not predictor else None
            p, diagnostics, memory = _direction(
                d, lam, U, b, previous, delta, memory, volume, rescale, measured, inverse
            )
            smallest, largest, raw, descent, damp = np.asarray(diagnostics)
            resolved = np.isfinite([chi, smallest, largest, raw]).all() and (
                smallest > len(lam) * np.finfo(float).eps * largest
            )
            if predictor and resolved:
                p = _fraction_step(jnp.asarray(x), H, b, local_start)
                descent = float(b @ p.ravel())
                log("using light fractions for the first volume correction")
            decrement, target, gap, count = raw, None, 0., 0
            if resolved and constrain is not None and np.isfinite(descent):
                adjusted = constrain(x, np.asarray(p), d, lam, U, b, tol)
                if adjusted is not None:
                    target, (decrement, descent, gap, count) = adjusted
            constraints.append((raw, gap, count))
            history.append((chi, smallest, largest, decrement, fraction))
            info = f" raw {raw:.3g} gap {gap:.3g} projections {int(count)}" if count else ""
            if damp:
                info += f" trial damping {damp:g}"
            log(f"step {iteration} cost*2/stat {chi / size:.8g} min eigenvalue {smallest:.3g} "
                f"decrement^2 {decrement:.3g} fraction {fraction:.2g}{info}")
            if callback is not None:
                callback(iteration, x, history[-1])
            if not resolved:
                reason = "unresolved rank"
                break
            if not np.isfinite(decrement) or not (0 <= gap <= max(tol**2 / 16, decrement / 18)):
                reason = "unresolved constraint"
                break
            if decrement <= tol**2:
                reason = "converged"
                if keep_factors:
                    final["factors"] = (d, lam, U)
                break
            if iteration == max_steps:
                break
            if not np.isfinite(descent) or descent <= 0:
                reason = "invalid descent direction"
                break
            if propose is not None and target is None:
                p, slope, affected = jax.device_get(propose(x, p, b, (d, lam, U)))
                if affected < 0:
                    log("unresolved margin, retaining the original proposal")
                elif affected:
                    log(f"crossing proposal adjustments {affected}, descent {descent:.8g} to {slope:.8g}")
                descent = float(slope)
            step = np.asarray(p)
            fraction = 1.0
            while fraction >= np.finfo(float).eps:
                trial = x + fraction * step if target is None else (1 - fraction) * x + fraction * target
                if valid(trial):
                    cost, r, values = evaluate(trial)
                    evaluations += 1
                    if cost < chi and chi - cost >= 0.5 * fraction * descent:
                        previous, delta = b, trial - x
                        x, chi, residual, sources = trial, cost, r, values
                        break
                    log(f"rejected step {iteration + 1} fraction {fraction:.6g} "
                        f"decrease {chi - cost:.8g} required {0.5 * fraction * descent:.8g}")
                    if screen and not rescale and np.isfinite(cost):
                        rescale = True
                        log(f"activate secant scaling after trial at step {iteration}")
                    if measured:
                        fraction = _shorter(fraction, descent, chi, cost)
                        continue
                fraction *= 0.5
            else:
                reason = "no resolvable decrease"
                break
    return {"x": x, "history": np.asarray(history), "reason": reason, "converged": reason == "converged",
            "twice_cost": chi, "min_eigenvalue": smallest, "decrement2": decrement,
            "unconstrained_decrement2": raw, "constraint_history": np.asarray(constraints),
            "evaluations": evaluations, **final}


def _matrix(x: jax.Array) -> tuple:
    m = x[..., 1:10].reshape((*x.shape[:-1], 3, 3))
    i, j = (jnp.asarray(a) for a in zip(*model._SYM))
    D = jnp.zeros_like(m).at[..., i, j].set(x[..., 10:]).at[..., j, i].set(x[..., 10:])
    return m, D


def _factors(x: jax.Array) -> tuple:
    """Return common polar and metric factors, including degenerate eigenspaces."""
    m, D = _matrix(x)
    left, s, right = jnp.linalg.svd(m)
    Q = left @ right
    change = m.swapaxes(1, 2) @ m - jnp.eye(3, dtype=x.dtype) + D
    delta, axes = jnp.linalg.eigh(change)
    valid = (x[:, 0] > 0) & (jnp.linalg.det(m) > 0) & (delta[:, 0] > -1)
    root = jnp.sqrt(jnp.where(valid[:, None], 1 + delta, 1))
    return m, Q, s, right, delta, axes, root, valid


@jax.jit
def _readout(x: jax.Array) -> tuple:
    """Return polar rotation relative to the index and effective strain in sample axes (:eq:`rf-effective-stretch`)."""
    _, Q, _, _, delta, axes, root, valid = _factors(x)
    # Rationalise 1/sqrt(1 + delta) - 1 to retain small strain components.
    strain = -delta / (root * (1 + root))
    sample = Q @ axes
    E = (sample * strain[:, None, :]) @ sample.swapaxes(1, 2)
    return jnp.where(valid[:, None, None], Q, jnp.nan), jnp.where(valid[:, None, None], E, jnp.nan)


@jax.jit
def _readout_probes(x: jax.Array, dx: jax.Array) -> jax.Array:
    """Propagate [population, probe, 16] to sample turns and strains (:eq:`rf-readout-probes`)."""
    m, Q, s, right, _, axes, root, valid = _factors(x)
    i, j = (jnp.asarray(a) for a in zip(*model._SYM))

    def perturb(delta: jax.Array) -> jax.Array:
        dm, dD = _matrix(delta)
        a = Q.swapaxes(1, 2) @ dm
        b = right @ (a - a.swapaxes(1, 2)) @ right.swapaxes(1, 2)
        spin = right.swapaxes(1, 2) @ (b / (s[:, :, None] + s[:, None, :])) @ right
        turn = Q @ spin @ Q.swapaxes(1, 2)
        theta = jnp.stack([turn[:, 2, 1], turn[:, 0, 2], turn[:, 1, 0]], axis=1)
        u = m.swapaxes(1, 2) @ dm
        dC = u + u.swapaxes(1, 2) + dD
        dr = (axes.swapaxes(1, 2) @ dC @ axes) / (root[:, :, None] + root[:, None, :])
        k = axes.swapaxes(1, 2) @ spin @ axes
        change = k / root[:, None, :] - k / root[:, :, None] - dr / (root[:, :, None] * root[:, None, :])
        sample = Q @ axes
        dE = sample @ change @ sample.swapaxes(1, 2)
        return jnp.where(valid[:, None], jnp.column_stack((theta, dE[:, i, j])), jnp.nan)

    return jax.vmap(perturb, in_axes=1, out_axes=1)(dx)


def _probes(plan: dict, fit: dict, whitener: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """Push the same cell signs through all populations' undamped tangent at a converged fit."""
    if not fit["converged"]:
        raise ValueError("the joint fit did not converge")
    with float64():
        x, L = jnp.asarray(fit["x"]), jnp.asarray(whitener)
        sources = _sources(x, plan["inputs"], plan["geom"], plan["h"], float(fit["extra"]))
        H, rhs = _normal(len(x), plan["groups"], sources, plan["data"], L, L @ jnp.asarray(probes))
        d, lam, U = solve._eigen(H)
        dx = (U @ ((U.T @ (rhs / d[:, None])) / lam[:, None])) / d[:, None]
        return np.asarray(_readout_probes(x, dx.reshape(*x.shape, -1).swapaxes(1, 2)))


@jax.jit
def _width_change(q1: jax.Array, e1: jax.Array, p1: jax.Array, q2: jax.Array, e2: jax.Array,
                  p2: jax.Array) -> jax.Array:  # fmt: skip
    """Compare changes and shared rms noise, each a rotation chord and six strains (:eq:`rf-width-readout`)."""
    i, j = (jnp.asarray(a) for a in zip(*model._SYM))
    difference = jnp.linalg.norm(q2 - q1, axis=(1, 2)) / jnp.sqrt(2.0)
    sampled = skew(p2[..., :3]) @ q2[:, None] - skew(p1[..., :3]) @ q1[:, None]
    chord = jnp.sqrt(jnp.mean(jnp.sum(sampled**2, axis=(-2, -1)), axis=1) / 2)
    strain = jnp.sqrt(jnp.mean((p2[..., 3:] - p1[..., 3:])**2, axis=1))
    return jnp.stack([jnp.column_stack((difference, (e2 - e1)[:, i, j])), jnp.column_stack((chord, strain))], axis=1)


_magnifications = jax.jit(jax.vmap(boxes._scales, (0, 0, 0, 0, 0, None, 0, None)))


def _observe(index: dict, predictions: Iterable, *, cut: int, pixels_in_spot: int, index_error: float,
             reach: float, block: int, n_probes: int, seed: int, log: Callable = lambda msg: None) -> tuple:  # fmt: skip
    """Read nominal and doubled windows together. No assignment of pixels to a population.

    index is the output of start.from_index. predictions supplies complete raw expected light
    by row from reading._predictions (or a cached rendering with the same geometry).
    Return the windows, both readings, the deficit and its fixed-weight input. Probes for
    grouped pixels give only the diagonal-cell scale, see :eq:`rf-frozen-loss`.
    """
    scan, geom = index["scan"], index["geom"]
    _check_scan(scan, geom)
    if not np.isfinite(index_error) or index_error < 0 or n_probes < 0 or block <= 0 or reach <= 0:
        raise ValueError("invalid index error, probe count, block size or reach")
    if len(index["density"]) == 0 or not np.all(np.isfinite(index["density"]) & (index["density"] > 0)):
        raise ValueError("positive indexed densities required")
    if not np.all(np.isfinite(index["sig_rot"]) & (index["sig_rot"] >= 0)):
        raise ValueError("invalid indexed rotation spread")
    b = boxes.boxes(index, scan, geom, index_error=index_error, chunk=32)
    if not len(b["wrow"]):
        raise ValueError("no predicted windows in scan")
    # Same centres and row selection, with a factor four in the covariance.
    wcov = np.stack((b["wwcov"], 4 * b["wwcov"]), axis=1)
    system = {
        "wrow": np.repeat(b["wrow"], 2), "wbranch": np.repeat(b["wbranch"], 2),
        "centre": np.repeat(b["wcentre"], 2, axis=0), "wcov": wcov.reshape(-1, 3, 3),
    }
    log(f'{len(index["density"])} populations, {len(b["wrow"])} windows at each width')
    args = geom, system, len(scan["omega"]), reach, block
    censored = cut > 0 or pixels_in_spot > 1
    measured, _, signs = reading._statistics(
        index["open_chunks"](), *args, n_probes=0 if censored else n_probes, seed=seed,
    )
    log("measured statistics read")
    with float64():
        chunks = reading._recording_chunks(predictions, scan, cut, pixels_in_spot, block)
        pilot, var, noise, deficit = reading._statistics(
            chunks, *args, recording=True, n_probes=n_probes if censored else 0, seed=seed,
        )
        pop = b["pop"]
        scales = np.asarray(_magnifications(
            b["g0"], b["omega"], np.linalg.inv(b["wcov"]), index["pos"][pop], index["sig_rot"][pop],
            index_error, b["photons"], geom,
        ))
    if pixels_in_spot > 1:
        log("grouped recording, probes omit correlations between different pixels")
    log("fixed expected-light statistics read")
    return b, measured, pilot, var, deficit, noise if censored else signs, scales


def _isolated(b: dict, outside: np.ndarray, reach: float) -> np.ndarray:
    """Check the whole doubled window against every outside reciprocal vector (:eq:`rf-isolate`)."""
    from scipy.spatial import KDTree

    c, u, w = b["centre"], b["g0"], b["wcov"]
    radius = np.linalg.norm(u - c, axis=1) + 4 * reach * np.sqrt(np.linalg.eigvalsh(w)[:, -1])
    tree = KDTree(outside)
    use = np.ones(len(c), bool)
    for i, point in enumerate(c):
        ids = tree.query_ball_point(point, np.nextafter(radius[i], np.inf))
        if ids:
            d = outside[ids] - u[i]
            offset = np.einsum("ni,ni->n", d, d + 2 * (u[i] - point))
            width = np.sqrt(np.einsum("ni,ij,nj->n", d, w[i], d))
            use[i] = np.all(offset > 4 * reach * width)
    return use


def _restore(plan: dict, b: dict, x: np.ndarray, pilot: np.ndarray, var: np.ndarray, *,
             phases: tuple, tol: float, max_steps: int, log: Callable, callback: Callable | None = None) -> tuple:  # fmt: skip
    """Initialise with a specified sequence of harmonic attenuations. Always fit the measured phase last."""
    if any(not 0 <= f < 1 for f in phases) or any(t <= s for s, t in zip(phases, phases[1:])):
        raise ValueError("initial phases must increase in [0, 1)")
    h = plan["h"]
    initial = []
    for rho in (*phases, 1.0):
        extra = np.inf if rho == 0 else -h**2 * np.log(rho) / (2 * np.pi**2)
        working = var
        if rho != 1:
            axis = boxes.rotation_axis(plan["geom"]["frame"])
            working = _initial_variance(pilot, var, b["wcentre"], b["g0"][b["wbox"]], axis, h * np.sqrt(1 - rho))
        L = solve.whiteners(working, pilot, b["wcentre"], b["wwcov"])
        if "isolated" in b:
            L[~b["isolated"][b["wbox"]]] = 0.
        log(f"fundamental harmonic {rho:g}")
        step = None if callback is None else partial(callback, rho)
        result = _fit(plan, x, L, tol=tol, max_steps=max_steps, extra=extra, log=log, callback=step)
        log(f'{result["reason"]}, {len(result["history"]) - 1} steps')
        if rho == 1:
            return result, initial, L
        initial.append(result)
        if result["reason"] != "unresolved rank":
            x = result["x"]
    raise AssertionError("missing measured phase")


def _refine(index: dict, observations: tuple, *, reach: float, phases: tuple, tol: float, max_steps: int,
            log: Callable = lambda msg: None, callback: Callable | None = None) -> dict:  # fmt: skip
    """Refine a small indexed map. Keep both solutions including unconverged attempts.

    observations must have been made for these same entries, scan and reach by _observe.
    No truth, fixed-strain or fixed-volume input. A width comparison is defined only for two
    converged fits with invertible readouts and paired probes.
    """
    b, measured, pilot, var, lost, noise, scales = observations
    def fit_width(k: int, x: np.ndarray, route: tuple) -> dict:
        width = k + 1
        current = dict(b, wcov=b["wcov"] * width**2, wwcov=b["wwcov"] * width**2)
        stats, t0, v0, signs = (a[k::2] for a in (measured + lost, pilot, var, noise))
        plan = _prepare(current, index["pos"], index["scan"], index["geom"], stats, reach=reach)
        log(f'width {width}, {plan["n_pairs"]} pairs')
        step = None if callback is None else partial(callback, width)
        sol, starts, L = _restore(
            plan, current, x, t0, v0, phases=route, tol=tol,
            max_steps=max_steps, log=log, callback=step,
        )
        sol["initialisations"] = starts
        sol["pairs"] = plan["n_pairs"]
        with float64():
            q, e = map(np.asarray, _readout(jnp.asarray(sol["x"])))
        sol["valid"] = sol["converged"] and bool(np.isfinite(q).all() and np.isfinite(e).all())
        if sol["valid"]:
            sol.update(Q=q, strain=e)
            if signs.shape[-1]:
                sol["probes"] = _probes(plan, sol, L, signs)
        return sol

    fits = [fit_width(k, _start(index["density"]), phases) for k in (0, 1)]
    if fits[0]["valid"] != fits[1]["valid"]:
        missing = 1 if fits[0]["valid"] else 0
        first = fits[missing]
        if first["reason"] in ("step limit", "no resolvable decrease"):
            log(f"restart width {missing + 1} from width {2 - missing} at measured phase")
            retry = fit_width(missing, fits[1 - missing]["x"], ())
            retry["initialisations"] = first["initialisations"]
            for name in ("reason", "history", "x"):
                retry["first_" + name] = first[name]
            fits[missing] = retry
    result = {"fits": fits, "scales": scales}
    if all("probes" in sol for sol in fits):
        with float64():
            arrays = (jnp.asarray(sol[k]) for sol in fits for k in ("Q", "strain", "probes"))
            result["width_change"] = np.asarray(_width_change(*arrays))
    return result
