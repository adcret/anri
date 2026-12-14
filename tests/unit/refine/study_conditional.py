"""Experimental single step from per-population templates (rf-conditional-start).

Use the catalogue and bounded-cut readings from the map refiner, in float64.
This is a start for solve._fit_catalogue(initial_x=...), with no uncertainty
or convergence claim. No truth, population selection or grain labels enter.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from anri.refine import map as refmap
from anri.refine import solve


@jax.jit
def _conditional(prediction, data, floor, scales, covariance=None):
    """Metric and integrated target of the linearised count and ratio residuals."""
    p, m = prediction[:, :1], prediction[:, 1:]
    y, n = data[:, :1], data[:, 1:]
    r = m / jnp.where(p > 0, p, 1)
    observed = n / jnp.where(y > 0, y, 1)
    target = jnp.column_stack((y, y * r + p * (observed - r)))
    b = jnp.broadcast_to(jnp.eye(5), (len(p), 5, 5)).at[:, 1:, 0].set(-r)
    count = 1 / jnp.maximum(jnp.maximum(p, y), floor)
    if covariance is not None:
        # rf-conditional-scatter uses the data centre for scatter and
        # the predicted centre for the derivative of the shape.
        rows = b[:, 1:, :]
        centre = rows.at[:, :, 0].set(-observed)
        c = covariance[:, 0, 0]
        live = (c > 0) & (y[:, 0] > 0)
        scatter = centre @ covariance @ centre.swapaxes(1, 2)
        scatter *= jnp.where(live, 1 / jnp.where(live, c, 1), 0)[:, None, None]
        solve_rows = jnp.linalg.solve(scatter + jnp.diag(scales**2), rows)
        metric = rows.swapaxes(1, 2) @ solve_rows
        metric *= (jnp.minimum(p, y) / jnp.maximum(p, floor) ** 2)[:, :, None]
        return metric.at[:, 0, 0].add(count[:, 0]), target
    shape = jnp.minimum(p, y) / (jnp.maximum(p, floor) * scales) ** 2
    weight = jnp.column_stack((count, shape))
    return b.swapaxes(1, 2) @ (weight[:, :, None] * b), target


@jax.jit
def _initial(cache, density, data):
    """Keep the indexed volume ratios and match the overall count scale."""
    x = jnp.zeros((len(density), 16)).at[:, 0].set(density)
    count = refmap._cached_forward(x, cache)[:, 0]
    scale = jnp.maximum(0, jnp.vdot(count, data[:, 0]) / jnp.vdot(count, count))
    return scale * x, scale


def _step(cache, x, metric, target, strength, volume_strength, chunk, max_iter=2000):
    """One damped map solve, using the existing population blocks and intensive step."""
    normal = refmap._cached_blocks(cache, metric, len(x), chunk)
    inverse, nulls, *_ = solve._preconditioner(normal)
    diag = jnp.diagonal(normal, axis1=1, axis2=2)
    linear = strength * diag[:, solve._LINEAR]
    linear = linear.at[:, 0].set(volume_strength * diag[:, 0])
    intensive = x[:, 1:] / jnp.where(x[:, :1] > 0, x[:, :1], 1)
    damping = intensive[:, :9], strength * diag[:, 1:10], linear
    pre = solve._damped_inverse(normal, damping)
    proposal, info = solve._solve_cached(cache, metric, target, x, pre, None, 0.05, 10, max_iter, damping)
    direction = solve._determined(proposal - x, inverse, normal, nulls)
    trial = solve._intensive_step(x, direction, 1.0, intensive)
    return trial, {**info, "local_nulls": (nulls > 0).sum(), "zero": (trial[:, 0] == 0).sum()}


def _start(system, stats, var, density, scales, *, cache_bytes, pair_bytes, chunk=8192):
    """Return the trial and diagnostics, with the original indexed UBIs as reference.

    Supply the fixed catalogue, recorded readings and their covariance as for
    solve._fit_catalogue with bound_cut. The caller reports the raw and group
    bounds separately. The four positive scales are working loss scales.
    Check convergence of this linear step before using it as initial_x.
    """
    import numpy as np

    from anri.maths.utils import float64

    if np.shape(scales) != (4,) or not np.all(np.isfinite(scales) & (np.asarray(scales) > 0)):
        raise ValueError("supply four positive finite moment scales")
    if not np.all(np.isfinite(density) & (np.asarray(density) > 0)):
        raise ValueError("supply positive indexed densities")
    pairs = refmap._pair_indices(system["nbr"], cache_bytes, chunk, 6, system.get("ptr"))
    if pairs is None:
        raise ValueError("the unit-response pairs must fit in the study cache")
    with float64():
        op = refmap._arrays(system, chunk, pair_bytes)
        anchor = jnp.zeros((len(density), 15))
        cache = refmap._pair_cache(op, anchor, *jax.device_put(pairs))
        data = jnp.asarray(stats, jnp.float64)
        covariance = jnp.asarray(var, jnp.float64)
        x, scale = _initial(cache, jnp.asarray(density, jnp.float64), data)
        if not (0 < float(scale) < np.inf):
            raise ValueError("no finite positive count scale")
        _, _, count_var = solve._whiten(covariance, data, op["centre"], op["wcov"])
        # Recover the common floor where the observed variance is smallest.
        k = jnp.argmin(covariance[:, 0, 0])
        floor = jnp.sqrt(count_var[k] - covariance[k, 0, 0])
        metric, target = _conditional(refmap._cached_forward(x, cache), data, floor, jnp.asarray(scales, jnp.float64))
        trial, info = _step(cache, x, metric, target, 0.01, 1.0, pairs[0].shape[1])
        return trial, {**info, "scale": scale}
