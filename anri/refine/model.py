"""The linear model of the soft boxes' statistics in every population's deformation moments (:eq:`rf-window`).

Unknowns per population, 16: V, Y1 = int F dmu (row-major, 9) and YC = int F^T F dmu (xx, yy, zz, yz, xz, xy),
:eq:`rf-moments`. In reflection h a population enters through u = (V, y, q), y = Y1 g0 and q = g0^T YC g0, with g0
its indexed U B h. A window i (box k in row b) is reached by every population j lighting a spot c_j there in the same
row and branch. Its five statistics (features 1, (g - c_k)/|c_k|, (|g|^2 - |c_k|^2)/|c_k|^2, :eq:`rf-round`) are

    T_i = sum_j f2_j [ chi_ij int f dmu_j + f(c_j) (grad chi_ij . m1_j) ],   m1_j = y_j - V_j g0_j,

with chi = phi_k w_j (the window times the beam's weight of j's voxel in row b) and grad chi = w_j grad phi_k +
phi_k grad w_j, both at c_j. The cells are read from the lab origin, so a photon of j at g is read at g + p_j, p_j =
c_j - g0_j (its parallax and the frames' binning, :eq:`rf-omega-saw`; constant to O(|x|/L) times its offset): int g dmu = y + V p and int |g|^2 dmu = q + 2 p.y +
V |p|^2. G is fixed from the indexer and geometry and never re-made from the fit (:eq:`rf-linear`).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from anri.maths.utils import float64

N_UNKNOWNS = 16
_SYM = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def pairs(windows: dict, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Find every (window i, window j) of one row and branch with c_j within ``reach`` of window i's covariance.

    Window j stands for its population's light in that row and reflection. Fixed once, before the fit.
    """
    rows, branch = np.asarray(windows["wrow"]), np.asarray(windows["wbranch"])
    centre, prec = np.asarray(windows["wcentre"]), np.linalg.inv(np.asarray(windows["wwcov"]))
    sd = np.sqrt(np.linalg.eigvalsh(np.asarray(windows["wwcov"]))[:, -1])
    out_i, out_j = [], []
    group = rows * 2 + branch
    order = np.argsort(group, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1, len(order)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        tree = cKDTree(centre[idx])
        radius = reach * sd[idx]
        for local, near in enumerate(tree.query_ball_point(centre[idx], radius)):
            near = np.asarray(near, int)
            i = idx[local]
            d = centre[idx[near]] - centre[i]
            keep = np.einsum("pi,ij,pj->p", d, prec[i], d) <= reach**2
            out_i.append(np.full(keep.sum(), i))
            out_j.append(idx[near[keep]])
    return np.concatenate(out_i).astype(np.int64), np.concatenate(out_j).astype(np.int64)


def reduce_unknowns(x: jax.Array, g0: jax.Array) -> jax.Array:
    """Return (V, y, q) [5] of one population's 16 unknowns in a reflection of indexed vector g0."""
    y1 = x[1:10].reshape(3, 3)
    yc = jnp.zeros((3, 3), x.dtype)
    for k, (a, b) in enumerate(_SYM):
        yc = yc.at[a, b].set(x[10 + k]).at[b, a].set(x[10 + k])
    return jnp.concatenate([x[:1], y1 @ g0, (g0 @ yc @ g0)[None]])


def _pair(u: jax.Array, ci: jax.Array, pi: jax.Array, cj: jax.Array, g0: jax.Array, w: jax.Array, dw: jax.Array,
          f2: jax.Array, kernel: jax.Array) -> jax.Array:  # fmt: skip
    """Return population j's contribution [5] to window i's statistics, linear in u = (V, y, q).

    cj is where j's light is read (its spot, turned by the frames' binning, :eq:`rf-omega-saw`); kernel [3, 3] is the
    instrument's covariance S_I of the recorded g about it, whose second-order terms (:eq:`rf-kernel`) enter on V.
    """
    v, y, q = u[0], u[1:4], u[4]
    n2 = ci @ ci
    n = jnp.sqrt(n2)
    d = cj - ci
    phi = jnp.exp(-0.5 * d @ pi @ d)
    chi = phi * w
    grad = w * (-phi * (pi @ d)) + phi * dw
    p = cj - g0
    moments = jnp.concatenate([v[None], (y + v * (p - ci)) / n, ((q + 2 * p @ y + v * (p @ p - n2)) / n2)[None]])
    at_c = jnp.concatenate([jnp.ones(1, u.dtype), d / n, ((cj @ cj - n2) / n2)[None]])
    # rf-kernel at x = c_j: Delta_f for f = 1, x - c_i, |x|^2 - |c_i|^2, times w V (the beam's weight is not displaced)
    gphi = -phi * (pi @ d)
    half_trace = 0.5 * jnp.sum((phi * (jnp.outer(pi @ d, pi @ d) - pi)) * kernel)
    kern = jnp.concatenate([half_trace[None], (half_trace * d + kernel @ gphi) / n,
                            ((half_trace * (cj @ cj - n2) + 2 * cj @ kernel @ gphi + phi * jnp.trace(kernel)) / n2)[None]])
    return f2 * (chi * moments + at_c * (grad @ (y - v * g0)) + w * v * kern)


def _contributions(x: jax.Array, i: jax.Array, j: jax.Array, live: jax.Array, arrays: dict) -> jax.Array:
    """Return [pairs, 5] contributions of one fixed-size chunk of pairs."""
    pop = arrays["pop"][j]
    u = jax.vmap(reduce_unknowns)(x[pop], arrays["g0"][j])
    terms = jax.vmap(_pair)(u, arrays["centre"][i], arrays["prec"][i], arrays["light"][j], arrays["g0"][j],
                            arrays["weight"][j], arrays["dweight"][j], arrays["f2"][j], arrays["kernel"][j])  # fmt: skip
    return jnp.where(live[:, None], terms, 0.0)


@partial(jax.jit, static_argnames="n_windows")
def apply(x: jax.Array, chunks: tuple, arrays: dict, n_windows: int) -> jax.Array:
    """Return G x [windows, 5] for unknowns x [populations, 16], summing pair chunks [c, size] with lax.scan."""

    def step(total: jax.Array, chunk: tuple) -> tuple:
        i, j, live = chunk
        return total.at[i].add(_contributions(x, i, j, live, arrays)), None

    return jax.lax.scan(step, jnp.zeros((n_windows, 5), x.dtype), chunks)[0]


def transpose(r: jax.Array, x_like: jax.Array, chunks: tuple, arrays: dict) -> jax.Array:
    """Return G^T r [populations, 16]: the exact transpose of :func:`apply` (G is linear in x)."""
    (out,) = jax.linear_transpose(lambda x: apply(x, chunks, arrays, r.shape[0]), x_like)(r)
    return out


def setup(windows: dict, n_populations: int, f2: np.ndarray, reach: float, size: int = 1 << 18) -> tuple:
    """Return the device arrays and pair chunks of the model: pairs found once, padded to whole chunks of ``size``."""
    i, j = pairs(windows, reach)
    n = len(i)
    total = max(size, -(-n // size) * size)
    pad = total - n
    live = np.r_[np.ones(n, bool), np.zeros(pad, bool)]
    i, j = np.r_[i, np.zeros(pad, np.int64)], np.r_[j, np.zeros(pad, np.int64)]
    shape = (total // size, size)
    with float64():
        chunks = tuple(jnp.asarray(a.reshape(shape)) for a in (i, j, live))
        box = np.asarray(windows["wbox"])
        arrays = {
            "pop": jnp.asarray(np.asarray(windows["pop"])[box]),
            "g0": jnp.asarray(np.asarray(windows["g0"])[box]),
            "centre": jnp.asarray(windows["wcentre"]),
            "light": jnp.asarray(windows["light"]),
            "prec": jnp.asarray(np.linalg.inv(np.asarray(windows["wwcov"]))),
            "weight": jnp.asarray(windows["weight"]),
            "dweight": jnp.asarray(windows["dweight"]),
            "f2": jnp.asarray(np.asarray(f2, float)[np.asarray(windows["hkl"])[box]]),
            "kernel": jnp.asarray(windows["kernel"]),
        }
    return chunks, arrays, n
