"""One weighted least-squares solve of the linear model for every population's moments (:eq:`rf-linear`).

The weights are per window (:eq:`rf-box-bias`): W_i = Sigma_i^-1 for its five statistics. Here Sigma_i is the data's
plug-in variance (the recorded cells' Poisson variance in the window) plus a one-count floor, so that a window
without recorded counts keeps a weight; any left inverse keeps the estimate unbiased (:eq:`rf-linear`), the weights
set only its efficiency. :eq:`rf-box-cov`'s expected-light weights are not implemented yet. The normal equations are
solved by conjugate gradients, preconditioned by each population's own 16 x 16 block, to a relative residual
``rtol``: an iteration stopped early would be a filter, so a solve that does not reach it says so.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from anri.maths.utils import float64

from . import boxes, model


def whiteners(var: np.ndarray, stats: np.ndarray, centre: np.ndarray, wcov: np.ndarray) -> np.ndarray:
    """Return one [5, 5] whitener per window, L^T L = (var + floor)^-1, with a Jacobi-scaled rank cut at 1e-12.

    The floor is one count of each feature's scale: c0 (1, t, t, t, 2 t^2), t the window's largest sd over |c|, c0
    the median variance of one count (corrected units).
    """
    counts = stats[:, 0]
    live = counts > 0
    c0 = float(np.median(var[live, 0, 0] / counts[live])) if live.any() else 1.0
    t = np.sqrt(np.linalg.eigvalsh(wcov)[:, -1]) / np.linalg.norm(centre, axis=1)
    floor = c0 * np.stack([np.ones_like(t), t, t, t, 2 * t**2], axis=1)
    sigma = var + np.einsum("ni,ij->nij", floor**2, np.eye(5))
    sd = np.sqrt(np.einsum("nii->ni", sigma))
    lam, u = np.linalg.eigh(sigma / sd[:, :, None] / sd[:, None, :])
    keep = lam >= 1e-12 * lam[:, -1:]
    inv_sqrt = np.where(keep, 1 / np.sqrt(np.where(keep, lam, 1)), 0.0)
    return inv_sqrt[:, :, None] * u.swapaxes(1, 2) / sd[:, None, :]


def _pair_jacobian(i: jax.Array, j: jax.Array, arrays: dict) -> jax.Array:
    """Return d(contribution of pair (i, j))/d(population j's 16 unknowns), [5, 16]."""

    def contribution(x: jax.Array) -> jax.Array:
        u = model.reduce_unknowns(x, arrays["g0"][j])
        return model._pair(u, arrays["centre"][i], arrays["prec"][i], arrays["light"][j], arrays["g0"][j],
                           arrays["weight"][j], arrays["dweight"][j], arrays["f2"][j], arrays["kernel"][j], arrays["turn"][j])  # fmt: skip

    return jax.jacfwd(contribution)(jnp.zeros(model.N_UNKNOWNS, arrays["g0"].dtype))


@partial(jax.jit, static_argnames="n_populations")
def blocks(chunks: tuple, arrays: dict, whitener: jax.Array, n_populations: int) -> jax.Array:
    """Return each population's diagonal block of G^T W G [populations, 16, 16] (its pairs' own terms)."""

    def step(total: jax.Array, chunk: tuple) -> tuple:
        i, j, live = chunk
        jac = jax.vmap(_pair_jacobian, (0, 0, None))(i, j, arrays)
        wj = jnp.einsum("pab,pbc->pac", whitener[i], jac) * live[:, None, None]
        return total.at[arrays["pop"][j]].add(jnp.einsum("pai,paj->pij", wj, wj)), None

    zero = jnp.zeros((n_populations, model.N_UNKNOWNS, model.N_UNKNOWNS), whitener.dtype)
    return jax.lax.scan(step, zero, chunks)[0]


def _block_inverse(b: np.ndarray) -> np.ndarray:
    """Pseudo-inverse of each block, Jacobi-scaled, eigenvalues below 1e-12 of the largest dropped."""
    d = np.sqrt(np.maximum(np.einsum("nii->ni", b), 1e-300))
    lam, u = np.linalg.eigh(b / d[:, :, None] / d[:, None, :])
    keep = lam >= 1e-12 * np.maximum(lam[:, -1:], 1e-300)
    inv = np.einsum("nij,nj,nkj->nik", u, np.where(keep, 1 / np.where(keep, lam, 1), 0.0), u)
    return inv / d[:, :, None] / d[:, None, :]


@jax.jit
def _normal(x: jax.Array, whitener: jax.Array, chunks: tuple, arrays: dict) -> jax.Array:
    """Return G^T W G x."""
    wr = jnp.einsum("nab,nb->na", whitener, model.apply(x, chunks, arrays, whitener.shape[0]))
    return model.transpose(jnp.einsum("nba,nb->na", whitener, wr), jnp.zeros_like(x), chunks, arrays)


def solve(stats: np.ndarray, var: np.ndarray, windows: dict, chunks: tuple, arrays: dict, n_populations: int, *,
          rtol: float = 1e-10, max_iter: int = 5000, check_every: int = 10, log: Callable = print,
          callback: Callable | None = None) -> dict:  # fmt: skip
    """Solve the weighted normal equations G^T W G x = G^T W T by preconditioned conjugate gradients.

    Returns x [populations, 16], chi2, the whitened residual [windows, 5], the iterations, whether ``rtol`` was
    reached, the whiteners and the inverse diagonal blocks. ``callback(iteration, x)`` is called at every check (one
    transfer of x to the host each time).
    """
    n_windows = len(stats)
    with float64():
        L = jnp.asarray(whiteners(var, stats, np.asarray(windows["wcentre"]), np.asarray(windows["wwcov"])))
        data = jnp.asarray(stats)
        x0 = jnp.zeros((n_populations, model.N_UNKNOWNS))

        normal = partial(_normal, whitener=L, chunks=chunks, arrays=arrays)
        rhs = model.transpose(jnp.einsum("nba,nb->na", L, jnp.einsum("nab,nb->na", L, data)), x0, chunks, arrays)
        inv_blocks = jnp.asarray(_block_inverse(np.asarray(blocks(chunks, arrays, L, n_populations))))

        def precondition(r: jax.Array) -> jax.Array:
            return jnp.einsum("nij,nj->ni", inv_blocks, r)

        x, r = x0, rhs
        z = precondition(r)
        p, rz = z, jnp.vdot(r, z)
        rz0 = float(rz)
        converged, it = rz0 == 0, 0
        while not converged and it < max_iter:
            ap = normal(p)
            alpha = rz / jnp.vdot(p, ap)
            x, r = x + alpha * p, r - alpha * ap
            z = precondition(r)
            rz_new = jnp.vdot(r, z)
            p, rz = z + (rz_new / rz) * p, rz_new
            it += 1
            if it % check_every == 0:
                rel = float(jnp.sqrt(rz / rz0))
                converged = rel <= rtol
                if callback is not None:
                    callback(it, np.asarray(x))
                if it % (check_every * 10) == 0 or converged:
                    log(f"CG {it}: relative residual {rel:.3e}")
        residual = jnp.einsum("nab,nb->na", L, data - model.apply(x, chunks, arrays, n_windows))
        chi2 = float(jnp.sum(residual**2))
    return {"x": np.asarray(x), "chi2": chi2, "residual": np.asarray(residual), "iterations": it,
            "converged": bool(converged), "whitener": np.asarray(L), "inv_blocks": np.asarray(inv_blocks),
            "normal": normal}  # fmt: skip


def dense_covariance(normal: Callable, n_populations: int, batch: int = 32) -> np.ndarray:
    """Return (G^T W G)^-1 by applying the normal operator to unit vectors (small problems only)."""
    n = n_populations * model.N_UNKNOWNS
    with float64():
        cols = []
        batched = jax.jit(jax.vmap(normal))
        for a in range(0, n, batch):
            e = jnp.zeros((min(batch, n - a), n)).at[jnp.arange(min(batch, n - a)), a + jnp.arange(min(batch, n - a))].set(1)
            cols.append(np.asarray(batched(e.reshape(-1, n_populations, model.N_UNKNOWNS))).reshape(-1, n))
    a_mat = np.concatenate(cols)
    return np.linalg.pinv(0.5 * (a_mat + a_mat.T), rcond=1e-12, hermitian=True)


def _window_lists(i: np.ndarray, j: np.ndarray) -> list:
    """Group pairs by window into buckets [windows, k] of pair indices, k a power of two, padded with -1."""
    order = np.argsort(i, kind="stable")
    i, j = i[order], j[order]
    starts = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    counts = np.diff(np.r_[starts, len(i)])
    width = np.maximum(1, 1 << np.ceil(np.log2(counts)).astype(int))
    buckets = []
    for k in np.unique(width):
        sel = np.flatnonzero(width == k)
        lists = np.full((len(sel), k), -1, np.int64)
        offsets = np.arange(k)[None, :]
        valid = offsets < counts[sel, None]
        lists[valid] = j[(starts[sel, None] + offsets)[valid]]
        buckets.append((i[starts[sel]], lists))
    return buckets


@partial(jax.jit, donate_argnums=(0, 1))
def _accumulate(a: jax.Array, b: jax.Array, windows: jax.Array, lists: jax.Array, arrays: dict, whitener: jax.Array,
                data: jax.Array) -> tuple:  # fmt: skip
    """Add one chunk of windows' terms to the normal matrix a [16 n, 16 n] and right-hand side b [16 n]."""
    live = lists >= 0
    j = jnp.maximum(lists, 0)
    i = jnp.broadcast_to(windows[:, None], lists.shape)
    jac = jax.vmap(jax.vmap(_pair_jacobian, (0, 0, None)), (0, 0, None))(i, j, arrays)  # [w, k, 5, 16]
    wj = jnp.einsum("wab,wkbc->wkac", whitener[windows], jac) * live[:, :, None, None]
    wt = jnp.einsum("wab,wb->wa", whitener[windows], data[windows])
    index = (16 * arrays["pop"][j])[:, :, None] + jnp.arange(16)  # [w, k, 16]
    block = jnp.einsum("wpai,wqaj->wpiqj", wj, wj)
    rows = jnp.broadcast_to(index[:, :, :, None, None], block.shape)
    cols = jnp.broadcast_to(index[:, None, None, :, :], block.shape)
    a = a.at[rows.ravel(), cols.ravel()].add(block.ravel())
    b = b.at[index.ravel()].add(jnp.einsum("wkai,wa->wki", wj, wt).ravel())
    return a, b


def normal_matrix(i: np.ndarray, j: np.ndarray, arrays: dict, whitener: np.ndarray, stats: np.ndarray,
                  n_populations: int, budget: int = 1 << 25) -> tuple:  # fmt: skip
    """Assemble G^T W G [16 n, 16 n] and G^T W T [16 n] exactly, from every window's pairs, on the device.

    ``budget`` bounds the block entries formed per call (chunk windows x k^2 x 256).
    """
    size = n_populations * model.N_UNKNOWNS
    with float64():
        a, b = jnp.zeros((size, size)), jnp.zeros(size)
        w, data = jnp.asarray(whitener), jnp.asarray(stats)
        for windows, lists in _window_lists(i, j):
            k = lists.shape[1]
            chunk = max(1, budget // (k * k * 256))
            pad = (-len(windows)) % chunk
            windows = np.r_[windows, np.full(pad, windows[0])]
            lists = np.r_[lists, np.full((pad, k), -1)]
            for s in range(0, len(windows), chunk):
                a, b = _accumulate(a, b, jnp.asarray(windows[s:s + chunk]), jnp.asarray(lists[s:s + chunk]), arrays,
                                   w, data)  # fmt: skip
    return a, b


@partial(jax.jit, donate_argnums=(0,))
def _eigen(a: jax.Array) -> tuple:
    """Return the Jacobi scaling d and the eigendecomposition of the scaled, symmetrised normal matrix (a donated)."""
    d = jnp.sqrt(jnp.maximum(jnp.diag(a), 1e-300))
    lam, u = jnp.linalg.eigh((0.5 * (a + a.T)) / d[:, None] / d[None, :])
    return d, lam, u


def direct(a: jax.Array, b: jax.Array, n_populations: int, cut: float = 1e-12) -> dict:
    """Solve G^T W G x = G^T W T exactly by the eigendecomposition of the Jacobi-scaled normal matrix.

    ``a`` is donated (its buffer is reused). Eigenvalues below ``cut`` of the largest are dropped and counted: those
    combinations are not determined. Returns x [n, 16], each population's covariance block [n, 16, 16] (the inverse
    under the weights), the scaled spectrum and the weakest eigenvectors' share in each unknown and population.
    """
    n16 = model.N_UNKNOWNS
    with float64():
        d, lam, u = _eigen(a)
        keep = lam >= cut * lam[-1]
        inv = jnp.where(keep, 1 / jnp.where(keep, lam, 1), 0.0)
        x = (u @ (inv * (u.T @ (b / d)))) / d
        weakest = jnp.argsort(lam)[:16]
        share = (u[:, weakest] ** 2).reshape(n_populations, n16, -1)
        u = u * jnp.sqrt(inv)[None, :] / d[:, None]  # covariance = u u^T
        blocks = _diagonal_blocks(u, n_populations)
    return {"x": np.asarray(x).reshape(n_populations, n16), "blocks": np.asarray(blocks), "eigenvalues": np.asarray(lam),
            "dropped": int(np.sum(~np.asarray(keep))), "weak_share": np.asarray(share),
            "weak_eigenvalues": np.asarray(lam[weakest])}  # fmt: skip


@partial(jax.jit, static_argnums=(1,))
def _diagonal_blocks(root: jax.Array, n_populations: int) -> jax.Array:
    """Return the diagonal 16 x 16 blocks of root root^T, population by population (lax.map, no full product)."""
    r = root.reshape(n_populations, model.N_UNKNOWNS, -1)
    return jax.lax.map(lambda q: q @ q.T, r)


def _probe_values(chunks: Iterable[tuple], seed: int) -> Iterator[tuple]:
    """Yield each chunk with its values replaced by z sqrt(count), z = +-1 independent per cell (:eq:`rf-probe-cells`)."""
    rng = np.random.default_rng(seed)
    for chunk in chunks:
        count = np.asarray(chunk[-1], np.float64)
        z = rng.choice([-1.0, 1.0], len(count))
        yield (*chunk[:-1], z * np.sqrt(np.maximum(count, 0.0))), count


def cell_probes(open_chunks: Callable[[], Iterable[tuple]], geom: dict, system: dict, n_rows: int, reach: float,
                whitener: np.ndarray, x: np.ndarray, chunks: tuple, arrays: dict, normal_solve: Callable,
                n_probes: int, seed: int = 0, log: Callable = lambda msg: None) -> np.ndarray:  # fmt: skip
    """Return each population's 16 x 16 covariance block of the estimate under the cells' variances, by sign probes.

    Each probe reads the cells with values z sqrt(count) (:func:`anri.refine.reading.map_statistics`, same windows),
    weights them as the data are weighted, applies the model's transpose and ``normal_solve`` (the inverse of the
    normal matrix G^T W G): its estimate has covariance A F diag(count) F^T A^T, every pair of windows sharing cells
    included (:eq:`rf-probe-cells`). The mean of n_probes outer products gives each variance to a relative sd of
    sqrt(2 / n_probes) at most. ``open_chunks`` starts a pass over the unscaled cells (slow, fast, omega, row, count).

    Returns
    -------
    np.ndarray
        [n_populations, 16, 16]
    """
    from . import reading

    n = len(x)
    W = jnp.asarray(np.einsum("wai,waj->wij", whitener, whitener))
    acc = np.zeros((n, model.N_UNKNOWNS, model.N_UNKNOWNS))
    for p in range(n_probes):
        with float64():
            t, _ = reading.map_statistics(_probe_values(open_chunks(), seed * 1_000_003 + p), geom, system, n_rows,
                                          reach=reach)  # fmt: skip
            g = model.transpose(jnp.einsum("wij,wj->wi", W, jnp.asarray(t)), jnp.asarray(x), chunks, arrays)
        xp = np.asarray(normal_solve(np.asarray(g).ravel())).reshape(n, model.N_UNKNOWNS)
        acc += xp[:, :, None] * xp[:, None, :]
        log(f"cell probe {p + 1}/{n_probes}")
    return acc / n_probes


def search_turns(x: np.ndarray, b: dict, pos: np.ndarray, scan: dict, geom: dict, stats: np.ndarray,
                 whitener: np.ndarray, chunks: tuple, arrays: dict, error: np.ndarray, *, reach: float = 3.0,
                 fine: int = 21, most: int = 161, log: Callable = lambda msg: None) -> dict:  # fmt: skip
    """Search each population's turn about the rotation axis, the others held (:eq:`rf-turn-search`).

    Parameters
    ----------
    x
        The unknowns [n, 16] at the current means
    b, arrays
        The boxes (:func:`anri.refine.boxes.boxes`, at the current means, no mean error) and the model's arrays made
        from them (:func:`anri.refine.model.setup`)
    pos, scan, geom
        The populations' positions, the scan and the geometry
    stats, whitener, chunks
        The windows' statistics [W, 5], their whiteners [W, 5, 5] (no binning spread) and the model's pair chunks
    error
        Each population's current error in its turn (sd, degrees): the coarse grid spans ``reach`` times it
    fine, most
        Points in the fine grid (over one coarse step either side of the least value), and at most in the coarse one

    Returns
    -------
    dict
        ``delta`` [n] (degrees, the turn of least chi^2), ``error`` [n] (the half-width of chi^2 <= least + 1),
        ``gain`` [n] (the least change of chi^2, <= 0), ``edge`` [n] (least value at the coarse grid's end)
    """
    n = len(x)
    wpop = b["pop"][b["wbox"]]
    v_lo = b["omega_var"][b["wbox"]] + float(geom.get("sig_omega", 0.0)) ** 2
    order = np.argsort(wpop, kind="stable")
    starts = np.searchsorted(wpop[order], np.arange(n))
    floor = np.sqrt(np.array([np.median(v_lo[order][a:z]) if z > a else np.inf
                              for a, z in zip(starts, np.r_[starts[1:], len(order)])]))  # fmt: skip
    half = reach * np.asarray(error, float)
    ratio = np.percentile((2 * half / (0.5 * floor))[np.isfinite(floor)], 99)  # coarse steps of <= sqrt(v_lo) / 2
    points = int(min(most, max(fine, 2 * np.ceil(ratio / 2) + 1)))
    shared = model.shared_windows(chunks, wpop)
    with float64():
        L = jnp.asarray(whitener)
        x0 = jnp.asarray(x)
        residual = jnp.einsum("nab,nb->na", L, jnp.asarray(stats) - model.apply(x0, chunks, arrays, len(stats)))

    def profile(offsets: np.ndarray) -> np.ndarray:
        out = np.zeros(offsets.shape)
        for k in range(offsets.shape[1]):
            t = boxes.turned(b, offsets[:, k], pos, scan, geom)
            with float64():
                a1 = {**arrays, "light": jnp.asarray(t["light"]), "kernel": jnp.asarray(t["kernel"]),
                      "turn": jnp.asarray(t["turn_fix"]), "g0": jnp.asarray(t["g0"]),
                      "weight": jnp.asarray(t["weight"]), "dweight": jnp.asarray(t["dweight"])}  # fmt: skip
                x1 = jnp.asarray(model.turn_unknowns(x, boxes.axis_turn(geom["frame"], offsets[:, k])))
                out[:, k] = np.asarray(model.change(x0, x1, residual, L, chunks, shared, arrays, a1, n))
        return out

    grid = half[:, None] * np.linspace(-1.0, 1.0, points)[None, :]
    coarse = profile(grid)
    zero = coarse[:, points // 2]
    best = np.argmin(coarse, axis=1)
    step = 2 * half / (points - 1)
    centre = grid[np.arange(n), best]
    log(f"turn search: coarse {points} points, step median {np.median(step):.4f} deg (floor sd / 2 median "
        f"{np.median(floor) / 2:.4f}); chi2 change at 0: max abs {np.max(np.abs(zero)):.2e}")
    fine_grid = centre[:, None] + step[:, None] * np.linspace(-1.0, 1.0, fine)[None, :]
    near = profile(fine_grid)
    at = np.argmin(near, axis=1)
    gain = near[np.arange(n), at]
    delta = np.where(gain < 0, fine_grid[np.arange(n), at], 0.0)
    gain = np.minimum(gain, 0.0)
    inside = near <= gain[:, None] + 1
    width = np.where(inside, fine_grid, np.nan)
    err = 0.5 * (np.nanmax(width, axis=1) - np.nanmin(width, axis=1))
    wide = inside[:, 0] | inside[:, -1]  # chi2 + 1 reaches past the fine grid: take the coarse grid's width
    inside_c = coarse <= gain[:, None] + 1
    width_c = np.where(inside_c, grid, np.nan)
    err = np.where(wide, 0.5 * (np.nanmax(width_c, axis=1) - np.nanmin(width_c, axis=1)), err)
    err = np.maximum(err, step / (fine - 1))
    edge = (best == 0) | (best == points - 1)
    return {"delta": delta, "error": err, "gain": gain, "edge": edge}
