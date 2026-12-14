"""Domain preconditioner for the refiner's normal equations (:eq:`rf-domain-symbol`, :eq:`rf-domain-precond`).

Each domain (neighbouring populations of nearly one orientation) is placed on a periodic voxel grid, and its
residual is multiplied by the inverse of the normal operator's symbol at every frequency, in the units of the
population blocks. The preconditioner changes only how fast conjugate gradients converge, never the solution.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from anri.geom.gonio import find_dty_for_beam_xy
from anri.refine import catalogue
from anri.refine import map as refmap

__all__ = ["apply", "domain_symbol", "plan"]


def _mv(matrix: jax.Array, vector: jax.Array) -> jax.Array:
    return (matrix @ vector[..., None])[..., 0]


def domain_symbol(blocks: jax.Array, k: jax.Array, n_grid: int, dx: float, sigma: float, mean_block: jax.Array,
                  length: float, ridge: float = 1e-6) -> jax.Array:  # fmt: skip
    """Return the symbol S(k) of one domain (:eq:`rf-domain-symbol`), at frequencies k [..., 2], as [..., 16, 16].

    ``blocks`` [bins, 16, 16] are the domain's mean population blocks from the branches whose dty axis falls in each
    of ``bins`` equal angle bins over [0, pi). W is pooled over the angle 2 pi / (length |k|) about the direction of k,
    ``length`` the domain's width (:eq:`rf-domain-precond`), at least one bin, all bins at k = 0, where |k| is taken
    as pi / (n_grid dx). ``ridge`` times ``mean_block`` is added. k and -k get the same value.
    """
    bins = blocks.shape[0]
    width_bin = jnp.pi / bins
    kx, ky = k[..., 0], k[..., 1]
    flip = (ky < 0) | ((ky == 0) & (kx < 0))
    kx, ky = jnp.where(flip, -kx, kx), jnp.where(flip, -ky, ky)
    norm = jnp.hypot(kx, ky)
    zero = norm == 0
    kk = jnp.where(zero, jnp.pi / (n_grid * dx), norm)
    theta = jnp.mod(jnp.arctan2(ky, kx), jnp.pi)
    width = jnp.where(zero, jnp.pi, jnp.minimum(jnp.pi, 2 * jnp.pi / (length * kk)))
    m = jnp.clip(jnp.round(width / width_bin), 1, bins).astype(jnp.int32)
    centre = jnp.clip(jnp.floor(theta / width_bin), 0, bins - 1).astype(jnp.int32)
    start = jnp.mod(centre - (m - 1) // 2, bins)
    total = jnp.concatenate([jnp.zeros((1, 16, 16), blocks.dtype), jnp.cumsum(jnp.concatenate([blocks, blocks]), 0)])
    pooled = (total[start + m] - total[start]) / (m * width_bin)[..., None, None]
    ratio = 2 * jnp.sqrt(jnp.pi) * sigma * jnp.exp(-(sigma**2) * kk**2)
    scale = 2 * jnp.pi / (kk * dx**2) * ratio
    return scale[..., None, None] * pooled + ridge * mean_block


def _rotation_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (rad) between stacks of UBIs, with no reduction by the crystal's symmetry.

    It is the angle of the orthogonal polar factor of inv(b) a, that is of (UB)_b (UB)_a^-1.
    """
    u, _, vt = np.linalg.svd(np.linalg.inv(b) @ a)
    q = u @ vt
    return np.arccos(np.clip((np.trace(q, axis1=1, axis2=2) - 1) / 2, -1, 1))


def _domains(pos: np.ndarray, ubi: np.ndarray, dx: float, threshold: float) -> tuple:
    """Label domains, and give each population its grid cell and layer, and the grid size (a power of two)."""
    ij = np.round(pos[:, :2] / dx).astype(np.int64)
    n = len(ij)
    key = {}
    for p, cell in enumerate(map(tuple, ij)):
        key.setdefault(cell, []).append(p)
    rows, cols = [], []
    for (i, j), here in key.items():
        for cell in ((i, j), (i + 1, j), (i, j + 1)):
            for q in key.get(cell, ()):
                for p in here:
                    if p < q or cell != (i, j):
                        rows.append(p)
                        cols.append(q)
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    if len(rows):
        keep = _rotation_angle(ubi[rows], ubi[cols]) < threshold
        rows, cols = rows[keep], cols[keep]
    graph = sparse.csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(n, n))
    count, label = sparse.csgraph.connected_components(graph, directed=False)
    low = np.full((count, 2), np.iinfo(np.int64).max)
    high = np.full((count, 2), np.iinfo(np.int64).min)
    np.minimum.at(low, label, ij)
    np.maximum.at(high, label, ij)
    local = ij - low[label]
    widths = (high - low).max(axis=1) + 1
    extent = int(widths.max())
    n_grid = 1 << int(np.ceil(np.log2(2 * extent)))
    order = np.lexsort((np.arange(n), local[:, 1], local[:, 0], label))
    layer = np.zeros(n, np.int64)
    same = np.r_[False, np.all(np.diff(np.column_stack((label, local))[order], axis=0) == 0, axis=1)]
    run = np.zeros(n, np.int64)
    for t in range(1, n):
        run[t] = run[t - 1] + 1 if same[t] else 0
    layer[order] = run
    return label.astype(np.int32), local.astype(np.int32), layer.astype(np.int32), count, n_grid, widths


@jax.jit
def _branch_angles(pop: jax.Array, refl: jax.Array, branch: jax.Array, entries: dict, hkls: jax.Array,
                   geom: dict) -> jax.Array:  # fmt: skip
    """Angle in [0, pi) of each source's dty axis in the sample's xy plane, at its Bragg omega."""
    om = catalogue._predict(pop, refl, branch, entries, hkls, geom)[0]
    frame, beam = geom["frame"], geom["k_in_lab"]
    unit = jnp.eye(3, dtype=jnp.float64)

    def axis(o: jax.Array) -> jax.Array:
        y0 = find_dty_for_beam_xy(jnp.zeros(3), beam, o, frame)
        return jnp.stack([find_dty_for_beam_xy(unit[0], beam, o, frame) - y0,
                          find_dty_for_beam_xy(unit[1], beam, o, frame) - y0])

    n = jax.lax.map(axis, om, batch_size=4096)
    return jnp.mod(jnp.arctan2(n[:, 1], n[:, 0]), jnp.pi)


@partial(jax.jit, static_argnames=("cells", "chunk"))
def _binned_blocks(cache: dict, metric: jax.Array, cell: jax.Array, cells: int, chunk: int) -> jax.Array:
    """Sum each pair's weighted normal matrix into the (domain, angle bin) cell of its population and source."""
    def add(blocks: jax.Array, pair: jax.Array) -> tuple:
        _, design = refmap._cached_design(cache, pair)
        weighted = metric[cache["window"][pair]] @ design
        return blocks.at[cell[pair]].add(design.swapaxes(1, 2) @ weighted), None

    pairs = jnp.arange(len(cache["window"]), dtype=jnp.int32).reshape(-1, chunk)
    return jax.lax.scan(add, jnp.zeros((cells, 16, 16), metric.dtype), pairs)[0]


def _sqrt(blocks: jax.Array, power: float) -> jax.Array:
    """Symmetric power of positive semidefinite blocks; eigenvalues below 1e-12 of the largest are dropped."""
    eig, u = jnp.linalg.eigh(blocks)
    keep = (eig >= 1e-12 * eig[..., -1:]) & (eig > 0)
    value = jnp.where(keep, jnp.where(keep, eig, 1) ** power, 0)
    return (u * value[..., None, :]) @ jnp.swapaxes(u, -1, -2)


@partial(jax.jit, static_argnames=("n_grid", "count", "layers"))
def _assemble(binned: jax.Array, members: jax.Array, length: jax.Array, normal: jax.Array, label: jax.Array,
              n_grid: int, count: int, layers: int, dx: float, sigma: float) -> dict:  # fmt: skip
    bins = binned.shape[0] // count
    mean = binned.reshape(count, bins, 16, 16) / jnp.maximum(members, 1)[:, None, None, None]
    mean_block = mean.sum(axis=1)
    f = 2 * jnp.pi * jnp.fft.fftfreq(n_grid, dx)
    k = jnp.stack(jnp.meshgrid(f, f, indexing="ij"), axis=-1)

    def one(blocks: jax.Array, bar: jax.Array, width: jax.Array) -> jax.Array:
        return _sqrt(domain_symbol(blocks, k, n_grid, dx, sigma, bar, width), -1.0)

    sinv = jax.lax.map(lambda a: one(*a), (mean, mean_block, length))
    return {"left": _sqrt(normal, -0.5), "root": _sqrt(mean_block, 0.5)[label], "sinv": sinv}


def plan(system: dict, cache: dict, metric: jax.Array, normal: jax.Array, pairs: tuple, entries: dict,
         hkls: jax.Array, geom: dict, *, bins: int = 180, threshold: float = 1.0, log: Callable = lambda msg: None) -> dict:  # fmt: skip
    """Build the domain preconditioner from the pair cache and the population blocks ``normal``.

    ``pairs`` are the cache's (windows, lit entries); ``entries`` the trial populations (``ubi``, ``pos``) used for
    the catalogue, ``geom`` its device geometry (with ``voxel_size``, ``sig_beam`` and ``width_beam``). ``threshold``
    (degrees) joins neighbouring voxels into one domain. Returns the arrays :func:`apply` takes.
    """
    pos, ubi = np.asarray(entries["pos"], float), np.asarray(entries["ubi"], float)
    dx = float(np.asarray(geom["voxel_size"]).ravel()[0])
    sigma = float(np.sqrt(float(geom["sig_beam"]) ** 2 + (float(geom.get("width_beam", 0.0)) ** 2 + dx**2) / 12))
    label, local, layer, count, n_grid, widths = _domains(pos, ubi, dx, np.radians(threshold))
    layers = int(layer.max()) + 1
    src = system["src"][jnp.maximum(pairs[1].ravel(), 0)]
    angle = _branch_angles(jnp.asarray(system["pop"]), jnp.asarray(system["refl"]), jnp.asarray(system["branch"]),
                           entries, hkls, geom)[src]
    bin_id = jnp.clip(jnp.floor(angle / (jnp.pi / bins)), 0, bins - 1).astype(jnp.int32)
    pop = jnp.asarray(system["pop"])[src]
    cell = jnp.asarray(label)[pop] * bins + bin_id
    binned = _binned_blocks(cache, metric, cell, count * bins, pairs[0].shape[1])
    members = jnp.asarray(np.bincount(label, minlength=count), jnp.float64)
    arrays = _assemble(binned, members, jnp.asarray(widths * dx, jnp.float64), normal, jnp.asarray(label), n_grid,
                       count, layers, dx, sigma)
    share = float(jnp.trace(binned.sum(0)) / jnp.trace(normal.sum(0)))
    log(f"Domain preconditioner: {count} domains on a {n_grid} x {n_grid} grid, {layers} layers, {bins} angle bins; "
        f"voxel {dx:.4g}, beam SD {sigma:.4g}; angle bins hold {share:.6f} of the blocks' trace")
    return {**arrays, "label": jnp.asarray(label), "layer": jnp.asarray(layer), "i": jnp.asarray(local[:, 0]),
            "j": jnp.asarray(local[:, 1]), "shape": jnp.zeros((count, layers, n_grid, n_grid, 0))}


@jax.jit
def apply(r: jax.Array, arrays: dict) -> jax.Array:
    """Apply M of :eq:`rf-domain-precond` to a residual r [populations, 16]."""
    count, layers, n_grid, _, _ = arrays["shape"].shape
    label, layer, i, j = arrays["label"], arrays["layer"], arrays["i"], arrays["j"]
    y = _mv(arrays["root"], _mv(arrays["left"], r))
    grid = jnp.zeros((count, layers, n_grid, n_grid, 16), r.dtype).at[label, layer, i, j].set(y)
    f = jnp.fft.fft2(grid, axes=(2, 3), norm="ortho")
    f = jnp.einsum("cijab,clijb->clija", arrays["sinv"], f)
    y = jnp.fft.ifft2(f, axes=(2, 3), norm="ortho").real[label, layer, i, j]
    return _mv(arrays["left"], _mv(arrays["root"], y))
