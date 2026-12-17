"""Private profile check under the simulated single-Gaussian population model."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import partial
from itertools import groupby
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from scipy.spatial import KDTree

from anri.calib.detector import _deviance
from anri.diffract.scatter import scale_norm_k
from anri.fwd import render
from anri.fwd.peak import hkl_to_k_omega
from anri.geom.beam import beam_offsets
from anri.geom.gonio import nearest_omega, scan_to_lab
from anri.index import occupancy
from anri.io import imaged11
from anri.maths.rotation import rmat_from_axis_angle
from anri.maths.utils import float64, inv3

from . import _iterate, model, reading


def _neighbours(frame: np.ndarray, pixel: np.ndarray, counts: np.ndarray, shape: tuple, group: int) -> tuple:
    """Find recorded cells, their censored perimeter, and which recorded counts require conditioning."""
    if group not in (1, 2, 3):
        raise ValueError("use group sizes 1, 2 or 3")
    ns, nf = shape
    frame = np.asarray(frame, np.int64)
    pixel = np.asarray(pixel, np.int64)
    n = len(frame)
    if not n:
        return frame, pixel, counts, np.zeros(0, bool)
    neighbours = imaged11.neighbourhoods(frame, pixel, np.arange(1, n + 1), shape, reach=1) - 1
    neighbours[:, 1, 1] = -1
    i, j, k = np.nonzero(neighbours >= 0)
    q = neighbours[i, j, k]
    # Directed edge i -> q. After deleting i, q needs zero, one or two more connected cells.
    degree = np.bincount(i, minlength=n)
    ok = degree[q] >= group
    if group == 3:
        # When q has only one other neighbour r, r must touch a cell outside {i, q}.
        sums = np.zeros(n, np.int64)
        np.add.at(sums, i, q)
        r = np.where(degree[q] == 2, sums[q] - i, 0)
        near = (np.abs(pixel[i] // nf - pixel[r] // nf) <= 1) & (np.abs(pixel[i] % nf - pixel[r] % nf) <= 1)
        ok |= (degree[q] == 2) & (degree[r] > 1 + near.astype(int))
    conditional = np.ones(n, bool)
    conditional[i[ok]] = False

    neighbours[:, 1, 1] = 0
    i, j, k = np.nonzero(neighbours < 0)
    slow, fast = pixel[i] // nf + j - 1, pixel[i] % nf + k - 1
    inside = (slow >= 0) & (slow < ns) & (fast >= 0) & (fast < nf)
    key = ((frame[i] * ns + slow) * nf + fast)[inside]
    f, p = np.divmod(np.unique(key), ns * nf)
    return (np.r_[frame, f], np.r_[pixel, p], np.pad(counts, (0, len(f))),
            np.pad(conditional, (0, len(f))))


def _gate(mu: jax.Array, cut: int) -> tuple:
    """Log probability at or below the cut and probability above it."""
    below, _ = occupancy.censored_below(mu, cut)
    failure = jnp.minimum(0., below - mu)
    return failure, -jnp.expm1(failure)


@jax.jit
def _group_transform(mu: jax.Array, cut: int, ratio: jax.Array) -> jax.Array:
    """Log generating function for the gated sum over the last axis (:eq:`rf-profile-group-count`)."""
    failure, success = _gate(mu, cut)
    prefix = jnp.concatenate((jnp.zeros_like(mu[..., :1]), jnp.cumsum(jnp.log(success[..., :-1]), axis=-1)), axis=-1)
    missed = jax.scipy.special.logsumexp(failure + prefix, axis=-1)
    _, tilted = _gate(ratio * mu, cut)
    seen = jnp.sum((ratio - 1) * mu + jnp.log(tilted), axis=-1)
    total = jnp.logaddexp(missed, seen)
    return jnp.where((ratio == 1) | jnp.any(mu == 0, axis=-1), 0., jnp.minimum(total, 0.))


@jax.jit
def _visibility(light: jax.Array, volume: jax.Array, hits: jax.Array, cut: int) -> tuple:
    """Return expected visible sets from each fixed candidate alone and a lower-tail log probability bound.

    light has shape [candidate, disjoint connected set, member], per unit volume. Fill unused
    sets with zero. hits counts complete recorded sets per candidate on an independent repeat.
    """
    mu = light * volume[:, None, None]
    _, survival = _gate(mu, cut)
    expected = jnp.sum(jnp.prod(survival, axis=-1), axis=-1)
    return expected, _visibility_bound(expected, hits)


@jax.jit
def _visibility_bound(expected: jax.Array, hits: jax.Array) -> jax.Array:
    """Apply the lower-tail bound after summing disjoint sets or independent repeats."""
    positive = jnp.maximum(hits, 1)
    ratio = jnp.maximum(expected, positive) / positive
    value = hits - expected + hits * jnp.log(ratio)
    return jnp.where(hits < expected, jnp.minimum(0., value), 0.)


@jax.jit
def _terms(mu: jax.Array, counts: jax.Array, conditional: jax.Array, cut: int) -> tuple:
    """Return negative log likelihood up to a constant, log-light score and curvature per cell."""
    d = jnp.asarray(cut + 1, mu.dtype)
    below, _ = occupancy.censored_below(mu, cut)
    # Avoid a long positive series at high counts that need no conditioning.
    above, upper = occupancy.saturated_above(jnp.where(conditional, mu, d), d)
    tiny = jnp.finfo(mu.dtype).tiny
    log_mu = jnp.log(jnp.maximum(mu, tiny))
    b = mu * jnp.exp(cut * log_mu - gammaln(d) - below)
    a = mu * upper
    recorded = counts > 0
    mean = jnp.where(conditional, a, mu)
    score = jnp.where(recorded, counts - mean, -b)
    weight = jnp.where(conditional, mu + (a - mu) * (d - a), jnp.where(recorded, mu, b * (d - mu + b)))
    small = mu < jnp.finfo(mu.dtype).eps
    z = mu / (d + 1)
    # Divide by the first included Poisson probability before taking logs in the far tail.
    value = counts * (jnp.log(jnp.maximum(counts, 1)) - 1)
    tail = value - (counts - d) * log_mu - gammaln(d + 1) + z
    far = jnp.where(conditional, tail, value - counts * log_mu + mu)
    regular = _deviance(jnp.maximum(mu, tiny), counts) + jnp.where(conditional, above, 0)
    cost = jnp.where(recorded, jnp.where(small, far, regular), jnp.maximum(0, mu - below))
    cost = jnp.where((mu < 0) | (recorded & (mu < tiny)), jnp.inf, cost)
    score = jnp.where(small & conditional, counts - d - z, score)
    weight = jnp.where(small & conditional, z, weight)
    return cost, score, weight


@partial(jax.jit, static_argnames=("n",))
def _normal(jac: jax.Array, pop: jax.Array, matches: jax.Array, mu: jax.Array, score: jax.Array,
            weight: jax.Array, n: int, cells: int, active: jax.Array | None = None) -> tuple:  # fmt: skip
    """Accumulate the log-light system of :eq:`rf-profile-rank`, adding coincident columns before squaring."""
    width = jac.shape[1]
    tile = matches.shape[1]
    size = n * width
    compact = active is not None and active.shape[1] > 0
    count = active.shape[1] if active is not None and compact else n
    pad = matches.shape[0] * tile - len(mu)
    data = [jnp.pad(v, (0, pad)).reshape(-1, tile) for v in (mu, score, weight)]
    origin = jnp.zeros((size, size), jac.dtype), jnp.zeros(size, jac.dtype)

    def step(i: jax.Array, state: tuple) -> tuple:
        h, b = state
        ids = matches[i]
        value, s, w = (v[i] for v in data)
        index = jnp.maximum(ids, 0)
        cols = pop[index]
        if active is not None and compact:
            local = jnp.zeros(n, active.dtype).at[active[i]].set(jnp.arange(count, dtype=active.dtype))
            cols = local[cols]
        cols = jnp.where(ids >= 0, cols, count)
        g = jnp.zeros((tile, count, width), jac.dtype)
        g = g.at[jnp.arange(tile)[:, None], cols].add(jac[index], mode="drop")
        g = g.reshape(tile, count * width) / jnp.where(value > 0, value, 1)[:, None]
        dh, db = g.T @ (w[:, None] * g), g.T @ s
        if active is None or not compact:
            return h + dh, b + db
        # The local-to-global map is injective within each product, even through the padding.
        take = active[i]
        h = h.reshape(n, width, n, width)
        update = dh.reshape(count, width, count, width).swapaxes(1, 2)
        h = h.at[take[:, None], :, take[None, :], :].add(update, unique_indices=True)
        b = b.reshape(n, width).at[take].add(db.reshape(count, width), unique_indices=True)
        return h.reshape(size, size), b.reshape(size)

    return jax.lax.fori_loop(0, (cells + tile - 1) // tile, step, origin)


@jax.jit
def _principal(pure: jax.Array, shared: jax.Array, rhs: jax.Array) -> tuple:
    """One block of :eq:`rf-profile-precondition`. Scale even the pure matrix by the full joint diagonal."""
    d, lam, axes = _iterate.solve._eigen(pure + shared)
    lowest, u = jnp.linalg.eigh((0.5 * (pure + pure.T)) / d[:, None] / d[None, :])
    z = rhs / d
    direct = jnp.sum((axes.T @ z)**2 / lam)
    upper = jnp.sum((u.T @ z)**2 / lowest)
    return (d, lam, axes), jnp.stack([lowest[0], lam[0], lam[-1], direct, upper])


def _recorded(index: dict, cut: int, group: int) -> list:
    """Collect raw counts for a small validation map. Keep indices in increasing omega order."""
    scan = index["scan"]
    shape = scan["det_shape"]
    om = np.sort(np.asarray(scan["omega"], dtype=float), axis=1)
    if np.any(np.diff(om, axis=1) <= 0):
        raise ValueError("the profile comparison requires distinct frame omegas per row")
    if group not in (1, 2, 3) or cut < 0 or int(cut) != cut:
        raise ValueError("expected an integer cut and grouping of one to three pixels")
    parts = [[] for _ in om]
    for i, fields in reading._row_chunks(index["open_chunks"](), len(om)):
        slow, fast, omega, _, counts = fields
        f = np.searchsorted(om[i], omega)
        if np.any(f == len(om[i])) or np.any(om[i, f] != omega):
            raise ValueError("cell not on an indexed frame")
        if np.any((counts <= cut) | (counts != np.floor(counts))) or not np.isfinite(counts).all():
            raise ValueError("expected raw integer counts above the cut")
        if np.any((slow != np.floor(slow)) | (fast != np.floor(fast))):
            raise ValueError("expected raw detector indices")
        px = np.ravel_multi_index((slow.astype(int), fast.astype(int)), shape)
        parts[i].append((f, px, counts))
    observed = []
    for row in parts:
        if row:
            f, px, counts = (np.concatenate(a) for a in zip(*row))
            if len(np.unique(f * np.prod(shape) + px)) != len(f):
                raise ValueError("duplicate detector cells in a frame")
            if group > 1 and not np.all(imaged11.segment(f, px, counts, shape, cut, group)):
                raise ValueError("recorded group smaller than stated minimum")
            observed.append(_neighbours(f, px, counts, shape, group))
        else:
            observed.append(None)
    return observed


@partial(jax.jit, static_argnames=("shape",))
def _locations(ubi: jax.Array, pos: jax.Array, hkls: jax.Array, geom: dict, row: dict, margin: jax.Array,
               shape: tuple) -> tuple:  # fmt: skip
    """Use the renderer's selection rule at indexed crossings, including the actual dty."""
    def one(u: jax.Array, p: jax.Array, h: jax.Array, sign: jax.Array) -> jax.Array:
        return render._centroid(u, p, h, sign, geom["wavelength"], 0., 0., row["dty_mid"], geom)[0]

    both = jax.vmap(one, in_axes=(None, None, None, 0))
    all_h = jax.vmap(both, in_axes=(None, None, 0, None))
    points = jax.vmap(all_h, in_axes=(0, 0, None, None))(ubi, pos, hkls, jnp.array([1., -1.], ubi.dtype))
    return points, render.select_peaks(ubi, pos, hkls, geom, row, margin, shape)


def _panel(values: tuple | None, panel: tuple, area: int) -> tuple:
    """Add fixed probes in sorted frame order for group size one. Count their union with the perimeter once."""
    if values is None:
        frame = pixel = np.empty(0, np.int64)
        counts, flags = np.empty(0), np.empty(0, bool)
    else:
        frame, pixel, counts, flags = values
    fixed = np.unique(np.asarray(panel[0], np.int64) * area + panel[1])
    keys = frame * area + pixel
    missing = np.setdiff1d(fixed, keys, assume_unique=True)
    f, p = np.divmod(missing, area)
    return (np.r_[frame, f], np.r_[pixel, p], np.pad(counts, (0, len(f))),
            np.pad(flags & ~np.isin(keys, fixed), (0, len(f))))


def _region(points: np.ndarray, target: np.ndarray, outside: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Select whole terms after finding all recorded components on the full frame."""
    def inside(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
        if not len(centres):
            return np.zeros(len(x), bool)
        _, closest = KDTree(centres / width).query(x / width, p=np.inf)
        return np.all(np.abs(x - centres[closest]) <= width, axis=1)

    keep = inside(points, target)
    if np.any(keep):
        keep[keep] = ~inside(points[keep], outside)
    return keep


def _points(centres: np.ndarray, selected: np.ndarray, row: dict) -> np.ndarray:
    points = centres[selected][:, [2, 0, 1]]
    points[:, 0] = nearest_omega(points[:, 0], row["omega_mid"])
    return points


@jax.jit
def _pole_beam(pos: jax.Array, edges: jax.Array, dty: jax.Array, geom: dict, tail: float) -> jax.Array:
    """Conservative beam search over each tile's complete frame ranges (:eq:`rf-profile-pole-beam`)."""
    frame = geom["frame"]
    v = pos @ frame["R_A"].T + frame["t_A"]
    rho = jnp.linalg.norm(v[:, :2], axis=1)
    width = geom["width_beam"] / 2 + geom["voxel_size"] + geom["sig_beam"] * jnp.sqrt(-2 * jnp.log(tail))

    def test(low: jax.Array, high: jax.Array) -> jax.Array:
        def one(p: jax.Array) -> jax.Array:
            point = scan_to_lab(p, frame, (low + high) / 2, dty)
            return beam_offsets(point, geom["k_in_lab"])[0]

        return jnp.abs(jax.vmap(one)(pos)) <= width + rho * jnp.radians((high - low) / 2)

    return jax.vmap(test)(edges[:, 0], edges[:, 1])


def _merge_tiles(slot: np.ndarray, source: np.ndarray, shape: tuple, extra: np.ndarray) -> tuple:
    """Union keys in tile order, so all contributors to an address share a block."""
    size = int(np.prod(shape))
    old = slot * size + np.ravel_multi_index(tuple(source.T), shape)
    slot, flat = np.divmod(np.unique(np.concatenate([old, extra])), size)
    return slot, np.column_stack(np.unravel_index(flat, shape))


def _window_hits(centres: np.ndarray, origins: np.ndarray, tile: tuple, half_width: tuple) -> tuple:
    """Return pairs of occupied tile and native frame window in :eq:`rf-profile-tile-cover`."""
    half = np.asarray(tile, np.int64) // 2
    radius = half + np.asarray((0, *half_width), np.int64)
    if np.any(2 * half + 1 != tile) or np.any(half < 0) or min(half_width) < 0:
        raise ValueError("use odd positive tiles and nonnegative detector half widths")
    if not len(centres) or not len(origins):
        return np.empty(0, np.intp), np.empty(0, np.intp)
    scale = math.lcm(*(int(r) for r in radius if r))
    bound = max(float(np.max(centres)), -float(np.min(centres)), float(np.max(origins)) + max(tile))
    if (scale + 1) * max(1., bound) >= 2**51:
        raise ValueError("tile coordinates exceed the exact integer range")
    weights = np.array([scale // r if r else scale + 1 for r in radius], np.int64)
    tiles = KDTree((origins + half) * weights)
    frames = KDTree(centres * weights)
    hits = tiles.sparse_distance_matrix(frames, scale + .5, p=np.inf, output_type="ndarray")
    return hits["i"], hits["j"]


def _include_tiles(slot: np.ndarray, source: np.ndarray, shape: tuple, origins: np.ndarray,
                   additions: np.ndarray) -> tuple:  # fmt: skip
    """Add (population, hkl row, branch, frame, slow, fast) pairs for the occupied tiles only."""
    if not len(additions):
        return slot, source
    # np.unique gives lexicographic origin order in _tiles. A row can visit several disjoint plans.
    extent = tuple(np.maximum(origins.max(0), additions[:, 3:].max(0)) + 1)
    occupied = np.ravel_multi_index(tuple(origins.T), extent)
    query = np.ravel_multi_index(tuple(additions[:, 3:].T), extent)
    pos = np.searchsorted(occupied, query)
    hit = np.r_[occupied, -1][pos] == query
    extra = pos[hit] * int(np.prod(shape)) + np.ravel_multi_index(tuple(additions[hit, :3].T), shape)
    return _merge_tiles(slot, source, shape, extra)


def _pole_union(slot: np.ndarray, source: np.ndarray, shape: tuple, tree: KDTree, g: np.ndarray,
                eta: np.ndarray, degrees: float, beam: tuple | None = None) -> tuple:  # fmt: skip
    """Include both signs near a tangency using the inverse reading in :eq:`rf-profile-pole`."""
    angle = np.radians(degrees)
    which = np.flatnonzero(np.abs(np.sin(np.radians(eta))) <= np.sin(angle))
    if not len(which):
        return slot, source
    radius = 2 * np.sin(angle / 2) * np.linalg.norm(g[which], axis=1)
    pairs = tree.query_ball_point(g[which], radius)
    counts = np.asarray([len(a) for a in pairs], dtype=np.intp)
    if not counts.any():
        return slot, source
    idx = np.concatenate(pairs).astype(np.intp)
    size = int(np.prod(shape))
    # Each entry in the tree represents a (population, reflection) pair. Include both Ewald branches.
    tiles = np.repeat(which, counts)
    if beam is not None:
        visible, row = beam
        keep = visible[row[tiles], idx // shape[1]]
        tiles, idx = tiles[keep], idx[keep]
    extra = tiles * size + 2 * idx
    return _merge_tiles(slot, source, shape, np.concatenate([extra, extra + 1]))


def _tile_readings(mid: np.ndarray, geom: dict) -> tuple:
    """Search coordinates for a finite set of sensor tiles. Round the array length up to a power of two."""
    from anri.index.data import pixel_angles

    from .moments import cell_readings

    n = len(mid)
    om, s, f = jnp.asarray(np.pad(mid, ((0, _bucket(n) - n), (0, 0)), mode="edge")).T
    g, _ = cell_readings(s, f, om, jnp.ones_like(om), geom)
    ang = pixel_angles(s, f, om, geom)
    return np.asarray(g)[:n], np.asarray(ang)[:n, 1]


def _tiles(cells: tuple, centres: np.ndarray, selected: np.ndarray, row: dict, shape: tuple,
           tile: tuple, margin: np.ndarray, pole: tuple | None = None,
           additions: np.ndarray | None = None) -> tuple:  # fmt: skip
    """Match disjoint sensor tiles with *all* candidate reflections inside the specified envelope."""
    frame, pixel, counts, _ = cells[:4]
    coords = np.column_stack((frame, *np.divmod(pixel, shape[1])))
    sizes = np.asarray(tile)
    origins, owner = np.unique((coords // sizes) * sizes, axis=0, return_inverse=True)
    loc = np.ravel_multi_index((coords % sizes).T, tile)
    members = np.full((len(origins), int(np.prod(sizes))), -1, np.int32)
    members[owner, loc] = np.arange(len(counts))
    omega = np.asarray(row["omega_sorted"])
    ends = np.minimum(origins[:, 0] + sizes[0] - 1, len(omega) - 1)
    first, last = omega[origins[:, 0]], omega[ends]
    mid = origins + (sizes - 1) / 2
    mid[:, 0] = (first + last) / 2
    radius = margin[[2, 0, 1]] + (sizes - 1) / 2
    span = last - first
    if additions is not None:
        # After regrouping, a tile in the old subset with the largest span can be absent.
        start = np.arange(0, len(omega), tile[0])
        span = omega[np.minimum(start + tile[0] - 1, len(omega) - 1)] - omega[start]
    radius[0] = margin[2] + np.max(span) / 2
    sources = np.column_stack(np.nonzero(selected))
    points = _points(centres, selected, row)
    if not len(points) and additions is None:
        raise ValueError("no predicted reflections for recorded cells")
    neighbours = KDTree(points / radius).query_ball_point(mid / radius, 1.0, p=np.inf, return_sorted=True)
    n = np.asarray([len(a) for a in neighbours], dtype=np.intp)
    slot = np.repeat(np.arange(len(origins)), n)
    source = sources[np.concatenate(neighbours).astype(np.intp)]
    if pole is not None:
        tree, angle, geom, pos, tail = pole
        g, eta = _tile_readings(mid, geom)
        beam = None
        if tail:
            start = np.arange(0, len(omega), tile[0])
            lo = np.minimum.reduceat(np.asarray(row["omega_lo"]), start)
            hi = np.maximum.reduceat(np.asarray(row["omega_hi"]), start)
            bounds = np.column_stack((lo, hi))
            visible = _pole_beam(pos, bounds, row["dty_mid"], geom, tail)
            beam = np.asarray(visible), origins[:, 0] // tile[0]
        slot, source = _pole_union(slot, source, selected.shape, tree, g, eta, angle, beam)
    if additions is not None:
        slot, source = _include_tiles(slot, source, selected.shape, origins, additions)
    if pole is not None or additions is not None:
        n = np.bincount(slot, minlength=len(origins))
    unsupported = (n[owner] == 0) & (counts > 0)
    if np.any(unsupported):
        raise ValueError(f"{unsupported.sum()} recorded cells without a candidate reflection")
    return np.column_stack((source, origins[slot])).astype(np.int32), members[slot]


def _pack(triples: np.ndarray, member: np.ndarray, batch: int) -> tuple:
    """Group up to 16 tile origins per crossing, so the batched renderer computes its geometry once."""
    per_source = min(16, batch)
    width = max(1, batch // per_source)
    if not len(triples):
        return tuple(v.reshape(0, width, per_source, v.shape[-1]) for v in (triples, member))
    shape = tuple(triples[:, :3].max(axis=0) + 1)
    ids = np.ravel_multi_index(tuple(triples[:, :3].T), shape)
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids[order]))]
    counts = np.diff(np.r_[starts, len(ids)])
    runs = (counts + per_source - 1) // per_source
    source = np.repeat(np.arange(len(runs)), runs)
    offset = np.arange(len(source)) - np.repeat(np.cumsum(runs) - runs, runs)
    at = offset[:, None] * per_source + np.arange(per_source)
    live = at < counts[source, None]
    idx = order[starts[source, None] + np.where(live, at, 0)]
    pad = -len(idx) % width
    block = np.pad(triples[idx], ((0, pad), (0, 0), (0, 0)), mode="edge")
    valid = member >= 0
    pair = np.full_like(member, -1)
    pair[valid] = np.arange(valid.sum())
    dest = np.where(live[:, :, None], pair[idx], -1)
    dest = np.pad(dest, ((0, pad), (0, 0), (0, 0)), constant_values=-1)
    return (block.reshape(-1, width, per_source, 6), dest.reshape(-1, width, per_source, member.shape[1]))


def _bucket(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def _blocks(triples: np.ndarray, member: np.ndarray, budget: int) -> Iterator[slice]:
    """Partition sorted tile origins, keeping every contributor to a detector cell in the same block."""
    ends = np.r_[1 + np.flatnonzero(np.any(np.diff(triples[:, 3:], axis=0), axis=1)), len(triples)]
    pairs = np.cumsum(np.count_nonzero(member >= 0, axis=1))[ends - 1]
    first = start = 0
    while first < len(ends):
        offset = pairs[first - 1] if first else 0
        stop = int(np.searchsorted(pairs, offset + budget, side="right"))
        if stop == first:
            raise ValueError("one tile exceeds the block budget")
        yield slice(start, ends[stop - 1])
        first, start = stop, ends[stop - 1]


def _active(pop: np.ndarray, receiver: np.ndarray, n: int, batches: int, width: int) -> np.ndarray:
    """Distinct population numbers per dense product, including all sources, or zero columns for the identity."""
    used = np.zeros((batches, n), bool)
    used[receiver // width, pop] = True
    k = (int(used.sum(axis=1).max()) + 31) // 32 * 32
    if k >= n:
        return np.empty((batches, 0), np.int32)
    return np.sort(np.argsort(~used, axis=1, kind="stable")[:, :k], axis=1).astype(np.int32)


def _block(triples: np.ndarray, member: np.ndarray, values: tuple, frames: np.ndarray,
           batch: int, n: int, *, cells: int | None = None) -> dict:  # fmt: skip
    """Compact receivers unless already numbered, retaining global population and frame numbers."""
    inputs = _pack(triples, member, batch)
    live = member >= 0
    if cells is None:
        used, receiver = np.unique(member[live], return_inverse=True)
    else:
        used, receiver = np.arange(cells), member[live]
    pop = triples[np.nonzero(live)[0], 0]
    lengths = np.bincount(receiver, minlength=len(used))
    order = np.argsort(receiver, kind="stable")
    # Chunk the dense product as well. Never allocate a full detector-by-parameter Jacobian.
    # Powers of two divide the padded row count. A large renderer batch also allows
    # larger products (128 instead of 32 MiB per local Jacobian, with at least one row).
    size = _bucket(len(used))
    scale = 4 if batch >= 32768 else 1
    limit = max(1, (scale << 22) // (16 * n))
    width = min(1024 * scale, size, 1 << (limit.bit_length() - 1))
    max_sources = int(np.max(lengths))
    matches = np.full((size, _bucket(max(1, max_sources))), -1, np.int32)
    offset = np.arange(len(receiver)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    matches[receiver[order], offset] = order
    pad = _bucket(max(1, len(receiver))) - len(receiver)
    part = {
        "inputs": inputs, "receivers": np.pad(receiver.astype(np.int32), (0, pad)),
        "pop": np.pad(pop, (0, pad)), "matches": matches.reshape(-1, width, matches.shape[1]),
        "active": _active(pop, receiver, n, size // width, width),
        "counts": np.pad(np.asarray(values[2][used], float), (0, size - len(used))),
        "conditional": np.pad(values[3][used], (0, size - len(used))),
        "frame": np.pad(frames[used], (0, size - len(used))),
        "pairs": len(receiver), "cells": len(used), "max_sources": max_sources,
    }
    if len(values) == 5:
        part["keys"] = np.pad(values[4][used], (0, size - len(used)), constant_values=-1)
    return part


def _anchor_block(part: dict, selected: np.ndarray, n: int) -> dict:
    """Retain the source-cell pairs inside a specified footprint and every original receiver."""
    if selected.shape != (part["pairs"],) or selected.dtype != np.bool_:
        raise ValueError("use one fixed binary membership per original pair")
    indices, dest, batches = part["inputs"]
    values = (None, None, part["counts"], part["conditional"])
    if "keys" in part:
        values += (part["keys"],)
    batch = indices.shape[1] * indices.shape[2]
    # The original destination numbers are the pair IDs. Their order
    # changes on repacking. Their receiver IDs must not.
    ids = dest[:batches]
    keep = (ids >= 0) & np.append(selected, False)[ids]
    tile = keep.any(axis=-1)
    receivers = part["receivers"][ids[tile]]
    member = np.where(keep[tile], receivers, -1)
    block = _block(indices[:batches][tile], member, values, part["frame"], batch, n, cells=part["cells"])
    block.update(row=part["row"], batches=len(block["inputs"][0]))
    return block


def _save_block(part: dict, file: Path) -> dict:
    """Write immutable integer joins and observations once, before padding a common batch dimension."""
    a, d = part["inputs"]
    keys = ("receivers", "counts", "conditional", "frame", "pop", "matches", "active")
    if "keys" in part:
        keys += ("keys",)
    with file.open("xb") as f:
        np.savez(f, indices=a, destination=d, **{k: part[k] for k in keys})
    return {"file": file, **{k: part[k] for k in ("pairs", "cells", "max_sources", "row", "batches")}}


def _parts(plan: dict) -> Iterator[dict]:
    """Visit one whole block at a time, whether its joins are in memory or on local scratch."""
    for part in plan["blocks"]:
        if "file" not in part:
            yield part
            continue
        with np.load(part["file"], allow_pickle=False) as f:
            a = dict(f)
        a.update(part)
        a["inputs"] = _padded(a.pop("indices"), a.pop("destination"), plan["capacity"])
        yield a


def _padded(indices: np.ndarray, dest: np.ndarray, capacity: int) -> tuple:
    pad = ((0, capacity - len(dest)), (0, 0), (0, 0), (0, 0))
    return np.pad(indices, pad), np.pad(dest, pad, constant_values=-1), np.int32(len(dest))


def _scan_row(scan: dict, i: int) -> dict:
    """Use the same frame edges, translation and exposure for every detector subset."""
    return render.make_row(
        scan["omega"][i], scan["dty"][i], transmission=scan["flux"][i] if "flux" in scan else None,
        omega_range=scan["omega_range"][i] if "omega_range" in scan else None,
    )


def _plan(index: dict, *, cut: int, group: int, support: tuple, tile: tuple, batch: int,
          budget: int = 1 << 20, panels: dict | None = None, outside: dict | None = None,
          scratch: Path | None = None, render_shape: tuple = (0, 0, 0),
          selected: tuple | None = None, log: Callable = lambda msg: None,
          pole_degrees: float = 0., pole_tail: float = 0., additions: Callable | None = None) -> dict:  # fmt: skip
    """Plan finite supports. Optionally add fixed probes or isolate targets using other indexed crossings.

    Each panel is a pair of sorted frame indices and flattened detector pixels, keyed by scan row.
    The block budget counts contributing source-cell pairs. For a large map use an empty
    scratch directory for the lifetime of the plan. render_shape optionally reserves
    populations, pairs and tile batches for reuse of the same compiled kernel on other maps.
    For disjoint disk components, selected can supply the preselected rows from _recorded
    and the original number of measured cells. Eligibility must precede the selection.
    A fifth field gives the shared address of each cell when restoring intersections.
    With a measured anchor, additions(i) can give the extra source and tile pairs
    of :eq:`rf-profile-tile-cover` for row i after restoring the visits of every group.
    """
    geom, scan = index["geom"], index["scan"]
    if "mask" in scan or any(k in geom for k in ("detector_mask", "spatial", "psf_mix")):
        raise ValueError("this simulation comparison requires an unmasked detector and a single PSF")
    odd = all(s > 0 and s % 2 == 1 for s in (*tile, *support))
    if min(batch, budget) < 1 or len(tile) != 3 or len(support) != 3 or not odd:
        raise ValueError("expected positive block and batch sizes and triples of positive odd extents")
    if panels is not None and group != 1:
        raise ValueError("fixed censored probes require group size one")
    if selected is None:
        observed = _recorded(index, cut, group)
        measured = sum(np.count_nonzero(v[2]) for v in observed if v is not None)
    else:
        observed, measured = selected
        if panels is not None or outside is not None or len(observed) != len(scan["omega"]):
            raise ValueError("use one preselected set per row and no additional masks")
    shape = tuple(scan["det_shape"])
    entries = [np.asarray(index[k], float) for k in ("ubi", "pos")]
    crystal = [np.asarray(scan[k], float) for k in ("hkls", "f2")]
    n = len(entries[0])
    pole = None
    if pole_tail and (not pole_degrees or not 0 < pole_tail < 1 or geom["sig_beam"] <= 0
                      or np.any(np.ptp(scan["dty"], axis=1))):
        raise ValueError("the beam bound requires a pole search, stationary rows, positive blur and 0 < tail < 1")
    if pole_degrees:
        if not 0 < pole_degrees < 90:
            raise ValueError("the pole search angle must lie between 0 and 90 degrees")
        q = np.linalg.inv(entries[0]) @ crystal[0].T
        pole = KDTree(q.swapaxes(1, 2).reshape(-1, 3)), pole_degrees, geom, entries[1], pole_tail
    rows, blocks = [], []
    total = seen = truncated = n_frames = 0
    frame_counts = []
    with float64():
        others = () if outside is None else tuple(jnp.asarray(outside[k], float) for k in ("ubi", "pos"))
        for i, values in enumerate(observed):
            if panels is not None and i in panels:
                values = _panel(values, panels[i], int(np.prod(shape)))
            if values is None or not len(values[0]):
                continue
            row = _scan_row(scan, i)
            margin = render._select_margin(support, row, geom, jnp.dtype(float))
            loc, keep = _locations(*entries, crystal[0], geom, row, margin, shape)
            loc, keep, margin = np.asarray(loc), np.asarray(keep), np.asarray(margin)
            if outside is not None:
                cen, sel = _locations(*others, crystal[0], geom, row, margin, shape)
                other = _points(np.asarray(cen), np.asarray(sel), row)
                # The number of recorded cells changes in every row. Index the fixed grid on the host.
                omega = np.asarray(row["omega_sorted"])
                coords = np.column_stack((omega[values[0]], *np.divmod(values[1], shape[1])))
                use = _region(coords, _points(loc, keep, row), other, margin[[2, 0, 1]])
                if not use.any():
                    continue
                values = tuple(a[use] for a in values)
            extra = None if additions is None else additions(i)
            triples, member = _tiles(values, loc, keep, row, shape, tile, margin, pole, extra)
            ids, inverse = np.unique(values[0], return_inverse=True)
            frames = inverse.astype(np.int32)
            frame_counts.append(len(ids))
            for s in _blocks(triples, member, budget):
                part = _block(triples[s], member[s], values, frames, batch, n)
                part["row"] = len(rows)
                part["batches"] = len(part["inputs"][0])
                if scratch is not None:
                    part = _save_block(part, scratch / f"part-{len(blocks)}.npz")
                blocks.append(part)
            rows.append(jax.device_put(row))
            n_frames += len(ids)
            total += len(values[0])
            seen += np.count_nonzero(values[2])
            truncated += np.count_nonzero(values[3])
        if not total:
            raise ValueError("no recorded cells")
        pairs = sum(a["pairs"] for a in blocks)
        peak = max(a["max_sources"] for a in blocks)
        count = sum(a["batches"] for a in blocks)
        padded = max(n, render_shape[0])
        slots = max(render_shape[1], _bucket(max(a["pairs"] for a in blocks)))
        capacity = max(render_shape[2], _bucket(max(a["batches"] for a in blocks)))
        log(f"{total} cells, {seen} recorded, {truncated} conditioned, {pairs} source-cell pairs")
        log(f"{count} batches of {batch} source tiles {tile}, at most {peak} sources per cell")
        log(f"{len(blocks)} blocks, one derivative buffer of {slots} pairs, {capacity} batches per block")
        if scratch is None:
            for a in blocks:
                a["inputs"] = _padded(*a["inputs"], capacity)
        # Bucket only the renderer. The tangent system has exactly the physical columns.
        entries = [np.pad(a, [(0, padded - n)] + [(0, 0)] * (a.ndim - 1)) for a in entries]
        data = tuple(jnp.asarray(a) for a in (*entries, *crystal))
        return {
            "geom": jax.device_put(geom), "rows": rows, "data": data, "shape": shape, "tile": tile,
            "cut": cut, "cells": total, "pairs": pairs, "slots": slots, "blocks": blocks, "n_frames": n_frames,
            "frame_counts": frame_counts, "frame_capacity": _bucket(max(frame_counts)),
            "capacity": capacity, "entries": n, "measured": measured, "recorded": seen, "conditioned": truncated,
        }


def _mark_terms(q: jax.Array, mass: jax.Array, first: jax.Array) -> jax.Array:
    """Stack the two contributions of each reflection in :eq:`rf-profile-marks`."""
    left = jnp.concatenate((mass[:, None] * q, first), axis=1)
    return left[:, :, None] * (q / jnp.sum(q**2, axis=1, keepdims=True))[:, None, :]


@partial(jax.jit, static_argnames=("tile",))
def _mark_block(total: jax.Array, inputs: tuple, counts: jax.Array, omega: jax.Array, data: tuple,
                geom: dict, tile: tuple) -> jax.Array:  # fmt: skip
    """Read the recorded zeroth and first moments from the very same tiles as the profile."""
    from .moments import cell_readings

    index, destination, stop = inputs
    ubi, _, hkls = data[:3]
    offsets = jnp.asarray(np.indices(tile).reshape(3, -1).T, jnp.int32)

    def step(k: jax.Array, terms: jax.Array) -> jax.Array:
        ids = destination[k]
        f, s, t = (index[k, :, :, None, 3:] + offsets).reshape(-1, 3).T
        value = jnp.where(ids >= 0, counts[ids], 0).ravel()
        g, c = cell_readings(s, t, omega[jnp.minimum(f, len(omega) - 1)], value, geom)
        c = jnp.where(value > 0, c, 0)
        e, h = index[k, :, 0, :2].T
        q = jnp.einsum("bij,bj->bi", inv3(ubi[e]), hkls[h])
        mass = c.reshape(len(e), -1).sum(axis=1)
        first = (g * c[:, None]).reshape(len(e), -1, 3).sum(axis=1)
        return terms.at[e].add(_mark_terms(q, mass, first))

    return jax.lax.fori_loop(jnp.int32(0), stop, step, total)


def _mark_start(plan: dict, index: dict) -> tuple:
    """Return a path-averaged numerical start for a unit-monitor simulation and check its joint rank."""
    if not np.all(np.asarray(index["scan"].get("flux", 1.0)) == 1):
        raise ValueError("the simulation starting statistic requires unit monitor ratios")
    with float64():
        total = jnp.zeros((plan["entries"], 6, 3))
        for part in _parts(plan):
            # One count per source-cell pair in the renderer's destination order.
            values = part["counts"][part["receivers"][:part["pairs"]]]
            counts = np.pad(values, (0, plan["slots"] - len(values)))
            row = plan["rows"][part["row"]]
            total = _mark_block(total, part["inputs"], counts, row["omega_sorted"], plan["data"],
                                plan["geom"], plan["tile"])
        a, y = np.split(np.asarray(total), 2, axis=1)
    scale = np.sqrt(np.diagonal(a, axis1=1, axis2=2))
    if not np.isfinite(a).all() or np.any(scale == 0):
        raise ValueError("missing directions in the starting statistic")
    lam = np.linalg.eigvalsh(a / scale[:, None, :] / scale[:, :, None])
    if lam.min() <= 9 * len(a) * np.finfo(float).eps * lam.max():
        raise ValueError("unresolved rank of the starting statistic")
    m = np.linalg.solve(a, y.swapaxes(1, 2)).swapaxes(1, 2)
    if not np.isfinite(m).all() or np.any(np.linalg.det(m) <= 0):
        raise ValueError("inadmissible starting lattice")
    return m, lam.min()


def _directions(x: jax.Array, g0: jax.Array) -> tuple:
    """Full to local and transpose of local to full, for one reflection (:eq:`rf-profile-directions`)."""
    eye = jnp.eye(3, dtype=x.dtype)
    rows = (eye[:, :, None] * g0).reshape(3, 9)
    n = 7 if x.shape[0] == 16 else 4
    first = jnp.zeros((n, len(x)), x.dtype).at[0, 0].set(1.)
    reduce = first.at[1:4, 1:10].set(rows)
    lift = first.at[1:4, 1:10].set(rows / (g0 @ g0))
    if n == 4:
        return reduce, lift
    g = jnp.asarray(x[1:10]).reshape(3, 3) @ g0
    unit = g / jnp.linalg.norm(g)
    v = unit.at[2].add(jnp.where(unit[2] < 0, -1., 1.))
    a, b = (eye[:, :2] - 2 * jnp.outer(v, v[:2]) / (v @ v)).T
    ab = jnp.outer(a, b)
    basis = jnp.stack((jnp.outer(a, a), jnp.outer(b, b), (ab + ab.T) / 2))
    i, j = (jnp.asarray(idx) for idx in zip(*model._SYM))
    packed = basis[:, i, j]
    reduce = reduce.at[4:, 10:].set(packed * jnp.where(i == j, 1., 2.))
    lift = lift.at[4:, 10:].set(packed.at[2].multiply(2.))
    return reduce, lift


def _simulation_sweeps(omega: np.ndarray, dty: np.ndarray, width: int, tile: tuple,
                       window: tuple, cap: int, geom: dict) -> tuple:  # fmt: skip
    """Prepare a simulation control with its original increasing sweeps and fixed translation."""
    if (width < 2 or len(omega) % width or width % tile[0] or np.any(np.diff(omega) <= 0)
            or np.ptp(dty) != 0 or dty.shape != omega.shape):
        raise ValueError("use complete increasing sweeps at fixed dty with tiles inside each sweep")
    if len(window) != 3 or not all(n > 0 and n % 2 for n in window) or cap < window[0]:
        raise ValueError("expected a positive odd simulation window and a frame cap at least that large")
    classes = render._window_classes(window, cap)
    largest = (classes[-1], *window[1:])
    rows = [render.make_row(o, y) for o, y in zip(omega.reshape(-1, width), dty.reshape(-1, width))]
    margins = [render._select_margin(largest, row, geom, jnp.dtype(float)) for row in rows]
    edges = [np.asarray(row["omega_edges"]) for row in rows]
    h = np.median(np.diff(edges), axis=1)
    stack = jax.tree_util.tree_map(lambda *v: jnp.stack(v), *rows)
    full = render.make_row(omega, dty)
    for key in ("omega_lo", "omega_hi"):
        full[key] = stack[key].ravel()
    return full, (stack, jnp.stack(margins), jnp.asarray(h), jnp.asarray(classes), tuple(n // 2 for n in window[1:]))


def _window_mask(start: jax.Array, tile: tuple, origins: tuple, classes: jax.Array, sigma_frames: jax.Array,
                 half_width: tuple, keep: jax.Array) -> jax.Array:  # fmt: skip
    """Membership of a fixed tile in one native simulator window (:eq:`rf-profile-window`)."""
    needed = 2 * jnp.ceil(3.5 * sigma_frames + .5) + 1
    half = classes[jnp.minimum(jnp.searchsorted(classes, needed), len(classes) - 1)] // 2
    centre, slow, fast = origins
    inside = jnp.abs(start[0] + jnp.arange(tile[0]) - centre) <= half
    s = jnp.abs(start[1] + jnp.arange(tile[1]) - slow[:, None]) <= half_width[0]
    f = jnp.abs(start[2] + jnp.arange(tile[2]) - fast[:, None]) <= half_width[1]
    return (keep & inside[:, None, None] & s[:, :, None] & f[:, None, :]).ravel()


def _source_entries(z: jax.Array, e: jax.Array, data: tuple) -> dict:
    """One current map entry per source, shared by integration and simulator selection."""
    ubi, pos = data[:2]
    m = z[:, 1:10].reshape(-1, 3, 3)
    ent = {"ubi": ubi[e] @ inv3(m), "pos": pos[e], "density": z[:, 0]}
    if z.shape[1] == 16:
        ent["sig_rot"] = _iterate._matrix(z)[1]
    elif len(data) == 5:
        ent["sig_rot"] = data[4][e]
    return ent


@partial(jax.jit, static_argnames=("slots", "shape", "tile"))
def _simulation_mask(x: jax.Array, inputs: tuple, row: dict, sweeps: tuple, data: tuple,
                     geom: dict, slots: int, shape: tuple, tile: tuple) -> jax.Array:  # fmt: skip
    """Recompute the finite window at the trial lattice, separately from the integrated values."""
    indices, destination, stop = inputs
    rows, margins, spacing, classes, half_width = sweeps
    width = rows["omega_sorted"].shape[1]
    hkls = data[2]

    def one(entry: dict, j: jax.Array, k: jax.Array, starts: jax.Array) -> jax.Array:
        pos = entry["pos"]
        centre, cov, valid = render._peak_shape(
            entry["ubi"], pos, hkls[j], 1. - 2. * k, entry.get("sig_rot"), row, geom,
        )
        mu, spread, _, _ = render._beam_fold(pos, centre, cov, row, geom)

        def at(start: jax.Array) -> jax.Array:
            group = start[0] // width
            sub = jax.tree_util.tree_map(lambda v: v[group], rows)
            local = start.at[0].add(-group * width)
            keep = render._keep(centre, valid, pos, geom, sub, margins[group], shape)
            # Keep the insertion frame on the whole sweep. On the tile's
            # original intervals a 2T+1 window always covers all T frames.
            c = render._sensor_cells(mu, mu, spread, None, sub, (1, 1, 1), shape, geom)[7][0]
            clip = sub.copy()
            for key in ("omega_edges", "omega_lo", "omega_hi", "omega_sorted"):
                clip[key] = jax.lax.dynamic_slice_in_dim(sub[key], local[0], tile[0] + (key == "omega_edges"))
            window = (2 * tile[0] + 1, 1, 1)
            first, slow, fast = render._sensor_cells(mu, mu, spread, None, clip, window, shape, geom)[7]
            at = jnp.arange(tile[0]) - first
            origins = (c, slow[at], fast[at])
            mask = _window_mask(local, tile, origins, classes, jnp.sqrt(cov[2]) / spacing[group], half_width, keep)
            same = nearest_omega(mu[2], sub["omega_mid"]) == nearest_omega(mu[2], row["omega_mid"])
            return jnp.where(mask, jnp.where(same, 1., jnp.nan), 0.)

        return jax.vmap(at)(starts)

    def step(i: jax.Array, out: jax.Array) -> jax.Array:
        batch = indices[i]
        e, h, branch = batch[:, 0, :3].T
        values = jax.vmap(one)(_source_entries(x[e], e, data), h, branch, batch[:, :, 3:])
        dest = jnp.where(destination[i] >= 0, destination[i], slots)
        return out.at[dest].set(values, mode="drop")

    return jax.lax.fori_loop(jnp.int32(0), stop, step, jnp.zeros(slots, x.dtype))


def _source_light(z: jax.Array, row: dict, indices: jax.Array, data: tuple, geom: dict,
                  shape: tuple, tile: tuple) -> jax.Array:  # fmt: skip
    """Render one copy of the indexed parameters per crossing, shared across its tiles."""
    hkls, f2 = data[2:4]
    e, h, branch = indices[:, 0, :3].T
    ent = _source_entries(z, e, data)

    def origin(tile_ids: jax.Array) -> jax.Array:
        frame, slow, fast = tile_ids.T
        org = (frame, jnp.broadcast_to(slow[:, None], (len(e), tile[0])),
               jnp.broadcast_to(fast[:, None], (len(e), tile[0])))
        return render.render_peaks(jnp.arange(len(e)), h, branch, ent, hkls, f2, geom, row, tile, shape, org)[2]

    return jax.vmap(origin, in_axes=1, out_axes=1)(indices[:, :, 3:])


def _source_tiles(x: jax.Array, row: dict, indices: jax.Array, data: tuple, geom: dict,
                  shape: tuple, tile: tuple, derivative: bool) -> tuple:  # fmt: skip
    """Render a batch and optionally its local Jacobian using the indexer's UBI and the simulator's full cell integral."""
    ubi, _, hkls = data[:3]
    e, h = indices[:, 0, :2].T

    def cells(delta: jax.Array) -> tuple:
        y = _source_light(x[e] + delta, row, indices, data, geom, shape, tile)
        return y, y

    if not derivative:
        return cells(jnp.zeros(x.shape[1], x.dtype))[0], None
    g0 = jnp.einsum("bij,bj->bi", inv3(ubi[e]), hkls[h])
    reduce, lift = jax.vmap(_directions)(x[e], g0)

    def local(delta: jax.Array) -> tuple:
        return cells(jnp.einsum("bkp,k->bp", lift, delta))

    jac, value = jax.jacfwd(local, has_aux=True)(jnp.zeros(lift.shape[1], x.dtype))
    return value, jnp.einsum("btck,bkp->btcp", jac, reduce)


@partial(jax.jit, static_argnames=("shape", "tile"))
def _source_curvature(blocks: jax.Array, x: jax.Array, inputs: tuple, row: dict, data: tuple, geom: dict,
                      shape: tuple, tile: tuple, coefficient: jax.Array) -> jax.Array:  # fmt: skip
    """Accumulate the second term of :eq:`rf-profile-observed` with fixed negative scores per unit of light."""
    indices, destination, stop = inputs
    ubi, _, hkls = data[:3]

    def step(i: jax.Array, total: jax.Array) -> jax.Array:
        ids = indices[i]
        e, h = ids[:, 0, :2].T
        g0 = jnp.einsum("bij,bj->bi", inv3(ubi[e]), hkls[h])
        reduce, lift = jax.vmap(_directions)(x[e, :10], g0)
        if x.shape[1] == 16:
            # At second order the plane of the spread rotates too. Keep all six increments.
            def extend(basis: jax.Array) -> jax.Array:
                full = jnp.pad(basis, ((0, 0), (0, 6), (0, 6)))
                return full.at[:, 4:, 10:].set(jnp.eye(6, dtype=x.dtype))

            reduce, lift = extend(reduce), extend(lift)
        dest = destination[i]
        weight = jnp.where(dest >= 0, coefficient[jnp.maximum(dest, 0)], 0)

        def weighted(delta: jax.Array) -> jax.Array:
            z = x[e] + jnp.einsum("bkp,k->bp", lift, delta)
            y = _source_light(z, row, ids, data, geom, shape, tile)
            return jnp.sum(y * weight, axis=(1, 2))

        # Computing columns inside the loop keeps only one second-order
        # direction live beside the first derivative batch.
        zero = jnp.zeros(lift.shape[1], x.dtype)

        def column(axis: jax.Array) -> jax.Array:
            return jax.jvp(jax.jacfwd(weighted), (zero,), (axis,))[1]

        local = jax.lax.map(column, jnp.eye(lift.shape[1], dtype=x.dtype)).transpose(1, 2, 0)
        return total.at[e].add(reduce.swapaxes(1, 2) @ local @ reduce)

    return jax.lax.fori_loop(jnp.int32(0), stop, step, blocks)


@jax.jit
def _curvature_inverse(factors: tuple, observed: jax.Array) -> tuple:
    """Positive central inverse for :eq:`rf-secant` and every ratio from :eq:`rf-profile-observed-step`."""
    d, lam, axes = factors
    basis = axes / jnp.sqrt(lam)
    a = basis / d[:, None]
    ratios, w = jnp.linalg.eigh(a.T @ observed @ a)
    resolved = ratios[0] > len(lam) * jnp.finfo(lam.dtype).eps * ratios[-1]
    r = jnp.where(resolved, ratios, 1 + jnp.abs(ratios - 1))
    return (d, r, basis @ w), ratios


@partial(jax.jit, static_argnames=("slots", "shape", "tile", "derivative"))
def _render(x: jax.Array, inputs: tuple, row: dict, data: tuple, geom: dict, slots: int,
            shape: tuple, tile: tuple, derivative: bool = True) -> tuple:  # fmt: skip
    """Compact tile outputs into one derivative block. Iterate over real batches only."""
    indices, destination, stop = inputs

    def step(i: jax.Array, state: tuple) -> tuple:
        values, jac = state
        light, grad = _source_tiles(x, row, indices[i], data, geom, shape, tile, derivative)
        dest = jnp.where(destination[i] >= 0, destination[i], slots)
        values = values.at[dest].set(light, mode="drop")
        if derivative:
            jac = jac.at[dest].set(grad, mode="drop")
        return values, jac

    init = jnp.zeros(slots, x.dtype), jnp.zeros((slots, x.shape[1]), x.dtype) if derivative else None
    return jax.lax.fori_loop(jnp.int32(0), stop, step, init)


@jax.jit
def _objective(values: jax.Array, receivers: jax.Array, counts: jax.Array, conditional: jax.Array, cut: int) -> tuple:
    mu = jnp.zeros_like(counts).at[receivers].add(values[:len(receivers)])
    cost, score, w = _terms(mu, counts, conditional, cut)
    return 2 * jnp.sum(cost), mu, score, w


@partial(jax.jit, donate_argnums=(0,))
def _add_light(total: jax.Array, values: jax.Array, cells: jax.Array, keys: jax.Array) -> jax.Array:
    """Add one block of predicted light to the shared sensor cells of :eq:`rf-profile-address`."""
    index = keys[cells]
    return total.at[jnp.where(index >= 0, index, len(total))].add(values[:len(cells)], mode="drop")


@jax.jit
def _shared_terms(total: jax.Array, visits: jax.Array, keys: jax.Array, counts: jax.Array,
                  conditional: jax.Array, cut: int) -> tuple:  # fmt: skip
    """Evaluate one visit using total light. Divide only the cost by the number of visits."""
    mu = jnp.where(keys >= 0, total[keys], 0.)
    cost, score, w = _terms(mu, counts, conditional, cut)
    return 2 * jnp.sum(cost / visits[keys]), mu, score, w


def _render_x(plan: dict, x: jax.Array) -> jax.Array:
    """Pad only unused gather rows. Their values cannot contribute to a cell."""
    return jnp.pad(x, ((0, len(plan["data"][0]) - len(x)), (0, 0)))


def _selected(plan: dict, x: jax.Array, row: int, inputs: tuple, derivative: bool) -> tuple:
    """Keep the original integral and derivatives. Only the simulator replay uses a native footprint."""
    args = (plan["data"], plan["geom"], plan["slots"], plan["shape"], plan["tile"])
    info = plan["rows"][row]
    light, jac = _render(x, inputs, info, *args, derivative)
    if "sweeps" in plan:
        mask = _simulation_mask(x, inputs, info, plan["sweeps"][row], *args)
        light = light * mask
        if derivative:
            jac = jnp.where(mask[:, None] == 0, 0., jac)
    return light, jac


def _illuminate(plan: dict, x: jax.Array, total: jax.Array) -> jax.Array:
    """First pass for shared cells. Accumulate all light at each address before any loss evaluation."""
    z = _render_x(plan, x)
    for part in _parts(plan):
        inputs, receiver, keys = jax.device_put((part["inputs"], part["receivers"], part["keys"]))
        light, _ = _selected(plan, z, part["row"], inputs, False)
        total = _add_light(total, light, receiver, keys)
    return total


def _block_terms(plan: dict, z: jax.Array, part: dict, shared: tuple | None = None) -> tuple:
    inputs, receiver, counts, conditional, pop = jax.device_put(
        (part["inputs"], part["receivers"], part["counts"], part["conditional"], part["pop"])
    )
    light, jac = _selected(plan, z, part["row"], inputs, True)
    if shared is None:
        value, mu, score, weight = _objective(light, receiver, counts, conditional, plan["cut"])
    else:
        value, mu, score, weight = _shared_terms(*shared, part["keys"], counts, conditional, plan["cut"])
    return value, mu, score, weight, jac, pop, receiver


def _curvature_block(plan: dict, padded: jax.Array, part: dict, blocks: jax.Array,
                     mu: jax.Array, score: jax.Array, receiver: jax.Array) -> jax.Array:  # fmt: skip
    """Add the source terms of :eq:`rf-profile-observed` using the total light at each address."""
    coefficient = jnp.where(mu > 0, -score / jnp.where(mu > 0, mu, 1), 0)
    # Keep the second derivative on the same pair capacity as the renderer.
    # Only the small gather varies with the bucket of the measured cells.
    values = jnp.pad(coefficient[receiver], (0, plan["slots"] - len(receiver)))
    if "sweeps" in plan:
        i = part["row"]
        values = values * _simulation_mask(padded, part["inputs"], plan["rows"][i], plan["sweeps"][i],
                                           plan["data"], plan["geom"], plan["slots"], plan["shape"], plan["tile"])
    return _source_curvature(blocks, padded, part["inputs"], plan["rows"][part["row"]], plan["data"],
                             plan["geom"], plan["shape"], plan["tile"], values)


def _add_curvature(outer: jax.Array, blocks: jax.Array, n: int) -> jax.Array:
    """Complete the principal matrix with the source blocks, excluding the gather padding."""
    ids = jnp.arange(n)
    width = blocks.shape[1]
    result = outer.reshape(n, width, n, width).at[ids, :, ids, :].add(blocks[:n])
    return result.reshape(outer.shape)


def _evaluate(plan: dict, x: np.ndarray, shared: tuple | None = None, *, observed: bool = False) -> tuple:
    """Stream disjoint receiver blocks, carrying the cost and joint system, optionally the observed Hessian."""
    z = jnp.asarray(x)
    cost = jnp.zeros((), z.dtype)
    h = jnp.zeros((z.size, z.size), z.dtype)
    b = jnp.zeros(z.size, z.dtype)
    padded = _render_x(plan, z)
    if observed:
        outer = jnp.zeros_like(h)
        blocks = jnp.zeros((len(padded), x.shape[1], x.shape[1]), z.dtype)
    for part in _parts(plan):
        value, mu, score, weight, jac, pop, receiver = _block_terms(plan, padded, part, shared)
        dh, db = _normal(jac, pop, part["matches"], mu, score, weight, len(x), part["cells"], part["active"])
        cost, h, b = cost + value, h + dh, b + db
        if observed:
            dk, _ = _normal(jac, pop, part["matches"], mu, score, weight + score, len(x), part["cells"], part["active"])
            outer = outer + dk
            blocks = _curvature_block(plan, padded, part, blocks, mu, score, receiver)
    if observed:
        return float(cost), b, h, _add_curvature(outer, blocks, len(x))
    return float(cost), b, h


def _frame_scores(plan: dict, x: jax.Array) -> Iterator:
    """Accumulate all blocks of a row before releasing its frames."""
    capacity = plan["frame_capacity"]
    padded = _render_x(plan, x)
    for _, blocks in groupby(_parts(plan), key=lambda part: part["row"]):
        frames = jnp.zeros((capacity, x.size), x.dtype)
        for part in blocks:
            _, mu, score, _, jac, pop, receiver = _block_terms(plan, padded, part)
            frames = frames + _scores(jac, pop, receiver, part["frame"], mu, score, len(x), capacity)
        yield frames


@jax.jit
def _weighted(jac: jax.Array, cells: jax.Array, mu: jax.Array, weight: jax.Array) -> jax.Array:
    """Source rows of :eq:`rf-profile-full-frame` before summing at the population and cell."""
    value = mu[cells]
    g = jac[:len(cells)] / jnp.where(value > 0, value, 1)[:, None]
    return jnp.sqrt(weight[cells])[:, None] * g


@partial(jax.jit, donate_argnums=(0,))
def _factor(normal: jax.Array) -> tuple:
    """Factor a resolved normal supplied by its lower triangle (:eq:`rf-profile-full-frame`)."""
    d = jnp.sqrt(jnp.diag(normal))
    c = normal / d[:, None] / d[None, :]
    return d, jax.lax.linalg.cholesky(c, symmetrize_input=False)


@partial(jax.jit, static_argnames=("count",))
def _panel_rhs(d: jax.Array, frames: jax.Array, count: int) -> list:
    return jnp.split(frames.T / d[:, None], count)


@partial(jax.jit, static_argnames=("back",))
def _panel_step(rhs: jax.Array, block: jax.Array, solved: jax.Array | None, back: bool) -> jax.Array:
    """Transfer one factor block. Keep solved rows on the device."""
    from jax.scipy.linalg import solve_triangular

    if solved is None:
        return solve_triangular(block, rhs, lower=True, trans=int(back))
    return rhs - (block.T if back else block) @ solved


@jax.jit
def _panel_result(d: jax.Array, blocks: list) -> jax.Array:
    return jnp.concatenate(blocks) / d[:, None]


def _panel_response(factors: tuple, frames: jax.Array) -> jax.Array:
    """Stream a host factor in equal square blocks in lower triangular order (:eq:`rf-profile-panels`)."""
    d, rows = factors
    n = len(rows)
    parts = _panel_rhs(d, frames, n)
    for i, row in enumerate(rows):
        for j in range(i):
            parts[i] = _panel_step(parts[i], row[j], parts[j], False)
        parts[i] = _panel_step(parts[i], row[i], None, False)
    for i in reversed(range(n)):
        for j in reversed(range(i + 1, n)):
            parts[i] = _panel_step(parts[i], rows[j][i], parts[j], True)
        parts[i] = _panel_step(parts[i], rows[i][i], None, True)
    return _panel_result(d, parts)


@jax.jit
def _response(factors: tuple, frames: jax.Array) -> jax.Array:
    """One response column per complete frame. The triangular solves include every cross block."""
    d, lower = factors
    return _panel_response((d, ((lower,),)), frames)


@partial(jax.jit, static_argnames=("n", "size"))
def _columns(values: jax.Array, receiver: jax.Array, pop: jax.Array, n: int, size: int) -> jax.Array:
    return jnp.zeros((size, n, *values.shape[1:]), values.dtype).at[receiver, pop].add(values[:len(receiver)])


def _fixed_design(plan: dict, x: np.ndarray) -> list:
    """Hold each candidate's lattice and spread fixed. Store unit intensities only for this small diagnostic."""
    with float64():
        unit = jnp.asarray(x).at[:, 0].set(1.)
        result = []
        padded = _render_x(plan, unit)
        for part in _parts(plan):
            light, _ = _selected(plan, padded, part["row"], part["inputs"], False)
            a = _columns(light, part["receivers"], part["pop"], len(x), len(part["counts"]))
            result.append((a, jnp.asarray(part["counts"]), jnp.asarray(part["conditional"])))
        return result


@jax.jit
def _fixed(a: jax.Array, v: jax.Array, counts: jax.Array, conditional: jax.Array, cut: int) -> tuple:
    """Conditional cost, gradient, working normal and unweighted positive-curvature row Gram matrix."""
    mu = a @ v
    cost, score, w = _terms(mu, counts, conditional, cut)
    den = jnp.where(mu > 0, mu, 1)
    gradient = jnp.where(mu > 0, -score / den, jnp.where(cut == 0, 1., 0.))
    scale = jnp.where(mu > 0, jnp.sqrt(jnp.maximum(0., w)) / den, jnp.sqrt(2.) * (cut == 1))
    rows = scale[:, None] * a
    curved = (counts > 0) | (cut == 1) | ((cut > 1) & (mu > 0))
    return jnp.sum(cost), a.T @ gradient, rows.T @ rows, a.T @ (a * curved[:, None])


def _fixed_fit(design: list, initial: np.ndarray, cut: int, *, tol: float, max_steps: int,
               log: Callable = lambda msg: None) -> dict:  # fmt: skip
    """Nonnegative volumes at fixed candidate shapes. A rank failure leaves the joint question open."""
    def evaluate(x: np.ndarray) -> tuple:
        v = jnp.asarray(x)
        total = None
        for a, counts, flags in design:
            terms = _fixed(a, v, counts, flags, cut)
            total = terms if total is None else tuple(x + y for x, y in zip(total, terms))
        return jax.device_get(total)

    v = np.asarray(initial, float)
    if not design or v.ndim != 1 or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("fixed designs need finite nonnegative starting volumes")
    if max_steps < 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("use a positive tolerance and a nonnegative step budget")
    history = []
    reason = "step limit"
    with float64():
        cost, grad, h, observed = evaluate(v)
        if not np.isfinite(cost):
            raise ValueError("positive initial light required on every recorded cell")
        for k in range(max_steps + 1):
            C, _, smallest = _iterate._correlation(observed)
            solved = _iterate._positive_volumes(h, (h @ v - grad)[:, None])
            if C is None or not solved["identified"]:
                reason = "unresolved rank"
                break
            target = solved["volume"]
            step = target - v
            descent = -grad @ step
            decrement = 2 * descent - step @ h @ step
            history.append((cost, smallest, solved["min_eigenvalue"], decrement))
            log(f"volume step {k} cost {cost:.10g} min eigenvalue {smallest:.3g} decrement^2 {decrement:.3g}")
            if not np.isfinite(decrement) or decrement < -tol**2:
                reason = "invalid descent direction"
                break
            if decrement <= tol**2:
                reason = "converged"
                break
            if k == max_steps:
                break
            fraction = 1.
            while fraction >= np.finfo(float).eps:
                trial = (1 - fraction) * v + fraction * target
                new = evaluate(trial)
                if new[0] < cost and cost - new[0] >= 0.25 * fraction * descent:
                    v = trial
                    cost, grad, h, observed = new
                    break
                fraction /= 2
            else:
                reason = "no resolvable decrease"
                break
    return {"volume": v, "gradient": grad, "cost": cost, "history": np.asarray(history).reshape(-1, 4),
            "min_eigenvalue": smallest, "working_min": solved["min_eigenvalue"], "reason": reason,
            "converged": reason == "converged"}


def _start(index: dict, *, spread: bool) -> np.ndarray:
    """Use every indexed density, central lattice and, for the spread fit, indexed isotropic width."""
    x = _iterate._start(index["density"])
    if spread:
        x[:, 10:13] = np.asarray(index["sig_rot"])[:, None] ** 2
        return x
    return x[:, :10].copy()


def _spread_edge(x: np.ndarray) -> tuple:
    """Check admissibility and flag active faces at the scale of the computed spread."""
    i, j = zip(*model._SYM)
    s = np.empty((len(x), 3, 3))
    s[:, i, j] = s[:, j, i] = x[:, 10:]
    values = np.linalg.eigvalsh(s)
    rounding = 16 * np.finfo(float).eps * np.max(np.abs(values), axis=1)
    return bool(np.all(values[:, 0] >= -rounding)), bool(np.any(values[:, 0] <= rounding))


def _valid(x: np.ndarray) -> bool:
    """Check that the simulated central lattices and rotation covariances are admissible."""
    if np.any(np.linalg.det(x[:, 1:10].reshape(-1, 3, 3)) <= 0):
        return False
    return x.shape[1] == 10 or _spread_edge(x)[0]


def _margin(g: jax.Array, k: jax.Array, ratio: jax.Array) -> tuple:
    """Harmonic margin, gradient and terms of its expansion for a target ratio."""
    z = g @ g + 2 * k[2] * g[2]
    w = g.at[2].add(k[2])
    rho2 = g[:2] @ g[:2]
    k2 = k[:2] @ k[:2]
    scale = k2 * ratio**2
    grad = 2 * g.at[2].set(0.) - (z / scale) * w
    return rho2 - z**2 / (4 * scale), grad, z, w, scale, rho2, k2


@jax.jit
def _root_response(m: jax.Array, q: jax.Array, cov: jax.Array, top: jax.Array, k: jax.Array,
                   ratio: jax.Array, radius: jax.Array) -> jax.Array:  # fmt: skip
    """Harmonic margin, frame scale, remainder and amplitude bound of :eq:`rf-profile-root-response`."""
    g = top @ (m @ q)
    gram = top @ jnp.einsum("ijkl,j,l->ik", cov.reshape(3, 3, 3, 3), q, q) @ top.T
    margin, grad, z, w, scale, rho2, k2 = _margin(g, k, ratio)
    b = radius * jnp.sqrt(jnp.trace(gram))
    error = b**2 + (2 * jnp.abs(z) * b**2 + (2 * jnp.linalg.norm(w) * b + b**2)**2) / (4 * scale)
    return jnp.stack([margin, jnp.sqrt(grad @ gram @ grad), error,
                      k2 * jnp.maximum(jnp.sqrt(rho2) - b, 0.)**2])


@jax.jit
def _branch_trial(m: jax.Array, g: jax.Array, top: jax.Array, wavelength: jax.Array, target: jax.Array) -> jax.Array:
    """Rotate a nonaxial vector to a trial ratio for a transverse incident beam (:eq:`rf-profile-branch`)."""
    if g.shape != (3,) or m.shape != (3, 3) or top.shape != (3, 3):
        raise ValueError("use a single reciprocal vector and two 3 by 3 matrices")
    pole = jnp.where(g[2] < 0, -1., 1.)
    axis = jnp.stack((-g[1], g[0], jnp.zeros_like(g[2]))) * pole
    psi = jnp.arctan2(jnp.linalg.norm(g[:2]), jnp.abs(g[2]))
    desired = jnp.arcsin(wavelength * jnp.linalg.norm(g) / (2 * target))
    rotation = rmat_from_axis_angle(axis, jnp.degrees(desired - psi))
    return top.T @ rotation @ top @ m


@jax.jit
def _branch_metric(m: jax.Array, q: jax.Array, top: jax.Array, k: jax.Array, ratio: jax.Array,
                   block: jax.Array) -> tuple:  # fmt: skip
    """Propose a crossing using the fixed-site cost. Require the bound below one (:eq:`rf-profile-branch-metric`)."""
    margin, grad, z, w, scale, _, _ = _margin(top @ (m @ q), k, ratio)
    h = jnp.outer(top.T @ grad, q).ravel()
    inv = jnp.linalg.solve(block, h)
    p = (-margin / (h @ inv)) * inv.reshape(3, 3)
    b = top @ (p @ q)
    v, s = w @ b, b @ b
    c2 = b[:2] @ b[:2] - (2 * z * s + 4 * v**2) / (4 * scale)
    c3 = -v * s / scale
    c4 = -s**2 / (4 * scale)
    length = jnp.where(margin == 0, 1., margin)
    bound = (4 * jnp.abs(c2) + 12 * jnp.abs(c3) + 32 * jnp.abs(c4)) / jnp.abs(length)

    def halve(_: int, interval: tuple) -> tuple:
        lo, hi = interval
        a = (lo + hi) / 2
        value = (1 - a) + a**2 * (c2 + a * (c3 + a * c4)) / length
        return jnp.where(value > 0, a, lo), jnp.where(value > 0, hi, a)

    zero = jnp.zeros_like(margin)
    lo, hi = jax.lax.fori_loop(0, jnp.finfo(m.dtype).nmant + 1, halve, (zero, zero + 2))
    alpha = (lo + hi) / 2
    return m + alpha * p, bound, alpha


@partial(jax.jit, static_argnames=("limit", "limit_clip"))
def _margin_step(x: jax.Array, step: jax.Array, b: jax.Array, factors: tuple, ubi: jax.Array,
                 hkls: jax.Array, geom: dict, limit: int, limit_clip: bool = True) -> tuple:  # fmt: skip
    """Limit a predicted validity change and optionally a clip crossing (:eq:`rf-profile-margin-step`)."""
    if limit < 1:
        raise ValueError("the correction budget must be positive")
    top = geom["frame"]["R_A"]
    k = geom["frame"]["R_L"].T @ scale_norm_k(geom["k_in_lab"], geom["wavelength"])
    q = inv3(ubi[:len(x)]) @ hkls.T
    # Only the proposal changes. omega_solns_core still uses both thresholds.
    ratios = jnp.asarray([1., 1. - 1e-6] if limit_clip else [1.], x.dtype)

    def offsets(z: jax.Array) -> jax.Array:
        return (top @ z.reshape(x.shape)[:, 1:10].reshape(-1, 3, 3) @ q).swapaxes(1, 2)

    def harmonic(g: jax.Array) -> tuple:
        return jax.vmap(lambda r: _margin(g, k, r)[:2])(ratios)

    margin, grad = jax.vmap(jax.vmap(harmonic))(offsets(x))
    p = step.ravel()

    def worst(z: jax.Array) -> tuple:
        slope = jnp.einsum("nhri,nhi->nhr", grad, offsets(z))
        rate = -slope / jnp.where(margin != 0, margin, 1)
        index = jnp.argmax(rate)
        return rate.ravel()[index], index

    def limit_one(state: tuple) -> tuple:
        count, z, updates, rate, index = state
        i, j, r = jnp.unravel_index(index, margin.shape)
        block = jnp.outer(top.T @ grad[i, j, r], q[i, :, j])
        a = jnp.zeros_like(x).at[i, 1:10].set(block.ravel()).ravel()
        # One auxiliary secant ensures G b = p even after scaling the initial proposal.
        s = _iterate._secant(*factors, a, p[None], b[None]) - updates.T @ (updates @ a)
        u = s * jnp.sqrt((1 - 0.5 / rate) / (a @ s))
        new = z - u * (u @ b)
        return count + 1, new, updates.at[count].set(u), *worst(new)

    initial = jnp.int32(0), p, jnp.zeros((limit, p.size), x.dtype), *worst(p)
    count, result, _, rate, _ = jax.lax.while_loop(
        lambda s: (s[0] < limit) & (s[3] >= 1), limit_one, initial
    )
    descent = b @ result
    ok = jnp.all(margin != 0) & jnp.isfinite(rate) & jnp.isfinite(descent) & (descent > 0)
    return jnp.where(ok, result.reshape(x.shape), step), jnp.where(ok, descent, b @ p), jnp.where(ok, count, -1)


@jax.jit
def _crossing_step(x: jax.Array, step: jax.Array, b: jax.Array, ubi: jax.Array,
                   hkls: jax.Array, geom: dict) -> tuple:  # fmt: skip
    """Try separate step lengths near a change in real roots (:eq:`rf-profile-crossing-step`)."""
    def flags(z: jax.Array, u: jax.Array) -> jax.Array:
        current = u @ inv3(z[1:10].reshape(3, 3))

        def valid(h: jax.Array) -> jax.Array:
            return hkl_to_k_omega(current, h, 1., geom["wavelength"], geom["k_in_lab"], 0., 0., geom["frame"])[3]

        return jax.vmap(valid)(hkls)

    roots = jax.vmap(flags)
    u = ubi[:len(x)]
    before = roots(x, u)

    def changes(t: jax.Array) -> jax.Array:
        return jnp.any(before != roots(x + t[:, None] * step, u), axis=1)

    def shorten(state: tuple) -> tuple:
        t, changed = state
        t = jnp.where(changed, jnp.where(t > jnp.finfo(x.dtype).eps, t / 2, 0.), t)
        return t, (t > 0) & changes(t)

    one = jnp.ones(len(x), x.dtype)
    different = changes(one)
    t, _ = jax.lax.while_loop(lambda s: jnp.any(s[1]), shorten, (one, different))
    q = t[:, None] * step
    slope, trial = b @ step.ravel(), b @ q.ravel()
    use = trial >= slope / 2
    return jnp.where(use, q, step), jnp.where(use, trial, slope), jnp.sum(different)


def _metric() -> tuple:
    i, j = (jnp.asarray(a) for a in zip(*model._SYM))
    return i, j, jnp.sqrt(jnp.where(i == j, 1., 2.))


def _project(z: jax.Array) -> jax.Array:
    """Project physical spread matrices in trace norm, independently for each population."""
    i, j, metric = _metric()
    data = z.reshape(-1, 6) / metric
    s = jnp.zeros((len(data), 3, 3), z.dtype)
    s = s.at[:, i, j].set(data).at[:, j, i].set(data)
    w, v = jnp.linalg.eigh(s)
    pos = (v * jnp.maximum(w, 0)[:, None, :]) @ v.swapaxes(1, 2)
    return (pos[:, i, j] * metric).ravel()


@jax.jit
def _accelerate(z: jax.Array, v: jax.Array, t: jax.Array, g: jax.Array, a: jax.Array, b: jax.Array) -> tuple:
    """Use a search point with the accelerated contraction, and a feasible point for the certificate."""
    alpha = jnp.sqrt(a / b)
    u = (z + alpha * v) / (1 + alpha)
    p = _project(u - (g @ (u - t)) / b)
    return p, (1 - alpha) * v + alpha * (u - (b / a) * (u - p))


@jax.jit
def _cone(x: jax.Array, d: jax.Array, lam: jax.Array, u: jax.Array, b: jax.Array, tol: float) -> tuple:
    """Minimise the full tangent quadratic with positive semidefinite rotation covariance per population."""
    idx = jnp.arange(x.size).reshape(x.shape)[:, 10:].ravel()
    weights = jnp.tile(_metric()[2], len(x))
    root = u[idx] * (weights / d[idx])[:, None]
    diag = jnp.sum(root**2 / lam, axis=1).reshape(-1, 6)
    scale = jnp.repeat(1 / jnp.sqrt(jnp.mean(diag, axis=1)), 6)
    weights = weights * scale
    root = root * scale[:, None]
    a = (root / lam) @ root.T
    spectrum, basis = jnp.linalg.eigh(a)
    g = (basis / spectrum) @ basis.T
    smallest, largest = 1 / spectrum[-1], 1 / spectrum[0]
    rhs = u.T @ (b / d)
    raw = jnp.sum(rhs**2 / lam)
    free = x.ravel() + (u @ (rhs / lam)) / d
    t = weights * free[idx]

    def bounds(z: jax.Array, v: jax.Array, k: jax.Array) -> tuple:
        ell = g @ (z - t)
        y = _project(ell)
        gap = jnp.abs(y @ z) + 0.5 * (ell - y) @ (a @ (ell - y))
        return z, v, ell, gap, k

    def advance(state: tuple) -> tuple:
        z, v, _, _, k = state
        new, search = _accelerate(z, v, t, g, smallest, largest)
        return bounds(new, search, k + 1)

    def unresolved(state: tuple) -> jax.Array:
        z, _, ell, gap, count = state
        gain = raw - ell @ (z - t)
        return (gap > jnp.maximum(tol**2 / 16, gain / 32)) & (count < 2048)

    start = _project(t)
    z, _, ell, gap, k = jax.lax.while_loop(unresolved, advance, bounds(start, start, jnp.asarray(1)))
    target = free + (u @ ((root.T @ ell) / lam)) / d
    target = target.at[idx].set(z / weights)
    p = target - x.ravel()
    descent = b @ p
    twice_gain = 2 * descent - jnp.sum(lam * (u.T @ (d * p))**2)
    upper = jnp.maximum(0., twice_gain) + 2 * gap
    return target.reshape(x.shape), jnp.stack((upper, descent, gap, k))


def _constrain(x: np.ndarray, step: np.ndarray, *args: object) -> tuple | None:
    if _spread_edge(x)[1] or not _spread_edge(x + step)[0]:
        return jax.device_get(_cone(x, *args))
    return None


def _fit(plan: dict, x: np.ndarray, *, tol: float, max_steps: int, log: Callable = lambda msg: None,
         callback: Callable | None = None, covariance: bool = False, fraction_start: bool = False,
         measured: bool = False, local_start: bool = False, secants: int = 16,
         inverse: tuple | None = None, crossing_step: bool = False, margin_steps: int = 0,
         limit_clip: bool = True) -> dict:  # fmt: skip
    """Fit the known simulation model jointly from raw sparse counts. Test stationarity at the boundary too."""
    if x.ndim != 2 or x.shape[1] not in (10, 16) or len(x) != plan["entries"]:
        raise ValueError("expected one central lattice per population with optional full rotation covariance")

    if (fraction_start or local_start) and x.shape[1] != 10:
        raise ValueError("the light-fraction predictor requires a fixed spread")

    def normal(h: jax.Array, score: jax.Array) -> tuple:
        return h, score

    if margin_steps < 0 or (margin_steps and crossing_step):
        raise ValueError("use at most one crossing proposal and a nonnegative correction budget")

    def propose(z: np.ndarray, step: jax.Array, b: jax.Array, factors: tuple) -> tuple:
        data = plan["data"][0], plan["data"][2], plan["geom"]
        if margin_steps:
            return _margin_step(z, step, b, factors, *data, limit=margin_steps, limit_clip=limit_clip)
        return _crossing_step(z, step, b, *data)

    adjust = _constrain if x.shape[1] == 16 else None
    with float64():
        result = _iterate._minimise(
            x, partial(_evaluate, plan), normal, tol, max_steps, log, callback, _valid, adjust, plan["cells"],
            keep_factors=covariance, screen=True, fraction_start=fraction_start, measured=measured,
            local_start=local_start, secants=secants, inverse=inverse,
            propose=propose if crossing_step or margin_steps else None,
        )
    result["boundary"] = x.shape[1] == 16 and _spread_edge(result["x"])[1]
    # The central lattice alone determines the simulator's strain. S has a different physical meaning from D.
    central = np.pad(result["x"][:, :10], ((0, 0), (0, 6)))
    with float64():
        q, e = map(np.asarray, _iterate._readout(jnp.asarray(central)))
    result["valid"] = result["converged"] and bool(np.isfinite(e).all() and np.isfinite(q).all())
    factors = result.pop("factors", None)
    if result["valid"]:
        result.update(Q=q, strain=e)
        if covariance and not result["boundary"]:
            log("estimating covariance from whole frames")
            result["cov"], result["param_cov"] = _covariances(plan, result, factors)
    return result


@partial(jax.jit, static_argnames=("n", "n_frames"))
def _scores(jac: jax.Array, pop: jax.Array, cells: jax.Array, frame: jax.Array, mu: jax.Array, score: jax.Array,
            n: int, n_frames: int) -> jax.Array:  # fmt: skip
    """Sum the score in each independent acquisition frame before forming any outer product."""
    out = jnp.zeros((n_frames, n, jac.shape[-1]), jac.dtype)
    gradient = jac[:len(cells)] / jnp.where(mu[cells] > 0, mu[cells], 1)[:, None]
    out = out.at[frame[cells], pop].add(gradient * score[cells, None])
    return out.reshape(n_frames, -1)


@jax.jit
def _frame_parts(total: jax.Array, near: jax.Array) -> tuple:
    """Separate responses to two pixel sets within the same frames (:eq:`rf-profile-frame-parts`)."""
    far = total - near
    mixed = near.swapaxes(1, 2) @ far
    return near.swapaxes(1, 2) @ near, far.swapaxes(1, 2) @ far, mixed + mixed.swapaxes(1, 2)


@jax.jit
def _uncertainty(x: jax.Array, factors: tuple, frames: jax.Array) -> tuple:
    """Apply the joint inverse before reducing a row of frame scores (:eq:`rf-profile-row`)."""
    d, lam, u = factors
    dx = (u @ ((u.T @ (frames.T / d[:, None])) / lam[:, None])) / d[:, None]
    read = _frame_readout(x, dx)
    dx = dx.reshape(*x.shape, -1)
    return read.swapaxes(1, 2) @ read, dx @ dx.swapaxes(1, 2)


def _frame_readout(x: jax.Array, dx: jax.Array) -> jax.Array:
    """Read the central response for either the spectral or the triangular solve."""
    dx = dx.reshape(*x.shape, -1)
    central = jnp.pad(x[:, :10], ((0, 0), (0, 6)))
    dc = jnp.pad(dx[:, :10], ((0, 0), (0, 6), (0, 0)))
    return _iterate._readout_probes(central, dc.swapaxes(1, 2))


def _covariances(plan: dict, result: dict, factors: tuple) -> tuple:
    """Estimate rotation and strain covariance, and raw parameter covariance, per population."""
    if not result["valid"] or result["boundary"]:
        raise ValueError("frame covariance requires a valid interior stationary solution")
    with float64():
        x = jnp.asarray(result["x"])
        cov = jnp.zeros((len(x), 9, 9), x.dtype)
        raw = jnp.zeros((len(x), x.shape[1], x.shape[1]), x.dtype)
        for frames in _frame_scores(plan, x):
            da, db = _uncertainty(x, factors, frames)
            cov, raw = cov + da, raw + db
        return jax.device_get((cov, raw))
