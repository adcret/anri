"""Read truncated reciprocal-space windows from sparse detector cells, one scan row at a time."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import partial, reduce
from itertools import groupby
from operator import add, itemgetter
from tempfile import TemporaryFile

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.geom.detector import det_to_lab
from anri.maths.utils import float64

from . import moments


def branch_of(g_lab: ArrayLike, geom: dict) -> jax.Array:
    """Return renderer branch 0 (+etasign) or 1 (-etasign) for lab vectors [..., 3].

    The Ewald derivative has the sign of g_lab dotted with beam cross scanned axis
    (:eq:`dif-omega-harmonic`). An outgoing ray gives the same sign since the beam
    lies in the separating plane. Exactly on that plane the branches meet; return 0.
    """
    with float64():
        axis = jnp.asarray(geom["frame"]["R_L"], jnp.float64)[:, 2]
        normal = jnp.cross(jnp.asarray(geom["k_in_lab"], jnp.float64), axis)
        return (jnp.asarray(g_lab, jnp.float64) @ normal < 0).astype(jnp.int32)


def _capacity(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


_PROBE_BYTES = 512 << 20
_SIDE = 1 << 20  # Three 20-bit grid coordinates and one branch bit fit in int64.
_UPPER = np.triu_indices(5)


def _key(xyz: np.ndarray | jax.Array, branch: np.ndarray | jax.Array) -> np.ndarray | jax.Array:
    x, y, z = xyz.T
    return (((x * _SIDE + y) * _SIDE + z) * 2) + branch


def _row_grid(centre: np.ndarray, wcov: np.ndarray, branch: np.ndarray, reach: float) -> tuple:
    """Index the windows' bounding balls in two grids sharing one origin and edge."""
    if not np.isfinite(centre).all() or np.any(np.all(centre == 0, axis=1)):
        raise ValueError("window centres must be finite and nonzero")
    if not np.isfinite(wcov).all() or not np.array_equal(wcov, wcov.swapaxes(-1, -2)):
        raise ValueError("window covariances must be finite and symmetric")
    whitener = np.linalg.inv(np.linalg.cholesky(wcov))
    origin = centre.min(axis=0)
    local = centre - origin
    sd = np.sqrt(np.linalg.eigvalsh(wcov)[:, -1])
    # Allow for the one-cell halo at both ends, even for arbitrarily narrow windows.
    edge = max((reach or 1.0) * sd.max(), local.max() / (_SIDE - 4))
    u = local / edge + 1
    base = np.floor(u).astype(np.int64)
    radius = (reach * sd / edge)[:, None]
    lo = np.floor(np.nextafter(u - radius, -np.inf))
    hi = np.floor(np.nextafter(u + radius, np.inf))
    # At most 27 cells per ball. Keep the bounding box; the kernel tests the exact ellipsoid.
    keys, entries = [], []
    for offset in np.ndindex(3, 3, 3):
        xyz = base + (np.asarray(offset) - 1)
        idx = np.flatnonzero(np.all((lo <= xyz) & (xyz <= hi), axis=1))
        keys.append(_key(xyz[idx], branch[idx]))
        entries.append(idx.astype(np.int32))
    key = np.concatenate(keys)
    order = np.argsort(key, kind="stable")
    unique, first = np.unique(key[order], return_index=True)
    nk = _capacity(len(unique))
    # Compressed buckets. A single crowded bin must not multiply every
    # cell's work (and every sign probe) by the longest candidate list.
    ptr = np.full(nk + 1, len(order), np.int64)
    ptr[:len(first)] = first
    ids = np.full(_capacity(len(order)), -1, np.int32)
    ids[:len(order)] = np.concatenate(entries)[order]
    table = ptr, ids
    keys_padded = np.concatenate((unique, (1 << 62) + np.arange(nk - len(unique), dtype=np.int64)))
    pad = _capacity(len(centre)) - len(centre)
    return (
        origin,
        edge,
        keys_padded,
        table,
        np.pad(centre, ((0, pad), (0, 0)), mode="edge"),
        np.pad(whitener, ((0, pad), (0, 0), (0, 0)), mode="edge"),
    )


def _terms(
    g: jax.Array, corrected: jax.Array, count: jax.Array, centre: jax.Array, whitener: jax.Array, reach2: jax.Array
) -> jax.Array:
    d = whitener @ (g - centre)
    distance2 = d @ d
    # One unit-weight cell reads precisely the five rf-round features.
    unit = jnp.ones(1, g.dtype)
    f = moments.window_statistics(g[None], unit, centre, unit)
    total = jnp.where((distance2 <= reach2) & (count > 0), jnp.exp(-0.5 * distance2) * corrected, 0.0)
    variance = total * (total / jnp.where(count > 0, count, 1.0))
    i, j = _UPPER
    return jnp.concatenate((total * f, variance * (f[i] * f[j])))


def _segment(ids: jax.Array, terms: jax.Array, n: int) -> jax.Array:
    # Sorted runs let a binary scan sum each window's cells (rf-round R3).
    order = jnp.argsort(ids)
    ids, terms = ids[order], terms[order]

    def combine(left: tuple, right: tuple) -> tuple:
        i, a = left
        j, b = right
        return j, jnp.where((i == j)[..., None], a + b, b)

    _, terms = jax.lax.associative_scan(combine, (ids, terms))
    end = jnp.append(ids[1:] != ids[:-1], True)
    ids = jnp.where(end, ids, -1)
    return jax.ops.segment_sum(terms, ids, n)


def cell_signs(slow: ArrayLike, fast: ArrayLike, omega: ArrayLike, row: int, probes: int, seed: int = 0) -> jax.Array:
    """Return [cells, probes] independent signs, +1 or -1, fixed by each cell's (row, slow, fast, omega) and the seed.

    A SplitMix64 hash of the cell's identity and the probe index: the same cell gets the same signs in any chunking.
    """
    with float64():
        stream = np.uint64((int(row) * 1_000_003 + int(seed)) & 0xFFFFFFFFFFFF)
        return _signs(*(jnp.asarray(a, jnp.float64) for a in (slow, fast, omega)), jnp.uint64(stream), probes)


@partial(jax.jit, static_argnames="probes")
def _signs(slow: jax.Array, fast: jax.Array, omega: jax.Array, stream: jax.Array, probes: int) -> jax.Array:
    bits = jax.lax.bitcast_convert_type(omega, jnp.uint64)
    cell = (slow.astype(jnp.uint64) << jnp.uint64(32)) ^ fast.astype(jnp.uint64)
    x = _mix(_mix(cell ^ _mix(bits)) ^ stream)
    q = jnp.arange(probes, dtype=jnp.uint64) * jnp.uint64(0x9E3779B97F4A7C15)
    h = _mix(x[:, None] ^ q[None, :])
    return 1.0 - 2.0 * (h >> jnp.uint64(63)).astype(jnp.float64)


def _mix(x: jax.Array) -> jax.Array:
    x = (x ^ (x >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
    return x ^ (x >> jnp.uint64(31))


@jax.jit
def _read_block(
    block: jax.Array,
    geom: dict,
    grid: tuple,
    reach2: jax.Array,
    signs: jax.Array | None = None,
) -> jax.Array:
    slow, fast, omega, value, count = block
    origin, edge, keys, table, centre, whitener = grid
    g, v = moments.cell_readings(slow, fast, omega, value, geom)
    det = (geom["det_trans"], geom["beam_cen_shift"], geom["x_distance_shift"])
    ray = jax.vmap(det_to_lab, (0, 0, None, None, None))(slow, fast, *det)
    xyz = jnp.clip(jnp.floor((g - origin) / edge + 1), 0, _SIDE - 1).astype(jnp.int64)
    key = _key(xyz, branch_of(ray, geom))
    pos = jnp.minimum(jnp.searchsorted(keys, key), keys.size - 1)
    ptr, table_ids = table
    begin = ptr[pos]
    lengths = jnp.where((keys[pos] == key) & (count > 0), ptr[pos + 1] - begin, 0)
    ends = jnp.cumsum(lengths)
    n = len(centre)
    probes = 0 if signs is None else signs.shape[1]
    cols = 20 + 5 * probes
    size = min(len(slow) * n, 65536, max(1, (1 << 22) // cols))
    lane = jnp.arange(size)

    def visit(i: jax.Array, total: jax.Array) -> jax.Array:
        pair = i * size + lane
        cell = jnp.minimum(jnp.searchsorted(ends, pair, side="right"), len(slow) - 1)
        offset = pair - (ends[cell] - lengths[cell])
        slot = jnp.minimum(begin[cell] + offset, len(table_ids) - 1)
        ids = jnp.where(pair < ends[-1], table_ids[slot], -1)
        safe = jnp.maximum(ids, 0)
        terms = jax.vmap(_terms, (0, 0, 0, 0, 0, None))(
            g[cell], v[cell], count[cell], centre[safe], whitener[safe], reach2
        )
        if signs is not None:
            scale = jax.lax.rsqrt(jnp.where(count[cell] > 0, count[cell], 1.0))
            sample = terms[:, :5, None] * scale[:, None, None] * signs[cell, None, :]
            terms = jnp.concatenate((terms, sample.reshape(size, -1)), axis=-1)
        if len(slow) > 10_000:
            return total + _segment(ids, terms, n)
        return total.at[jnp.where(ids >= 0, ids, n)].add(terms, mode="drop")

    return jax.lax.fori_loop(0, (ends[-1] + size - 1) // size, visit, jnp.zeros((n, cols), g.dtype))


def _row_chunks(chunks: Iterable[tuple], n_rows: int) -> Iterator[tuple]:
    """Group each incoming chunk by scan row, retaining the file order within each row."""
    for item in chunks:
        if len(item) == 2:
            chunk, count = item
        else:
            chunk, count = item, item[-1]
        slow, fast, omega, row, value = chunk
        row, count = np.asarray(row), np.asarray(count)
        if count.shape != row.shape or np.any(count < 0):
            raise ValueError("supply one nonnegative raw count per cell")
        if not row.size:
            continue
        if row.max() >= n_rows:
            raise ValueError("scan row exceeds n_rows")
        fields = tuple(np.asarray(x) for x in (slow, fast, omega, value, count))
        if np.all(row == row[0]):
            if row[0] >= 0:
                yield int(row[0]), fields
            continue
        order = np.argsort(row, kind="stable")
        sorted_rows = row[order]
        for idx in np.split(order, np.flatnonzero(sorted_rows[1:] != sorted_rows[:-1]) + 1):
            r = int(row[idx[0]])
            if r >= 0:
                yield r, tuple(x[idx] for x in fields)


def _cell_blocks(parts: Iterable[tuple], size: int) -> Iterator[np.ndarray]:
    """Pack successive chunks of this row into fixed blocks, padding only the last."""
    block = np.empty((5, size), np.float64)
    used = 0
    for _, fields in parts:
        start = 0
        while start < len(fields[0]):
            n = min(size - used, len(fields[0]) - start)
            for dest, source in zip(block, fields):
                dest[used : used + n] = source[start : start + n]
            start += n
            used += n
            if used == size:
                yield block
                block = np.empty_like(block)  # a dispatched block can still be in use
                used = 0
    if used:
        block[:3, used:] = block[:3, :1]
        block[3:, used:] = 0.0
        yield block


def _add_partial(stack: list, current: jax.Array | np.ndarray) -> None:
    """Combine equally deep sums by binary carry."""
    for level, previous in enumerate(stack):
        if previous is None:
            stack[level] = current
            return
        current = previous + current
        stack[level] = None
    stack.append(current)


def _total(stack: list) -> jax.Array | np.ndarray:
    return reduce(add, (part for part in stack if part is not None))


def _sample_buffer(shape: tuple) -> np.ndarray:
    """Back large probe sets by temporary storage, released with the last view."""
    if 8 * np.prod(shape) <= _PROBE_BYTES:
        return np.zeros(shape)
    with TemporaryFile() as file:
        return np.memmap(file, dtype=np.float64, mode="w+", shape=shape)


def map_statistics(
    chunks: Iterable[tuple], geom: dict, system: dict, n_rows: int, reach: float = 6, block_size: int = 65536,
    probes: int = 0, seed: int = 0,
) -> tuple:
    """Read each distinct window's five statistics and within-window plug-in Poisson covariance.

    Supply the fixed window arrays ``wrow`` (sorted), ``wbranch``, ``centre`` and ``wcov``
    in ``system``. Only cells of the same row and branch within ``reach`` Mahalanobis
    widths contribute. Negative scan rows are skipped. Individual chunks can mix or revisit rows.

    An unscaled :func:`anri.io.imaged11.stream_sparse` chunk is (slow, fast, omega, row, count)
    in float64. For monitor-scaled data supply (chunk, raw_count), where the chunk's last array
    is the scaled value and raw_count holds the original recorded counts in identical cell order.
    For example, pair the monitored chunks with the count arrays from an unmonitored
    stream read with the same chunk size and selection.

    For raw count N > 0 and corrected value v = value / LP, one photon contributes
    a = phi * (v / N) * f, with Gaussian weight phi and the five features f of :eq:`rf-round`.
    The outputs sum N * a and N * outer(a, a), respectively. A zero count contributes zero.
    They have shapes [windows, 5] and [windows, 5, 5], both float64. The covariance
    assumes independent Poisson cells and returns the diagonal window blocks of :eq:`rf-box-cov`.

    Cell blocks are padded. Candidate pairs stream through bounded tiles of the occupied
    hash buckets. Row sums stay on device until their single final transfer.

    With ``probes`` > 0 a third output [windows, 5, probes] holds noise samples whose covariance is the full
    covariance of the statistics, between windows that share cells too (:eq:`rf-cell-probes`); the signs are
    :func:`cell_signs` of each cell with ``seed``.
    """
    if n_rows < 1 or block_size < 1 or not np.isfinite(reach) or reach < 0:
        raise ValueError("n_rows and block_size must be positive and reach finite and nonnegative")
    rows = np.asarray(system["wrow"])
    if np.any(rows[1:] < rows[:-1]) or np.any((rows < 0) | (rows >= n_rows)):
        raise ValueError("system rows must be sorted and in range")
    bounds = np.searchsorted(rows, np.arange(n_rows + 1))
    branch = np.asarray(system["wbranch"])
    centres, covs = np.asarray(system["centre"], np.float64), np.asarray(system["wcov"], np.float64)
    if branch.shape != rows.shape or centres.shape != (len(rows), 3) or covs.shape != (len(rows), 3, 3):
        raise ValueError("supply one branch, centre and covariance per window")
    if np.any((branch != 0) & (branch != 1)):
        raise ValueError("invalid window branch")
    branch = branch.astype(np.int32, copy=False)

    # Carry pairs of equally deep block sums, also for rows revisited later in the stream.
    stats = np.zeros((len(rows), 5))
    var = np.zeros((len(rows), 5, 5))
    noise = _sample_buffer((len(rows), 5, probes))
    i, j = _UPPER
    # Keep the first visit in the output itself. Only revisited rows need
    # additional partial sums on the host.
    seen = np.zeros(n_rows, bool)
    stacks: dict[int, list] = {}
    with float64():
        reading: dict = {
            k: jnp.asarray(geom[k], jnp.float64)
            for k in ("det_trans", "beam_cen_shift", "x_distance_shift", "k_in_lab", "pol_factor", "wavelength")
        }
        reading["frame"] = {k: jnp.asarray(geom["frame"][k], jnp.float64) for k in ("R_L", "R_A")}
        for r, parts in groupby(_row_chunks(chunks, n_rows), key=itemgetter(0)):
            a, b = bounds[r : r + 2]
            if a == b:
                continue
            grid = jax.device_put(_row_grid(centres[a:b], covs[a:b], branch[a:b], reach))
            stack: list = []
            for block in _cell_blocks(parts, block_size):
                signs = cell_signs(block[0], block[1], block[2], r, probes, seed) if probes else None
                _add_partial(stack, _read_block(block, reading, grid, np.float64(reach**2), signs))
            # A row contiguous in the file retains only its final sum. A revisited row
            # keeps a second binary tree over visits, irrespective of how chunks were split.
            current = np.asarray(_total(stack))[: b - a]
            if seen[r]:
                if r not in stacks:
                    first = np.column_stack((stats[a:b], var[a:b, i, j], noise[a:b].reshape(b - a, -1)))
                    stacks[r] = [first]
                _add_partial(stacks[r], current.copy())
                current = _total(stacks[r])
            seen[r] = True
            stats[a:b] = current[:, :5]
            var[a:b, i, j] = var[a:b, j, i] = current[:, 5:20]
            if probes:
                noise[a:b] = current[:, 20:].reshape(-1, 5, probes)

        return (stats, var, noise) if probes else (stats, var)
