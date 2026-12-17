"""Read truncated reciprocal-space windows from sparse detector cells, one scan row at a time."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import partial, reduce
from itertools import groupby
from operator import add, itemgetter

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.fwd import render
from anri.geom.detector import det_to_lab
from anri.io import imaged11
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


@jax.jit
def _read_block(
    block: jax.Array,
    geom: dict,
    grid: tuple,
    reach2: jax.Array,
    signs: jax.Array | None = None,
) -> jax.Array:
    slow, fast, omega, value, count = block[:5]
    recording = len(block) == 7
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
    cols = 20 + 5 * (int(recording) + (0 if signs is None else signs.shape[1]))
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
        if recording or signs is not None:
            raw = jnp.where(count[cell] > 0, count[cell], 1)
            variance = raw
            extra = []
            if recording:
                # The last column is always the fixed deficit. The monitor enters only through value.
                variance = block[6, cell]
                terms = jnp.concatenate((terms[:, :5], terms[:, 5:] * (variance / raw)[:, None]), axis=1)
                extra.append((block[5, cell] / raw)[:, None])
            if signs is not None:
                # One sign per photon-counting cell, shared across every receiving window.
                scale = jnp.sqrt(variance) / raw if recording else 1 / jnp.sqrt(raw)
                extra.insert(0, scale[:, None] * signs[cell])
            p = terms[:, :5, None] * jnp.concatenate(extra, axis=1)[:, None, :]
            terms = jnp.concatenate((terms, p.reshape(len(cell), -1)), axis=1)
        if len(slow) > 10_000:
            return total + _segment(ids, terms, n)
        return total.at[jnp.where(ids >= 0, ids, n)].add(terms, mode="drop")

    return jax.lax.fori_loop(0, (ends[-1] + size - 1) // size, visit, jnp.zeros((n, cols), g.dtype))


def _row_chunks(chunks: Iterable[tuple], n_rows: int, recording: bool = False) -> Iterator[tuple]:
    """Group each incoming chunk by scan row, retaining the file order within each row."""
    for item in chunks:
        extra = ()
        if recording:
            chunk, count, missing, variance = item
            extra = (missing, variance)
        elif len(item) == 2:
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
        fields = tuple(np.asarray(x) for x in (slow, fast, omega, value, count, *extra))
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


def _cell_blocks(parts: Iterable[tuple], size: int, recording: bool = False) -> Iterator[np.ndarray]:
    """Pack successive chunks of this row into fixed blocks, padding only the last."""
    block = np.empty((7 if recording else 5, size), np.float64)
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


def map_statistics(
    chunks: Iterable[tuple], geom: dict, system: dict, n_rows: int, reach: float = 6, block_size: int = 65536,
) -> tuple:
    """Read each distinct window's five statistics and within-window plug-in Poisson covariance.

    Supply the fixed window arrays ``wrow`` (sorted), ``wbranch``, ``centre`` and ``wcov``
    in ``system``. Only cells of the same row and branch within ``reach`` Mahalanobis
    widths contribute. Negative scan rows are skipped. Individual chunks can mix or revisit rows.

    An unscaled chunk is (slow, fast, omega, row, count) with positions in float64. For monitor-scaled data supply (chunk, raw_count), where the chunk's last array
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

    """
    return _statistics(chunks, geom, system, n_rows, reach, block_size)[:2]


def _statistics(chunks: Iterable[tuple], geom: dict, system: dict, n_rows: int, reach: float, block_size: int, *,
                n_probes: int = 0, seed: int = 0, recording: bool = False) -> tuple:  # fmt: skip
    """Read the data and optionally their shared sign probes in the same pass (:eq:`rf-probe-cells`).

    Reuse the seed, stream and block size for the paired width check. Every row consumes
    the same random numbers even when one width has no windows there.
    For :eq:`rf-frozen-loss`, pass (normalised chunk, raw light, raw deficit, recorded variance)
    and set recording. A fourth output then holds the predicted deficit in the observation units.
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
    probes = np.zeros((len(rows), 5, n_probes + int(recording)))
    rng = np.random.default_rng(seed)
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
        for r, parts in groupby(_row_chunks(chunks, n_rows, recording), key=itemgetter(0)):
            a, b = bounds[r : r + 2]
            if a == b and not n_probes:
                continue
            grid = None if a == b else jax.device_put(_row_grid(centres[a:b], covs[a:b], branch[a:b], reach))
            stack: list = []
            for block in _cell_blocks(parts, block_size, recording):
                signs = None
                if n_probes:
                    signs = 2 * rng.integers(0, 2, (block_size, n_probes), dtype=np.int8) - 1
                if grid is not None:
                    _add_partial(stack, _read_block(block, reading, grid, np.float64(reach**2), signs))
            if a == b:
                continue
            # A row contiguous in the file retains only its final sum. A revisited row
            # keeps a second binary tree over visits, irrespective of how chunks were split.
            current = np.asarray(_total(stack))[: b - a]
            if seen[r]:
                if r not in stacks:
                    first = np.column_stack((stats[a:b], var[a:b, i, j], probes[a:b].reshape(b - a, -1)))
                    stacks[r] = [first]
                _add_partial(stacks[r], current.copy())
                current = _total(stacks[r])
            seen[r] = True
            stats[a:b] = current[:, :5]
            var[a:b, i, j] = var[a:b, j, i] = current[:, 5:20]

            probes[a:b] = current[:, 20:].reshape(b - a, 5, probes.shape[-1])

    if recording:
        return stats, var, probes[..., :n_probes], probes[..., -1]
    return stats, var, probes


@partial(jax.jit, static_argnames=("cut", "pixels_in_spot"))
def _loss(light: jax.Array, cut: int, pixels_in_spot: int) -> jax.Array:
    """Return deficit and recorded variance in raw photons at the given prediction."""
    if pixels_in_spot == 1:
        light = jnp.broadcast_to(light[:, None, None], (len(light), 5, 5))
    mean, variance = imaged11.recorded_moments(light, cut, pixels_in_spot)
    raw = light[:, 2, 2]
    return jnp.stack([raw - jnp.clip(mean, 0, raw), jnp.maximum(variance, 0)])


def _recording_chunks(predictions: Iterable[tuple], scan: dict, cut: int, pixels_in_spot: int,
                      block_size: int) -> Iterator:  # fmt: skip
    """Read one complete prediction per row, adding overlaps before modelling the cut (:eq:`rf-frozen-loss`).

    Each input is (row number, frame indices, flat pixel indices, total raw expected light).
    Neighbours must be available even across block boundaries. Cells absent from the *prediction*
    have zero predicted light. No such inference is made from absent measurements.
    """
    if not isinstance(cut, (int, np.integer)) or cut < 0 or pixels_in_spot not in (1, 2, 3):
        raise ValueError("use a nonnegative integer cut and a group size from one to three")
    for row, frame, pixel, lam in predictions:
        if np.any(~np.isfinite(lam) | (lam < 0)):
            raise ValueError("invalid expected light")
        omega = scan["omega"][row]
        flux = scan["flux"][row] if "flux" in scan else np.ones_like(omega)
        slow, fast = np.divmod(pixel, scan["det_shape"][1])
        # A tiny predicted count still contributes to the complete-light statistics.
        # Only the recorded moments can be neglected here (rf-pilot-tail).
        if cut or pixels_in_spot > 1:
            threshold = 2.**-((52 + cut - 1) // cut) if cut else 0.
            active = np.flatnonzero(lam > threshold)
            values = lam[active]
            if pixels_in_spot > 1:
                values = imaged11.neighbourhoods(frame[active], pixel[active], values, scan["det_shape"])
            loss = np.asarray(lam, float).copy()
            var = np.zeros(len(lam))
            for begin in range(0, len(active), block_size):
                take = slice(begin, begin + block_size)
                index = active[take]
                buf = np.zeros((block_size, *values.shape[1:]), dtype=float)
                buf[:len(index)] = values[take]
                loss[index], var[index] = np.asarray(_loss(buf, cut, pixels_in_spot))[:, :len(index)]
        else:
            loss, var = np.zeros_like(lam), lam
        for begin in range(0, len(lam), block_size):
            take = slice(begin, begin + block_size)
            raw = lam[take]
            deficit, variance = loss[take], var[take]
            f = frame[take]
            chunk = slow[take], fast[take], omega[f], np.full(len(f), row), raw / flux[f]
            yield chunk, raw, deficit, variance


def _predictions(entries: dict, scan: dict, geom: dict, window: tuple, max_frames: int, batch: int) -> Iterator:
    """Render the index once per row with the same frame and exposure definitions as the scan."""
    populations = {k: entries[k] for k in ("pos", "ubi", "density", "sig_rot")}
    for i, (omega, dty) in enumerate(zip(scan["omega"], scan["dty"])):
        exposure = scan["flux"][i] if "flux" in scan else None
        edges = scan["omega_range"][i] if "omega_range" in scan else None
        row = render.make_row(omega, dty, transmission=exposure, omega_range=edges)
        frame, pixel, lam, _ = render.render_row(
            populations, scan["hkls"], scan["f2"], geom, row, scan["det_shape"], window,
            batch=batch, select_chunk=16384, min_value=0., max_frames=max_frames,
        )
        yield i, frame, pixel, lam
