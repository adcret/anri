"""Expected cut and connected-group losses in the map refiner's fixed measurement windows."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd import render
from anri.fwd.render import make_row, render_phases, to_device
from anri.geom.beam import beam_basis
from anri.geom.detector import detector_basis_vectors_lab
from anri.geom.gonio import nearest_omega, scan_rotation
from anri.io.imaged11 import recorded_moments, sorted_neighbourhoods
from anri.maths.utils import float64
from anri.refine import catalogue, reading


@jax.jit
def _box_cut(centre: jax.Array, sd: jax.Array, omega: jax.Array, scale: jax.Array, frame: dict,
             beam: jax.Array, wavelength: float, pol: float, reach: float, kappa: float,
             expansion: float, span: jax.Array, pixels: int) -> jax.Array:  # fmt: skip
    """Envelope of all Gaussian cell weights, one scan row at a time (rf-box-cut)."""
    unit = beam / jnp.linalg.norm(beam)
    incident = jax.vmap(lambda angle: scan_rotation(frame, angle).T @ unit)(omega)

    def one(args: tuple) -> jax.Array:
        c, s = args
        a = wavelength * s
        r = jnp.linalg.norm(incident + wavelength * c, axis=1)
        z = (r - 1) / a
        h = 2 * a * expansion / jnp.sqrt(jnp.where(r > 0, r, 1))
        count = span.prod() + jnp.sqrt(jnp.pi / 2) * span.sum() * h + 2 * h**2
        area = jnp.where(r > 0, jnp.minimum(pixels, count), pixels)
        mass = kappa * jnp.sum(scale * area * jnp.exp(-0.5 * z**2))
        length = jnp.linalg.norm(c)
        u = reach * s / length
        q = wavelength * (length + reach * s)
        p = jnp.maximum((1 - jnp.abs(pol)) / 2, jnp.maximum(0, 1 - q**2 / 2) ** 2)
        features = jnp.array([1, u, u, u, 2 * u + u**2])
        return jnp.where(p > 0, mass * jnp.minimum(1, q) * features / p, jnp.inf)

    # Keep windows times frames bounded even for long scans.
    return jax.lax.map(lambda pair: jax.vmap(one)(pair), (centre, sd))


def cut_bound(system: dict, scan: dict, geom: dict, reach: float) -> np.ndarray:
    """Absolute raw-cut bias bounds [windows, 5] before whitening (:eq:`rf-box-cut`).

    Supply the fixed catalogue, its scan including the raw cut and optional
    monitor_scale, and the reading geometry including any spatial offsets.
    Group loss and selection of the catalogue are separate.
    """
    cut = int(scan.get("cut", 0))
    result = np.zeros((len(system["centre"]), 5))
    if not cut or not len(result):
        return result
    phi = (1 + np.sqrt(5)) / 2
    kappa = {1: np.exp(-1.0), 2: phi**3 * np.exp(-phi)}.get(cut, float(cut))
    shape = np.asarray(scan["det_shape"])
    dx, dy = geom.get("spatial", (0.0, 0.0))
    low = np.array([np.min(dy), np.min(dx)], float)
    high = np.array([np.max(dy), np.max(dx)], float)
    corners = np.where(list(np.ndindex(2, 2)), shape - 1 + high, low)
    with float64():
        det = (jnp.asarray(geom[k], jnp.float64) for k in ("det_trans", "beam_cen_shift", "x_distance_shift"))
        slow, fast, origin = np.asarray(detector_basis_vectors_lab(*det))
        steps = np.stack((slow, fast))
        normal = np.cross(slow, fast)
        height = abs(normal @ origin) / np.linalg.norm(normal)
        distance2 = np.sum((origin + corners @ steps) ** 2, axis=1).max()
        expansion = distance2 / (height * np.linalg.svd(steps, compute_uv=False).min())
        frame = {k: np.asarray(geom["frame"][k], float) for k in ("R_L", "R_A")}
        beam = np.asarray(geom["k_in_lab"], float)
        omega = np.asarray(scan["omega"], float)
        scale = np.broadcast_to(np.asarray(scan.get("monitor_scale", 1.0), float), omega.shape)
        args = (
            frame,
            beam,
            float(geom["wavelength"]),
            float(geom["pol_factor"]),
            float(reach),
            float(kappa),
            float(expansion),
            1 + high - low,
            int(shape.prod()),
        )
        rows = np.asarray(system["wrow"])
        size = min(8192, 1 << (len(rows) - 1).bit_length())
        width = min(128, size)
        for start in range(0, len(rows), size):
            stop = min(start + size, len(rows))
            ids = np.arange(start, stop)
            sd = np.sqrt(np.linalg.eigvalsh(system["wcov"][start:stop])[:, -1])
            for row in np.unique(rows[start:stop]):
                take = ids[rows[start:stop] == row]
                padded = np.pad(take, (0, size - len(take)), mode="edge").reshape(-1, width)
                block = _box_cut(system["centre"][padded], sd[padded - start], omega[row], scale[row], *args)
                result[take] = np.asarray(block).reshape(-1, 5)[: len(take)]
    return result


@partial(jax.jit, static_argnames=("cut", "pixels_in_spot", "variance"))
def _read_losses(cells: jax.Array, light: jax.Array, geom: dict, grid: tuple, reach2: float,
                 cut: float, pixels_in_spot: int, variance: bool = False) -> jax.Array:  # fmt: skip
    """Accumulate the missing five features and complete model count in the same fixed windows.

    With ``variance``, also the 15 upper-triangle terms of each window's statistics' variance at this light,
    sum_p F_kp F_lp Var(r_p) (:eq:`rf-box-cov` with C diagonal, Var(r_p) from :eq:`rec-expected`).
    """
    coords, scale = cells[:3], cells[3]
    if "spatial" in geom:
        slow, fast = coords[:2].astype(jnp.int32)
        dx, dy = geom["spatial"]
        coords = coords.at[0].add(dy[slow, fast]).at[1].add(dx[slow, fast])
    lam = light[:, 2, 2]
    recorded, spread = recorded_moments(light, cut, pixels_in_spot)
    lost = reading._read_block(jnp.vstack((coords, (lam - recorded) * scale, lam)), geom, grid, reach2)
    full = reading._read_block(jnp.vstack((coords, lam * scale, lam)), geom, grid, reach2)
    columns = (lost[:, :5], full[:, 0:1])
    if variance:
        # One unit-count reading of sd * scale gives (phi * u * sd)^2 f f^T per cell: u^2 Var(r_p) in the window.
        sd = jnp.sqrt(jnp.maximum(spread, 0))
        noise = reading._read_block(jnp.vstack((coords, sd * scale, (sd > 0).astype(lam.dtype))), geom, grid, reach2)
        columns += (noise[:, 5:20],)
    return jnp.concatenate(columns, axis=1)


@partial(jax.jit, static_argnames=("shape", "size", "cut", "pixels_in_spot", "variance"))
def _read_slice(key: jax.Array, light: jax.Array, cells: jax.Array, start: jax.Array, geom: dict, grid: tuple,
                reach2: float, shape: tuple, size: int, cut: float, pixels_in_spot: int,
                variance: bool = False) -> jax.Array:  # fmt: skip
    """:func:`_read_losses` of the cells start to start + size of a chunk sorted by key, gathered on the device."""
    patches = sorted_neighbourhoods(key, light, start + jnp.arange(size), shape)
    coords = jax.lax.dynamic_slice(cells, (jnp.zeros_like(start), start), (cells.shape[0], size))
    return _read_losses(coords, patches, geom, grid, reach2, cut, pixels_in_spot, variance)


@partial(jax.jit, static_argnames=("cut", "variance"))
def _single_pixels(block: jax.Array, geom: dict, grid: tuple, reach2: float, cut: float,
                   variance: bool = False) -> jax.Array:  # fmt: skip
    """Read a cut using only the central pixel."""
    light = jnp.broadcast_to(block[4, :, None, None], (block.shape[1], 5, 5))
    return _read_losses(block[:4], light, geom, grid, reach2, cut, 1, variance)


def _chunk_arrays(frame: np.ndarray, pixel: np.ndarray, light: np.ndarray, cells: tuple, shape: tuple,
                  size: int) -> tuple:  # fmt: skip
    """Put the chunk's sorted keys, light and cells on the device, padded to size x a power of 2 (few compiles).

    Padding cells take keys past every cell's neighbours and no light, so they read nothing.
    """
    key = frame.astype(np.int64) * (shape[0] * shape[1]) + pixel
    order = np.argsort(key, kind="stable") if np.any(key[1:] < key[:-1]) else slice(None)
    n = len(key)
    total = size * (1 << (-(-n // size) - 1).bit_length())
    k = np.full(total, int(key.max()) + 2**40, np.int64)  # past every cell's neighbours
    k[:n] = key[order]
    lam = np.zeros(total, light.dtype)
    lam[:n] = light[order]
    c = np.stack([x[order] for x in cells])
    c = np.pad(c, ((0, 0), (0, total - n)), mode="edge")
    return jax.device_put((k, lam, c))


@jax.jit
def _project(ids: jax.Array, ent: dict, hkls: jax.Array, geom: dict) -> tuple:
    """Projection shared by every frame slice, including sources outside the fit catalogue."""
    pop, refl = jnp.divmod(ids // 2, len(hkls))
    om, dy, valid, _ = catalogue._predict(pop, refl, ids % 2, ent, hkls, geom)
    return om, jnp.where(valid >= 0, dy, jnp.nan)


@partial(jax.jit, static_argnames="shape")
def _select(source: jax.Array, segment: jax.Array, ent: dict, h: jax.Array, geom: dict,
            motors: dict, margins: jax.Array, shape: tuple) -> jax.Array:
    """Apply the renderer's exact selection to the range query's candidates."""
    def one(s: jax.Array, i: jax.Array) -> jax.Array:
        p, k = jnp.divmod(s // 2, len(h))
        row = {key: motors[key][i] for key in ("omega_min", "omega_max", "omega_mid", "dty_mid")}
        c, valid = render._centroid(ent["ubi"][p], ent["pos"][p], h[k], 1.0 - 2.0 * (s % 2),
                                    geom["wavelength"], 0., 0., row["dty_mid"], geom)
        return render._keep(c, valid, ent["pos"][p], geom, row, margins[i], shape)

    return jax.vmap(one)(source, segment)


@partial(jax.jit, static_argnames=("window", "shape"))
def _raw(source: jax.Array, segment: jax.Array, ent: dict, h: jax.Array, f: jax.Array, geo: dict,
         motors: dict, window: tuple, shape: tuple) -> tuple:
    """Render a block of peaks and merge duplicate raw cells before returning them."""
    def one(args: tuple) -> tuple:
        s, r = args
        row = jax.tree_util.tree_map(lambda x: x[r], motors)
        p, k = jnp.divmod(jnp.maximum(s, 0) // 2, len(h))
        fr, px, light, _ = render.render_peaks(p, k, s % 2, ent, h, f, geo, row, window, shape)
        return fr + r * len(row["order"]), px, jnp.where((s[:, None] >= 0) & (fr >= 0), light, 0.)

    frame, pixel, lam = jax.lax.map(one, (source, segment))
    if jax.default_backend() == "cpu":
        return render._compact(frame, pixel, lam)
    npix = shape[0] * shape[1]
    if npix * motors["order"].size >= 2**31 - 1:
        npix = 0
    return render._merge(frame, pixel, lam, npix)


def _projection(phase: tuple, geom: dict) -> tuple:
    ent, h, _ = phase
    n = len(ent["pos"]) * len(h) * 2
    angle, required = np.empty((2, n))
    for live, ids in catalogue._batches(np.arange(n, dtype=np.int32), min(n, 2**17)):
        om, y = jax.device_get(_project(ids, ent, h, geom))
        angle[live], required[live] = om[:len(live)], y[:len(live)]
    across = abs(float(beam_basis(geom["k_in_lab"])[1] @ geom["frame"]["d"]))
    radius = np.linalg.norm(np.asarray(ent["pos"]), axis=1).max()
    extent = radius + sum(np.linalg.norm(np.asarray(geom["frame"][k])) for k in ("t_A", "t_L"))
    order = np.argsort(required).astype(np.int32)
    return angle, required[order], order, across, radius, extent


def _selected(phase: tuple, projection: tuple, geo: dict, rows: dict, margins: np.ndarray,
              shape: tuple) -> tuple:
    """Range query over dty, then omega. Round the broad phase outwards and retest with _keep."""
    angle, required, order, across, radius, extent = projection
    ent, h, _ = phase
    y = rows["dty_mid"]
    gap = margins[:, 3] + radius * np.radians(margins[:, 2])
    if across:
        # The across-beam offset is affine in dty (frm-reduce). Include
        # roundoff in both projections, even close to parallel motion.
        scale = extent + np.max(np.abs(y))
        width = (gap + 128 * np.finfo(float).eps * scale) / across
        left = np.searchsorted(required, y - width)
        right = np.searchsorted(required, y + width, side="right")
    else:
        left, right = np.zeros(len(y), int), np.full(len(y), len(order))
    selected = []
    for row, index in catalogue._ranges(left, right, 2**20):
        ids = order[index]
        om = nearest_omega(angle[ids], rows["omega_mid"][row])
        tol = margins[row, 2] + 128 * np.finfo(float).eps * (360 + np.abs(om))
        use = (om >= rows["omega_min"][row] - tol) & (om <= rows["omega_max"][row] + tol)
        if use.any():
            selected.append((ids[use], row[use]))
    if not selected:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    ids, row = map(np.concatenate, zip(*selected))
    meta = jax.device_put({k: rows[k] for k in ("omega_mid", "omega_min", "omega_max", "dty_mid")})
    m = jax.device_put(margins)
    keep = np.empty(len(ids), bool)
    for live, ix in catalogue._batches(np.arange(len(ids)), min(2**17, len(order) * len(y))):
        keep[live] = np.asarray(_select(ids[ix], row[ix], ent, h, geo, meta, m, shape))[:len(live)]
    ids, row = ids[keep], row[keep]
    perm = np.lexsort((ids, row))
    return ids[perm], row[perm]


def _render_slices(phase: tuple, projection: tuple, geom: dict, geo: dict, motors: dict, margins: np.ndarray,
                   shape: tuple, window: tuple, batch: int, floor: float) -> tuple:
    """Group slices of equal length. Keep their exposure edges, rates and frame indices separate."""
    ids, row = _selected(phase, projection, geo, motors, margins, shape)
    if not len(ids):
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0)
    ent, h, f = phase
    width = min(batch, 1024, reading._capacity((2 * len(h) * len(ent["pos"]) + len(margins) - 1) // len(margins)))
    which, packed, take = catalogue._pack_rows(row, ids, width)
    packed.fill(-1)
    packed.ravel()[take] = ids
    motors = jax.device_put(motors)
    group = min(max(1, batch // width), reading._capacity(len(which)))
    mix = geom.get("psf_mix")
    parts = []
    for weight, sd in mix or [(1., None)]:
        obj, instrument = ent, geo
        if sd is not None:
            obj = {**ent, "density": ent["density"] * weight}
            instrument = {**geo, "sig_psf": jnp.asarray(sd, geo["sig_psf"].dtype)}
        for live, ix in catalogue._batches(np.arange(len(which)), group):
            sources = packed[ix]
            sources[len(live):] = -1
            result = _raw(sources, which[ix], obj, h, f, instrument, motors, window, shape)
            parts.append(render._shard_pixels(*result[:3], result[3][None], result[0].size))
    frame, pixel, lam = (np.concatenate(part) for part in zip(*parts))
    return render._at_least(*render._merge_host(frame, pixel, lam, shape[0] * shape[1]), floor)


def deficit_statistics(
    entries: dict | list, hkls: np.ndarray | list, f2: np.ndarray | list, omega: np.ndarray, dty: np.ndarray,
    geom: dict, det_shape: tuple[int, int], window: tuple[int, int, int], system: dict, reach: float = 6, cut: float = 0,
    pixels_in_spot: int = 1, *, batch: int = 2**14, block_size: int = 4096, min_value: float = 0.0,
    transmission: np.ndarray | None = None, monitor_scale: np.ndarray | None = None, mask: np.ndarray | None = None,
    max_frames: int | None = None, frames_per_render: int | None = 240, variance: bool = False,
) -> tuple:  # fmt: skip
    """Return expected missing statistics [windows, 5] and the missing fraction per window.

    With ``variance`` a third output [windows, 5, 5] holds each window's statistics' variance at the rendered light,
    the cells' recorded variances (:eq:`rec-expected`, cut and group rule included) summed with the windows' weights:
    the per-box weights in use of :eq:`rf-box-cov`, evaluated at these entries' light rather than at the data.

    Add the first result to the recorded statistics before applying their whitener. The fraction
    uses the complete rendered light in the same truncated row/branch window, with zero returned
    for a window without model light. Both outputs are float64.

    Supply renderer entries with current densities and UBIs, or parallel lists of entries, hkls
    and f2 for several phases. Their light is summed on raw pixels before the cut and group rule
    (:eq:`mom-deficit`). Each row of the [rows, frames] motor grids is one row of the fixed system.
    The default renders all positive light. To match a simulator file, use its rendering floor
    (``min_value=1e-3`` for the default simulator), peak window, ``max_frames`` and transmission.

    Optional per-frame transmission acts on raw light before recording. For monitor-normalised
    readings also supply the data's post-recording multiplier M_ref/M_frame in ``monitor_scale``.
    A nonzero raw detector mask excludes a pixel from both group formation and reading. Spatial
    distortion in ``geom`` corrects pixel positions only after group formation, as on data.
    ``frames_per_render`` bounds the frames rendered at once (None: a whole row), which bounds host memory.
    """
    if not np.isfinite(cut) or cut < 0 or not isinstance(pixels_in_spot, (int, np.integer)) or pixels_in_spot > 3:
        raise ValueError("supply a finite nonnegative cut and an integer group size of at most 3")
    pixels_in_spot = max(pixels_in_spot, 1)  # ImageD11 disables grouping at one or below.
    if min(batch, block_size) < 1 or not np.isfinite(min_value) or min_value < 0:
        raise ValueError("batch and block_size must be positive and min_value finite and nonnegative")
    omega, dty = np.asarray(omega, np.float64), np.asarray(dty, np.float64)
    if omega.ndim != 2 or dty.shape != omega.shape or omega.shape[1] < 2:
        raise ValueError("supply matching [rows, frames] motor grids with at least two frames")
    for scale in (transmission, monitor_scale):
        if scale is not None and np.shape(scale) != omega.shape:
            raise ValueError("frame factors must match the motor grids")
    if mask is not None and np.shape(mask) != tuple(det_shape):
        raise ValueError("mask must match the raw detector shape")
    rows = np.asarray(system["wrow"])
    if np.any(rows[1:] < rows[:-1]) or np.any((rows < 0) | (rows >= len(omega))):
        raise ValueError("system rows must be sorted and in range")
    if not np.isfinite(reach) or reach < 0:
        raise ValueError("reach must be finite and nonnegative")
    deficit = np.zeros((len(rows), 5), np.float64)
    share = np.zeros(len(rows), np.float64)
    var = np.zeros((len(rows), 5, 5), np.float64)
    done = (deficit, share, var) if variance else (deficit, share)
    if not len(rows) or (cut < 1 and pixels_in_spot == 1 and not variance):
        return done

    if isinstance(entries, dict):
        phases = [(entries, hkls, f2)]
    else:
        if not len(entries) == len(hkls) == len(f2) or not len(entries):
            raise ValueError("supply entries, hkls and f2 for each phase")
        phases = list(zip(entries, hkls, f2))
    bounds = np.searchsorted(rows, np.arange(len(omega) + 1))
    branch = np.asarray(system["wbranch"])
    centres, wcov = np.asarray(system["centre"]), np.asarray(system["wcov"])
    with float64():
        device_phases = []
        for ent, h, strength in phases:
            if np.any(np.asarray(ent["density"]) < 0):
                raise ValueError("the recording model needs nonnegative population densities")
            u = "ubi" if "ubi" in ent else "grain_ubi"
            host = {**ent, u: np.asarray(ent[u], np.float64)}
            device_phases.append(to_device(host, np.asarray(h), np.asarray(strength)))
        geo = jax.device_put(geom)

        n = omega.shape[1]
        step = n if frames_per_render is None else max(2, frames_per_render)
        edges = list(range(0, n, step)) + [n]
        if len(edges) > 2 and edges[-1] - edges[-2] < 2:
            edges.pop(-2)
        slices = list(zip(edges[:-1], edges[1:]))
        groups = []
        # The map stage has one flat phase and a fixed patch. Grain volumes
        # and adaptive patches use the general forward renderer.
        if len(phases) == 1 and "ubi" in phases[0][0] and max_frames is None and len(phases[0][0]["pos"]) and len(phases[0][1]):
            render._psf_components(geom)
            phase = device_phases[0]
            projection = _projection(phase, geo)
            for size in dict.fromkeys(np.diff(edges)):
                starts = np.asarray([a for a, b in slices if b - a == size])
                idx = starts[:, None] + np.arange(size)
                raw = render._row_arrays(omega[:, idx], dty[:, idx], None if transmission is None else transmission[:, idx])
                groups.append((idx.ravel(), raw, render._margins(window, raw, geom)))

        def rendered(r: int) -> Iterator[tuple]:
            if groups:
                for idx, raw, margins in groups:
                    motors = {k: v[r] for k, v in raw.items()}
                    fr, px, lam = _render_slices(phase, projection, geom, geo, motors, margins[r],
                                                  det_shape, window, batch, min_value)
                    yield idx[fr], px, lam
                return
            for lo, hi in slices:
                sl = slice(lo, hi)
                row = make_row(omega[r, sl], dty[r, sl], None if transmission is None else transmission[r, sl])
                fr, px, lam, _ = render_phases(device_phases, geo, row, det_shape, window=window, batch=batch,
                                                min_value=min_value, max_frames=max_frames)
                yield lo + fr, px, lam

        def read_row(r: int, a: int, b: int) -> None:
            grid = jax.device_put(reading._row_grid(centres[a:b], wcov[a:b], branch[a:b], reach))
            size = block_size
            stack: list = []
            for frame, pixel, lam in rendered(r):
                slow, fast = np.divmod(pixel, det_shape[1])
                if mask is not None:
                    live = np.asarray(mask)[slow, fast] == 0
                    frame, pixel, lam, slow, fast = (v[live] for v in (frame, pixel, lam, slow, fast))
                if not len(lam):
                    continue
                scale = np.ones_like(lam) if monitor_scale is None else monitor_scale[r, frame]
                cells = (slow, fast, omega[r, frame], scale)
                if pixels_in_spot == 1:
                    for part in reading._cell_blocks([(r, (*cells, lam))], size):
                        reading._add_partial(stack, _single_pixels(part, geo, grid, reach**2, cut, variance))
                    continue
                key, light, at = _chunk_arrays(frame, pixel, lam, cells, det_shape, size)
                for start in range(0, len(lam), size):
                    reading._add_partial(stack, _read_slice(key, light, at, jnp.int32(start), geo, grid, reach**2,
                                                            tuple(det_shape), size, cut, pixels_in_spot,
                                                            variance))  # fmt: skip
                del frame, pixel, lam, slow, fast, cells, key, light, at
            if not stack:
                return
            sums = np.asarray(reading._total(stack))[: b - a]
            deficit[a:b] = sums[:, :5]
            np.divide(sums[:, 0], sums[:, 5], out=share[a:b], where=sums[:, 5] > 0)
            if variance:
                i, j = reading._UPPER
                var[a:b, i, j] = var[a:b, j, i] = sums[:, 6:21]

        for r, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if a < b:
                read_row(r, int(a), int(b))
    return done
