"""Expected cut and connected-group losses in the map refiner's fixed measurement windows."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd.render import make_row, render_phases, to_device
from anri.io.imaged11 import neighbourhoods, recorded_moments
from anri.maths.utils import float64
from anri.refine import reading


@partial(jax.jit, static_argnames=("cut", "pixels_in_spot"))
def _read_losses(cells: jax.Array, light: jax.Array, geom: dict, grid: tuple, reach2: float,
                 cut: float, pixels_in_spot: int) -> jax.Array:  # fmt: skip
    """Accumulate the missing five features and complete model count in the same fixed windows."""
    coords, scale = cells[:3], cells[3]
    if "spatial" in geom:
        slow, fast = coords[:2].astype(jnp.int32)
        dx, dy = geom["spatial"]
        coords = coords.at[0].add(dy[slow, fast]).at[1].add(dx[slow, fast])
    lam = light[:, 2, 2]
    recorded, _ = recorded_moments(light, cut, pixels_in_spot)
    lost = reading._read_block(jnp.vstack((coords, (lam - recorded) * scale, lam)), geom, grid, reach2)
    full = reading._read_block(jnp.vstack((coords, lam * scale, lam)), geom, grid, reach2)
    return jnp.column_stack((lost[:, :5], full[:, 0]))


def _blocks(frame: np.ndarray, pixel: np.ndarray, light: np.ndarray, cells: tuple,
            shape: tuple, size: int) -> Iterator[tuple]:  # fmt: skip
    """Yield padded raw neighbourhoods, pixel positions and frame readings of the same cells."""
    key = frame.astype(np.int64) * (shape[0] * shape[1]) + pixel
    # In a sorted row the largest key offset in a 5 x 5 stencil is two detector rows and two columns.
    # neighbourhoods also checks the actual frame and the physical detector edges.
    halo = 2 * shape[1] + 2
    for start in range(0, len(light), size):
        end = min(start + size, len(light))
        lo, hi = np.searchsorted(key, [key[start] - halo, key[end - 1] + halo + 1])
        patches = neighbourhoods(frame[lo:hi], pixel[lo:hi], light[lo:hi], shape)[start - lo : end - lo]
        coords = np.stack([x[start:end] for x in cells])
        pad = size - (end - start)
        if pad:
            patches = np.pad(patches, ((0, pad), (0, 0), (0, 0)))
            coords = np.pad(coords, ((0, 0), (0, pad)), mode="edge")
        yield coords, patches


def deficit_statistics(
    entries: dict | list, hkls: np.ndarray | list, f2: np.ndarray | list, omega: np.ndarray, dty: np.ndarray,
    geom: dict, det_shape: tuple[int, int], window: tuple[int, int, int], system: dict, reach: float = 6, cut: float = 0,
    pixels_in_spot: int = 1, *, batch: int = 256, block_size: int = 4096, min_value: float = 0.0,
    transmission: np.ndarray | None = None, monitor_scale: np.ndarray | None = None, mask: np.ndarray | None = None,
    max_frames: int | None = None, frames_per_render: int | None = 240,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Return expected missing statistics [windows, 5] and the missing fraction per window.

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
    if not len(rows) or (cut < 1 and pixels_in_spot == 1):
        return deficit, share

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
            phase = {**ent, u: np.asarray(ent[u], np.float64)}
            device_phases.append(to_device(phase, np.asarray(h), np.asarray(strength)))
        geo = jax.device_put(geom)

        def read_row(r: int, a: int, b: int) -> None:
            grid = jax.device_put(reading._row_grid(centres[a:b], wcov[a:b], branch[a:b], reach))
            size = min(block_size, max(1, 65536 // grid[3].shape[1]))  # same pair budget as the data reader
            stack: list = []
            # The cut and group rule act within a frame (rec-reach), so the row renders in chunks of frames: each
            # chunk integrates its own exposures of every peak, and the chunks' window sums add.
            n = omega.shape[1]
            step = n if frames_per_render is None else max(2, frames_per_render)
            edges = list(range(0, n, step)) + [n]
            if len(edges) > 2 and edges[-1] - edges[-2] < 2:
                edges.pop(-2)
            for lo, hi in zip(edges[:-1], edges[1:]):
                sl = slice(lo, hi)
                row = make_row(omega[r, sl], dty[r, sl], None if transmission is None else transmission[r, sl])
                frame, pixel, lam, _ = render_phases(
                    device_phases,
                    geo,
                    row,
                    det_shape,
                    window=window,
                    batch=batch,
                    min_value=min_value,
                    max_frames=max_frames,
                )
                slow, fast = np.divmod(pixel, det_shape[1])
                if mask is not None:
                    live = np.asarray(mask)[slow, fast] == 0
                    frame, pixel, lam, slow, fast = (v[live] for v in (frame, pixel, lam, slow, fast))
                if not len(lam):
                    continue
                scale = np.ones_like(lam) if monitor_scale is None else monitor_scale[r, sl][frame]
                cells = (slow, fast, omega[r, sl][frame], scale)
                for coords, patches in _blocks(frame, pixel, lam, cells, det_shape, size):
                    reading._add_partial(stack, _read_losses(coords, patches, geo, grid, reach**2, cut, pixels_in_spot))
                del frame, pixel, lam, slow, fast, cells
            if not stack:
                return
            sums = np.asarray(reading._total(stack))[: b - a]
            deficit[a:b] = sums[:, :5]
            np.divide(sums[:, 0], sums[:, 5], out=share[a:b], where=sums[:, 5] > 0)

        for r, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if a < b:
                read_row(r, a, b)
    return deficit, share
