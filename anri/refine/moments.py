"""Read the same diffraction moments from detector cells and from forward-projected light."""

from __future__ import annotations

from collections.abc import Iterable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.diffract.factors import lorentz_polarisation
from anri.diffract.scatter import k_to_q_lab, scale_norm_k
from anri.geom.detector import det_to_lab
from anri.geom.gonio import scan_rotation
from anri.maths.utils import float64


@jax.jit
def _read(slow: jax.Array, fast: jax.Array, omega: jax.Array, value: jax.Array, det: tuple,
          frame: dict, beam: jax.Array, wavelength: jax.Array, polarisation: jax.Array) -> tuple:  # fmt: skip
    k_in = scale_norm_k(beam, wavelength)

    def one(s: jax.Array, f: jax.Array, om: jax.Array, intensity: jax.Array) -> tuple:
        k_out = scale_norm_k(det_to_lab(s, f, *det), wavelength)
        g = scan_rotation(frame, om).T @ k_to_q_lab(k_in, k_out)
        lp = lorentz_polarisation(k_in, k_out, frame, polarisation)
        return g, intensity / lp

    return jax.vmap(one)(slow, fast, omega, value)


def cell_readings(slow: ArrayLike, fast: ArrayLike, omega: ArrayLike, value: ArrayLike, geom: dict) -> tuple:
    """Read one fixed-size block of cells for the statistic in :eq:`rf-statistic`.

    Parameters
    ----------
    slow, fast, omega, value
        Matching [N] arrays. Pixel centres include the spatial correction applied in float64;
        omega is the frame centre in degrees. Values are recorded counts already multiplied by
        the reference monitor over the frame monitor, or expected light on the same scale.
    geom
        Calibrated geometry built in float64, as from :func:`anri.io.imaged11.geom_from_pars`.
        Both the direction of the incident beam and the goniometer's rotation axis enter the reading.
        Use cells where polarisation is nonzero.

    Returns
    -------
    g, corrected : jax.Array
        [N, 3] sample-frame scattering vectors in inverse angstroms and [N] values divided by
        the Lorentz and polarisation factors. The origin used to read a cell is the lab origin;
        the renderer accounts for each contributing population's own position.
    """
    with float64():
        det = tuple(jnp.asarray(geom[k], jnp.float64) for k in ("det_trans", "beam_cen_shift", "x_distance_shift"))
        frame = {k: jnp.asarray(geom["frame"][k], jnp.float64) for k in ("R_L", "R_A")}
        return _read(*(jnp.asarray(x, jnp.float64) for x in (slow, fast, omega, value)), det, frame,
                     *(jnp.asarray(geom[k], jnp.float64) for k in ("k_in_lab", "wavelength", "pol_factor")))  # fmt: skip


def _sum_cells(terms: jax.Array) -> jax.Array:
    # rf-round R3: enforce a binary reduction tree on large boxes, on every backend.
    if terms.shape[0] > 10_000:
        size = 1 << (terms.shape[0] - 1).bit_length()
        terms = jnp.pad(terms, ((0, size - terms.shape[0]),) + ((0, 0),) * (terms.ndim - 1))
        while terms.shape[0] > 1:
            terms = terms[::2] + terms[1::2]
        return terms[0]
    return jnp.sum(terms, axis=0)


@jax.jit
def _statistics(g: jax.Array, corrected: jax.Array, centre: jax.Array, window: jax.Array) -> jax.Array:
    norm2 = centre @ centre
    delta = g - centre
    first = delta / jnp.sqrt(norm2)
    metric = jnp.sum(delta * (g + centre), axis=1) / norm2
    features = jnp.column_stack((jnp.ones_like(metric), first, metric))
    terms = (window * corrected)[:, None] * features
    return _sum_cells(terms)


def window_statistics(g: ArrayLike, corrected: ArrayLike, centre: ArrayLike, window: ArrayLike) -> jax.Array:
    """Sum the five float64 features of one fixed window and dty row (:eq:`rf-round`).

    Parameters
    ----------
    g, corrected
        [N, 3] and [N], as from :func:`cell_readings`. Use the same cells to compute all five features.
    centre
        [3] nonzero reference scattering vector of the window, in inverse angstroms.
    window
        [N] window weights at the cells, including the fade. A padded cell can have a finite
        reading and zero weight. For shared cells each box supplies its own weights.

    Returns
    -------
    jax.Array
        [5] counts, the three centred first moments divided by the centre's length, and the
        centred squared-length moment divided by the centre's squared length; all unnormalised
        in counts. For multiple blocks contributing to one window, add their sums pairwise.
    """
    with float64():
        return _statistics(*(jnp.asarray(x, jnp.float64) for x in (g, corrected, centre, window)))


@jax.jit
def _source_moments(g: jax.Array, light: jax.Array, reference: jax.Array) -> tuple:
    total = _sum_cells(light)
    lit = total > 0
    mass = jnp.where(lit, total, 0)
    # rf-cell-share: keep the inverse square in the quotient JVP representable.
    scale = jnp.where(lit & (mass < 2.0**-510), 2.0**564, 1.0)
    share = jnp.where(lit, light * scale, 0) / jnp.where(lit, mass * scale, 1)
    delta = g - reference
    first = _sum_cells(share[:, None] * delta)
    centred = delta - first
    covariance = _sum_cells(share[:, None, None] * centred[:, :, None] * centred[:, None, :])
    return mass, reference + first, covariance


def source_moments(g: ArrayLike, corrected_light: ArrayLike, reference: ArrayLike) -> tuple:
    """Mass, mean and covariance of one renderer source per unit population volume (:eq:`rf-render-equiv`).

    Read its expected detector cells using :func:`cell_readings`. Supply their [N, 3] vectors and [N]
    nonnegative corrected light before segmentation, including its beam and instrument response.
    The [3] reference keeps the sums centred. Zero-mass sources return that reference and zero covariance.
    """
    with float64():
        return _source_moments(*(jnp.asarray(x, jnp.float64) for x in (g, corrected_light, reference)))


@jax.jit
def _rendered_cells(
    frame: jax.Array, pixel: jax.Array, light: jax.Array, omega: jax.Array, n_fast: int, geom: dict
) -> tuple:
    slow, fast = pixel // n_fast, pixel % n_fast
    if "spatial" in geom:
        dx, dy = geom["spatial"]
        slow, fast = slow.astype(jnp.float64) + dy[slow, fast], fast.astype(jnp.float64) + dx[slow, fast]
    g, corrected = cell_readings(
        slow.ravel(), fast.ravel(), omega[jnp.maximum(frame, 0)].ravel(), jnp.where(frame >= 0, light, 0).ravel(), geom
    )
    return g.reshape((*frame.shape, 3)), corrected.reshape(frame.shape)


def rendered_sources(
    frame: ArrayLike,
    pixel: ArrayLike,
    light: ArrayLike,
    omega: ArrayLike,
    n_fast: int,
    geom: dict,
    reference: ArrayLike,
) -> tuple:
    """Read each source of a batch from :func:`anri.fwd.render.render_peaks` (:eq:`rf-render-equiv`).

    Pass its [sources, cells] frame, pixel and expected light arrays (each source rendered at **unit density**),
    the scan row's frame-centre omega readings in original file order, detector width, calibrated geometry and
    [sources, 3] reference vectors. The renderer integrates the exposures. Masked cells must be handled the same
    way on data and predictions. Returns per-source masses, means and covariances, including zero-mass sources.
    """
    with float64():
        g, corrected = rendered_cells(frame, pixel, light, omega, n_fast, geom)
        return _source_batch(g, corrected, jnp.asarray(reference, jnp.float64))


_source_batch = jax.jit(jax.vmap(_source_moments))


def rendered_cells(
    frame: ArrayLike, pixel: ArrayLike, light: ArrayLike, omega: ArrayLike, n_fast: int, geom: dict
) -> tuple:
    """Read the fixed-size [sources, cells] output of the renderer for :func:`anri.refine.rays.cell_blocks`.

    As for :func:`rendered_sources`, pass unit-density light, file-order omega readings and the calibrated
    geometry (including any spatial correction). Returns [sources, cells, 3] vectors and [sources, cells]
    corrected light. A renderer cell with negative frame has zero weight.
    """
    with float64():
        keys = ("frame", "k_in_lab", "wavelength", "pol_factor", "det_trans", "beam_cen_shift", "x_distance_shift")
        reading = {k: geom[k] for k in keys}
        if "spatial" in geom:
            reading["spatial"] = geom["spatial"]
        return _rendered_cells(
            jnp.asarray(frame),
            jnp.asarray(pixel),
            jnp.asarray(light, jnp.float64),
            jnp.asarray(omega, jnp.float64),
            n_fast,
            reading,
        )


def _soft_window(g: jax.Array, corrected: jax.Array, centre: jax.Array, covariance: jax.Array) -> jax.Array:
    delta = g - centre
    distance2 = jnp.sum(delta * jnp.linalg.solve(covariance, delta.T).T, axis=-1)
    return _statistics(g, corrected, centre, jnp.exp(-0.5 * distance2))


@jax.jit
def _windows(g: jax.Array, corrected: jax.Array, centres: jax.Array, windows: jax.Array) -> jax.Array:
    def one(args: tuple) -> jax.Array:
        return _soft_window(g, corrected, *args)

    return jax.lax.map(one, (centres, windows))


def soft_windows(g: ArrayLike, corrected: ArrayLike, centres: ArrayLike, covariances: ArrayLike) -> jax.Array:
    """Sum the five measured features of every fixed Gaussian window in one acquisition.

    Supply [cells, 3] sample vectors and [cells] corrected counts, as from :func:`cell_readings`,
    with any common detector mask or fade applied to counts, and [windows, 3] centres and
    [windows, 3, 3] positive definite window covariances. Windows can overlap. Sum fixed-sized
    cell chunks to read a large acquisition. No pixel ownership or intensity threshold is assigned here.
    """
    with float64():
        return _windows(*(jnp.asarray(x, jnp.float64) for x in (g, corrected, centres, covariances)))


def scan_statistics(
    chunks: Iterable[tuple], geom: dict, centres: ArrayLike, covariances: ArrayLike, n_rows: int, block_size: int = 1024
) -> np.ndarray:
    """Read fixed soft windows from a calibrated sparse scan, one bounded block at a time.

    ``chunks`` yields (slow, fast, omega, row, value) in float64 from
    :func:`anri.io.imaged11.stream_sparse`. Use the same row numbering as the response.
    Negative row indices are dropped by the scan selection. Supply any common masks or fades in
    the values before calling. The result is [rows, windows, 5] in recorded units. Segmentation
    loss and saturated cells need their own treatment. Working storage is logarithmic in the
    number of cell chunks per row, plus the compact output.
    """
    if n_rows < 1 or block_size < 1:
        raise ValueError("n_rows and block_size must be positive")
    # Binary carry between chunks keeps the sum depth logarithmic without retaining a long scan.
    stacks: list[list] = [[] for _ in range(n_rows)]
    with float64():
        cs, ws = jnp.asarray(centres, jnp.float64), jnp.asarray(covariances, jnp.float64)
        for slow, fast, omega, row, value in chunks:
            row = np.asarray(row)
            for k in np.unique(row[row >= 0]):
                if k >= n_rows:
                    raise ValueError("scan row exceeds n_rows")
                selected = np.flatnonzero(row == k)
                for start in range(0, len(selected), block_size):
                    idx = selected[start : start + block_size]
                    n = len(idx)
                    idx = np.pad(idx, (0, block_size - n), mode="edge")
                    g, corrected = cell_readings(
                        slow[idx], fast[idx], omega[idx], np.where(np.arange(block_size) < n, value[idx], 0.0), geom
                    )
                    current = np.asarray(_windows(g, corrected, cs, ws))
                    stack = stacks[k]
                    for level, previous in enumerate(stack):
                        if previous is None:
                            stack[level] = current
                            break
                        current = previous + current
                        stack[level] = None
                    else:
                        stack.append(current)
    result = np.zeros((n_rows, cs.shape[0], 5))
    for k, stack in enumerate(stacks):
        for part in stack:
            if part is not None:
                result[k] += part
    return result
