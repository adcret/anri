"""Read the same diffraction moments from detector cells and from forward-projected light."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from anri.diffract.factors import lorentz_polarisation
from anri.diffract.scatter import k_to_q_lab, scale_norm_k
from anri.geom.detector import det_to_lab
from anri.geom.gonio import scan_rotation
from anri.maths.utils import float64


def _cell(s: jax.Array, f: jax.Array, om: jax.Array, det: tuple, frame: dict, beam: jax.Array,
          wavelength: jax.Array, polarisation: jax.Array) -> tuple:  # fmt: skip
    """One cell's sample-frame scattering vector, read from the lab origin with the nominal beam, and its L P."""
    k_in = scale_norm_k(beam, wavelength)
    k_out = scale_norm_k(det_to_lab(s, f, *det), wavelength)
    g = scan_rotation(frame, om).T @ k_to_q_lab(k_in, k_out)
    return g, lorentz_polarisation(k_in, k_out, frame, polarisation)


@jax.jit
def _read(slow: jax.Array, fast: jax.Array, omega: jax.Array, value: jax.Array, det: tuple,
          frame: dict, beam: jax.Array, wavelength: jax.Array, polarisation: jax.Array) -> tuple:  # fmt: skip
    def one(s: jax.Array, f: jax.Array, om: jax.Array, intensity: jax.Array) -> tuple:
        g, lp = _cell(s, f, om, det, frame, beam, wavelength, polarisation)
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


