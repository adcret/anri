"""Soft boxes: one Gaussian window per population and reflection, fixed from the indexer (theory: refiner, "Soft boxes").

Each population k gets, in each reflection it lights, a window centred on its predicted spot c_k, read exactly as a
cell is (:func:`anri.refine.moments.cell_readings`: from the lab origin, nominal beam), so that parallax is in c_k.
Its covariance is the smallest that holds the counts' first-order remainder below their counting noise
(:eq:`rf-window-aniso`): Sigma_W = (3 C sqrt(N) / 2) S, with S the light's second moment about c_k from the
instrument, the population's spread and the indexer's error, and N its photons. Boxes are never merged and never
moved. The fade before unmeasured cells (:eq:`rf-fade`) is not implemented yet: boxes whose spot lies off the
detector or outside the scanned omega range are left out.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from anri.fwd.peak import hkl_to_k_omega
from anri.geom.beam import beam_weight
from anri.geom.detector import detector_basis_vectors_lab, raytrace_to_det
from anri.geom.gonio import dty_and_origin_lab, origin_lab
from anri.maths.utils import float64

from . import moments, reading


def _det(geom: dict) -> tuple:
    return tuple(geom[k] for k in ("det_trans", "beam_cen_shift", "x_distance_shift"))


def _read(s: jax.Array, f: jax.Array, om: jax.Array, geom: dict) -> jax.Array:
    """Read a cell's scattering vector as the data are read (nominal beam, lab origin)."""
    return moments._cell(s, f, om, _det(geom), geom["frame"], geom["k_in_lab"], geom["wavelength"],
                         geom["pol_factor"])[0]  # fmt: skip


def _land(beam: jax.Array, ubi: jax.Array, hkl: jax.Array, etasign: float, pos: jax.Array, geom: dict) -> tuple:
    """Where a photon of a population at pos lands for a beam of (wavelength, ky, kz): (slow, fast, omega, valid)."""
    wavelength, ky, kz = beam
    _, k_out, omega, valid = hkl_to_k_omega(ubi, hkl, etasign, wavelength, geom["k_in_lab"], ky, kz, geom["frame"])
    _, origin = dty_and_origin_lab(pos, geom["k_in_lab"], omega, geom["frame"])
    s_step, f_step, det0 = detector_basis_vectors_lab(*_det(geom))
    slow, fast = raytrace_to_det(k_out, origin, s_step, f_step, det0)
    return slow, fast, omega, valid


def _spot(ubi: jax.Array, hkl: jax.Array, etasign: float, pos: jax.Array, geom: dict, read_cov: jax.Array) -> tuple:
    """Predicted spot of one population and reflection: centre c, instrument covariance of g about it, and place."""
    beam = jnp.stack([geom["wavelength"], 0.0, 0.0]).astype(ubi.dtype)
    slow, fast, omega, valid = _land(beam, ubi, hkl, etasign, pos, geom)
    point = jnp.stack([slow, fast, omega])
    centre = _read(slow, fast, omega, geom)
    # The detector's point spread and pixel, and the frame's omega width, move where the light is read.
    j_read = jax.jacfwd(lambda p: _read(p[0], p[1], p[2], geom))(point)
    # The bandwidth and convergence move where the light lands; it is read with the nominal beam.
    j_beam = jax.jacfwd(lambda b: _read(*_land(b, ubi, hkl, etasign, pos, geom)[:3], geom))(beam)
    beam_cov = jnp.diag(jnp.stack([geom["sig_wavelength"], geom["sig_ky"], geom["sig_kz"]]) ** 2)
    instrument = j_read @ read_cov @ j_read.T + j_beam @ beam_cov @ j_beam.T
    return centre, instrument, slow, fast, omega, valid


@partial(jax.jit, static_argnames="etasign")
def _spots(ubi: jax.Array, pos: jax.Array, hkls: jax.Array, etasign: float, geom: dict, read_cov: jax.Array) -> tuple:
    """Predict the [populations, reflections] spots of one chunk of populations."""
    over_hkl = jax.vmap(_spot, (None, 0, None, None, None, None))
    return jax.vmap(over_hkl, (0, None, None, 0, None, None))(ubi, hkls, etasign, pos, geom, read_cov)


@jax.jit
def _row_weights(pos: jax.Array, omega: jax.Array, dty: jax.Array, geom: dict) -> jax.Array:
    """[boxes, rows] beam weight of each box's voxel at its spot's omega, at each row's dty."""

    def one(p: jax.Array, om: jax.Array, d: jax.Array) -> jax.Array:
        return beam_weight(origin_lab(p, geom["k_in_lab"], om, geom["frame"], d), om, geom)

    return jax.vmap(jax.vmap(one, (None, None, 0)), (0, 0, None))(pos, omega, dty)


def _psf_variance(geom: dict) -> float:
    mix = geom.get("psf_mix")
    if mix:
        return float(sum(w * sd**2 for w, sd in mix))
    return float(geom.get("sig_psf", 0.0)) ** 2


def boxes(entries: dict, scan: dict, geom: dict, *, index_error: float, rows_floor: float = 1e-3,
          chunk: int = 64) -> dict:  # fmt: skip
    """Make the soft boxes of every population, and the (box, row) windows they are read in.

    Parameters
    ----------
    entries
        The indexer's populations (:func:`anri.refine.start.from_index`): ``ubi``, ``pos`` (sample frame, µm),
        ``density`` and ``sig_rot`` (per-axis rotation sd, radians)
    scan
        ``hkls``, ``f2`` (density x f2 is a population's photons in a reflection), ``omega`` and ``dty``
        ([rows, frames]) and ``det_shape``
    geom
        The calibrated geometry, float64
    index_error
        The indexer's orientation error, rms per axis in radians: e in :eq:`rf-window-norms`
    rows_floor
        A box is read in every row where its voxel's beam weight at the spot's omega is at least this fraction of
        its largest
    chunk
        Populations per compiled call (one compile for all chunks)

    Returns
    -------
    dict
        Per box: ``pop``, ``hkl``, ``sign`` (+1 or -1), ``centre`` [3], ``S`` and ``wcov`` [3, 3], ``omega``,
        ``slow``, ``fast``, ``photons``, ``branch``. Per window (one box in one row), sorted by row as
        :func:`anri.refine.reading.map_statistics` needs: ``wbox``, ``wrow``, ``wbranch``, ``wcentre``, ``wwcov``
        and ``weight`` (the box's own voxel's beam weight there).
    """
    omega_grid, dty_grid = np.asarray(scan["omega"], float), np.asarray(scan["dty"], float)
    frame_width = float(np.median(np.abs(np.diff(omega_grid, axis=1))))
    read_var = _psf_variance(geom) + 1 / 12
    read_cov = np.diag([read_var, read_var, frame_width**2 / 12 + float(geom.get("sig_omega", 0.0)) ** 2])
    ubi = np.asarray(entries["ubi"], float)
    pos = np.asarray(entries["pos"], float)
    hkls = np.asarray(scan["hkls"], float)
    n, m = len(ubi), len(hkls)
    lo, hi = omega_grid.min(), omega_grid.max()
    shape = scan["det_shape"]
    parts = []
    with float64():
        g = jax.device_put(geom)
        rc = jnp.asarray(read_cov)
        for sign in (1.0, -1.0):
            for start in range(0, n, chunk):
                idx = np.minimum(np.arange(start, start + chunk), n - 1)
                out = jax.device_get(_spots(jnp.asarray(ubi[idx]), jnp.asarray(pos[idx]), jnp.asarray(hkls), sign,
                                            g, rc))  # fmt: skip
                live = slice(0, min(chunk, n - start))
                centre, instrument, slow, fast, omega, valid = (np.asarray(a)[live] for a in out)
                omega = lo + np.mod(omega - lo, 360.0)  # the same rotation, in the scanned range if it is there
                k, h = np.meshgrid(idx[live], np.arange(m), indexing="ij")
                ok = (valid & np.isfinite(slow) & np.isfinite(fast) & (omega >= lo) & (omega <= hi)
                      & (slow >= 0) & (slow <= shape[0] - 1) & (fast >= 0) & (fast <= shape[1] - 1))  # fmt: skip
                parts.append((k[ok], h[ok], np.full(ok.sum(), sign), centre[ok], instrument[ok], slow[ok], fast[ok],
                              omega[ok]))  # fmt: skip
        pop, hkl, sign, centre, instrument, slow, fast, omega = (np.concatenate(a) for a in zip(*parts))

        # S: the light's second moment about c (:eq:`rf-window-aniso`): instrument, spread and the indexer's error,
        # the last two rotations of c, with covariance s^2 (|c|^2 I - c c^T) per axis sd s.
        c2 = np.sum(centre**2, axis=1)
        tangent = c2[:, None, None] * np.eye(3) - centre[:, :, None] * centre[:, None, :]
        sig = np.asarray(entries["sig_rot"], float)[pop]
        S = instrument + (sig**2 + index_error**2)[:, None, None] * tangent
        S = 0.5 * (S + S.swapaxes(1, 2))  # J C J^T is symmetric only to rounding
        photons = np.asarray(entries["density"], float)[pop] * np.asarray(scan["f2"], float)[hkl]
        wcov = 1.5 * np.sqrt(np.maximum(photons, 1.0))[:, None, None] * S  # C = 1, no fade yet

        s_step, f_step, det0 = (np.asarray(v) for v in detector_basis_vectors_lab(*_det(g)))
        ray = det0 + slow[:, None] * s_step + fast[:, None] * f_step
        branch = np.asarray(reading.branch_of(ray, geom))

        row_dty = np.median(dty_grid, axis=1)
        weights = np.concatenate([
            np.asarray(_row_weights(jnp.asarray(pos[pop[a:a + 65536]]), jnp.asarray(omega[a:a + 65536]),
                                    jnp.asarray(row_dty), g))
            for a in range(0, len(pop), 65536)
        ])  # fmt: skip
    lit = weights >= rows_floor * weights.max(axis=1, keepdims=True)
    lit &= weights > 0
    wbox, wrow = np.nonzero(lit)
    order = np.lexsort((wbox, wrow))
    wbox, wrow = wbox[order], wrow[order]
    return {
        "pop": pop, "hkl": hkl, "sign": sign, "centre": centre, "S": S, "wcov": wcov, "omega": omega,
        "slow": slow, "fast": fast, "photons": photons, "branch": branch,
        "wbox": wbox, "wrow": wrow, "wbranch": branch[wbox], "wcentre": centre[wbox], "wwcov": wcov[wbox],
        "weight": weights[wbox, wrow],
    }  # fmt: skip
