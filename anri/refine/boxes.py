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

from anri.diffract.scatter import omega_from_core, omega_solns_core, scale_norm_k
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
    # The omega kernel's Gaussian floor (:eq:`rf-omega-kernel`): where the bandwidth and convergence move omega, deg^2.
    j_omega = jax.jacfwd(lambda b: _land(b, ubi, hkl, etasign, pos, geom)[2])(beam)
    omega_var = j_omega @ beam_cov @ j_omega
    # rf-bin-cov: n = dg/d(omega read), per degree, and c = Cov(g, omega where the photon diffracts) from the beam
    coupling = j_beam @ beam_cov @ j_omega
    return centre, instrument, slow, fast, omega, valid, omega_var, j_read[:, 2], coupling


@partial(jax.jit, static_argnames="etasign")
def _spots(ubi: jax.Array, pos: jax.Array, hkls: jax.Array, etasign: float, geom: dict, read_cov: jax.Array) -> tuple:
    """Predict the [populations, reflections] spots of one chunk of populations."""
    over_hkl = jax.vmap(_spot, (None, 0, None, None, None, None))
    return jax.vmap(over_hkl, (0, None, None, 0, None, None))(ubi, hkls, etasign, pos, geom, read_cov)


def _beam(g: jax.Array, pos: jax.Array, etasign: float, dty: jax.Array, geom: dict) -> jax.Array:
    """Return the beam's weight on a voxel at pos in a row at dty, for light of scattering vector g.

    g diffracts at omega(g) (the Ewald solution of this branch); the weight is the beam's profile integrated over the
    voxel there (:func:`anri.geom.beam.beam_weight`). Its gradient in g is the beam's part of grad chi in
    :eq:`rf-window`.
    """
    frame = geom["frame"]
    k_in = scale_norm_k(geom["k_in_lab"], geom["wavelength"])
    asin_term, phi, _ = omega_solns_core(frame["R_A"] @ g, frame["R_L"].T @ k_in)
    omega = omega_from_core(asin_term, phi, etasign)
    return beam_weight(origin_lab(pos, geom["k_in_lab"], omega, frame, dty), omega, geom)


@partial(jax.jit, static_argnames="etasign")
def _row_weights(g0: jax.Array, pos: jax.Array, etasign: float, dty: jax.Array, geom: dict) -> tuple:
    """Return [boxes, rows] beam weights of each box's voxel at each row's dty, and their gradients in g [.., 3]."""
    one = jax.value_and_grad(_beam)
    over_rows = jax.vmap(one, (None, None, None, 0, None))
    return jax.vmap(over_rows, (0, 0, None, None, None))(g0, pos, etasign, dty, geom)


@jax.jit
def _read_many(slow: jax.Array, fast: jax.Array, omega: jax.Array, geom: dict) -> jax.Array:
    return jax.vmap(_read, (0, 0, 0, None))(slow, fast, omega, geom)


def sawtooth(offset: np.ndarray, h: float, var: np.ndarray, terms: int = 64) -> np.ndarray:
    """Return E[u] of :eq:`rf-omega-saw` for a point population at ``offset`` from its frame's centre (degrees).

    h is the frame width and var the omega kernel's Gaussian floor (deg^2); the population is taken as a point
    (chi_q = 1).
    """
    k = np.arange(1, terms + 1)
    damp = np.exp(-2 * np.pi**2 * k**2 * np.asarray(var)[..., None] / h**2)
    series = ((-1.0) ** (k + 1) / k) * damp * np.sin(2 * np.pi * k * np.asarray(offset)[..., None] / h)
    return h / np.pi * series.sum(-1)


def binning_moments(offset: np.ndarray, h: float, var: np.ndarray, mean_u: np.ndarray, terms: int = 64) -> tuple:
    """Return Var(u) and kappa = Cov(y, u) / v of :eq:`rf-bin-cov` for Gaussian omega N(offset, var) on frames of h.

    u is the sawtooth y - y_c(y); mean_u its mean (:func:`sawtooth`). E[u^2] = h^2/12 + (h^2/pi^2) sum (-1)^k e_k
    cos(2 pi k x / h) / k^2 and kappa = 2 sum (-1)^(k+1) e_k cos(2 pi k x / h), e_k = exp(-2 pi^2 k^2 var / h^2).
    """
    k = np.arange(1, terms + 1)
    e = np.exp(-2 * np.pi**2 * k**2 * np.asarray(var)[..., None] / h**2)
    cos = np.cos(2 * np.pi * k * np.asarray(offset)[..., None] / h)
    second = h**2 / 12 + (h**2 / np.pi**2) * np.sum((-1.0) ** k * e * cos / k**2, axis=-1)
    kappa = 2 * np.sum((-1.0) ** (k + 1) * e * cos, axis=-1)
    return np.maximum(second - np.asarray(mean_u) ** 2, 0.0), kappa


def _psf_variance(geom: dict) -> float:
    mix = geom.get("psf_mix")
    if mix:
        return float(sum(w * sd**2 for w, sd in mix))
    return float(geom.get("sig_psf", 0.0)) ** 2


def boxes(entries: dict, scan: dict, geom: dict, *, index_error: float, widen: float = 1.0, rows_floor: float = 1e-3,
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
    widen
        Every window's widths times this. 1 holds each population's own count remainder at its counting noise
        (:eq:`rf-window-width`); a box holding n populations' light along a ray needs n^(1/4) to hold their sum at
        the box's noise (:eq:`rf-box-bias-n`)
    rows_floor
        A box is read in every row where its voxel's beam weight at the spot's omega is at least this fraction of
        its largest
    chunk
        Populations per compiled call (one compile for all chunks)

    Returns
    -------
    dict
        Per box: ``pop``, ``hkl``, ``sign`` (+1 or -1), ``centre`` [3] (the predicted spot, read as a cell), ``g0`` [3], ``S`` and ``wcov`` [3, 3], ``omega``,
        ``slow``, ``fast``, ``photons``, ``branch``. Per window (one box in one row), sorted by row as
        :func:`anri.refine.reading.map_statistics` needs: ``wbox``, ``wrow``, ``wbranch``, ``wcentre``, ``wwcov``
        ``weight`` (the box's own voxel's beam weight there), ``dweight`` [3] (its gradient in g, at g0),
        ``binning`` (E[u] of :eq:`rf-omega-saw`, degrees) and ``light`` [3] (where its population's light is read:
        the spot's pixel at omega - E[u]).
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
                centre, instrument, slow, fast, omega, valid, omega_var, turn, coupling = (np.asarray(a)[live]
                                                                                          for a in out)  # fmt: skip
                omega = lo + np.mod(omega - lo, 360.0)  # the same rotation, in the scanned range if it is there
                k, h = np.meshgrid(idx[live], np.arange(m), indexing="ij")
                ok = (valid & np.isfinite(slow) & np.isfinite(fast) & (omega >= lo) & (omega <= hi)
                      & (slow >= 0) & (slow <= shape[0] - 1) & (fast >= 0) & (fast <= shape[1] - 1))  # fmt: skip
                parts.append((k[ok], h[ok], np.full(ok.sum(), sign), centre[ok], instrument[ok], slow[ok], fast[ok],
                              omega[ok], omega_var[ok], turn[ok], coupling[ok]))  # fmt: skip
        pop, hkl, sign, centre, instrument, slow, fast, omega, omega_var, turn, coupling = (
            np.concatenate(a) for a in zip(*parts))  # fmt: skip

        # S: the light's second moment about c (:eq:`rf-window-aniso`): instrument, spread and the indexer's error,
        # the last two rotations of c, with covariance s^2 (|c|^2 I - c c^T) per axis sd s.
        c2 = np.sum(centre**2, axis=1)
        tangent = c2[:, None, None] * np.eye(3) - centre[:, :, None] * centre[:, None, :]
        sig = np.asarray(entries["sig_rot"], float)[pop]
        S = instrument + (sig**2 + index_error**2)[:, None, None] * tangent
        S = 0.5 * (S + S.swapaxes(1, 2))  # J C J^T is symmetric only to rounding
        photons = np.asarray(entries["density"], float)[pop] * np.asarray(scan["f2"], float)[hkl]
        wcov = widen**2 * 1.5 * np.sqrt(np.maximum(photons, 1.0))[:, None, None] * S  # C = 1, no fade yet
        g0 = np.einsum("nij,nj->ni", np.linalg.inv(ubi[pop]), hkls[hkl])  # the indexer's g0 = U B h, sample frame

        s_step, f_step, det0 = (np.asarray(v) for v in detector_basis_vectors_lab(*_det(g)))
        ray = det0 + slow[:, None] * s_step + fast[:, None] * f_step
        branch = np.asarray(reading.branch_of(ray, geom))

        row_dty = jnp.asarray(np.median(dty_grid, axis=1))
        weights = []
        for sgn in (1.0, -1.0):
            sel = np.flatnonzero(sign == sgn)
            for a in range(0, len(sel), 65536):
                part = sel[a:a + 65536]
                w, dw = _row_weights(jnp.asarray(g0[part]), jnp.asarray(pos[pop[part]]), sgn, row_dty, g)
                weights.append((part, np.asarray(w), np.asarray(dw)))
        weight = np.zeros((len(pop), len(row_dty)))
        dweight = np.zeros((len(pop), len(row_dty), 3))
        for part, w, dw in weights:
            weight[part], dweight[part] = w, dw
        weights = weight
    lit = weights >= rows_floor * weights.max(axis=1, keepdims=True)
    lit &= weights > 0
    wbox, wrow = np.nonzero(lit)
    order = np.lexsort((wbox, wrow))
    wbox, wrow = wbox[order], wrow[order]
    # rf-omega-saw: a cell is read at its frame's centre, so the light of a narrow population is seen turned by E[u],
    # the sawtooth of its omega's offset from the frame centre in that row, damped by the kernel's floor.
    binning = np.zeros(len(wbox))
    offset = np.zeros(len(wbox))
    for row in np.unique(wrow):
        sel = np.flatnonzero(wrow == row)
        centres = np.sort(omega_grid[row])
        at = np.clip(np.searchsorted(centres, omega[wbox[sel]]), 1, len(centres) - 1)
        nearest = np.where(np.abs(centres[at] - omega[wbox[sel]]) < np.abs(centres[at - 1] - omega[wbox[sel]]),
                           centres[at], centres[at - 1])  # fmt: skip
        binning[sel] = sawtooth(omega[wbox[sel]] - nearest, frame_width, omega_var[wbox[sel]])
        offset[sel] = omega[wbox[sel]] - nearest
    with float64():
        light = np.asarray(_read_many(jnp.asarray(slow[wbox]), jnp.asarray(fast[wbox]),
                                      jnp.asarray(omega[wbox] - binning), g))  # fmt: skip
    # rf-bin-cov: the recorded light's covariance about its binned mean, the instrument's kernel S_I of rf-kernel.
    # Frames: S + Var(u) n n^T - kappa (c n^T + n c^T), S without the frames' binning; its mean moves by
    # 1/2 Var(u) n2 - kappa A c, which keeps |g|. Pixels are a wide grid (h^2/12 stays, within rf-bin-cov's bound).
    sig_omega2 = float(geom.get("sig_omega", 0.0)) ** 2
    v = omega_var[wbox] + sig_omega2
    n_vec = turn[wbox]
    c_vec = coupling[wbox] + n_vec * sig_omega2
    var_u, kappa = binning_moments(offset, frame_width, v, binning)
    free = instrument[wbox] - (frame_width**2 / 12) * np.einsum("wi,wj->wij", n_vec, n_vec)
    kernel = (free + var_u[:, None, None] * np.einsum("wi,wj->wij", n_vec, n_vec)
              - kappa[:, None, None] * (np.einsum("wi,wj->wij", c_vec, n_vec) + np.einsum("wi,wj->wij", n_vec, c_vec)))
    rad = np.pi / 180
    z = np.array([0.0, 0.0, 1.0])
    n2 = -rad**2 * np.c_[light[:, :2], np.zeros(len(light))]
    a_c = -rad * np.cross(z, c_vec)
    light = light + 0.5 * var_u[:, None] * n2 - kappa[:, None] * a_c
    return {
        "pop": pop, "hkl": hkl, "sign": sign, "centre": centre, "g0": g0, "S": S, "instrument": instrument,
        "wcov": wcov, "omega": omega, "omega_var": omega_var,
        "slow": slow, "fast": fast, "photons": photons, "branch": branch,
        "wbox": wbox, "wrow": wrow, "wbranch": branch[wbox], "wcentre": centre[wbox], "wwcov": wcov[wbox],
        "weight": weights[wbox, wrow], "dweight": dweight[wbox, wrow], "binning": binning, "light": light,
        "kernel": kernel,
    }  # fmt: skip
