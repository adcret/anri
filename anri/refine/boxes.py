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
from types import ModuleType
from typing import Union

import jax
import jax.numpy as jnp
import numpy as np

from anri.diffract.scatter import omega_from_core, omega_solns_core, scale_norm_k
from anri.fwd.peak import hkl_to_k_omega
from anri.geom.beam import beam_weight
from anri.geom.detector import detector_basis_vectors_lab, raytrace_to_det
from anri.geom.gonio import dty_and_origin_lab, origin_lab, scan_rotation
from anri.maths.rotation import skew
from anri.maths.utils import float64

from . import moments, reading

_Array = Union[np.ndarray, jax.Array]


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


def _harmonics(offset: _Array, h: float | jax.Array, var: _Array, terms: int, xp: ModuleType) -> tuple:
    """Return frequencies, signed damping and phases for the frame series in NumPy or JAX."""
    k = xp.arange(1, terms + 1)
    damping = xp.exp(-2 * np.pi**2 * k**2 * xp.asarray(var)[..., None] / h**2)
    return k, xp.where(k % 2, damping, -damping), 2 * np.pi * k * xp.asarray(offset)[..., None] / h


def _mean(series: tuple, h: float | jax.Array, xp: ModuleType) -> _Array:
    """Return the signed mean displacement in degrees, :eq:`rf-omega-saw`."""
    k, e, angle = series
    return h / np.pi * xp.sum((e / k) * xp.sin(angle), axis=-1)


def _variance_slope(series: tuple, h: float | jax.Array, mean: _Array, xp: ModuleType) -> tuple:
    """Return the displacement variance and the slope of its mean, :eq:`rf-bin-cov`."""
    k, e, angle = series
    a = e * xp.cos(angle)
    second = h**2 / 12 - (h**2 / np.pi**2) * xp.sum(a / k**2, axis=-1)
    return xp.maximum(second - xp.asarray(mean) ** 2, 0.0), 2 * xp.sum(a, axis=-1)


def sawtooth(offset: np.ndarray, h: float, var: np.ndarray, terms: int = 64) -> np.ndarray:
    """Return E[u] of :eq:`rf-omega-saw` for a point population at ``offset`` from its frame's centre (degrees)."""
    return np.asarray(_mean(_harmonics(offset, h, var, terms, np), h, np))


def binning_moments(offset: np.ndarray, h: float, var: np.ndarray, mean_u: np.ndarray, terms: int = 64) -> tuple:
    """Return Var(u) and kappa = Cov(y, u) / v of :eq:`rf-bin-cov` for Gaussian omega N(offset, var) on frames of h."""
    return _variance_slope(_harmonics(offset, h, var, terms, np), h, mean_u, np)


def binning_spread(offset: np.ndarray, h: float, var: np.ndarray, mean_var: np.ndarray, terms: int = 24,
                   chunk: int = 65536) -> np.ndarray:  # fmt: skip
    """Return the binning offset's variance over the mean's error (:eq:`rf-omega-mean-error`).

    The mean omega is off by a Gaussian of variance ``mean_var`` (deg^2); the light's floor is ``var`` (deg^2), the
    frames h wide.

    E[u](x + d) = sum b_k sin(k (theta + phi)), b_k = (h / pi) (-1)^(k + 1) e_k / k, phi = 2 pi d / h ~ N(0, s^2);
    E sin(A + k phi) sin(B + l phi) = (cos(A - B) c_(k-l) - cos(A + B) c_(k+l)) / 2, c_m = exp(-m^2 s^2 / 2).
    """
    offset, var, mean_var = (np.broadcast_to(np.asarray(a, float), np.shape(offset)) for a in (offset, var, mean_var))
    k = np.arange(1, terms + 1)
    out = np.zeros(offset.shape)
    for a in range(0, offset.size, chunk):
        sl = slice(a, a + chunk)
        b = (h / np.pi) * ((-1.0) ** (k + 1) / k) * np.exp(-2 * np.pi**2 * k**2 * var[sl, None] / h**2)
        th = 2 * np.pi * offset[sl, None] / h
        s2 = (2 * np.pi / h) ** 2 * mean_var[sl, None, None]
        dk = k[:, None] - k[None, :]
        sk = k[:, None] + k[None, :]
        A = k[None, :] * th  # [w, K]
        cdiff = np.cos(A[:, :, None] - A[:, None, :]) * np.exp(-(dk**2) * s2 / 2)
        csum = np.cos(A[:, :, None] + A[:, None, :]) * np.exp(-(sk**2) * s2 / 2)
        second = 0.5 * np.einsum("wk,wl,wkl->w", b, b, cdiff - csum)
        mean = np.sum(b * np.exp(-(k**2) * s2[:, :, 0] / 2) * np.sin(A), axis=1)
        out[sl] = np.maximum(second - mean**2, 0.0)
    return out


def _psf_variance(geom: dict) -> float:
    mix = geom.get("psf_mix")
    if mix:
        return float(sum(w * sd**2 for w, sd in mix))
    return float(geom.get("sig_psf", 0.0)) ** 2



def _binned(omega: np.ndarray, omega_var: np.ndarray, wrow: np.ndarray, omega_grid: np.ndarray, h: float,
            e2: np.ndarray) -> tuple:  # fmt: skip
    """Return each window's offset from its row's nearest frame centre and E[u] (:eq:`rf-omega-saw`), degrees.

    A cell is read at its frame's centre, so the light of a narrow population is seen turned by E[u], the sawtooth of
    its omega's offset, damped by the kernel's floor (and by the mean's error e2, :eq:`rf-omega-mean-error`).
    """
    binning, offset = np.zeros(len(omega)), np.zeros(len(omega))
    for row in np.unique(wrow):
        sel = np.flatnonzero(wrow == row)
        centres = np.sort(omega_grid[row])
        at = np.clip(np.searchsorted(centres, omega[sel]), 1, len(centres) - 1)
        nearest = np.where(np.abs(centres[at] - omega[sel]) < np.abs(centres[at - 1] - omega[sel]),
                           centres[at], centres[at - 1])  # fmt: skip
        offset[sel] = omega[sel] - nearest
        binning[sel] = sawtooth(offset[sel], h, omega_var[sel] + e2[sel])
    return offset, binning


def _omega_slope(g: jax.Array, r: jax.Array, geom: dict) -> jax.Array:
    """Negative Ewald derivative in radians per reciprocal length (:eq:`rf-omega-response`)."""
    outgoing = r.T @ scale_norm_k(geom["k_in_lab"], geom["wavelength"]) + g
    return outgoing / (outgoing @ jnp.cross(geom["frame"]["R_A"][2], g))


def _scales(g: jax.Array, omega: jax.Array, precision: jax.Array, pos: jax.Array, spread: jax.Array,
            error: jax.Array, photons: jax.Array, geom: dict) -> jax.Array:  # fmt: skip
    """Angular magnification, inverse width, beam and window scales and count check (:eq:`rf-scale-diagnostic`)."""
    frame = geom["frame"]
    slope = _omega_slope(g, scan_rotation(frame, omega), geom)
    magnification = jnp.linalg.norm(jnp.cross(g, slope))
    turn = skew(g)
    inverse_width = jnp.sqrt(jnp.linalg.eigvalsh(turn.T @ precision @ turn)[-1])
    radius = jnp.linalg.norm(jnp.cross(frame["R_A"][2], pos))
    inverse_beam = radius * magnification / geom["sig_beam"]
    beam = spread * inverse_beam
    window = jnp.hypot(spread, error) * jnp.maximum(inverse_width, inverse_beam)
    return jnp.stack([magnification, inverse_width, beam, window, jnp.sqrt(photons) * beam**2 / 2])


def _response(g: jax.Array, light: jax.Array, omega: jax.Array, binning: jax.Array, kappa: jax.Array,
              geom: dict) -> jax.Array:  # fmt: skip
    """Return the derivative of a binned vector at a simple Ewald crossing (:eq:`rf-omega-response`)."""
    frame = geom["frame"]
    axis = frame["R_A"][2]
    r = scan_rotation(frame, omega)
    slope = _omega_slope(g, r, geom)
    return scan_rotation(frame, omega - binning).T @ r - kappa * jnp.outer(jnp.cross(axis, light), slope)


_responses = jax.jit(jax.vmap(_response, (0, 0, 0, 0, 0, None)))


def _binned_kernel(light: _Array, instrument: _Array, n: _Array, c: _Array, h: float | jax.Array, var_u: _Array, kappa: _Array, axis: _Array,
                   xp: ModuleType) -> tuple:  # fmt: skip
    """Apply the second-order binning corrections to the mean and covariance (:eq:`rf-bin-cov`)."""
    nn = n[..., :, None] * n[..., None, :]
    cn = c[..., :, None] * n[..., None, :] + n[..., :, None] * c[..., None, :]
    kernel = instrument + (var_u - h**2 / 12)[..., None, None] * nn - kappa[..., None, None] * cn
    rad = np.pi / 180
    n2 = rad**2 * xp.cross(axis, xp.cross(axis, light))
    a_c = -rad * xp.cross(axis, c)
    return light + 0.5 * var_u[..., None] * n2 - kappa[..., None] * a_c, kernel


def _read_light(slow: np.ndarray, fast: np.ndarray, omega: np.ndarray, omega_var: np.ndarray, offset: np.ndarray,
                binning: np.ndarray, instrument: np.ndarray, n_vec: np.ndarray, coupling: np.ndarray, g0: np.ndarray,
                h: float, geom: dict, e2: np.ndarray) -> tuple:  # fmt: skip
    """Return where each window's light is read, its kernel, its slope term and its binning spread.

    Per window: the spot's pixel and omega, the omega kernel's floor variance, the offset and E[u] of
    :func:`_binned`, the instrument's covariance, the read Jacobian n = dg/d(omega read), the coupling c and g0.
    Returns ``light`` [W, 3] (:eq:`rf-omega-saw`, :eq:`rf-bin-cov`), ``kernel`` [W, 3, 3] (:eq:`rf-kernel`),
    ``turn_fix`` [W, 3, 3] (:eq:`rf-omega-slope`) and ``bin_spread`` [W] (:eq:`rf-omega-mean-error`; zero where e2 is).
    """
    with float64():
        light = np.asarray(_read_many(jnp.asarray(slow), jnp.asarray(fast), jnp.asarray(omega - binning),
                                      jax.device_put(geom)))  # fmt: skip
    # rf-bin-cov: the recorded light's covariance about its binned mean, the instrument's kernel S_I of rf-kernel.
    # Frames: S + Var(u) n n^T - kappa (c n^T + n c^T), S without the frames' binning; its mean moves by
    # 1/2 Var(u) n2 - kappa A c, which keeps |g|. Pixels are a wide grid (h^2/12 stays, within rf-bin-cov's bound).
    sig_omega2 = float(geom.get("sig_omega", 0.0)) ** 2
    v = omega_var + sig_omega2
    bin_spread = np.zeros(len(omega)) if not np.any(e2) else binning_spread(offset, h, v, e2)
    v = v + e2
    c_vec = coupling + n_vec * sig_omega2
    var_u, kappa = binning_moments(offset, h, v, binning)
    light, kernel = _binned_kernel(light, instrument, n_vec, c_vec, h, var_u, kappa, rotation_axis(geom["frame"]), np)
    with float64():
        small = {key: geom[key] for key in ("k_in_lab", "wavelength", "frame")}
        response = np.asarray(_responses(g0, light, omega, binning, kappa, small))
    return light, kernel, response, bin_spread


def rotation_axis(frame: dict) -> np.ndarray:
    """Return the rotation axis in the sample frame, R_A^T z (:eq:`rf-turn-search`)."""
    return np.asarray(frame["R_A"], float).T @ np.array([0.0, 0.0, 1.0])


def axis_turn(frame: dict, delta: np.ndarray) -> np.ndarray:
    """Return T = R_A^T R_z(delta) R_A [..., 3, 3], the turn by delta (degrees) about the rotation axis.

    A population turned by T diffracts at omega - delta, at the same pixel (:eq:`rf-turn-search`).
    """
    ra = np.asarray(frame["R_A"], float)
    d = np.radians(np.asarray(delta, float))
    rz = np.zeros(d.shape + (3, 3))
    rz[..., 0, 0] = rz[..., 1, 1] = np.cos(d)
    rz[..., 1, 0] = np.sin(d)
    rz[..., 0, 1] = -rz[..., 1, 0]
    rz[..., 2, 2] = 1.0
    return ra.T @ rz @ ra


@partial(jax.jit, static_argnames="etasign")
def _window_weights(g0: jax.Array, pos: jax.Array, etasign: float, dty: jax.Array, geom: dict) -> tuple:
    """Return [windows] beam weights of each window's voxel at its row's dty, and their gradients in g [.., 3]."""
    return jax.vmap(jax.value_and_grad(_beam), (0, 0, None, 0, None))(g0, pos, etasign, dty, geom)


def turned(b: dict, delta: np.ndarray, pos: np.ndarray, scan: dict, geom: dict) -> dict:
    """Return each window as its population turned by ``delta`` [populations] degrees about the axis would give it.

    :eq:`rf-turn-search`: the spot diffracts at omega - delta on the same pixel; the read Jacobian, instrument
    covariance, coupling and g0 turn by T; the binning offset, slope, read position and kernel are taken there from
    the floor alone (no mean error), and the beam's weight and its gradient at the new omega. ``b`` from
    :func:`boxes`, ``pos`` the populations' positions. Returns ``light``, ``kernel``, ``turn_fix``, ``g0``,
    ``weight``, ``dweight``, per window.
    """
    wbox, wrow = b["wbox"], b["wrow"]
    pop = b["pop"][wbox]
    delta = np.asarray(delta, float)
    T = axis_turn(geom["frame"], delta[pop])
    rot = lambda a: np.einsum("wij,wj->wi", T, a)
    omega_grid = np.asarray(scan["omega"], float)
    h = float(np.median(np.abs(np.diff(omega_grid, axis=1))))
    omega = b["omega"][wbox] - delta[pop]
    zero = np.zeros(len(wbox))
    floor = b["omega_var"][wbox] + float(geom.get("sig_omega", 0.0)) ** 2
    offset, binning = _binned(omega, floor, wrow, omega_grid, h, zero)
    g0 = rot(b["g0"][wbox])
    instrument = np.einsum("wij,wjk,wlk->wil", T, b["instrument"][wbox], T)
    light, kernel, turn_fix, _ = _read_light(b["slow"][wbox], b["fast"][wbox], omega, b["omega_var"][wbox], offset,
                                             binning, instrument, rot(b["turn"][wbox]), rot(b["coupling"][wbox]), g0,
                                             h, geom, zero)  # fmt: skip
    weight, dweight = np.zeros(len(wbox)), np.zeros((len(wbox), 3))
    row_dty = np.median(np.asarray(scan["dty"], float), axis=1)
    sign = b["sign"][wbox]
    size = 1 << 18
    with float64():
        g = jax.device_put(geom)
        for sgn in (1.0, -1.0):
            sel = np.flatnonzero(sign == sgn)
            for a in range(0, len(sel), size):
                part = sel[a:a + size]
                part = np.r_[part, np.full(size - len(part), part[-1])]  # one shape for every call
                w, dw = _window_weights(jnp.asarray(g0[part]), jnp.asarray(pos[pop[part]]), sgn,
                                        jnp.asarray(row_dty[wrow[part]]), g)  # fmt: skip
                weight[part], dweight[part] = np.asarray(w), np.asarray(dw)
    return {"light": light, "kernel": kernel, "turn_fix": turn_fix, "g0": g0, "weight": weight, "dweight": dweight}


def boxes(entries: dict, scan: dict, geom: dict, *, index_error: float, widen: float = 1.0, rows_floor: float = 1e-3,
          chunk: int = 64, fixed: dict | None = None, mean_error: np.ndarray | None = None) -> dict:  # fmt: skip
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
    fixed
        Boxes made before (by this function, for the same populations, hkls and scan). Their boxes and windows are
        kept, where the indexer put them (centres, covariances, rows), and only what depends on each population's
        current mean is recomputed from ``entries``: where its light is read, the kernel, the binning and the beam's
        weights (:eq:`rf-mean-omega`'s outer step, entries at the current means). A box whose spot leaves the
        scan keeps its old values.
    mean_error
        Each population's uncertainty in its mean omega, sd in degrees (:eq:`rf-omega-mean-error`): the binning
        offset and its slope are averaged over it (the floor's variance plus its square), and ``bin_spread`` holds
        what that leaves. None: the means are taken as known.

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
    if fixed is not None:
        # Keep the old boxes: align the new spots to them by (population, reflection, sign).
        key = lambda p_, h_, s_: (np.asarray(p_, np.int64) * m + np.asarray(h_)) * 2 + (np.asarray(s_) < 0)
        new_key, old_key = key(pop, hkl, sign), key(fixed["pop"], fixed["hkl"], fixed["sign"])
        order_new = np.argsort(new_key)
        at = np.clip(np.searchsorted(new_key[order_new], old_key), 0, len(new_key) - 1)
        found = new_key[order_new][at] == old_key
        src = order_new[at]
        n_box = len(old_key)

        def take(new_arr: np.ndarray, old_arr: np.ndarray) -> np.ndarray:
            out = np.array(old_arr, copy=True)
            out[found] = new_arr[src[found]]
            return out

        omega, omega_var = take(omega, fixed["omega"]), take(omega_var, fixed["omega_var"])
        slow, fast = take(slow, fixed["slow"]), take(fast, fixed["fast"])
        instrument = take(instrument, fixed["instrument"])
        turn = take(turn, fixed["turn"]) if "turn" in fixed else turn[src]
        coupling = take(coupling, fixed["coupling"]) if "coupling" in fixed else coupling[src]
        g0 = take(g0, fixed["g0"])
        w_old = np.zeros((n_box, weights.shape[1]))
        dw_old = np.zeros((n_box, weights.shape[1], 3))
        w_old[fixed["wbox"], fixed["wrow"]] = fixed["weight"]
        dw_old[fixed["wbox"], fixed["wrow"]] = fixed["dweight"]
        weights, dweight = take(weights, w_old), take(dweight, dw_old)
        pop, hkl, sign = fixed["pop"], fixed["hkl"], fixed["sign"]
        centre, S, wcov, photons, branch = fixed["centre"], fixed["S"], fixed["wcov"], fixed["photons"], fixed["branch"]
        wbox, wrow = fixed["wbox"], fixed["wrow"]
    else:
        lit = weights >= rows_floor * weights.max(axis=1, keepdims=True)
        lit &= weights > 0
        wbox, wrow = np.nonzero(lit)
        order = np.lexsort((wbox, wrow))
        wbox, wrow = wbox[order], wrow[order]
    e2w = np.zeros(len(wbox)) if mean_error is None else np.asarray(mean_error, float)[pop[wbox]] ** 2
    floor = omega_var[wbox] + float(geom.get("sig_omega", 0.0)) ** 2
    offset, binning = _binned(omega[wbox], floor, wrow, omega_grid, frame_width, e2w)
    light, kernel, turn_fix, bin_spread = _read_light(slow[wbox], fast[wbox], omega[wbox], omega_var[wbox], offset,
                                                      binning, instrument[wbox], turn[wbox], coupling[wbox], g0[wbox],
                                                      frame_width, geom, e2w)  # fmt: skip
    return {
        "pop": pop, "hkl": hkl, "sign": sign, "centre": centre, "g0": g0, "S": S, "instrument": instrument,
        "wcov": wcov, "omega": omega, "omega_var": omega_var, "turn": turn, "coupling": coupling,
        "slow": slow, "fast": fast, "photons": photons, "branch": branch,
        "wbox": wbox, "wrow": wrow, "wbranch": branch[wbox], "wcentre": centre[wbox], "wwcov": wcov[wbox],
        "weight": weights[wbox, wrow], "dweight": dweight[wbox, wrow], "binning": binning, "light": light,
        "kernel": kernel, "turn_fix": turn_fix, "bin_spread": bin_spread,
    }  # fmt: skip
