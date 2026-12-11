"""A strained, cell-structured fcc disk for map-scale refiner validation."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from Dans_Diffraction import Crystal

from anri import phantom
from anri.crystal import structure
from anri.crystal.lattice import U_B_to_UBI
from anri.fwd.render import _peak_shape, make_row, render_row
from anri.io.imaged11 import geom_from_pars, motor_grid, segment, write_scan
from anri.io.params import HC
from anri.maths.rotation import mean_rotation
from anri.maths.utils import float64
from anri.simulate.stages import simulate_sparse
from tests.gonio import nscope_pars


def _map_inputs(seed, n, fluence, omega_range, ostep, *, rings=5, dty_step=1.0, step=1.0, material="Fe_fcc",
                phantom_options=None, scan=None):
    """Build the truth, the independently indexed start, and the inputs for simulate_sparse.

    ``step`` is the voxel pitch in micrometres, ``material`` an fcc CIF in tests/data/cif, ``phantom_options``
    overrides :func:`anri.phantom.polycrystal`'s options, and ``scan`` overrides the synthetic instrument with
    ImageD11 parameters (``wavelength`` in angstrom, ``distance`` in micrometres, ``y_center``, ``z_center`` and tilts)
    and a ``det_shape``.
    """
    radius = (n - 1) * step / 2
    options = {
        "n_grains": 5,
        "cell_size": 3 * step,
        "cell_spread_deg": 0.03,
        "cell_walk_deg": 0.02,
        "cell_sig_deg": 0.02,
        "twin_grains": 0,
        "strain_rms": 3e-4,
        **(phantom_options or {}),
    }
    ph = phantom.polycrystal(n, step, radius, seed=seed, **options)
    n_grains = options["n_grains"]
    inside = ph["inside"]
    pos, grain, cell = ph["pos"][inside.ravel()], ph["grain"][inside], ph["cell"][inside]
    orientations = ph["U"][inside]
    crystal = Crystal(str(Path(__file__).resolve().parents[2] / f"data/cif/{material}.cif"))
    lattice = structure.lattice_parameters(crystal)
    B = structure.B_matrix(lattice)
    # phantom.tensormap's sample-frame direct strain multiplies each unstrained UBI on the right.
    ubi = np.asarray(U_B_to_UBI(orientations, B)) @ (np.eye(3) + ph["strain"][grain])
    means = jax.vmap(mean_rotation, in_axes=(None, 0))(orientations, np.arange(n_grains)[:, None] == grain)
    reference = np.asarray(U_B_to_UBI(means, B))[grain]
    left, stretch, right_t = np.linalg.svd(np.linalg.solve(ubi, reference))
    rotation = left @ right_t
    strain = (right_t.swapaxes(1, 2) * (1 / stretch - 1)[:, None, :]) @ right_t

    wl = HC / 54.0 if scan is None else scan["wavelength"]
    if not isinstance(rings, (int, np.integer)) or not 1 <= rings <= 20:
        raise ValueError("supply 1 to 20 fcc rings")
    if not np.isfinite(dty_step) or dty_step <= 0:
        raise ValueError("dty_step must be finite and positive")
    # Squared indices through 64 cover the first twenty distinct fcc powder lines.
    table = structure.reflections(lattice, 225, wl, np.sqrt(12 if rings <= 5 else 64) / lattice[0])
    shell, _ = structure.rings(table["ds"])
    keep = shell < rings
    hkls = table["hkl"][keep]
    f2 = structure.structure_factors(crystal, hkls, wl)
    f2 *= fluence * dty_step / f2[shell[keep] < 5].max()
    # At 54 keV and 150 mm the 222 ring has radius 451 pixels.
    size = 1024
    if rings > 5:
        # Grow the active area in whole pixels, retaining the first rings' subpixel centres.
        radius_px = 150e3 / 75 * np.tan(np.deg2rad(table["tth"][keep].max()))
        size = max(size, 256 * int(np.ceil((radius_px * 1.02 + 8) / 128)))
    pars = {
        "y_center": size / 2,
        "z_center": size / 2,
        "y_size": 75.0,
        "z_size": 75.0,
        "tilt_x": 0.001,
        "tilt_y": 0.002,
        "tilt_z": -0.002,
        "distance": 150e3,
        "o11": -1.0,
        "o12": 0.0,
        "o21": 0.0,
        "o22": -1.0,
        "wavelength": wl,
    }
    det_shape = (size, size)
    if scan is not None:
        pars.update({k: v for k, v in scan.items() if k != "det_shape"})
        det_shape = tuple(scan["det_shape"])
    # Synthetic Gaussian optics: 80 µrad convergence and a 0.6 pixel detector PSF.
    # A 5-pixel window then extends at least 2 pixels beyond even a half-pixel centre.
    geom = geom_from_pars(
        *nscope_pars(pars),
        0.0,
        wl * 0.0004,
        80e-6,
        80e-6,
        step / np.sqrt(8 * np.log(2)),
        step,
        sig_psf=0.6,
        pol_factor=0.9,
    )
    edge = (np.ceil(radius / step) + 2) * step
    omega, dty = motor_grid(omega_range, ostep, (-edge, edge), dty_step)
    sig_rot = ph["sig_rot"][inside] if "sig_rot" in ph else np.zeros(len(pos))  # no intrinsic spread asked for
    entries = {"pos": pos, "ubi": ubi, "density": np.ones(len(pos)), "sig_rot": sig_rot}
    return {
        "entries": entries,
        "pos": pos,
        "reference_ubi": reference,
        "true_rotation": rotation,
        "true_strain": strain,
        "grain": grain,
        "cell": cell,
        "grain_strain": ph["strain"],
        "geom": geom,
        "hkls": hkls,
        "f2": f2,
        "det_shape": det_shape,
        "omega": omega,
        "dty": dty,
        "ybinedges": np.r_[dty[:, 0] - dty_step / 2, dty[-1, 0] + dty_step / 2],
    }


@partial(jax.jit, static_argnames="detector")
def _widest_omega(ubi, pos, hkls, sig, geom, *, detector=False):
    """Largest diffracting omega sd, optionally with the slow and fast pixel sds."""

    def variance(u, p, h, spread, sign):
        _, shape, valid = _peak_shape(u, p, h, sign, spread, {"dty_mid": geom["y0"]}, geom)
        return jnp.where(valid, jnp.stack(shape[:3]) if detector else shape[2], 0.0)

    branches = jax.vmap(variance, (None, None, None, None, 0))
    reflections = jax.vmap(branches, (None, None, 0, None, None))

    def widest_in_cell(cell):
        u, p, spread = cell
        return jnp.max(reflections(u, p, hkls, spread, jnp.array([1.0, -1.0])), axis=(0, 1))

    return jnp.sqrt(jnp.max(jax.lax.map(widest_in_cell, (ubi, pos, sig)), axis=0))


def _finish_row(scans, i, parts, omega, dty, shape, cut, pixels_in_spot):
    """Join consecutive exposures and group their sparse counts, keeping one scan per dty."""
    names = [f"{i * parts + j + 1}.1" for j in range(parts)]
    counts = np.concatenate([scans[name]["intensity"][:] for name in names])
    if parts == 1 and pixels_in_spot == 1:
        return len(counts), int(counts.sum(dtype=np.uint64))
    nnz = np.concatenate([scans[name]["nnz"][:] for name in names])
    frame = np.repeat(np.arange(len(nnz)), nnz)
    pixel = np.concatenate(
        [scans[name]["row"][:].astype(np.int64) * shape[1] + scans[name]["col"][:] for name in names]
    )
    keep = (frame < len(omega)) & segment(frame, pixel, counts, shape, cut, pixels_in_spot)
    for name in names:
        del scans[name]
    counts = counts[keep]
    written = write_scan(scans, f"{i + 1}.1", frame[keep], pixel[keep], counts, omega, dty, shape)
    return written, int(counts.sum(dtype=np.uint64))


def _render_window(bed, ostep):
    ent = bed["entries"]
    _, first = np.unique(np.column_stack((bed["grain"], bed["cell"])), axis=0, return_index=True)
    wide = np.any(np.sum(bed["hkls"] ** 2, axis=1) > 12)
    sd = _widest_omega(
        ent["ubi"][first], ent["pos"][first], bed["hkls"], ent["sig_rot"][first], bed["geom"], detector=bool(wide)
    )
    if wide:
        slow, fast, omega = np.asarray(sd)
        # A half-width of ceil(3.2 sigma) covers the displaced subpixel centre.
        return (
            2 * int(np.ceil(3 * omega / ostep)) + 1,
            max(5, 2 * int(np.ceil(3.2 * slow)) + 1),
            max(5, 2 * int(np.ceil(3.2 * fast)) + 1),
        )
    return 2 * int(np.ceil(3 * float(sd) / ostep)) + 1, 5, 5


def expected_cells(bed):
    """Yield merged, unrounded truth light before recording, in the map reader's native chunk format."""
    for r, (omega, dty) in enumerate(zip(bed["omega"], bed["dty"])):
        # The bed renders in two sweeps. The split also bounds the memory of the pixel merge.
        for indices in np.array_split(np.arange(len(omega)), 2 if len(omega) >= 4 else 1):
            with float64():
                frame, pixel, lam, _ = render_row(
                    bed["entries"], bed["hkls"], bed["f2"], bed["geom"], make_row(omega[indices], dty[indices]),
                    bed["det_shape"], bed["window"], batch=32, min_value=0,
                )
            slow, fast = np.divmod(pixel, bed["det_shape"][1])
            yield slow, fast, omega[indices[frame]], np.full(len(frame), r, np.int32), lam


def small_map(
    path,
    seed=0,
    cut=0,
    pixels_in_spot=1,
    fluence=400.0,
    n=21,
    *,
    omega_range=(-180.0, 180.0),
    ostep=0.05,
    window=None,
    rings=5,
    dty_step=1.0,
    max_frames=None,
    min_capture=0.99,
    frames_per_sweep=None,
    **inputs,
):
    """Write one ImageD11 sparse count file and return its motor grids, geometry, truth and indexed start.

    The disk fills an n-by-n grid at 1 µm pitch. Fluence scales the strongest reflection before
    illumination, Lorentz and polarisation. Returned ``f2`` includes this scale. The entries in
    ``entries`` render the truth. Substitute ``reference_ubi`` for their UBIs to render the start.
    ``ybinedges`` bins the sparse file's dty readings. ``photons`` counts the recorded photons.
    The returned ``window`` is the same fixed support for the renderer and the refiner. By default
    it holds at least three omega standard deviations on either side of the broadest reflection.
    The scan renders in two sweeps to bound the pixel merge (one for a scan shorter than four frames). Each sweep
    integrates the parts of all peaks that enter its exposures. The sweeps join in file order.
    Per-row peak diagnostics count a source in both sweeps when it reaches their common edge.
    The simulator draws and thresholds every count. ImageD11's group rule uses sparse pixels.
    ``rings`` selects the lowest fcc powder lines in d*. Extra rings enlarge the detector
    at the same distance and pixel pitch. ``dty_step`` is in µm and scales the per-row
    exposure, keeping the fluence per unit translation distance fixed. Further keyword ``inputs`` go to
    ``_map_inputs`` (voxel step, material, phantom options, scan geometry). ``max_frames`` lets broad peaks take
    larger windows (window classes of :func:`anri.fwd.render.render_row`); ``min_capture`` is the smallest peak
    capture accepted. ``frames_per_sweep`` bounds the frames rendered at once (default: two sweeps per row).
    """
    with float64():
        bed = _map_inputs(seed, n, fluence, omega_range, ostep, rings=rings, dty_step=dty_step, **inputs)
        if window is None:
            window = _render_window(bed, ostep)
        omega, dty = bed["omega"], bed["dty"]
        rows, frames = omega.shape
        parts = 2 if frames >= 4 else 1
        if frames_per_sweep is not None:
            # Each sweep holds every rendered cell of the peaks it reaches: bound its frames to bound host memory.
            parts = max(parts, -(-frames // frames_per_sweep))
        width = (frames + parts - 1) // parts
        pad = width * parts - frames
        # A partial last sweep needs the same shape. Discard these extra exposures when joining.
        om = np.column_stack((omega, omega[:, -1:] + ostep * np.arange(1, pad + 1)))
        dy = np.pad(dty, ((0, 0), (0, pad)), mode="edge")
        sweeps = simulate_sparse(
            str(path),
            bed["entries"],
            bed["hkls"],
            bed["f2"],
            bed["geom"],
            om.reshape(rows * parts, width),
            dy.reshape(rows * parts, width),
            bed["det_shape"],
            cut=cut,
            pixels_in_spot=1,
            noise="poisson",
            seed=seed,
            window=window,
            batch=32,
            max_frames=max_frames,
        )
    stats = {key: values.reshape(rows, parts).sum(1) for key, values in sweeps.items() if key != "captured_min"}
    stats["captured_min"] = sweeps["captured_min"].reshape(rows, parts).min(1)
    photons = 0
    with h5py.File(path, "r+") as scans:
        for i in range(rows):
            pixels, count = _finish_row(scans, i, parts, omega[i], dty[i], bed["det_shape"], cut, pixels_in_spot)
            stats["n_pixels"][i] = pixels
            photons += count
    capture = np.min(stats["captured_min"])
    if not capture > min_capture:
        raise ValueError(f"Minimum in-scan peak capture {capture:.5f}. Widen the render window.")
    return {**bed, "path": str(path), "window": window, "stats": stats, "photons": photons}
