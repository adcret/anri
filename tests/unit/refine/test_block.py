"""Refine two adjacent deformed quartz voxels from an unsegmented ImageD11 sparse count file."""

from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from Dans_Diffraction import Crystal
from scipy.linalg import polar
from scipy.spatial.transform import Rotation

from anri.crystal.lattice import lpars_to_B
from anri.crystal.structure import structure_factors
from anri.fwd.render import make_row, render_peaks
from anri.io.imaged11 import geom_from_pars, stream_sparse, write_scan
from anri.maths.utils import float64
from anri.refine import block, moments
from tests.gonio import nscope_pars


def test_dark_source_jvp():
    # Two equal cells whose squared total underflows in the quotient JVP. An absent
    # source keeps its reference placeholder even for a nonzero light seed.
    with float64():
        g = jnp.array([[1., 0., 0.], [1., 1., 0.]])
        for mass in (0., 1e-225):
            light = jnp.full(2, mass / 2)
            seed = light if mass else jnp.ones_like(light)
            value, change = jax.jvp(lambda w: moments.source_moments(g, w, g[0]), (light,), (seed,))
            assert value[0] == change[0] == mass
            for tangent in change[1:]:
                assert np.isfinite(tangent).all()
                if mass == 0:
                    np.testing.assert_array_equal(tangent, 0)


def quartz_block(path, seed=19, fluence=100.0):
    """Use the stored deformed bases as truth and one unstrained orientation as the common start."""
    data = Path(__file__).resolve().parents[2] / "data"
    with h5py.File(data / "phantoms/quartz_flyxdm/quartz_flyxdm_tmap.h5") as h:
        maps = h["TensorMap/maps"]
        truth = maps["UBI"][0, 48, 53:55]
        orient = maps["U"][0, 48, 53]
        pos = np.column_stack((maps["X"][0, 48, 53:55], maps["Y"][0, 48, 53:55], np.zeros(2)))
        lattice = np.fromstring(h["TensorMap/phases/0"][()].decode(), sep=" ")[:6]
    wl = 0.2845704100778472
    nf = 4096
    pars = {
        "y_center": nf / 2,
        "y_size": 75.0,
        "tilt_y": 0.002,
        "z_center": nf / 2,
        "z_size": 75.0,
        "tilt_z": -0.002,
        "tilt_x": 0.001,
        "distance": 300e3,
        "o11": -1.0,
        "o12": 0.0,
        "o21": 0.0,
        "o22": -1.0,
        "wavelength": wl,
    }
    hk = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 3], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, -1, 1], [1, 0, 2], [0, 1, 2]], float
    )
    intensity = structure_factors(Crystal(str(data / "cif/SiO2.cif")), hk, wl) * fluence
    with float64():
        base = orient @ np.asarray(lpars_to_B(jnp.asarray(lattice)))
        geom = geom_from_pars(
            *nscope_pars(pars), 0.0, wl * 0.0004, 0.0002, 0.0002, 0.45, 0.787, sig_psf=0.8, pol_factor=0.9
        )
    indexed = np.repeat(np.linalg.inv(base)[None], 2, axis=0)
    centres = hk @ base.T
    W = np.eye(3)[None] * ((np.linalg.norm(centres, axis=1) * 0.025) ** 2)[:, None, None]
    dtys = np.array([-1.5, -0.75, 0.0, 0.75, 1.5])
    omega = np.tile(np.arange(-179.975, 180.0, 0.05), (len(dtys), 1))
    dty = dtys[:, None] + 0.02 * (omega - omega.mean()) / 180
    i = np.arange(4 * len(hk))
    catalogue = np.column_stack([i % 2, i // 4, (i // 2) % 2])
    node, reflection, branch = catalogue.T
    weights = np.array([0.65, 1.25])
    window = (15, 13, 13)
    rng = np.random.default_rng(seed)
    photons = 0
    with float64(), h5py.File(path, "w") as out:
        for index, (om, dy) in enumerate(zip(omega, dty)):
            row = make_row(om, dy)
            f, p, light, _ = render_peaks(
                node,
                reflection,
                branch,
                {"pos": pos, "ubi": truth, "density": weights},
                hk,
                intensity,
                geom,
                row,
                window,
                (nf, nf),
            )
            f, p, light = (np.asarray(a).ravel() for a in (f, p, light))
            good = (f >= 0) & (light > 0)
            # Superpose the two voxels and both Ewald branches before drawing the observed cell counts.
            keys, idx = np.unique(f[good].astype(np.int64) * nf**2 + p[good], return_inverse=True)
            count = rng.poisson(np.bincount(idx, weights=light[good]))
            recorded = count > 0
            fr, pixel = np.divmod(keys[recorded], nf**2)
            write_scan(out, f"{index + 1}.1", fr, pixel, count[recorded], om, dy, (nf, nf))
            photons += count.sum()
    stream = stream_sparse(
        str(path), np.r_[dtys - 0.375, dtys[-1] + 0.375], "rot_center", "dty", 8192, dtype=np.float64
    )
    measured = moments.scan_statistics(stream, geom, centres, W, len(dtys))
    # Counts and their variance scale with the reflection intensity. Fix relative weights before the fit.
    factors = np.broadcast_to(np.eye(5) / np.sqrt(intensity)[:, None, None], measured.shape + (5,))
    result = block.refine(
        measured,
        centres,
        W,
        indexed,
        {"pos": pos, "ubi": indexed, "density": np.ones(2)},
        [0, 1],
        hk,
        intensity,
        catalogue,
        omega,
        dty,
        geom,
        (nf, nf),
        window,
        tolerance=1e-10,
        whitener=factors,
    )
    ground = np.linalg.solve(truth, indexed)
    parts = [polar(F) for F in ground]
    rot = np.array([r for r, _ in parts])
    strain = np.array([np.linalg.inv(u) - np.eye(3) for _, u in parts])
    errors = Rotation.from_matrix(rot.transpose(0, 2, 1) @ np.asarray(result["polar_rotation"])).magnitude()
    angle = np.degrees(Rotation.from_matrix(rot[1] @ rot[0].T).magnitude())
    return result, np.degrees(errors), np.asarray(result["effective_strain"]) - strain, angle, photons


def test_quartz_block(tmp_path):
    result, angle_error, strain_error, _, _ = quartz_block(tmp_path / "quartz.h5", fluence=900.0)
    assert result["converged"] and result["rank"] == 32
    # Recovery targets for the specified geometry, fluence and stored deformation field.
    assert angle_error.max() < 0.004
    assert np.abs(strain_error).max() < 50e-6
