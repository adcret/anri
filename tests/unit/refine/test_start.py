"""An indexed populations/entries pair supplies the same reference as the renderer."""

from itertools import product

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anri.crystal.structure import B_matrix
from anri.fwd.render import make_row, render_peaks
from anri.io import params, provenance
from anri.maths.utils import float64
from anri.refine import moments, rays
from anri.refine.start import from_index
from tests.gonio import nscope_gonio


def test_index_start(tmp_path):
    hist, fit, pop, sparse, ds = (tmp_path / (s + ".h5") for s in ("hist", "fit", "populations", "counts", "scan"))
    entries = tmp_path / "populations_entries.npz"
    lattice = np.array([3.0, 3.2, 3.4, 88.0, 93.0, 101.0])
    hkls = np.array([h for h in product((-1, 0, 1), repeat=3) if any(h)])
    U = Rotation.from_euler("zyx", [[45, 28, -7], [10, 4, 17]], degrees=True).as_matrix()
    ubi = np.linalg.inv(U @ B_matrix(lattice))
    frac = np.array([0.75, 0.25])
    sig = np.radians([0.02, 0.04])
    pars = {
        "wavelength": 0.25,
        "distance": 10000.0,
        "y_center": 64.0,
        "z_center": 64.0,
        "y_size": 75.0,
        "z_size": 75.0,
        "tilt_x": 0.0,
        "tilt_y": 0.0,
        "tilt_z": 0.0,
        "o11": 1.0,
        "o12": 0.0,
        "o21": 0.0,
        "o22": -1.0,
    }
    motors = np.arange(-179.5, 180.0)
    with h5py.File(ds, "w") as h:
        h.attrs.update(omegamotor="rot", dtymotor="dty", sparsefile=str(sparse))
        h["scans"] = [b"1.1"]
        h["omega"] = motors[None, :]
        h["dty"] = np.ones((1, len(motors)))
        h["ybincens"], h["ybinedges"], h["obinedges"] = [1.0], [0.5, 1.5], np.arange(-180.0, 181.0)
    with h5py.File(sparse, "w") as h:
        h["1.1/measurement/dty"] = np.linspace(0.9, 1.1, len(motors))
        h["1.1/measurement/i0"] = np.tile([1.0, 3.0], len(motors) // 2)
        h["1.1/nnz"] = np.r_[1, 1, np.zeros(len(motors) - 2, int)]
        h["1.1/row"], h["1.1/col"], h["1.1/intensity"] = [5, 6], [7, 8], [2, 9]
        h["1.1"].attrs.update(shape0=128, shape1=128)
    with h5py.File(hist, "w") as h:
        provenance.write_provenance(
            h,
            "histogram",
            None,
            {"monitor": "i0"},
            {
                "phase": "p",
                "lattice": lattice,
                "space_group": 1,
                "sparsefile": str(sparse),
                "dataset_file": str(ds),
                "polarisation": 0.9,
            },
        )
        provenance.write_gonio(h, nscope_gonio())
        provenance.write_attrs(h.create_group("geometry"), pars)
        h["rings/hkls"], h["rings/F2"] = hkls, np.ones(len(hkls))
        q = params.quantity
        h["provenance"].attrs["geometry_file"] = params.dumps_tables(
            {
                "beam": {"profile": "gaussian", "fwhm": q(1.0, "um"), "bandwidth": q(0.001, "1")},
                "optics": {"lens": {"convergence": q([1e-4, 2e-4], "rad")}},
                "detector": {"sensor1": {"shape": [128, 128], "psf": {"core": q(0.5, "px")}}},
            }
        )
    with h5py.File(fit, "w") as h:
        provenance.write_provenance(h, "fit", str(hist), {}, {"y0": 1.0, "voxel_size": 0.8})
        h["pos"], h["seen"], h["f"] = [[0.0, 0.0, 0.0]], [1.0], [2 * frac]
    with h5py.File(pop, "w") as h:
        provenance.write_provenance(h, "populations", str(fit), {}, {})
        h["present"], h["frac"], h["U_pop"] = [[True, True]], frac[None], U[None]
        h["spread"] = np.degrees(sig[None]) * np.sqrt(3.0)
    np.savez(
        entries,
        ubi=ubi,
        voxel=[0, 0],
        population=[0, 1],
        pos=np.zeros((2, 3)),
        sig_rot=sig,
        density=2 * frac,
        seen=[1.0, 1.0],
        phase="p",
        lattice=lattice,
        space_group=1,
        voxel_size=0.8,
    )
    both = from_index(pop, entries)
    np.testing.assert_array_equal(both["fraction"], frac)
    np.testing.assert_array_equal(both["pos"], np.zeros((2, 3)))
    np.testing.assert_array_equal(both["sig_rot"], sig)
    ((corrected, raw),) = both["chunks"]
    np.testing.assert_array_equal(raw, [2, 9])
    np.testing.assert_array_equal(corrected[-1], [4, 6])
    np.testing.assert_array_equal(corrected[-2], [0, 0])
    start = from_index(pop, min_frac=0.5)
    geo, scan = start["geom"], start["scan"]
    assert start["ubi"].shape == (1, 3, 3) and start["ubi"].dtype == np.float64
    np.testing.assert_array_equal(scan["ybinedges"], [0.5, 1.5])
    np.testing.assert_array_equal(scan["omega"][0], motors)
    np.testing.assert_allclose(scan["dty"][0, [0, -1]], [0.9, 1.1])
    assert (geo["voxel_size"], geo["y0"], geo["sig_psf"], geo["sig_kz"]) == (0.8, 1.0, 0.5, 2e-4)

    # Data rendered with the archive UBI, independently of the refiner's reconstructed
    # UBI. Sum each illuminated pixel through the same windows as the small-block fit.
    with float64():
        idx = np.arange(2 * len(hkls))
        row = make_row(motors, scan["dty"][0])
        known = {"ubi": ubi[:1], "pos": np.zeros((1, 3)), "density": np.ones(1), "sig_rot": sig[:1]}

        def cells(ent):
            fr, px, light, _ = render_peaks(
                idx * 0, idx // 2, idx % 2, ent, hkls, scan["f2"], geo, row, scan["window"], scan["det_shape"]
            )
            return moments.rendered_cells(fr, px, light, motors, 128, geo)

        g, light = cells(known)
        c = hkls @ (U[0] @ B_matrix(lattice)).T
        w = (np.linalg.norm(c, axis=1) * 0.02)[:, None, None] ** 2 * np.eye(3)
        observed = moments.soft_windows(g.reshape(-1, 3), light.ravel(), c, w)
        ref = np.linalg.solve(start["ubi"][0], hkls.T).T
        model = {k: start[k] for k in known}
        model["density"] = np.ones(1)
        blocks = rays.cell_blocks(ref[idx // 2], cells(model), np.zeros((len(idx), 15)), idx * 0, c, w, 1)
        result = rays.fit(blocks, observed)
    assert int(result["rank"]) == 16
    tol = 32 * np.finfo(float).eps * np.linalg.cond(np.asarray(blocks).reshape(-1, 16))
    np.testing.assert_allclose(np.asarray(result["polar_rotation"])[0], np.eye(3), atol=tol)
    np.testing.assert_allclose(np.asarray(result["effective_strain"])[0], 0, atol=tol)
    with h5py.File(pop, "r+") as h:
        h["frac"][0, 0] = 0.7
    with pytest.raises(ValueError, match="disagrees"):
        from_index(pop)
    with h5py.File(hist, "r+") as h:
        h["provenance"].attrs["id"] = "remade"
    with pytest.raises(ValueError, match="remade or replaced"):
        from_index(pop)
