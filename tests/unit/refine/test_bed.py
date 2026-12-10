"""Validation of the strained fcc bed through its recorded photons."""

import jax
import numpy as np
import pytest
from scipy.ndimage import label

from anri.fwd.peak import hkl_to_k_omega
from anri.fwd.render import make_row, render_peaks
from anri.geom.gonio import find_dty_for_beam_xy
from anri.index.data import pixel_angles
from anri.io.imaged11 import motor_grid, read_sparse_frames, segment, stream_sparse
from anri.maths.utils import float64
from anri.refine.moments import cell_readings
from tests.unit.refine.bed import small_map

_SECTOR = (-81.0, -78.95)  # 41 frames, including a peak across the two sweeps' join


@pytest.fixture(scope="module")
def bed(tmp_path_factory):
    # Keep every voxel, row and hkl. This short sector contains the isolated 220 arc below.
    return small_map(tmp_path_factory.mktemp("fcc") / "counts.h5", omega_range=_SECTOR)


def test_sparse_counts_and_start(bed):
    assert 300 <= len(bed["pos"]) <= 700
    assert len(np.unique(bed["grain"])) == 5
    h = bed["hkls"]
    np.testing.assert_array_equal(np.unique((h * h).sum(1)), [3, 4, 8, 11, 12])
    assert set(map(tuple, h)) == set(map(tuple, -h))
    assert bed["stats"]["captured_min"].min() > 0.99
    photons = pixels = 0
    for slow, fast, om, row, count in stream_sparse(
        bed["path"], bed["ybinedges"], "rot_center", "dty", 1024, dtype=np.float64
    ):
        assert slow.dtype == fast.dtype == om.dtype == count.dtype == np.float64
        assert np.all((row >= 0) & (row < len(bed["dty"])))
        photons += int(count.sum())
        pixels += len(count)
    assert photons == bed["photons"] > 0
    assert pixels == bed["stats"]["n_pixels"].sum()
    # Verify that both reported polar factors belong to the same voxel as the renderer's UBI.
    rot = bed["true_rotation"]
    back = bed["reference_ubi"] @ (np.eye(3) + bed["true_strain"]) @ rot.swapaxes(1, 2)
    np.testing.assert_allclose(back, bed["entries"]["ubi"], rtol=0, atol=32 * np.spacing(3.5966))
    # The generator stretched the direct axes in the sample frame, after turning each cell.
    sample_strain = rot @ bed["true_strain"] @ rot.swapaxes(1, 2)
    np.testing.assert_allclose(sample_strain, bed["grain_strain"][bed["grain"]], atol=32 * np.spacing(1.0), rtol=0)
    for grain in np.unique(bed["grain"]):
        refs = bed["reference_ubi"][bed["grain"] == grain]
        assert np.all(refs == refs[0])


def test_single_voxel_radial_strain(bed, record_property):
    # At the origin and dty=0 the cell reading has no parallax. Six 220 normals measure six
    # independent contractions of the symmetric reciprocal metric, including both shear signs.
    k = np.flatnonzero(np.all(bed["pos"] == 0, axis=1)).item()
    hkls = 2 * np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]])
    refl = np.array([np.flatnonzero(np.all(bed["hkls"] == h, axis=1)).item() for h in hkls])
    omega, dty = motor_grid((-180.0, 180.0), 0.05, (0.0, 0.0), 1.0)
    with float64():
        fr, px, light, cap = render_peaks(
            np.full(2 * len(refl), k),
            np.repeat(refl, 2),
            np.tile([0, 1], len(refl)),
            bed["entries"],
            bed["hkls"],
            bed["f2"],
            bed["geom"],
            make_row(omega[0], dty[0]),
            bed["window"],
            bed["det_shape"],
        )
    assert np.min(np.asarray(cap)) > 0.99
    # Pool the two independent Ewald crossings of each hkl.
    fr, px, light = (np.asarray(x).reshape(len(refl), -1) for x in (fr, px, light))
    count = np.random.default_rng(42).poisson(light)
    slow, fast = np.divmod(px.ravel(), bed["det_shape"][1])
    g, inv_lp = cell_readings(slow, fast, omega[0, fr.ravel()], np.ones(px.size), bed["geom"])
    z = np.sum(np.asarray(g) ** 2, axis=1).reshape(fr.shape)
    a = np.asarray(inv_lp).reshape(fr.shape)
    mass = (a * count).sum(1)
    moment = (a * count * z).sum(1) / mass
    g0 = np.linalg.solve(bed["reference_ubi"][k], hkls.T).T
    length = np.linalg.norm(g0, axis=1)
    measured = length / np.sqrt(moment) - 1
    # F = R (I + strain)^-1, so a radial measurement sees the norm of the inverse
    # direct stretch along g0. This keeps the second-order terms for an oblique direction.
    stretched = np.linalg.solve(np.eye(3) + bed["true_strain"][k], g0.T).T
    truth = length / np.linalg.norm(stretched, axis=1) - 1
    # For independent Poisson cells, d(moment)/d(count_i) = a_i (z_i - moment) / mass.
    sigma = (1 + measured) / (2 * moment * mass) * np.sqrt((light * (a * (z - moment[:, None])) ** 2).sum(1))
    assert np.max(np.abs(truth) / sigma) > 5
    assert np.all(np.abs(measured - truth) < 4 * sigma)
    record_property("max_radial_error_in_sigma", np.max(np.abs(measured - truth) / sigma))


def test_segmented_bed(bed, tmp_path):
    censored = small_map(
        tmp_path / "segmented.h5",
        cut=1,
        pixels_in_spot=3,
        omega_range=_SECTOR,
        window=bed["window"],
    )
    photons = 0
    for i in range(len(bed["dty"])):
        group = f"{i + 1}.1"
        raw = read_sparse_frames(bed["path"], group)
        p = read_sparse_frames(censored["path"], group)
        pixel = raw["row"].astype(np.int64) * raw["shape"][1] + raw["col"]
        # Replay ImageD11's group rule on the uncut realisation, including frames at the sweep join.
        keep = segment(raw["frame"], pixel, raw["intensity"], raw["shape"], 1, 3)
        for key in ("frame", "row", "col", "intensity"):
            np.testing.assert_array_equal(p[key], raw[key][keep])
        assert censored["stats"]["n_pixels"][i] == keep.sum()
        photons += int(p["intensity"].sum())
    assert 0 < photons == censored["photons"] < bed["photons"]


def test_continuous_arc(bed, record_property):
    # Grain 0's (-2,0,-2), positive eta, through the rotation centre of the seed-0 disk.
    row = np.flatnonzero(bed["dty"][:, 0] == 0).item()
    in_sector = np.flatnonzero((bed["omega"][row] >= _SECTOR[0]) & (bed["omega"][row] < _SECTOR[1]))
    p = read_sparse_frames(bed["path"], f"{row + 1}.1", frames=range(in_sector[0], in_sector[-1] + 1))
    omega = bed["omega"][row, p["frame"]]
    h = np.array([-2, 0, -2])
    grain = bed["grain"] == 0
    reference = np.linalg.solve(bed["reference_ubi"][grain][0], h)
    radius = 0.012 * np.linalg.norm(reference)
    # Isolate this spot in the actual file. Check the separation from every competing hkl
    # of every grain in sample coordinates. The short sector isolates its Ewald branch.
    vectors = np.linalg.inv(bed["entries"]["ubi"]) @ bed["hkls"].T
    distance = np.linalg.norm(vectors - reference[:, None], axis=1)
    np.testing.assert_array_equal(distance < 3 * radius, grain[:, None] & np.all(bed["hkls"] == h, axis=1))
    g, _ = cell_readings(p["row"], p["col"], omega, p["intensity"], bed["geom"])
    keep = np.linalg.norm(np.asarray(g) - reference, axis=1) < radius
    assert keep.any()
    with float64():
        geom = bed["geom"]
        slow, fast = p["row"][keep], p["col"][keep]
        _, eta, om = np.asarray(pixel_angles(slow, fast, omega[keep], geom)).T
        across = find_dty_for_beam_xy(bed["pos"], geom["k_in_lab"], np.median(om), geom["frame"])
        voxels = grain & (np.abs(np.asarray(across)) < geom["voxel_size"] / 2)
        assert len(np.unique(bed["cell"][voxels])) >= 3
        _, _, centres, valid = jax.vmap(hkl_to_k_omega, in_axes=(0, None, None, None, None, None, None, None))(
            bed["entries"]["ubi"][voxels], h, 1, geom["wavelength"], geom["k_in_lab"], 0.0, 0.0, geom["frame"]
        )
        assert np.all(np.asarray(valid)) and np.ptp(np.asarray(centres)) > 2 * np.diff(bed["omega"][row])[0]
        # Local eta gradient (degrees per tangential pixel) on this tilted detector.
        _, angles, _ = np.asarray(
            pixel_angles(
                np.median(slow) + np.array([0, 1, 0]), np.median(fast) + np.array([0, 0, 1]), np.zeros(3), geom
            )
        ).T
        deta = np.linalg.norm(angles[1:] - angles[0])

    # One eta bin per tangential pixel, one omega bin per exposure. A ladder has gaps
    # between its bright islands even if a few counts connect their faint tails.
    eb = np.rint((eta - np.median(eta)) / deta).astype(int)
    eb -= eb.min()
    frames = p["frame"][keep]
    hist = np.zeros((len(bed["omega"][row]), eb.max() + 1))
    np.add.at(hist, (frames, eb), p["intensity"][keep])
    for fraction in (0.1, 0.5):
        core = hist >= fraction * hist.max()
        assert label(core, np.ones((3, 3)))[1] == 1
    ob, eb = np.nonzero(hist >= 0.1 * hist.max())
    assert np.ptp(ob) >= 4
    assert np.ptp(eb) >= 2
    record_property("arc_omega_extent_deg", np.ptp(bed["omega"][row, ob]))
    record_property("arc_eta_extent_deg", np.ptp(eb) * deta)
