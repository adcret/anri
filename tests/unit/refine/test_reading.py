"""Sparse map readings against individual photons, dense windows and both rendered branches."""

import jax
import numpy as np

from anri.fwd.render import make_row, render_peaks
from anri.geom.detector import detector_basis_vectors_lab
from anri.maths.utils import float64
from anri.refine import catalogue, moments, reading


def _geom():
    return {
        "k_in_lab": np.array([1.0, 0.0, 0.0]),
        "frame": {"R_A": np.eye(3), "R_L": np.eye(3)},
        "wavelength": 0.25,
        "pol_factor": 0.9,
        "det_trans": np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float),
        "beam_cen_shift": np.array([-256.0, -256.0, 0.0]),
        "x_distance_shift": np.array([1000.0, 0.0, 0.0]),
    }


def _cells(seed, n):
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1, 1], n)
    slow = 268 + rng.normal(0, 2, n)
    fast = 256 + sign * (22 + rng.normal(0, 2, n))
    omega = np.where(sign > 0, 0.0, 180.0) + rng.normal(0, 2, n)
    row = rng.choice([-1, 0, 1, 2], n)
    count = rng.integers(0, 8, size=n).astype(float)
    return slow, fast, omega, row, count


def _system():
    rng = np.random.default_rng(42)
    centres = rng.normal([0, 0.088, 0.048], [0.004, 0.008, 0.008], (8, 3))
    # One row has a distant isolated window; the others overlap with rotated ellipsoids.
    centres[3] = [-0.5, 0.3, -0.5]
    root = rng.normal(0, 0.004, (8, 3, 3))
    return {
        "centre": centres,
        "wcov": root @ root.transpose(0, 2, 1) + 0.008**2 * np.eye(3),
        "wrow": np.repeat([0, 2], 4),
        "wbranch": np.array([0, 1, 1, 0, 1, 0, 0, 1]),
    }


def _brute(chunk, count, geom, system, reach):
    slow, fast, omega, row, value = chunk
    g, corrected = map(np.asarray, moments.cell_readings(slow, fast, omega, value, geom))
    # With beam along x, vertical axis and this detector basis, positive lab y is branch 1.
    branch = fast > 256
    stats = np.zeros((len(system["wrow"]), 5))
    var = np.zeros((len(stats), 5, 5))
    for cell, measured in enumerate(count):
        for i, centre in enumerate(system["centre"]):
            if row[cell] != system["wrow"][i] or branch[cell] != system["wbranch"][i] or measured == 0:
                continue
            d = g[cell] - centre
            z = d @ np.linalg.solve(system["wcov"][i], d)
            if z > reach**2:
                continue
            f = np.r_[1, d / np.linalg.norm(centre), d @ (g[cell] + centre) / (centre @ centre)]
            a = np.exp(-z / 2) * (corrected[cell] / measured) * f
            stats[i] += measured * a
            var[i] += measured * np.outer(a, a)
    return stats, var


def test_random_rows_branches_monitor_and_covariance():
    geom, system = _geom(), _system()
    slow, fast, omega, row, count = _cells(28, 173)
    value = count * np.resize([0.75, 2.0, 1.25], len(count))
    chunk = slow, fast, omega, row, value
    reach = 1.8
    expected = _brute(chunk, count, geom, system, reach)
    # Chunks and blocks have independent boundaries, rows recur, and row 1 has no windows.
    groups = np.array_split(np.arange(len(count)), 5)
    chunks = ((tuple(field[g] for field in chunk), count[g]) for g in groups)
    result = reading.map_statistics(chunks, geom, system, 3, reach, 7)
    assert np.count_nonzero(expected[0][:, 0]) == 7
    for actual, ref in zip(result, expected):
        assert actual.dtype == np.float64 and actual.shape == ref.shape
        # A different floating-point reduction order on at most 173 row cells.
        np.testing.assert_allclose(actual, ref, rtol=0, atol=len(count) * np.finfo(float).eps * np.max(abs(ref)))
    np.testing.assert_array_equal(result[1], result[1].swapaxes(1, 2))
    np.testing.assert_array_equal(result[0][3], 0)
    np.testing.assert_array_equal(result[1][3], 0)


def test_wide_single_branch_matches_dense_windows_and_reuses_compile(caplog):
    geom, system = _geom(), _system()
    system["wbranch"][:] = 1
    s, f, om, row, count = _cells(3, 36)
    chunk = s, 256 + abs(f - 256), om, row, count
    reach, size = 1000, 8
    stats, _ = reading.map_statistics([chunk], geom, system, 3, reach, size)
    dense = moments.scan_statistics([chunk], geom, system["centre"], system["wcov"], 3, size)
    ref = dense[system["wrow"], np.arange(len(stats))]
    np.testing.assert_allclose(stats, ref, rtol=0, atol=36 * np.finfo(float).eps * np.max(abs(ref)))
    # Different pixels, counts, chunk lengths, and number of padded blocks.
    chunk2 = tuple(x[:-3] for x in (s + 1, chunk[1], om - 1, row, 2 * count))
    caplog.clear()
    with jax.log_compiles():
        changed, _ = reading.map_statistics([chunk2], geom, system, 3, reach, size)
    assert not any("Compiling" in record.getMessage() for record in caplog.records)
    assert np.any(changed != stats)


def test_outside_window_and_empty_stream():
    geom = _geom()
    s, f, om = np.array([270.0]), np.array([278.0]), np.array([3.0])
    g, _ = moments.cell_readings(s, f, om, np.ones(1), geom)
    centre = np.asarray(g) + [0.005, 0, 0]
    # Inside the broad bounding ball, outside the narrow semiaxis.
    system = {"wrow": [0], "wbranch": [1], "centre": centre, "wcov": [np.diag([1e-6, 1e-2, 1e-2])]}
    for chunks in ([(s, f, om, np.array([0]), np.array([9.0]))], []):
        stats, var = reading.map_statistics(chunks, geom, system, 1, 2.0, 8)
        np.testing.assert_array_equal(stats, np.zeros((1, 5)))
        np.testing.assert_array_equal(var, np.zeros((1, 5, 5)))


def test_large_padded_block_matches_repeated_recorded_cells():
    geom = _geom()
    s = np.array([256.0, 256.0, 256.0, 290.0])
    f = np.array([245.0, 268.0, 287.0, 252.0])
    om = np.zeros(4)
    row = np.zeros(4, int)
    count = np.array([9.0, 3.0, 5.0, 0.0])
    g, _ = moments.cell_readings(s, f, om, count, geom)
    centre = np.asarray(g[:3]).copy()
    # The third cell sits exactly on its window's truncation surface.
    centre[2, 2] += 0.125
    system = {
        "wrow": row[:3],
        "wbranch": [0, 1, 1],
        "centre": centre,
        "wcov": np.tile(0.0625**2 * np.eye(3), (3, 1, 1)),
    }
    idx = np.arange(10003) % 4
    total = np.bincount(idx) * count
    ref = _brute((s, f, om, row, total), total, geom, system, 2.0)
    assert ref[0][2, 0] > 0
    result = reading.map_statistics([tuple(x[idx] for x in (s, f, om, row, count))], geom, system, 1, 2.0, 10005)
    for actual, expected in zip(result, ref):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=64 * np.finfo(float).eps * np.max(abs(expected)))


def test_pixel_from_each_renderer_branch():
    # A horizontal rotation axis and oblique beam put BOTH peaks on the same side in lab y.
    geom = _geom()
    geom["frame"].update(
        R_L=np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), d=np.array([0.0, 1, 0]), t_A=np.zeros(3), t_L=np.zeros(3)
    )
    geom.update(
        k_in_lab=np.array([1.0, 0.12, 0]),
        sig_psf=0.4,
        sig_omega=0.2,
        sig_wavelength=1e-5,
        sig_ky=0.0001,
        sig_kz=0.0001,
        voxel_size=1.0,
        sig_beam=1.0,
        width_beam=0.0,
        sig_beam_v=0.0,
        width_beam_v=0.0,
        voxel_3d=False,
    )
    omega = np.arange(-180.0, 180.0)
    with float64():
        geom["s_step_lab"], geom["f_step_lab"], geom["det_origin_lab"] = detector_basis_vectors_lab(
            geom["det_trans"], geom["beam_cen_shift"], geom["x_distance_shift"]
        )
        frame, pixel, light, _ = render_peaks(
            np.zeros(2, int),
            np.zeros(2, int),
            np.array([0, 1]),
            {"ubi": 4 * np.eye(3)[None], "pos": np.zeros((1, 3)), "density": np.ones(1)},
            np.array([[1.0, 0, 1]]),
            np.ones(1),
            geom,
            make_row(omega, np.zeros_like(omega)),
            (3, 3, 3),
            (512, 512),
        )
    idx = np.arange(2), np.argmax(np.asarray(light), axis=1)
    assert np.all(np.asarray(light)[idx] > 0)
    assert np.all(np.asarray(frame)[idx] >= 0)
    s, f = np.divmod(np.asarray(pixel)[idx], 512)
    om = omega[np.asarray(frame)[idx]]
    ray = np.column_stack((np.full(2, 1000), f - 256, s - 256))
    beam = geom["k_in_lab"] / np.linalg.norm(geom["k_in_lab"])
    g_lab = (ray / np.linalg.norm(ray, axis=1)[:, None] - beam) / geom["wavelength"]
    assert np.all(g_lab[:, 1] < 0)
    np.testing.assert_array_equal(reading.branch_of(g_lab, geom), [0, 1])
    # Identical reciprocal windows on both branches. A pixel lights only its own.
    # Three identical indexed populations on both branches. Each test photon has exactly
    # one eligible (centre, covariance) reading, regardless of how many populations emit there.
    system = catalogue.windows(
        {"row": np.zeros(6, int), "src": np.arange(6)},
        {"branch": np.tile([0, 1], 3), "g0": np.tile([0.25, 0, 0.25], (6, 1))}, 0.01 / np.hypot(0.25, 0.25),
    )
    for branch in range(2):
        chunk = tuple(x[branch : branch + 1] for x in (s, f, om, np.zeros(2, int), np.ones(2)))
        stats, _ = reading.map_statistics([chunk], geom, system, 1, 3, 2)
        assert np.count_nonzero(stats[:, 0]) == 1 and stats[branch, 0] > 0


def test_cell_probes_sum_signed_single_cell_readings():
    # rf-cell-probes: the noise samples are sum_p z_pq a_p / sqrt(N_p), with a_p a cell's own reading in every window
    # it reaches. Two overlapping windows share these cells.
    geom = _geom()
    s = np.array([256.0, 257.0, 256.0, 258.0, 255.0])
    f = np.array([268.0, 268.0, 269.0, 267.0, 268.0])
    om = np.array([0.0, 0.05, 0.1, 0.0, 0.05])
    count = np.array([9.0, 3.0, 5.0, 1.0, 0.0])
    g, _ = moments.cell_readings(s, f, om, count, geom)
    centre = np.vstack((np.asarray(g[0]), np.asarray(g[0]) + [0.0, 0.002, 0.0]))
    system = {"wrow": [0, 0], "wbranch": [reading.branch_of(np.asarray(g[0])[None], geom)[0]] * 2, "centre": centre,
              "wcov": [np.eye(3) * 1e-4] * 2}
    system["wbranch"] = np.asarray([int(b) for b in system["wbranch"]])
    row = np.zeros(5, int)
    with float64():
        stats, _, noise = reading.map_statistics([(s, f, om, row, count)], geom, system, 1, 6.0, 8, probes=7, seed=3)
        signs = np.asarray(reading.cell_signs(s, f, om, 0, 7, 3))
        single = [reading.map_statistics([(s[i:i + 1], f[i:i + 1], om[i:i + 1], row[:1], count[i:i + 1])], geom, system,
                                         1, 6.0, 8)[0] for i in range(5)]
    assert np.all(np.abs(signs) == 1) and signs.shape == (5, 7)
    expected = sum(np.asarray(single[i])[:, :, None] * signs[i] / np.sqrt(count[i]) for i in range(4))
    assert np.all(stats[:, 0] > 0)
    np.testing.assert_allclose(noise, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
    # The same cells in another chunking draw the same signs.
    with float64():
        again = reading.map_statistics([(s[:2], f[:2], om[:2], row[:2], count[:2]), (s[2:], f[2:], om[2:], row[2:], count[2:])],
                                       geom, system, 1, 6.0, 3, probes=7, seed=3)[2]
    np.testing.assert_allclose(again, noise, rtol=1e-12, atol=1e-12 * np.abs(noise).max())


def test_probe_tile_compiles_once(record_property):
    system = _system()
    grid = reading._row_grid(system["centre"], system["wcov"], system["wbranch"], 6)
    with float64():
        args = (_geom(), grid, np.float64(36), np.ones((32, 4)))
        before = reading._read_block._cache_size()
        for value in (1., 2.):
            reading._read_block(np.full((5, 32), value), *args).block_until_ready()
        assert reading._read_block._cache_size() - before <= 1
        hlo = reading._read_block.lower(np.ones((5, 32)), *args).compile().as_text()
    record_property("reading_hlo_bytes", len(hlo))
    assert len(hlo) < 1_000_000
