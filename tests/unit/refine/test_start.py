"""Refinement reads the original motors and preserves measured motion."""

import h5py
import numpy as np

from anri.refine import start


def test_stationary_scan_preserves_row_correction(tmp_path):
    n = 3600
    data = np.full((2, n), 0.125)
    ds = {"dty": data, "scans": ["1.1::[0:3600]", "1.1::[3600:7200]"], "dtymotor": "dty", "dty_scale": 1.0}
    path = tmp_path / "sparse.h5"
    with h5py.File(path, "w") as out:
        out["1.1/measurement/dty"] = np.r_[np.full(n, -41.8), np.arange(n, dtype=float)]
    result = start._frame_dty(ds, str(path))
    np.testing.assert_array_equal(result[0], data[0])
    assert result[1, -1] > result[1, 0]


def test_sparse_scan_slices_mask_and_monitor(tmp_path):
    """Use the original scan indices and preserve tiny corrections and raw counts across chunk boundaries."""
    from anri.refine import solve

    delta = 2.0**-28
    ds = {
        "scans": ["1.1::[3:5]", "1.1::[0:2]"],
        "dty": np.array([[0, 0], [1, 1]]),
        "omega": np.array([[270.0, 275.0], [179.0 + delta, 180.0]]),
        "ybinedges": np.array([-0.5, 0.5, 1.5]),
        "masterfile": None,
    }
    path = tmp_path / "sparse.h5"
    with h5py.File(path, "w") as out:
        out["1.1/nnz"] = [2, 0, 1, 1, 1]
        out["1.1/row"] = [1, 0, 1, 0, 0]
        out["1.1/col"] = [1, 1, 1, 0, 0]
        out["1.1/intensity"] = [2**24 + 1, 3, 5, 9, 4]
        out["1.1/measurement/i0"] = [1, 3, 2, 4, 0]
    dx = np.full((2, 2), delta)
    mask = np.array([[False, True], [False, False]])
    a = list(start._chunks(ds, str(path), "i0", {}, chunk=2, maps=(dx, -dx), mask=mask))
    cells, raw = zip(*a)
    slow, fast, omega, row, value = (np.concatenate(v) for v in zip(*cells))
    np.testing.assert_array_equal(slow, [1 - delta, -delta])
    np.testing.assert_array_equal(fast, [1 + delta, delta])
    np.testing.assert_array_equal(omega, [179 + delta, 270])
    np.testing.assert_array_equal(row, [1, 0])
    np.testing.assert_array_equal(np.concatenate(raw), [2**24 + 1, 9])
    np.testing.assert_array_equal(value, [2 * (2**24 + 1), 4.5])
    probes = list(solve._probe_values(a, seed=3))
    assert abs(probes[1][0][-1][0]) == 1.5
    b = list(start._chunks(ds, str(path), None, {}, chunk=1, mask=mask))
    np.testing.assert_array_equal(np.concatenate([piece[-1] for piece in b]), [2**24 + 1, 9, 4])
