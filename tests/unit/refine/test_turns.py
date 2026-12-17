"""Regression cases for the two grids in the turn search."""

import numpy as np

from anri.refine.solve import _profile_minimum


def test_fine_only_interval():
    """A better off-grid minimum can exclude every coarse sample, even at a fine grid edge."""
    grid = np.tile([-2, 0, 2], (4, 1))
    coarse = np.array([[10, 0, 10], [10, 0, 10], [0, 0, 0], [1, 0, -3]])
    fine = np.tile(np.arange(-2, 2.5, 0.5), (4, 1))
    fine[3] += 2
    near = np.array([[10, -5, 1, 1, 0, 1, 1, 1, 10], [10, 1, 1, 1, 0, 1, -6, -6, 10], [0] * 9,
                     [0, -1, -2, -2, -3, -5, -6, -7, -9]])
    ans = _profile_minimum(grid, coarse, fine, near)
    np.testing.assert_array_equal(ans["error"], [0.25, 0.25, 2, 0.25])
    np.testing.assert_array_equal(ans["delta"], [-1.5, 1, 0, 4])
    np.testing.assert_array_equal(ans["edge"], [False, False, True, True])
