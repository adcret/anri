"""Normalised window statistics in the optional per-population start."""

import sympy as sp


def test_shape():
    # One arbitrary moment row, differentiated from the ratio of the two sums.
    y, p = sp.symbols("y p", positive=True)
    t, m, n, dp, dm = sp.symbols("t m n dp dm")
    ratio = (m + t * dm) / (p + t * dp)
    slope = ratio.diff(t).subs(t, 0)
    assert sp.cancel(p * slope - (dm - (m / p) * dp)) == 0
    assert sp.cancel(slope.subs({dp: p, dm: m})) == 0
    # Match the linearised residual of count and normalised shape to an
    # integrated-coordinate least squares problem for every direction.
    b = sp.Matrix([[1, 0], [-ratio.subs(t, 0), 1]])
    assert b.det() == 1
    target = sp.Matrix([y, y * m / p + p * (n / y - m / p)])
    linear = sp.Matrix([y - p - dp, p * (n / y - ratio.subs(t, 0) - slope)])
    assert (b * (target - sp.Matrix([p + dp, m + dm])) - linear).applyfunc(sp.cancel).is_zero_matrix


def test_shape_code():
    # Powers of two make all intermediate operations exact, including the floor,
    # zero-count cases, ratios and quadratic weights. Compare the losses directly.
    import numpy as np

    from anri.maths.utils import float64
    from tests.unit.refine.study_conditional import _conditional

    pred = np.array([[4, 2, 1, -2, 4], [1, 0, 0, 1, 0], [0, 0, 0, 0, 0], [1, 1, 0, 1, 0]], float)
    data = np.array([[8, 1, -2, 4, 2], [0, 0, 0, 0, 0], [2, 1, 3, 0, 0], [2, 0, 1, 0, 0]], float)
    scales = np.array([1, 0.5, 2, 4])
    with float64():
        metric, target = map(np.asarray, _conditional(pred, data, 2.0, scales))
    # A quadratic is fixed by its values at zero, plus and minus each basis
    # vector, and their pairwise sums.
    basis = np.eye(5)
    for step in np.vstack((np.zeros(5), basis, -basis, [a + b for i, a in enumerate(basis) for b in basis[:i]])):
        for f, obs, w, z in zip(pred, data, metric, target):
            p, y = f[0], obs[0]
            loss = (y - p - step[0]) ** 2 / max(y, p, 2)
            if p and y:
                slope = (step[1:] * p - f[1:] * step[0]) / p**2
                difference = obs[1:] / y - f[1:] / p - slope
                loss += min(p, y) * (p / max(p, 2)) ** 2 * np.sum((difference / scales) ** 2)
            residual = z - f - step
            assert residual @ w @ residual == loss


def test_scatter():
    # Differentiate the two ratios of count sums for independent Poisson cells.
    i, j = sp.symbols("i j")
    m, n = sp.symbols("m n")
    t, u, v = sp.symbols("t u v")
    cells = sp.Matrix([t, u, v])
    features = sp.Matrix([[1, 2, 1], [i, j, m], [n, i, j]])
    y, a, b = features * cells
    jac = sp.Matrix([a / y, b / y]).jacobian(cells)
    cov = sp.diag(*cells)
    block = features * cov * features.T
    r = sp.Matrix([[-a / y, 1, 0], [-b / y, 0, 1]])
    relative = (features[0, :] * cov * features[0, :].T)[0] / y**2
    diff = jac * cov * jac.T / relative - r * block * r.T / block[0, 0]
    assert diff.applyfunc(sp.cancel).is_zero_matrix


def test_scatter_code():
    import numpy as np

    from anri.maths.utils import float64
    from tests.theory.common import tol
    from tests.unit.refine.study_conditional import _conditional

    # Two equal-count cells with unit weight. The mean is n/y, and
    # their deviations are +/- v. The inverse of I+vvᵀ is I-vvᵀ/4.
    v = np.array([1, 1, 1, 0])
    centre = np.array([1, 0.5, 0, 0, 1])
    cells = centre + np.outer([1, -1], np.r_[0, v])
    covariance = 2 * cells.T @ cells
    data = 2 * cells.sum(0)
    pred = np.array([4.0, 0, 0, 0, 0])
    with float64():
        metric, _ = _conditional(pred[None], data[None], 1.0, np.ones(4), covariance[None])
    expected = np.eye(5) / 4
    expected[1:, 1:] -= np.outer(v, v) / 16
    # All inputs and centred products are dyadic. The 4x4 solve has
    # condition 4, with up to 3 elimination and 4 substitution rows
    # of at most 4 multiply-adds plus division each.
    np.testing.assert_allclose(metric[0], expected, **tol(4 * np.linalg.norm(expected, 2), 7 * 9))
