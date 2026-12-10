"""Coupled errors of the reported physical readouts, including volume and null directions."""

import jax
import numpy as np
from scipy import linalg
from scipy.spatial.transform import Rotation

from anri.maths.utils import float64
from anri.refine import rays, report
from tests.unit.refine.test_map import dense_pairs


def test_readout_jacobian():
    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.05, (3, 16))
    x[:, 0] = [1, 0.7, 1.5]
    x[0, 1:] = 0  # triply repeated singular values and eigenvalues
    x[-1, 1:10] = x[-1, 0] * (Rotation.from_rotvec([1.7, -1.6, 1.4]).as_matrix() - np.eye(3)).ravel()
    h = np.cbrt(np.finfo(float).eps)
    both = (x[:, None, None] + np.array([-h, h])[None, :, None, None] * np.eye(16)).reshape(-1, 16)
    with float64():
        phys = jax.jit(jax.vmap(rays._physical))(both, np.ones_like(both, bool))
    strain = np.asarray(phys["effective_strain"])[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]
    y = np.column_stack((Rotation.from_matrix(phys["polar_rotation"]).as_rotvec(), strain)).reshape(3, 2, 16, 9)
    diff = ((y[:, 1] - y[:, 0]) / (2 * h)).swapaxes(1, 2)
    jac = np.asarray(report.readout_jacobian(x))
    assert jac.dtype == np.float64
    np.testing.assert_allclose(jac, diff, rtol=0, atol=24 * (np.finfo(float).eps / h + h**2))


def test_region_means():
    # Two fitted xx metric entries and volumes, with common and anticorrelated noise.
    v = np.array([3.0, 1.0, 2.0])
    e = np.array([0.03, -0.02, 0.01])
    x = np.zeros((3, 16))
    x[:, 0] = v
    x[:, 10] = v * ((1 + e) ** -2 - 1)
    perturb = np.zeros((3, 16, 2))
    perturb[:, 0] = [[0.1, 0.2], [0.2, -0.05], [0.03, 0.1]]
    perturb[:, 10] = [[0.2, 0], [-0.1, 0.05], [0.1, 0.05]]
    factor = perturb.reshape(48, 2)
    cov = factor @ factor.T
    labels = [8, 8, 3]
    r = report.region_means({"x": x}, labels, cov)
    np.testing.assert_array_equal(r["labels"], [3, 8])
    mean = v[:2] @ e[:2] / v[:2].sum()
    de = -0.5 * (1 + e[:, None]) ** 3 * (perturb[:, 10] - (x[:, 10] / v)[:, None] * perturb[:, 0]) / v[:, None]
    dm = (v[:2] @ de[:2] + (e[:2] - mean) @ perturb[:2, 0]) / v[:2].sum()
    np.testing.assert_allclose(r["mean"][:, 3], [e[2], mean])
    np.testing.assert_allclose(r["deviation"][:, 3], [e[0] - mean, e[1] - mean, 0])
    expected = np.zeros((2, 9, 9))
    expected[:, 3, 3] = [de[2] @ de[2], dm @ dm]
    np.testing.assert_allclose(r["mean_cov"], expected)
    np.testing.assert_allclose(r["mean_sd"] ** 2, np.diagonal(expected, axis1=1, axis2=2))
    np.testing.assert_allclose(r["deviation_sd"][:, 3], [*np.linalg.norm(de[:2] - dm, axis=1), 0])

    # The unmeasured difference of two equally weighted populations cancels in their mean.
    x = np.zeros((2, 16))
    x[:, 0] = 1
    null = np.zeros((32, 1))
    null[[10, 26], 0] = [2**-0.5, -(2**-0.5)]
    r = report.region_means({"x": x}, [1, 1], {"matrix": np.eye(32) - null @ null.T, "null": null})
    assert np.isfinite(r["mean_sd"]).all()
    assert np.isinf(r["deviation_sd"][:, 3]).all()


def test_covariance():
    rng = np.random.default_rng(31)
    g = rng.normal(size=(24, 3))
    g = np.repeat(g, 2, axis=0)
    ids = np.arange(len(g), dtype=np.int32)
    nbr = np.column_stack((ids, np.where(ids % 3, -1, ids ^ 1))).astype(np.int32)
    system = {
        "pop": ids % 2,
        "g0": g,
        "src": ids,
        "centre": g,
        "mean": g + 0.02 * rng.normal(size=g.shape),
        "wcov": np.tile(np.eye(3), (len(g), 1, 1)),
        "cov": np.tile(0.1 * np.eye(3), (len(g), 1, 1)),
        "mass": rng.uniform(0.5, 1.5, len(g)),
        "nbr": nbr,
    }
    anchor = rng.normal(0, 0.05, (2, 15))
    metric = rng.normal(size=(len(g), 5, 5))
    metric = metric.swapaxes(1, 2) @ metric + np.eye(5)

    def design():
        i, _, k, blocks = dense_pairs(system, anchor)
        a = np.zeros((len(g), 2, 5, 16))
        np.add.at(a, (i, k), blocks)
        return a.transpose(0, 2, 1, 3).reshape(-1, 32)

    a = design()
    gram = a.T @ linalg.block_diag(*metric) @ a
    r = report.covariance(system, anchor, metric)
    eps = np.finfo(float).eps
    assert r["rank"] == 32
    np.testing.assert_allclose(r["matrix"], np.linalg.inv(gram), rtol=0, atol=eps * len(g) * np.linalg.cond(gram))
    # Give the two populations identical sources, keeping a nontrivially scaled joint null space.
    system.update(nbr=np.column_stack((ids & ~1, ids | 1)), mean=g, mass=np.tile([1.0, 2.0], len(g) // 2))
    anchor[:] = 0
    a = design()
    gram = a.T @ linalg.block_diag(*metric) @ a
    r = report.covariance(system, anchor, metric)
    assert r["rank"] == 16
    np.testing.assert_allclose(r["matrix"], linalg.pinvh(gram), rtol=0, atol=eps * len(g) * np.linalg.norm(r["matrix"]))

    # The design can distinguish nearby column ratios even when squaring its
    # condition number loses those directions in the normal matrix.
    system["mass"][1::2] *= 1 + 1e-7 * rng.normal(size=len(g) // 2)
    w = np.linalg.cholesky(metric).swapaxes(1, 2)
    white = (w @ design().reshape(-1, 5, 32)).reshape(-1, 32)
    inverse = linalg.pinv(white)
    expected = inverse @ inverse.T
    r = report.covariance(system, anchor, metric)
    assert r["normal_rank"] < r["rank"] == 32
    np.testing.assert_allclose(
        r["matrix"], expected, rtol=0, atol=8 * eps * np.linalg.cond(white) * np.linalg.norm(expected)
    )
