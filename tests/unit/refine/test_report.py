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


def test_block_means_edges_and_full_covariance():
    # Two populations share a voxel, a second label splits a tile, and a slice
    # at the same xy must stay separate. The final voxel is on a partial edge.
    pos = np.array([[0, 0, 2], [0, 0, 2], [2, 0, 2], [2, 2, 2], [4, 0, 2], [0, 0, 3]])
    labels = np.array(["a", "a", "a", "b", "a", "a"])
    v = np.array([3, 1, 2, 1, 5, 1])
    e = np.array([0.03, -0.02, 0.01, 0.08, -0.05, 0.04])
    x = np.zeros((len(v), 16))
    x[:, 0], x[:, 10] = v, v * ((1 + e) ** -2 - 1)
    # A single common perturbation moves both volume and E_xx in every population.
    dx = np.zeros_like(x)
    dx[:, 0], dx[:, 10] = np.arange(6) * 0.01, [0.2, -0.1, -0.06, 0.04, 0.015, 0.1]
    result = report.block_means({"x": x}, pos, labels, 2, np.outer(dx, dx), voxel_size=2)
    translated = (pos * 0.1 + [123.0, -37.5, 0.0]).astype(np.float32)
    metric_units = report.block_means({"x": x}, translated, labels, 2, np.outer(dx, dx), voxel_size=0.2)
    assert set(result) == {1, 2}
    for b, expected in [(1, [0, 0, 1, 2, 3, 4]), (2, [0, 0, 0, 1, 2, 3])]:
        level = result[b]
        group = level["membership"]
        np.testing.assert_array_equal(group, metric_units[b]["membership"])
        np.testing.assert_array_equal(group[:, None] == group, np.equal.outer(expected, expected))
        for i in np.unique(group):
            ids = group == i
            mean = np.average(e[ids], weights=v[ids])
            de = -0.5 * (1 + e[ids]) ** 3 * (dx[ids, 10] - x[ids, 10] / v[ids] * dx[ids, 0]) / v[ids]
            derivative = (v[ids] @ de + (e[ids] - mean) @ dx[ids, 0]) / v[ids].sum()
            cov = np.zeros((9, 9))
            cov[3, 3] = derivative**2
            np.testing.assert_allclose(level["mean"][i, 3], mean)
            np.testing.assert_allclose(level["mean_cov"][i], cov)
            assert level["count"][i] == ids.sum()


def test_contrast_variance_and_block_solver():
    import jax.numpy as jnp
    import pytest

    rng = np.random.default_rng(16)
    a = rng.normal(size=(64, 32))
    gram = a.T @ a
    inverse = np.linalg.inv(gram)
    c = rng.normal(size=(5, 2, 16))

    def normal(v):
        return (gram @ v.ravel()).reshape(v.shape)

    def pre(v):
        return v / gram.diagonal().reshape(v.shape)

    np.testing.assert_allclose(
        report.contrast_variance(c, normal, pre),
        np.einsum("bi,ij,bj->b", c.reshape(5, -1), inverse, c.reshape(5, -1)),
        rtol=1e-8,
    )
    x = np.zeros((2, 16))
    x[:, 0] = [1, 3]
    x[:, 10] = [0.01, 0.05]
    args = {"x": x}, [[0, 0], [1, 0]], ["one", "one"], 2
    exact = report.block_means(*args, inverse)
    solver = report.block_means(*args, (normal, pre))
    for b in exact:
        np.testing.assert_allclose(solver[b]["mean_cov"], exact[b]["mean_cov"], atol=1e-10)
    with pytest.raises(ArithmeticError, match="PCG"):
        report.contrast_variance(c, normal, pre, max_iter=1)

    # A null difference cancels in the volume-weighted regional strain, but both
    # individual readouts see it. Use a preconditioner that mixes range and null.
    x[:, 0], x[:, 10] = 1, 0
    null = np.zeros((32, 1))
    null[[10, 26], 0] = [2**-0.5, -(2**-0.5)]
    projector = np.eye(32) - null @ null.T

    def singular(v):
        return (projector @ v.ravel()).reshape(v.shape)

    got = report.contrast_variance(c, singular, lambda v: v * jnp.arange(1, 33).reshape(2, 16), null=null)
    np.testing.assert_allclose(got, np.einsum("bi,ij,bj->b", c.reshape(5, -1), projector, c.reshape(5, -1)))
    r = report.block_means(*args, (singular, lambda v: v), null=null)
    assert np.isinf(r[1]["mean_sd"][:, 3]).all()
    assert np.isnan(r[1]["mean_cov"][:, 3]).all()
    assert np.isfinite(r[2]["mean_sd"]).all()


def test_probe_diagonal():
    # For B=I the strain Jacobian at identity has one nonzero entry per
    # component. Squared sign probes then recover all six of its variances exactly.
    x = np.zeros((2, 16))
    x[:, 0] = [1, 0.5]

    def same(v):
        return v

    probe = report.probe_diagonal({"x": x}, same, same, same, x.shape, probes=64, seed=7)
    np.testing.assert_array_equal(probe["volume_variance"], np.ones(len(x)))
    jac = np.asarray(report.readout_jacobian(x))
    truth = (jac**2).sum(axis=-1)
    np.testing.assert_allclose(probe["variance"][:, 3:], truth[:, 3:])
    np.testing.assert_allclose(probe["variance"][:, :3], truth[:, :3], rtol=3 * probe["relative_se_bound"])
    assert probe["relative_se_bound"] == (2 / 64) ** 0.5
    boundary = x.copy()
    boundary[0] = 0
    zero = report.probe_diagonal({"x": boundary}, same, same, same, x.shape, probes=4)
    assert zero["volume_variance"][0] == 1
    assert np.isinf(zero["variance"][0]).all()

    # Two populations share a voxel. Compare all 81 entries of its probed
    # covariance to the same fixed sign perturbations propagated independently.
    x[:, 10] = [0.03, -0.02]
    r = report.block_means(
        {"x": x},
        [[0, 0], [0, 0]],
        ["a", "a"],
        2,
        (same, same),
        voxel_probes=64,
        whitened_transpose=same,
        data_shape=x.shape,
        seed=7,
    )
    with float64():
        draws = np.asarray(
            jax.vmap(
                lambda i: jax.random.rademacher(jax.random.fold_in(jax.random.PRNGKey(7), i), x.shape, dtype=np.float64)
            )(np.arange(64))
        )
    jac = np.asarray(report.readout_jacobian(x))
    dy = np.einsum("pim,spm->spi", jac, draws)
    y = np.zeros((2, 9))
    y[:, 3] = (1 + x[:, 10] / x[:, 0]) ** -0.5 - 1
    mean = np.average(y, weights=x[:, 0], axis=0)
    dm = (np.einsum("p,spi->si", x[:, 0], dy) + draws[:, :, 0] @ (y - mean)) / x[:, 0].sum()
    np.testing.assert_allclose(r[1]["mean_cov"][0], dm.T @ dm / len(dm), atol=32 * np.finfo(float).eps)
    np.testing.assert_allclose(r[2]["mean_cov"], report.region_means({"x": x}, ["a", "a"], np.eye(x.size))["mean_cov"])
    assert r[1]["probes"] == 64 and "probes" not in r[2]


def test_resolution_map():
    def level(sd, membership):
        arr = np.zeros((len(sd), 9))
        arr[:, :3] = np.inf  # the target applies to strains only
        arr[:, -1] = sd
        return {"mean_sd": arr, "membership": np.array(membership)}

    blocks = {
        4: level([0.03, np.inf], [0, 0, 0, 1]),
        1: level([0.1, 0.02, 0.2, np.nan], [0, 1, 2, 3]),
        2: level([0.08, 0.4, np.inf], [0, 0, 1, 2]),
    }
    np.testing.assert_equal(report.resolution_map(blocks, 0.1), [2, 1, 4, np.nan])


def test_probe_columns(monkeypatch):
    from anri.refine import reading

    x = np.zeros((2, 16))
    x[:, 0] = 1
    samples = np.random.default_rng(0).normal(size=(2, 16, 4))

    def same(v):
        return v

    args = {"x": x}, same, same, same, x.shape
    expected = report.probe_diagonal(*args, samples=samples)
    monkeypatch.setattr(reading, "_PROBE_BYTES", 0)
    monkeypatch.setattr(report, "_PROBE_BYTES", 0)
    disk = reading._sample_buffer(samples.shape)
    assert isinstance(disk, np.memmap)
    disk[:] = samples
    actual = report.probe_diagonal(*args, samples=disk)
    for k in ("variance", "volume_variance"):
        np.testing.assert_array_equal(expected[k], actual[k])


def test_independent_stops(record_property):
    """Zero, exact, breakdown, delayed and capped exits in the same compiled solve."""
    import jax.numpy as jnp

    from tests.theory.common import tol

    with float64():
        diagonal = jnp.array([1.0, 2.0, 4.0, -1.0])
        normal = jax.tree_util.Partial(jnp.multiply, diagonal)
        pre = jax.tree_util.Partial(jnp.positive)
        rhs = jnp.array([[0.0, 0, 0, 0], [1.0, 0, 0, 0], [0.0, 0, 0, 1], [1.0, 1, 1, 0]])
        for limit in (2, 20):
            args = (normal, pre, limit)
            before = report._solve_columns._cache_size()
            actual = report._solve_columns(rhs, *args)
            jax.block_until_ready(report._solve_columns(-rhs, *args))
            assert report._solve_columns._cache_size() == before + 1
            hlo = report._solve_columns.lower(rhs, *args).compile().as_text()
            record_property(f"solve_columns_{limit}_bytes", len(hlo))
            assert len(hlo) < 400_000
            expected = jax.lax.map(lambda b, cap=limit: report._inverse_action(b, normal, pre, None, 1e-8, cap), rhs)
            for a, b in zip(actual[1:], expected[1:]):
                np.testing.assert_array_equal(a, b)
            # At most four rounding operations per diagonal dot, condition at most four.
            np.testing.assert_allclose(actual[0], expected[0], **tol(4, n=4 * limit))
            assert len(np.unique(actual[2])) >= 3


def test_stage_probe_batches(monkeypatch, record_property):
    """Exercise different input and solve widths, including a partial final batch and generated signs."""
    import jax.numpy as jnp

    from tests.theory.common import tol

    x = np.zeros((2, 16))
    x[:, 0] = [1, 0]
    c = x[None]
    same = jax.tree_util.Partial(jnp.positive)
    draws = np.random.default_rng(42).standard_normal((*x.shape, 7))
    with float64():
        for samples in (None, draws):
            want = report.probe_diagonal({"x": x}, same, same, same, x.shape, samples=samples, probes=7)
            monkeypatch.setattr(report, "_PROBE_BYTES", 2 * x.nbytes)
            before = [fn._cache_size() for fn in (report._probe_rhs, report._sum_columns)]
            variance, got = report._stage_probes(x, c, (same, same, same), x.shape, 7, samples, 3, lambda _: None)
            assert variance == 1
            for key in ("variance", "volume_variance"):
                np.testing.assert_allclose(got[key], want[key], **tol(1, n=7 * 16))
            assert report._probe_rhs._cache_size() == before[0] + 1
            assert report._sum_columns._cache_size() == before[1] + int(samples is None)
        v = jnp.zeros((3, *x.shape))
        for fn, args in (
            (report._probe_rhs, (v, same, x.shape, 2, 0, 1, 2, draws[..., :2])),
            (report._sum_columns, (x, v, 1, 3, np.zeros((2, 10)))),
        ):
            hlo = fn.lower(*args).compile().as_text()
            record_property(f"{fn.__name__}_bytes", len(hlo))
            assert len(hlo) < 1_000_000
