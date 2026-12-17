"""Private iteration software checks. Formula checks live in test_refine_iteration."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from anri.maths.utils import float64
from anri.refine import _iterate, model, reading
from tests.theory.common import tol


def test_window_groups():
    """Different source orderings, long runs, a repeated population and padding in both dimensions."""
    pop = np.array([0, 1, 0, 2, 1, 2])
    ids = [[0, 1, 2], [1, 2, 0], [1, 0, 2], [0, 1, 2], [0, 1, 2], [3, 5], [2], [0, 1, 3]]
    i = np.repeat(np.arange(len(ids)), list(map(len, ids)))
    j = np.concatenate(ids)
    rng = np.random.default_rng(42)
    n = len(pop)
    x = _iterate._start(np.array([2, 1, 3]))
    c = rng.normal(size=(len(ids), 3))
    prec = np.tile(np.eye(3), (len(ids), 1, 1))
    g0 = rng.normal(size=(n, 3))
    light = g0 + rng.normal(size=g0.shape) / 4
    kernel = prec[:n] / 16
    weights = rng.random(n)
    L = rng.normal(size=(len(ids), 5, 5))
    residual = rng.normal(size=(len(ids), 5))

    with float64():
        array = jnp.asarray
        data = tuple(map(array, (c, prec, pop, g0, residual)))
        response = tuple(map(array, (weights, light, kernel)))
        projection = jax.vmap(model.reduce_unknowns)(array(x[pop]), array(g0))
        tangents = tuple(jnp.zeros(a.shape + (3,)) for a in response)
        tangents = tangents[0], array(prec[:n]), tangents[2]
        sources = projection, response, tangents
        groups = _iterate._groups(i, j, budget=8192)
        H, rhs = _iterate._normal(len(x), groups, sources, data, array(L), array(residual))

        # Build the same sum as an ungrouped array, add repeated columns before squaring.
        _, blocks = jax.vmap(_iterate._pair)(
            projection[j], array(g0[j]), array(c[i]), array(prec[i]),
            tuple(a[j] for a in response), tuple(a[j] for a in tangents),
        )
        dense = np.zeros((len(ids), 5, len(x) * 16))
        for receiver, p, a in zip(i, pop[j], np.asarray(blocks)):
            dense[receiver, :, 16 * p : 16 * (p + 1)] += a
        G = (L @ dense).reshape(-1, dense.shape[-1])
        # Each sum has at most len(G) terms, with 5 terms in the whitening and two repeated columns.
        bound = np.abs(L) @ np.abs(dense)
        bound = bound.reshape(G.shape)
        np.testing.assert_allclose(H, G.T @ G, **tol((bound.T @ bound).max(), 2 * len(G) + 16))
        np.testing.assert_allclose(rhs, G.T @ residual.ravel(),
                                   **tol((bound.T @ np.abs(residual.ravel())).max(), 2 * len(G) + 16))


def test_unsupported_trajectory():
    """Fail before any use of an invalid fixed-row approximation."""
    omega = np.arange(6.0).reshape(2, 3)
    with pytest.raises(ValueError, match="stationary dty"):
        _iterate._prepare({}, np.zeros((1, 3)), {"omega": omega, "dty": omega}, {}, np.empty(0), reach=6)
    with pytest.raises(ValueError, match="uniform omega"):
        _iterate._prepare({}, np.zeros((1, 3)), {"omega": omega**2, "dty": 0 * omega}, {}, np.empty(0), reach=6)


def test_conditional_volumes(monkeypatch):
    """Report unidentifiable, absent and overlapping slots without silently removing columns."""
    plan = {"inputs": (), "geom": {}, "h": 0.1, "groups": [], "data": ()}
    stats = np.ones((3, 5))
    var = np.repeat(np.eye(5)[None], 3, axis=0)
    x = _iterate._start(np.ones(2))
    monkeypatch.setattr(_iterate, "_sources", lambda *args: ())
    N = np.eye(32)
    b = np.ones((32, 1))
    monkeypatch.setattr(_iterate, "_normal", lambda *args: (N, b))
    N[16, 16] = 0
    assert not _iterate._volumes(plan, x, stats, var)["identified"]
    N[16, 16] = N[0, 16] = N[16, 0] = 1
    assert not _iterate._volumes(plan, x, stats, var)["identified"]
    N[16, 16] = 2
    b[0] = 3
    result = _iterate._volumes(plan, x, stats, var)
    assert result["identified"] and result["volume"].shape == (2,)
    assert result["signed"][1] < 0 and result["volume"][1] == 0 and result["gradient"][1] > 0
    np.testing.assert_array_equal(x[:, 0], np.ones(2))


def test_same_signs_across_windows():
    """Batched probes and separate readings agree, including a revisited row and an empty row."""
    geom = {
        "frame": {"R_A": np.eye(3), "R_L": np.eye(3)},
        "wavelength": 1.0,
        "k_in_lab": np.array([1.0, 0, 0]),
        "det_trans": np.eye(3)[::-1],
        "beam_cen_shift": np.zeros(3),
        "x_distance_shift": np.array([10.0, 0, 0]),
        "pol_factor": 0.8,
    }
    system = {
        "wrow": np.array([0, 0]),
        "wbranch": np.array([1, 1]),
        "centre": np.array([[0, 0.1, 0], [0, 0.2, 0]]),
        "wcov": np.array([np.eye(3), np.eye(3)]),
    }
    raw = np.array([4.0, 16, 16])
    rows = np.array([0, 1, 0])

    def chunks(v):
        for i in range(len(rows)):
            chunk = np.array([1.0]), np.array([i + 1.0]), np.array([2.0]), rows[i:i + 1], v[i:i + 1]
            yield chunk, raw[i:i + 1]

    data = 2 * raw
    expected = reading.map_statistics(chunks(data), geom, system, 2, block_size=1)
    stats, var, probes = reading._statistics(chunks(data), geom, system, 2, 6, 1, n_probes=4, seed=10)
    np.testing.assert_array_equal(stats, expected[0])
    np.testing.assert_array_equal(var, expected[1])
    assert (stats[:, 0] > 0).all()
    rng = np.random.default_rng(10)
    signs = np.stack([2 * rng.integers(0, 2, 4, dtype=np.int8) - 1 for _ in rows])
    for i, z in enumerate(signs.T):
        # The scale factors are powers of two. This isolates the batching and sign assignment.
        single = reading.map_statistics(chunks(z * (data / np.sqrt(raw))), geom, system, 2, block_size=1)
        np.testing.assert_array_equal(probes[:, :, i], single[0])


def test_recording_chunks():
    """Only split predictions after finding their neighbours. Exposure normalisation leaves the raw counts intact."""
    scan = {"det_shape": (4, 4), "omega": np.array([[8., 7.]]), "flux": np.array([[2., 4.]])}
    raw = np.array([4., 7., 13., 2., 8., 3.])
    frame = np.array([0, 0, 0, 1, 1, 1])
    pixel = np.array([0, 4, 5, 0, 4, 5])
    predictions = [(0, frame, pixel, raw)]

    def blocks(size):
        with float64():
            pieces = list(reading._recording_chunks(predictions, scan, 1, 3, size))
        return np.vstack([np.column_stack([*chunk, counts, lost, var]) for chunk, counts, lost, var in pieces])

    separate = blocks(2)
    together = blocks(8)
    np.testing.assert_array_equal(separate[:, :6], together[:, :6])
    np.testing.assert_array_equal(separate[:, 4], raw / scan["flux"][0, frame])
    np.testing.assert_array_equal(separate[:, 5], raw)
    # Both paths use the same local Poisson sums. Different vector widths may contract products.
    np.testing.assert_allclose(separate[:, 6:], together[:, 6:], **tol(np.max(raw**2)))
    with pytest.raises(ValueError, match="expected light"):
        list(reading._recording_chunks([(0, frame, pixel, -raw)], scan, 1, 3, 2))


@pytest.mark.parametrize("reason", ["no resolvable decrease", "step limit", "unresolved rank"])
def test_restart_width(monkeypatch, reason):
    """Retry a stalled fit only from a valid companion. Preserve the first attempt and both objectives."""
    index = {"density": np.ones(1), "pos": np.zeros((1, 3)), "scan": {}, "geom": {}}
    b = {"wcov": np.ones(1), "wwcov": np.ones(1)}
    stats = np.arange(2)
    observations = b, stats, stats, stats, np.zeros(2), np.empty((2, 5, 0)), None
    calls = []

    def prepare(current, pos, scan, geom, sample, *, reach):
        return {"n_pairs": int(sample[0]) + 1}

    def restore(plan, current, x, pilot, var, *, phases, **kwargs):
        calls.append((plan["n_pairs"], x[0, 0], phases))
        value = x.copy()
        value[0, 0] += plan["n_pairs"]
        success = len(calls) > 1
        status = "converged" if success else reason
        return {"x": value, "converged": success, "reason": status, "history": len(calls)}, [len(calls)], None

    monkeypatch.setattr(_iterate, "_prepare", prepare)
    monkeypatch.setattr(_iterate, "_restore", restore)
    result = _iterate._refine(index, observations, reach=6., phases=(0.,), tol=1e-3, max_steps=10)
    narrow, wide = result["fits"]
    assert calls[:2] == [(1, 1., (0.,)), (2, 1., (0.,))]
    assert wide["valid"] and "width_change" not in result
    assert narrow["initialisations"] == [1]
    if reason == "unresolved rank":
        assert len(calls) == 2 and not narrow["valid"] and "first_reason" not in narrow
    else:
        assert calls[2:] == [(1, 3., ())]
        assert narrow["valid"] and narrow["first_reason"] == reason
        assert narrow["first_history"] == 1 and narrow["first_x"][0, 0] == 2.
