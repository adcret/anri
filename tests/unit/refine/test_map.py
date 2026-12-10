"""Sparse map assembly, adjoint, pairwise normal blocks and padded window chunks."""

import jax
import numpy as np
import pytest

from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import rays
from tests.theory.common import tol


def map_example(seed):
    rng = np.random.default_rng(seed)
    pop = np.array([0, 1, 0, 2, 1, 2], np.int32)
    branch = np.array([0, 0, 0, 0, 1, 1], np.int32)
    src = np.array([0, 1, 2, 3, 4, 5, 0, 1, 3, 5], np.int32)
    row = np.repeat([0, 1], [6, 4])
    g = [0.8, -0.3, 1.1] + rng.normal(0, 0.1, (6, 3))
    c = g[src]
    mass = rng.uniform(0.5, 2, len(src))
    mass[1] = 0  # its window still sees other sources

    def covariance(sd, size):
        axes = rng.normal(0, sd, (len(src), size, size))
        return axes @ axes.swapaxes(1, 2) + sd**2 * np.eye(size)

    nbr = np.full((len(src), 4), -1, np.int32)
    for i, s in enumerate(src):
        js = np.flatnonzero((row == row[i]) & (branch[src] == branch[s]))
        nbr[i, : len(js)] = rng.permutation(js)
    system = {
        "pop": pop,
        "src": src,
        "g0": g,
        "centre": c,
        "wcov": covariance(0.3, 3),
        "mass": mass,
        "mean": c + rng.normal(0, 0.05, c.shape),
        "cov": covariance(0.08, 3),
        "nbr": nbr,
    }
    anchor = rng.normal(0, 0.07, (3, 15))
    return system, anchor, rng.normal(size=(3, 16)), rng.normal(size=(len(src), 5)), covariance(0.7, 5)


def dense_pairs(system, anchor):
    """Evaluate every listed pair at once with the public small-block reference."""
    i, slot = np.nonzero(system["nbr"] >= 0)
    j = system["nbr"][i, slot]
    s = system["src"][j]
    k = system["pop"][s]
    args = (
        system["g0"][s],
        system["centre"][i],
        system["wcov"][i],
        system["mass"][j],
        system["mean"][j],
        system["cov"][j],
        anchor[k],
    )
    with float64():
        J = np.asarray(jax.jit(jax.vmap(rays.window_design))(*args))
    return i, j, k, J


@pytest.fixture(scope="module")
def example():
    return map_example(71)


@pytest.fixture(scope="module")
def pairs(example):
    return dense_pairs(*example[:2])


def test_forward(example, pairs):
    system, anchor, x, r, _ = example
    i, _, k, J = pairs
    A = np.zeros((len(r), len(x), 5, 16))
    np.add.at(A, (i, k), J)
    want = np.einsum("ikfm,km->if", A, x)
    result = refmap.forward(x, anchor, system, chunk=3)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, want, **tol(np.max(np.einsum("ikfm,km->if", abs(A), abs(x))), n=48))


def test_adjoint(example):
    system, anchor, x, r, _ = example
    f = np.asarray(refmap.forward(x, anchor, system, chunk=3))
    t = np.asarray(refmap.transpose(r, anchor, system, len(x), chunk=3))
    assert t.dtype == np.float64
    scale = np.sum(abs(r * f)) + np.sum(abs(x * t))
    np.testing.assert_allclose(np.vdot(r, f), np.vdot(x, t), **tol(scale, n=max(r.size, x.size)))


@pytest.mark.parametrize("weighted", [False, True])
def test_normal_blocks(example, pairs, weighted):
    system, anchor, x, _, metric = example
    i, _, k, J = pairs
    MJ = metric[i] @ J if weighted else J
    normal = np.zeros((len(x), 16, 16))
    np.add.at(normal, k, J.swapaxes(1, 2) @ MJ)
    result = refmap.normal_blocks(anchor, system, len(x), metric if weighted else None, chunk=3)
    assert result.dtype == np.float64
    scale = np.zeros_like(normal)
    np.add.at(scale, k, abs(J.swapaxes(1, 2)) @ (abs(metric[i]) @ abs(J) if weighted else abs(J)))
    np.testing.assert_allclose(result, normal, **tol(scale.max(), n=32))


def test_chunk_size(example):
    system, anchor, x, r, metric = example

    def apply(chunk):
        return (
            refmap.forward(x, anchor, system, chunk),
            refmap.transpose(r, anchor, system, len(x), chunk),
            refmap.normal_blocks(anchor, system, len(x), metric, chunk),
        )

    # A partial final chunk must not contribute the last real window's pairs a second time.
    for padded, full in zip(apply(3), apply(len(r))):
        np.testing.assert_allclose(padded, full, **tol(np.max(abs(np.asarray(full))), n=system["nbr"].size))
