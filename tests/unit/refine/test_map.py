"""Sparse map assembly, adjoint, pairwise normal blocks and padded window chunks."""

import jax
import numpy as np
import pytest

from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import rays, solve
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


def test_cached_operator(example):
    system, anchor, x, r, metric = example
    chunk = 3
    with float64():
        live = np.count_nonzero(system["nbr"] >= 0)
        cap = 48 * (live + (-live % chunk)) + 16 * len(r)
        indices = refmap._pair_indices(system["nbr"], cap, chunk)
        assert refmap._pair_indices(system["nbr"], cap - 1, chunk) is None
        cache = refmap._pair_cache(refmap._arrays(system), anchor, *indices)

        def forward(v):
            return refmap._cached_forward(v, cache)

        result = forward(x), jax.linear_transpose(forward, x)(r)[0], refmap._cached_blocks(cache, metric, len(x), chunk)
        expected = (
            refmap.forward(x, anchor, system, chunk),
            refmap.transpose(r, anchor, system, len(x), chunk),
            refmap.normal_blocks(anchor, system, len(x), metric, chunk),
        )
    for got, want in zip(result, expected):
        np.testing.assert_allclose(got, want, **tol(np.max(np.abs(want)), n=system["nbr"].size))


def test_domain_blocks(example, pairs):
    system, anchor, x, r, metric = example
    # Populations 0 and 2 share primary windows. Some windows also receive multiple
    # responses from a single population, whose cross terms belong in the principal block.
    system = {**system, "win": system["pop"][system["src"]] % 2}
    i, _, k, design = pairs
    response = np.zeros((len(r), len(x), 5, 16))
    np.add.at(response, (i, k), design)
    with float64():
        indices = refmap._pair_indices(system["nbr"], 1 << 20, 3)
        cache = refmap._pair_cache(refmap._arrays(system), anchor, *indices)
        members, (ids, row, col), slots, tiles = solve._domain_plan(system, indices, len(x), 1 << 20)
        lower, scale = map(np.asarray, solve._domain_factor(cache, metric, members, slots, tiles))
        # Check packing and application separately on a well-conditioned factor.
        check = np.linalg.cholesky(np.eye(lower.shape[1]) + lower @ lower.swapaxes(1, 2))
        action = solve._apply_domains(x, (row, col, solve._inverse_blocks(check, scale, ids)))
    for member, factor, units in zip(members, lower, scale):
        active = member[member >= 0]
        a = response[:, active].transpose(0, 2, 1, 3).reshape(len(r), 5, -1)
        a = a * units[:a.shape[-1]]
        expected = np.einsum("wfi,wfg,wgj->ij", a, metric, a)
        size = len(expected)
        got = factor[:size, :size] @ factor[:size, :size].T
        # The factor includes a diagonal of dim * eps in these local column units.
        np.testing.assert_allclose(got, expected, **tol(np.abs(expected).max(), n=len(factor) + r.size))
    for member, factor, units in zip(members, check, scale):
        active = member[member >= 0]
        size = len(active) * 16
        scale_x = units[:size] * x[active].ravel()
        f = factor[:size, :size]
        want = units[:size] * np.linalg.solve(f.T, np.linalg.solve(f, scale_x))
        np.testing.assert_allclose(np.asarray(action)[active].ravel(), want, **tol(np.abs(want).max(), n=3 * size))


def test_domain_memory_budget():
    # Seven populations sharing a single window exceed this factor budget together.
    n = 7
    labels = np.arange(n, dtype=np.int32)
    window = np.zeros(n, dtype=np.int32)
    system = {"centre": np.ones((1, 3)), "pop": labels, "src": labels, "win": window}
    pairs = window[None], labels[None]
    members, (_, row, col), *_ = solve._domain_plan(system, pairs, n, 64 << 10)
    np.testing.assert_array_equal(members, [[0, 1, 2], [3, 4, 5], [6, -1, -1]])
    np.testing.assert_array_equal(row // 3, col // 3)
    np.testing.assert_array_equal(row[row == col], labels)
    assert solve._domain_plan(system, pairs, n, 4096) is None


def test_rendered_cache_and_flat_turn(example):
    from anri.refine import report

    system, anchor, x, r, metric = example
    g = system["g0"][system["src"]]
    # A perfectly frame-locked response: the two visible vector coordinates are
    # height and in-plane radius. Rotation about z is invisible to every source.
    axis = np.cross([0, 0, 1], g)
    unit = axis / np.linalg.norm(axis, axis=1)[:, None]
    theta = np.zeros((len(g), 10, 3))
    theta[:, 1:4] = np.eye(3) - unit[:, :, None] * unit[:, None, :]
    anchor = anchor * 0
    system = {**system, "response": theta, "metric_offset": anchor[:, 9:]}
    probe = np.zeros_like(x)
    probe[:, 2], probe[:, 4] = -1, 1
    with float64():
        indices = refmap._pair_indices(system["nbr"], 1 << 20, 3, 21)
        cache = refmap._pair_cache(refmap._arrays(system), anchor, *indices)
        def cached(v):
            return refmap._cached_forward(v, cache)
        np.testing.assert_allclose(cached(x), refmap.forward(x, anchor, system, 3), **tol(np.linalg.norm(x), n=64))
        np.testing.assert_allclose(jax.linear_transpose(cached, x)(r)[0], refmap.transpose(r, anchor, system, len(x), 3),
                                   **tol(np.linalg.norm(r), n=64))
        nr = refmap.normal_blocks(anchor, system, len(x), metric, 3)
        np.testing.assert_allclose(refmap._cached_blocks(cache, metric, len(x), 3), nr, **tol(np.linalg.norm(nr), n=64))
        np.testing.assert_allclose(cached(probe), 0, **tol(np.linalg.norm(g), n=64))
        x = probe * 0
        x[:, 0] = 1
        _, nulls, _, _, sd = solve._preconditioner(nr, x)
        assert np.all(np.asarray(nulls) > 0)
        assert np.isinf(np.asarray(sd)[:, (0, 1), (1, 0)]).all()
        coupled = report.covariance(system, anchor, metric)
        uncertainty = report.region_means({"x": x}, np.arange(len(x)), coupled)
        assert np.isinf(uncertainty["mean_sd"][:, 2]).all()


def test_damped_domain_preconditioner(example):
    # The same penalty (nine mean-increment rows, and the volume and metric diagonal) must enter the PCG product and
    # each local Cholesky factor, even in a padded group with a non-unit fitted volume.
    _, anchor, x, _, _ = example
    weight = 1 + np.abs(x[:, 1:10])
    constraints = np.zeros((len(x), 9, 16))
    constraints[:, :, 0] = -anchor[:, :9]
    constraints[:, :, 1:10] = np.eye(9)
    gram = constraints.swapaxes(1, 2) @ (weight[:, :, None] * constraints)
    # rf-damping: a plain diagonal on volume and the six metric coordinates as well.
    linear = 0.5 + np.abs(x[:, (0, 10, 11, 12, 13, 14, 15)])
    idx = np.r_[0, 10:16]
    gram[:, idx, idx] += linear
    members = np.array([[2, 0], [1, -1]])
    with float64():
        damping = tuple(jax.device_put(v) for v in (anchor[:, :9], weight, linear))
        actual = np.asarray(solve._damp_blocks(jax.device_put(np.zeros((2, 32, 32))), members, damping))
        product = solve._damp(jax.device_put(x), damping)
    wanted = np.zeros_like(actual)
    for group, row in enumerate(members):
        for slot, k in enumerate(row):
            if k >= 0:
                sl = slice(16 * slot, 16 * (slot + 1))
                wanted[group, sl, sl] = gram[k]
    np.testing.assert_allclose(actual, wanted, **tol(np.max(np.abs(wanted)), n=16))
    np.testing.assert_allclose(product, (gram @ x[..., None])[..., 0], **tol(np.linalg.norm(gram) * np.linalg.norm(x), n=16))


def test_streamed_normal_tiles(example, record_property, monkeypatch):
    # An empty chunk, then a window spanning several tiles. Only the complete
    # forward sum can enter the transpose, even across a tile boundary.
    system, anchor, x, _, metric = example
    nbr = np.full((len(metric), 23), -1, np.int32)
    nbr[3] = np.arange(23) % len(system["src"])
    nbr[-1, :2] = [1, 0]
    system = dict(system, nbr=nbr, response=np.ones((len(nbr), 10, 3)), metric_offset=anchor[:, 9:])
    csr = dict(system, ptr=np.r_[0, np.cumsum((nbr >= 0).sum(axis=1))], nbr=nbr[nbr >= 0])

    @jax.jit
    def normal(op, a, v, m):
        return refmap._stream(op, a, 2, x=v, metric=m)

    with float64():
        args = refmap._arrays(csr), anchor, x, metric
        value = normal(*args)
        normal(*args).block_until_ready()
        assert normal._cache_size() == 1
        hlo = normal.lower(*args).compile().as_text()
        record_property("stream_hlo_bytes", len(hlo))
        assert len(hlo) < 1_500_000
        y = refmap.forward(x, anchor, system, 3)
        expected = refmap.transpose((metric @ y[..., None])[..., 0], anchor, system, len(x), 3)
        np.testing.assert_allclose(value, expected, **tol(np.max(np.abs(expected)), n=nbr.size))
        monkeypatch.setattr(refmap, "_RESIDENT", 0)
        monkeypatch.setattr(refmap, "_PAGE", 8)
        paged = refmap._arrays(csr, 2)
        assert len(paged["spans"]) > 1
        result = normal(paged, anchor, x, metric)
        np.testing.assert_allclose(result, expected, **tol(np.max(np.abs(expected)), n=nbr.size))
        assert normal._cache_size() == 2
        hlo = normal.lower(paged, anchor, x, metric).compile().as_text()
        record_property("paged_hlo_bytes", len(hlo))
        assert len(hlo) < 1_500_000


def test_projected_normal(example, record_property, monkeypatch):
    import jax.numpy as jnp

    system, anchor, x, _, metric = example
    nbr = system["nbr"].copy()
    nbr[0] = -1
    nbr[-1] = [1, 0, 0, 3]
    system = dict(
        system,
        nbr=nbr,
        wcov=np.broadcast_to(np.eye(3) * 0.1, (len(nbr), 3, 3)),
        response=np.random.default_rng(42).normal(size=(len(nbr), 10, 3)),
        metric_offset=anchor[:, 9:],
        boundary=np.array([True, False, False]),
    )
    csr = dict(system, ptr=np.r_[0, np.cumsum((nbr >= 0).sum(axis=1))], nbr=nbr[nbr >= 0])
    monkeypatch.setattr(refmap, "_PAGE", 8)

    def normal(op, a, v, m, paged):
        if "buckets" in op:
            if paged:
                return refmap._stream(op, a, 2, x=v, whitener=m)
            return refmap._stream(op, a, 2, x=v, metric=m)
        # Exercise both window bodies in CPU CI with ordinary JAX arrays.
        inputs, target, transpose = refmap._product_inputs(op, a, v, m, paged)

        def one(i, entries):
            return refmap._window_product(i, entries, entries >= 0, inputs, paged, paged)

        s, valid, values = jax.vmap(one)(jnp.arange(len(m)), op["nbr"])
        result = jnp.zeros_like(target).at[s].add(jnp.where(valid[..., None], jnp.stack(values, axis=-1), 0))
        return transpose(result)

    kernel = jax.jit(normal, static_argnames="paged")
    with float64():
        anchor, x, metric = jax.device_put((anchor, x, metric))
        for layout, cap in ((system, 1024), (csr, 1024), (csr, 1)):
            paged = cap == 1
            plan = refmap._pair_plan(layout)
            if plan:
                op = refmap._arrays(layout, 2, cap)
                assert ("load" in op) == paged
                op["buckets"] = plan
            elif layout is csr and not paged:
                continue
            else:
                op = refmap._arrays(system)
            m = jnp.tril(metric) if paged else metric
            weight = m.swapaxes(1, 2) @ m if paged else m
            want = refmap._stream(refmap._arrays(system), anchor, 2, x=x, metric=weight)
            before = kernel._cache_size()
            got = kernel(op, anchor, x, m, paged)
            kernel(op, anchor, -x, m, paged).block_until_ready()
            assert kernel._cache_size() == before + 1
            hlo = kernel.lower(op, anchor, x, m, paged).compile().as_text()
            record_property(f"projected_{before}_hlo_bytes", len(hlo))
            assert len(hlo) < 1_500_000
            np.testing.assert_allclose(got, want, **tol(np.max(np.abs(want)), n=4 * nbr.size))


def test_uncertainty_products(example, record_property, monkeypatch):
    """Apply a nonsymmetric whitener, including the independent adjoint used for cell draws."""
    import jax.numpy as jnp

    from anri.refine import diagnostics

    system, anchor, x, r, metric = example
    nbr = system["nbr"]
    system = dict(
        system,
        ptr=np.r_[0, np.cumsum((nbr >= 0).sum(axis=1))],
        nbr=nbr[nbr >= 0],
        wcov=np.broadcast_to(0.1 * np.eye(3), (len(nbr), 3, 3)),
        response=np.random.default_rng(42).normal(size=(len(nbr), 10, 3)),
        metric_offset=anchor[:, 9:],
        boundary=np.array([True, False, False]),
    )
    monkeypatch.setattr(refmap, "_PAGE", 8)

    @jax.jit
    def products(normal, adjoint, vectors, draws):
        return jax.vmap(normal)(vectors), jax.vmap(adjoint)(draws)

    with float64():
        w = jnp.tril(jnp.asarray(metric))
        vectors = jnp.stack((x, x[::-1], -x))
        draws = jnp.stack((r, -r, r[::-1]))
        frozen = {
            "operator": refmap._arrays(system),
            "anchor": jnp.asarray(anchor),
            "whitener": w,
            "inverse": np.zeros((len(x), 16, 16)),
        }
        normal, _, wt = diagnostics._operators(frozen, 2)
        reference = jax.lax.map(normal, vectors), jax.lax.map(wt, draws)
        for budget in (1024, 1):
            frozen.update(pair_bytes=budget, buckets=refmap._pair_plan(system))
            # The callback needs the host catalogue to stay live.
            frozen["operator"]["nbr"] = system["nbr"]
            normal, _, wt = diagnostics._operators(frozen, 2)
            args = normal, wt, vectors, draws
            before = products._cache_size()
            actual = products(*args)
            jax.block_until_ready(products(normal, wt, -vectors, -draws))
            assert products._cache_size() == before + 1
            hlo = products.lower(*args).compile().as_text()
            record_property(f"uncertainty_products_{budget}_bytes", len(hlo))
            assert len(hlo) < 2_500_000
            for got, want in zip(actual, reference):
                np.testing.assert_allclose(got, want, **tol(np.max(np.abs(want)), n=4 * nbr.size))
