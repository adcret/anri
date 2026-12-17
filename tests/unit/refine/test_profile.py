"""Software checks for the private simulation comparison."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from anri.maths.utils import float64
from anri.refine import _iterate, _profile


def test_recorded():
    """Use raw counts across input chunks, on a reversed scan, including an empty row."""
    scan = {"det_shape": (4, 4), "omega": np.array([[8., 7., 6.], [1., 2., 3.]])}
    raw = np.array([4., 7., 12.])
    fields = np.zeros(3), np.arange(3), np.full(3, 8.), np.zeros(3, int), raw / 2
    inputs = [(tuple(a[s] for a in fields), raw[s]) for s in (slice(0, 1), slice(1, 3))]
    index = {"scan": scan, "open_chunks": lambda: iter(inputs)}
    data, empty = _profile._recorded(index, 2, 3)
    assert empty is None
    frame, pixel, counts, _ = data
    np.testing.assert_array_equal(frame, np.full(len(frame), 2))
    np.testing.assert_array_equal(pixel[:3], np.arange(3))
    np.testing.assert_array_equal(counts[:3], raw)
    inputs.append(inputs[0])
    with pytest.raises(ValueError, match="duplicate"):
        _profile._recorded(index, 2, 3)
    inputs[:] = inputs[:1]
    with pytest.raises(ValueError, match="group smaller"):
        _profile._recorded(index, 2, 3)
    with pytest.raises(ValueError, match="counts above"):
        _profile._recorded(index, 4, 1)
    scan["omega"][0, 0] = 9.
    with pytest.raises(ValueError, match="indexed frame"):
        _profile._recorded(index, 2, 1)


def test_extra_candidates():
    """Only the new visits supply this row. Ignore absent tiles, and keep each branch once."""
    cells = np.array([0, 1]), np.array([0, 1]), np.array([4, 3]), np.array([False, True])
    tile = (3, 3, 3)
    shape = (6, 6)
    row = {"omega_sorted": np.arange(6.), "omega_mid": 2.5}
    chosen = np.zeros((1, 1, 2), bool)
    centres = np.zeros((*chosen.shape, 3))
    args = cells, centres, chosen, row, shape, tile, np.ones(5)
    extra = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match="no predicted"):
        _profile._tiles(*args)
    with pytest.raises(ValueError, match="without a candidate"):
        _profile._tiles(*args, additions=extra[1:2])
    plan, member = _profile._tiles(*args, additions=np.tile(extra, (3, 1)))
    np.testing.assert_array_equal(plan, extra[[2, 0]])
    np.testing.assert_array_equal(member[:, [0, 10]], [[0, 1], [0, 1]])
    assert np.count_nonzero(member != -1) == 4
    # Regrouping can remove the tile that supplied the widest angular span.
    row["omega_sorted"] = np.array([0., 1., 2., 4., 7., 10.])
    chosen[0, 0, 0] = True
    centres[0, 0, 0] = (1., 1., 4.)
    more = tuple(np.r_[c, v] for c, v in zip(cells, (3, 0, 1, False)))
    full, _ = _profile._tiles(more, *args[1:])
    old, _ = _profile._tiles(*args, additions=extra[1:2])
    np.testing.assert_array_equal(old, full[full[:, 3] == 0])
    empty = np.empty((0, 3), int)
    one = np.zeros((1, 3), int)
    assert all(x.size == 0 for x in _profile._window_hits(empty, one, tile, (0, 0)))
    with pytest.raises(ValueError, match="odd"):
        _profile._window_hits(one, one, (2, 1, 1), (0, 0))
    with pytest.raises(ValueError, match="integer range"):
        _profile._window_hits(one + 2**51, one, tile, (0, 0))


def test_blocks_and_packing(tmp_path):
    """Keep long runs of the same crossing, repeated reflections, partially empty tiles and all destinations."""
    tile = np.repeat(np.arange(19), 3)
    sources = np.tile([[1, 0, 0], [1, 1, 1], [0, 1, 0]], (19, 1))
    triples = np.column_stack((sources, np.zeros((len(tile), 2), int), 3 * tile)).astype(np.int32)
    members = np.column_stack([2 * tile, -np.ones_like(tile), 2 * tile + 1]).astype(np.int32)
    recorded = np.arange(38) + 1
    frames = np.arange(38, dtype=np.int32) // 5
    keys = np.arange(38)[::-1].astype(np.int32)
    values = frames, np.arange(38), recorded, np.zeros(38, bool), keys
    with pytest.raises(ValueError, match="one tile"):
        list(_profile._blocks(triples, members, 5))
    for budget in (6, 105, 256):
        seen = []
        for s in _profile._blocks(triples, members, budget):
            part = _profile._block(triples[s], members[s], values, frames, 32, 2)
            assert part["pairs"] <= budget
            rows, indices = part["inputs"]
            if not seen:
                part.update(row=1, batches=len(rows))
                item = _profile._save_block(part, tmp_path / f"{budget}.npz")
                stored = next(_profile._parts({"blocks": [item], "capacity": len(rows) + 1}))
                a, d, n = stored["inputs"]
                assert n == len(rows) and np.all(d[n:] == -1)
                np.testing.assert_array_equal(a[:n], rows)
                np.testing.assert_array_equal(d[:n], indices)
                for k in ("receivers", "counts", "conditional", "frame", "pop", "matches", "active", "keys"):
                    np.testing.assert_array_equal(stored[k], part[k])
                with pytest.raises(FileExistsError):
                    _profile._save_block(part, item["file"])
            # The geometry is shared only inside each source group.
            assert np.all(rows[:, :, :1, :3] == rows[..., :3])
            live = indices >= 0
            pairs = indices[live]
            np.testing.assert_array_equal(np.sort(pairs), np.arange(part["pairs"]))
            observed = np.broadcast_to(rows[..., None, :], (*indices.shape, 6))[live]
            expected = triples[s][np.nonzero(members[s] >= 0)[0]]
            np.testing.assert_array_equal(observed, expected[pairs])
            receivers = part["receivers"][:part["pairs"]]
            np.testing.assert_array_equal(part["counts"][receivers], recorded[members[s][members[s] >= 0]])
            np.testing.assert_array_equal(part["keys"][receivers], keys[members[s][members[s] >= 0]])
            assert (part["keys"][part["cells"]:] == -1).all()
            seen.extend(part["counts"][:part["cells"]])
        np.testing.assert_array_equal(seen, recorded)


def test_fixed_footprint(tmp_path):
    """Pruning source pairs preserves the spatial address of every term, even an empty shared visit."""
    entry = np.tile([[2, 0, 0], [1, 1, 1], [1, 1, 0]], (23, 1))
    frame = np.arange(len(entry)) // 3
    triples = np.column_stack((entry, frame, frame*3, frame*5)).astype(np.int32)
    members = np.column_stack([frame*2, frame*2+1, -np.ones_like(frame)]).astype(np.int32)
    keys = np.arange(46, dtype=np.int32)[::-1]
    obs = keys, keys, keys+1, keys%2 == 0, keys
    original = _profile._block(triples, members, obs, keys, 32, 3)
    original["row"] = 1
    original["inputs"] = _profile._padded(*original["inputs"], len(original["inputs"][0])+1)
    pairs = original["pairs"]
    identity = np.arange(pairs)

    def layout(part):
        (src, dest, _), ids = part["inputs"], part["receivers"]
        where = np.nonzero(dest >= 0)
        pair = dest[where]
        rows = np.column_stack([src[where[:3]], where[3], ids[pair]])
        return sorted(map(tuple, rows))

    before = np.column_stack((np.repeat(triples, 2, axis=0), identity%2, members[members >= 0]))
    assert layout(original) == sorted(map(tuple, before))
    with pytest.raises(ValueError, match="binary"):
        _profile._anchor_block(original, np.ones(pairs), 3)
    for i, mask in enumerate((identity >= 0, identity%5 == 3, identity < 0)):
        revised = _profile._anchor_block(original, mask, 3)
        info = _profile._save_block(revised, tmp_path / f"piece{i}.npz")
        part = next(_profile._parts({"blocks": [info], "capacity": len(original["inputs"][0])}))
        assert part["cells"] == original["cells"] and part["pairs"] == mask.sum()
        assert layout(part) == sorted(map(tuple, before[mask]))
        for key in ("counts", "conditional", "frame", "keys"):
            np.testing.assert_array_equal(part[key], original[key])
        linked = part["matches"].reshape(len(part["counts"]), -1)
        np.testing.assert_array_equal(np.sort(linked[linked >= 0]), np.arange(mask.sum()))
        count = np.bincount(original["receivers"][:pairs][mask], minlength=len(linked))
        np.testing.assert_array_equal((linked >= 0).sum(axis=1), count)


def test_active_columns():
    """Each batch keeps all source entries and pads with distinct indices even in an empty suffix."""
    pop = np.array([63, 63, 2, 36, 36, 7])
    receiver = np.array([0, 0, 0, 3, 5, 6])
    active = _profile._active(pop, receiver, 64, 4, 3)
    assert active.shape == (4, 32)
    for i, ids in enumerate(active):
        assert np.all(np.diff(ids) > 0)
        assert ids[0] >= 0 and ids[-1] < 64
        assert np.isin(pop[receiver // 3 == i], ids).all()
    assert _profile._active(np.arange(33), np.zeros(33, int), 64, 2, 1).shape == (2, 0)


def test_large_tile_batch():
    """A wider product can make local columns become dense. It must keep every row and source."""
    frames = np.arange(3073, dtype=np.int32)
    pop = frames % 16 + 16 * (frames // 1024)
    triples = np.zeros((len(frames), 6), np.int32)
    triples[:, 0], triples[:, 3] = pop, frames
    obs = frames, frames, frames + 1, frames < 0

    def block(batch, n):
        return _profile._block(triples, frames[:, None], obs, frames, batch, n)

    small, large = (block(batch, 64) for batch in (4096, 32768))
    assert small["matches"].shape == (4, 1024, 1) and small["active"].shape == (4, 32)
    assert large["matches"].shape == (1, 4096, 1) and large["active"].shape == (1, 0)
    assert block(4096, 329)["matches"].shape == (8, 512, 1)
    assert block(32768, 329)["matches"].shape == (2, 2048, 1)
    np.testing.assert_array_equal(small["matches"].ravel(), large["matches"].ravel())

    def product(part):
        jac = jnp.stack([part["pop"] % 3, part["receivers"] % 5], axis=1).astype(jnp.float32)
        ones = jnp.ones(len(part["counts"]), jnp.float32)
        return _profile._normal(jac, part["pop"], part["matches"], ones, ones, ones, 64, len(frames), part["active"])

    for a, b in zip(product(small), product(large)):
        np.testing.assert_array_equal(a, b)


def test_normal_padding():
    """Changing the occupied prefix must reuse the program, including a partial final batch."""
    with float64():
        jac = jnp.arange(12., dtype=jnp.float64).reshape(6, 2)
        pop = jnp.array([0, 0, 1, 0, 1, 1])
        ids = jnp.array([[0, 1], [2, -1], [3, 4], [5, -1]])
        ids = jnp.pad(ids, ((0, 4), (0, 0)), constant_values=-1).reshape(4, 2, 2)
        ones = jnp.ones(8)
        pair = jac, pop, ids, ones, ones, ones
        full = _profile._normal(*pair, 2, 8)
        before = _profile._normal._cache_size()
        for n in (4, 8):
            np.testing.assert_array_equal(_profile._normal(*pair, 2, n)[0], full[0])
        last = ids.at[1, 1].set(-1)
        short = jac, pop, last, ones, ones, ones
        a = _profile._normal(*short, 2, 3)
        b = _profile._normal(*short, 2, 8)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        assert _profile._normal._cache_size() == before


def test_fraction_start():
    """Only the first step changes, and its volume limit does not become a bound on the solution."""
    def evaluate(x):
        return float((x[0, 0] - 1)**2 + x[0, 1]**2), jnp.asarray([1 - x[0, 0], -x[0, 1]]), None

    history = []

    def store(i, x, entry):
        history.append(x.copy())

    with float64():
        result = _iterate._minimise(np.array([[4., 1.]]), evaluate, lambda _, b: (jnp.eye(2), b),
                                    1.e-3, 5, lambda msg: None, store, screen=True, fraction_start=True)
    assert result["converged"] and len(history) == 3
    np.testing.assert_array_equal(history[1], [[2., 0.]])
    np.testing.assert_array_equal(history[2], [[1., 0.]])
    with pytest.raises(ValueError, match="fixed spread"):
        _profile._fit({"entries": 1}, np.zeros((1, 16)), tol=1.e-3, max_steps=1, fraction_start=True)


@pytest.mark.parametrize("measured,secants", [(False, 16), (True, 1), (True, 128)])
def test_boundary_diagnostics(measured, secants):
    """Exercise the common optimiser on a quadratic with no stationary point in the interior."""
    x = _iterate._start(np.array([2.]))
    x[:, 10:13] = 1.
    target = x.copy()
    target[0, 10] = -1.
    target[0, 0] = 3.
    visited = []

    def evaluate(z):
        r = (target - z).ravel()
        return r @ r, jnp.asarray(r), None

    with float64():
        fit = _iterate._minimise(
            x, evaluate, lambda _, b: (jnp.eye(x.size), b), 1e-3, 4, lambda _: None,
            lambda k, *args: visited.append(k), _profile._valid, _profile._constrain, screen=True, measured=measured,
            secants=secants,
        )
    assert fit["converged"] and visited == [0, 1]
    assert fit["unconstrained_decrement2"] > fit["decrement2"]
    assert np.all(fit["constraint_history"][:, 2] > 0)
    assert _profile._spread_edge(fit["x"]) == (True, True)
    np.testing.assert_array_equal(x[:, 0], 2.)
    with pytest.raises(ValueError, match="interior"):
        _profile._covariances({}, {"valid": True, "boundary": True}, ())


def test_invalid_profile_inputs():
    invalid = {"scan": {"mask": 1}, "geom": {}}
    with pytest.raises(ValueError, match="unmasked"):
        _profile._plan(invalid, cut=1, group=1, tile=(1, 1, 1), support=(3, 3, 3), batch=1)
    invalid["scan"].clear()
    with pytest.raises(ValueError, match="odd"):
        _profile._plan(invalid, cut=1, group=1, tile=(2, 1, 1), support=(3, 3, 3), batch=1)
    with pytest.raises(ValueError, match="covariance"):
        _profile._fit({}, np.ones((1, 12)), tol=1e-3, max_steps=1)
    with pytest.raises(ValueError, match="secant history"):
        _profile._fit({"entries": 1, "cells": 1}, _iterate._start(np.ones(1))[:, :10],
                      tol=1e-3, max_steps=1, secants=0)


def test_fixed_volume_diagnostic():
    """Interior, absent and duplicated candidates. Do not paper over a missing rank or unsupported counts."""
    design = np.array([[1., 0.], [1., 1.], [0., 1.]])
    counts = np.array([6., 3., 0.])
    flags = np.zeros(3, bool)

    def fit(a, x):
        return _profile._fixed_fit([(a, counts, flags)], x, 0, tol=1e-3, max_steps=20)

    initial = np.ones(2)
    result = fit(design, initial)
    assert result["converged"] and np.all(np.diff(result["history"][:, 0]) < 0)
    assert result["volume"][0] > 0 and result["volume"][1] == 0 and result["gradient"][1] > 0
    np.testing.assert_array_equal(initial, np.ones(2))
    duplicate = fit(design[:, [0, 0]], initial)
    assert duplicate["reason"] == "unresolved rank" and not duplicate["converged"]
    with pytest.raises(ValueError, match="initial light"):
        fit(design, np.zeros(2))
    with pytest.raises(ValueError, match="nonnegative"):
        fit(design, -initial)


@pytest.mark.parametrize("gap, accepted", [(0.01, True), (0.25, False)])
def test_step_certificate(gap, accepted):
    """Only take a trial after resolving its improvement. Always demand the absolute certificate at the end."""
    def evaluate(x):
        return float((x[0, 0] - 1)**2), jnp.asarray([1 - x[0, 0]]), None

    def constrain(x, p, *args):
        return x + p, (1., 1., gap, 1) if p[0, 0] else (1.e-6, 0., 1.e-7, 1)

    with float64():
        fit = _iterate._minimise(
            np.array([[2.]]), evaluate, lambda _, b: (jnp.eye(1), b), 1e-3, 5,
            lambda _: None, None, None, constrain,
        )
    assert fit["reason"] == "unresolved constraint"
    assert len(fit["history"]) == (2 if accepted else 1)


@pytest.mark.parametrize("margin", [False, True])
def test_crossing_proposals(margin):
    """Branch changes affect the trial only. Do not mask a nonzero score in the stopping test."""
    x = np.zeros((2, 10))
    x[:, 0] = 2.
    x[:, 1:] = np.eye(3).ravel()
    if margin:
        x[0, 1] = 1.875
    target = x.copy()
    target[0, 1] = 2.25
    target[1, 0] = 3.
    geom = {"k_in_lab": np.array([1., 0., 0.]), "wavelength": 1.,
            "frame": {"R_A": np.eye(3), "R_L": np.eye(3)}}
    ubi, h = np.tile(np.eye(3), (2, 1, 1)), np.eye(3)
    calls = []

    def evaluate(z):
        r = (target - z).ravel()
        return float(r @ r), jnp.asarray(r), None

    fn = _profile._margin_step if margin else _profile._crossing_step

    def propose(z, p, b, factors):
        args = (z, p, b, factors, ubi, h, geom, 4) if margin else (z, p, b, ubi, h, geom)
        calls.append(args)
        return fn(*args)

    with float64():
        fn.clear_cache()
        fit = _iterate._minimise(
            x, evaluate, lambda _, b: (jnp.eye(len(b)), b), 1e-3, 2, lambda _: None, None, propose=propose,
        )
        assert fit["reason"] == "step limit" and not fit["converged"]
        assert len(calls) == 2 and fit["evaluations"] == 3 and np.all(np.diff(fit["history"][:, 0]) < 0)
        assert fn._cache_size() == 1
        assert len(fn.lower(*calls[0]).compile().as_text()) < 2_000_000


def test_branch_batch():
    """Reject column vectors and accept varying target ratios with one dtype-preserving executable."""
    turn = _profile._branch_trial
    with float64():
        m = jnp.eye(3, dtype=jnp.float32)
        g = jnp.array([.25, 0., .5], dtype=m.dtype)
        wave = jnp.asarray(1.0, m.dtype)
        with pytest.raises(ValueError, match="single reciprocal vector"):
            turn(m, g[:, None], m, wave, wave)
        batch = jax.jit(jax.vmap(turn, (None, None, None, None, 0)))
        arg = jnp.array([.75, .9, 1.1], dtype=m.dtype)
        for ratios in (arg, arg[::-1]):
            actual = batch(m, g, m, wave, ratios)
            assert actual.shape == (3, 3, 3) and actual.dtype == m.dtype
        assert batch._cache_size() == 1
        assert len(batch.lower(m, g, m, wave, arg).compile().as_text()) < 2_000_000


def test_sweep_replay():
    """Compare two native centred sweeps with fixed tiles straddling their detector boundaries."""
    from itertools import product

    from anri.fwd import render
    from tests.unit.fwd.test_render import _single_peak_setup

    with float64():
        _, shape, geom, entries, hkl, centre = _single_peak_setup()
        width, window, cap = 12, (3, 5, 5), 15
        tile = (3, 3, 3)
        omega = centre + (np.arange(-width, width) + .25) / 16
        dty = np.zeros_like(omega)
        with pytest.raises(ValueError, match="complete"):
            _profile._simulation_sweeps(omega, dty, 8, tile, window, cap, geom)
        full, sweeps = _profile._simulation_sweeps(omega, dty, width, tile, window, cap, geom)
        data = tuple(map(jnp.asarray, (entries["ubi"][:1], np.zeros((1, 3)), hkl[None], np.ones(1))))
        ent = {"ubi": data[0], "pos": data[1], "density": jnp.ones(1)}
        ref = {}
        for start in (0, width):
            row = render.make_row(omega[start:start+width], dty[start:start+width])
            e, h, k, which, ws = render.row_peaks(ent, data[2], geom, row, shape, window, cap, select_chunk=4)
            assert len(e) == 1 and k[0] == 0
            fr, px, light, _ = render.render_peaks(
                e, h, k, ent, data[2], data[3], geom, row, (ws[which[0]], *window[1:]), shape,
            )
            for n, p, y in zip(*(np.asarray(a).ravel() for a in (fr, px, light))):
                if n >= 0:
                    ref[start+n, p//shape[1], p%shape[1]] = y
        assert any(n < width for n, _, _ in ref) and any(n >= width for n, _, _ in ref)
        starts = sorted({tuple(v//3*3 for v in key) for key in ref})
        ijk = np.array(starts, np.int32)
        src = np.pad(ijk, ((0, 0), (3, 0)))[None]
        expected = np.array([[ref.get(tuple(point+d), 0.) for d in product(range(3), repeat=3)] for point in ijk])
        z = _iterate._start(np.ones(1))[:, :10]
        inputs = (src[None], np.arange(expected.size, dtype=np.int32).reshape(1, 1, len(ijk), -1), np.int32(1))
        args = z, inputs, full, sweeps, data, geom, expected.size, shape, tile
        plan = {"rows": [full], "sweeps": [sweeps], "data": data, "geom": geom, "tile": tile,
                "shape": shape, "slots": expected.size}
        fn = _profile._simulation_mask
        fn.clear_cache()
        observed = np.asarray(_profile._selected(plan, z, 0, inputs, False)[0]).reshape(expected.shape)
        np.testing.assert_array_equal(observed > 0, expected > 0)
        # Same profile at two batch layouts. The centre in pixels or degrees is subtracted before binning.
        scale = max(shape) + abs(centre) * 16
        np.testing.assert_allclose(observed, expected, rtol=0, atol=64*np.finfo(float).eps*scale*expected.sum())
        assert fn._cache_size() == 1
        assert len(fn.lower(*args).compile().as_text()) < 4_000_000


def test_response_batches():
    """Factor and frame count stay off the per-block compile path. Frame batches concatenate exactly."""
    d = jnp.ones(8, jnp.float32)
    lower = np.tril(np.ones((8, 8), np.float32))
    tiles = tuple(tuple(lower[i : i + 2, j : j + 2].copy() for j in range(0, i + 1, 2)) for i in range(0, 8, 2))
    frames = jnp.arange(64, dtype=d.dtype).reshape(8, 8)
    fn = _profile._panel_step
    fn.clear_cache()
    pieces = [_profile._panel_response((d, tiles), v) for v in jnp.split(frames, 2)]
    assert fn._cache_size() == 4  # One product and one triangular solve in each direction.
    assert pieces[0].dtype == d.dtype
    np.testing.assert_array_equal(jnp.concatenate(pieces, axis=1), _profile._response((d, lower), frames))
    for back in (False, True):
        for other in (None, pieces[0][:2]):
            program = fn.lower(pieces[0][:2], tiles[0][0], other, back).compile()
            assert len(program.as_text()) < 128_000


def test_tiled_derivatives(monkeypatch):
    """Compare two tiles and seven local directions to one window and all sixteen at once.

    Use a small stand-in with the same dependencies as a crossing to test the batching
    and parameter packing without compiling two copies of the full simulation.
    """
    from anri.fwd import render
    from anri.maths.rotation import skew
    from anri.maths.utils import inv3

    def signal(z, g, cov, cols):
        t = skew(g)
        shape = t @ cov @ t.swapaxes(1, 2)
        return z[:, None] * (cols + g.sum(1)[:, None] + shape.sum((1, 2))[:, None])

    def small(entry, h, branch, entries, hkls, f2, geom, row, tile, shape, org):
        g = jnp.einsum("bij,bj->bi", inv3(entries["ubi"][entry]), hkls[h])
        cols = org[2] + jnp.arange(tile[2])
        return None, None, signal(entries["density"][entry], g, entries["sig_rot"][entry], cols)

    monkeypatch.setattr(render, "render_peaks", small)
    with float64():
        eye = jnp.eye(3)
        data = jnp.stack([eye, eye]), jnp.zeros((2, 3)), eye, jnp.ones(3)
        start = jnp.array([[1, 0, 0, 0, 4, 5], [0, 2, 1, 0, 4, 1]])
        ids = jnp.stack([start, start.at[:, 5].add(3)], axis=1)
        x = _iterate._start(np.array([2., 4.]))
        x[:, 10:] = np.array([3., 2., 1., 0.25, 0.5, -0.5]) / 16

        def direct(delta):
            z = (jnp.asarray(x) + delta)[start[:, 0]]
            m = z[:, 1:10].reshape(-1, 3, 3)
            g = jnp.stack([m[0, :, 0], m[1, :, 2]])
            cov = z[:, jnp.array([[10, 15, 14], [15, 11, 13], [14, 13, 12]])]
            y = signal(z[:, 0], g, cov, start[:, 5:] + jnp.arange(6))
            return y, y

        expected, y = jax.jit(jax.jacfwd(direct, has_aux=True))(jnp.zeros(16))
        tiled = jax.jit(lambda a: _profile._source_tiles(a, {}, ids, data, {}, (10, 12), (1, 1, 3), True))
        actual, jac = tiled(x)
        # Coordinate-axis reflections and dyadic entries make both paths exact.
        np.testing.assert_array_equal(actual.reshape(y.shape), y)
        np.testing.assert_array_equal(jac.reshape(expected.shape), expected)
        # Reserving unused gather rows and freezing the spread leaves the central columns unchanged.
        fixed = _iterate._matrix(jnp.asarray(x))[1]
        big = (*(jnp.pad(y, ((0, 3),) + ((0, 0),) * (y.ndim-1)) for y in data[:2]), *data[2:], fixed)
        small_x = _profile._render_x({"data": big}, jnp.asarray(x[:, :10]))
        assert small_x.shape == (5, 10)
        compare = jax.jit(lambda a: _profile._source_tiles(a, {}, ids, big, {}, (10, 12), (1, 1, 3), True))
        values, columns = compare(small_x)
        np.testing.assert_array_equal(values, actual)
        np.testing.assert_array_equal(columns, jac[..., :10])


def test_mark_buckets(monkeypatch):
    """The same recorded pairs in one block or three give the same start. Reject missing directions."""
    from anri.refine import moments

    def readings(s, f, om, value, geom):
        return jnp.stack([om, s, f], axis=1), value

    monkeypatch.setattr(moments, "cell_readings", readings)
    idx = np.array([[0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 2, 0, 0, 0, 1]], np.int32)
    cells = np.arange(3, dtype=np.int32)
    values = (cells, cells, np.array([3., 1., 2.]), np.zeros(3, bool))

    def block(sub):
        a = _profile._block(idx[sub], cells[sub, None], values, cells, 4, 1)
        return dict(a, row=0, inputs=_profile._padded(*a["inputs"], 4))

    with float64():
        plan = {
            "entries": 1, "slots": 4, "rows": [{"omega_sorted": jnp.arange(2.)}], "tile": (1, 1, 1),
            "data": (jnp.eye(3)[None], jnp.zeros((1, 3)), jnp.eye(3)), "geom": {},
        }
        original = dict(plan, blocks=[block(slice(None))])
        split = dict(plan, blocks=[block(slice(i, i + 1)) for i in [2, 0, 1]])
        _profile._mark_block.clear_cache()
        first = _profile._mark_start(original, {"scan": {}})
        second = _profile._mark_start(split, {"scan": {}})
        for x, y in zip(first, second):
            np.testing.assert_array_equal(x, y)
        assert _profile._mark_block._cache_size() == 1
        assert len(_profile._mark_block.lower(
            jnp.zeros((1, 6, 3)), original["blocks"][0]["inputs"], jnp.ones(4),
            plan["rows"][0]["omega_sorted"], plan["data"], {}, plan["tile"],
        ).compile().as_text()) < 2_000_000
        with pytest.raises(ValueError, match="missing directions"):
            _profile._mark_start(dict(split, blocks=split["blocks"][1:]), {"scan": {}})
        with pytest.raises(ValueError, match="monitor"):
            _profile._mark_start(original, {"scan": {"flux": np.array([2.])}})


def test_curvature_buckets(monkeypatch):
    """Changing the number of real pairs must not recompile the second derivative."""
    def light(z, row, indices, data, geom, shape, tile):
        return jnp.broadcast_to((z[:, 0] * z[:, 1]**2)[:, None, None], (*indices.shape[:2], 1))

    monkeypatch.setattr(_profile, "_source_light", light)
    ids = np.zeros((3, 6), np.int32)
    ids[:, 3] = np.arange(3)
    cells = np.arange(3, dtype=np.int32)
    values = (cells, cells, np.full(3, 6.), np.zeros(3, bool))

    def block(s):
        part = _profile._block(ids[s], cells[s, None], values, cells, 4, 1)
        return dict(part, row=0, inputs=_profile._padded(*part["inputs"], 1))

    with float64():
        plan = {
            "data": (jnp.eye(3)[None], jnp.zeros((1, 3)), jnp.eye(3)), "slots": 4,
            "cut": 1, "tile": (1, 1, 1), "shape": (1, 1), "geom": {}, "rows": [{}],
        }
        x = _iterate._start(np.array([2.]))[:, :10]
        _profile._source_curvature.clear_cache()
        _profile._render.clear_cache()
        combined = dict(plan, blocks=[block(slice(None))])
        split = dict(plan, blocks=[block(slice(1)), block(slice(1, None))])
        together = _profile._evaluate(combined, x, observed=True)
        separate = _profile._evaluate(split, x, observed=True)
        for a, b in zip(together[1:], separate[1:]):
            np.testing.assert_array_equal(a, b)
        assert _profile._source_curvature._cache_size() == _profile._render._cache_size() == 1
        args = (jnp.zeros((1, 10, 10)), jnp.asarray(x), combined["blocks"][0]["inputs"], {},
                plan["data"], {}, plan["shape"], plan["tile"], jnp.zeros(4))
        assert len(_profile._source_curvature.lower(*args).compile().as_text()) < 2_000_000
        _profile._source_curvature.clear_cache()
        _profile._render.clear_cache()
