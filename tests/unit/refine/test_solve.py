"""Linear closure and paired sparse-count validation of the fixed-window map solve."""

import json
from shutil import copyfile
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anri import utils
from anri.io.imaged11 import stream_sparse
from anri.maths.utils import float64
from anri.refine import catalogue, solve
from anri.refine import map as refmap
from tests.unit.refine.bed import _finish_row, _map_inputs, small_map

BLOCK = 512  # Bound the live pairs and recording neighbourhoods in this small CPU validation.


@pytest.fixture(scope="module", autouse=True)
def configure_cpu():
    # conftest has configured JAX; change the device count while a standalone test run is still cold.
    from jax._src import xla_bridge

    if not xla_bridge.backends_are_initialized():
        utils.setup(2)


@pytest.mark.parametrize("singular", ["full", "duplicate", "mixed"])
def test_pcg(singular):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(27, 8))
    if singular == "mixed":
        a[:, -2:] = a[:, :2] @ [[1, 2], [2, -1]]
    if singular == "duplicate":
        a[:, -2:] = a[:, :2]
    a *= np.linspace(0.3, 2, len(a))[:, None]
    b = rng.normal(size=len(a))
    want = np.linalg.lstsq(a, b, rcond=None)[0]
    with float64():
        normal, rhs = jnp.asarray(a.T @ a), jnp.asarray(a.T @ b)
        # In the mixed case the two exact nulls are rounded differently
        # by the Gram and RHS. Leakage into those directions can even give
        # negative curvature. Project onto the known six-dimensional row
        # space in this fixture and check the whole minimum-norm solution.
        if singular == "mixed":
            rows = np.linalg.svd(a, full_matrices=False)[2][:6]
            pre = jnp.asarray(rows.T @ rows)
        elif singular == "full":
            pre = jnp.diag(1 / jnp.diag(normal))
        else:
            pre = jnp.eye(8)
        x, info = solve.pcg(lambda v: normal @ v, rhs, lambda v: pre @ v, np.zeros(8), epsilon=1e-10)
    assert info["converged"] and float(info["estimate_squared"]) <= 1e-20
    np.testing.assert_allclose(x, want, atol=1e-10, rtol=0)


def test_pcg_stop():
    with float64():
        a = jnp.diag(jnp.array([1.0, 3.0, 9.0, 27.0]))
        b = jnp.ones(4)
        args = (lambda v: a @ v, b, lambda r: r, jnp.zeros(4))
        x, info = solve.pcg(*args, epsilon=100, delay=2)
        assert info["converged"] and info["iterations"] == 2
        # The two observed decrements are precisely the objective's fall over those steps.
        np.testing.assert_allclose(info["estimate_squared"], x @ (2 * b - a @ x))
        _, info = solve.pcg(*args, epsilon=100, delay=2, max_iter=2)
        assert not info["converged"]
        _, info = solve.pcg(lambda v: v, b, lambda r: r, b)
        assert info["converged"] and info["iterations"] == 0


def test_whiteners():
    var = np.zeros((3, 5, 5))
    var[0] = np.eye(5)
    var[1] = np.diag([8, 1, 3, 4, 5])
    var[1, 1, 4] = var[1, 4, 1] = 0.75
    stats = np.zeros((3, 5))
    stats[:, 0] = [1, 4, 0]
    c = np.eye(3)
    cov = np.tile(np.eye(3) * 0.01, (3, 1, 1))
    w = np.asarray(solve.whiteners(var, stats, c, cov))
    floor = np.diag((1.5 * np.array([1, 0.1, 0.1, 0.1, 0.02])) ** 2)
    assert w.dtype == np.float64
    np.testing.assert_allclose(w.swapaxes(1, 2) @ w, np.linalg.inv(var + floor), atol=1e-12)
    empty = np.asarray(solve.whiteners(var * 0, stats * 0, c, cov))
    assert np.isfinite(empty).all()


def test_outer_step_volume_units():
    # Changing a population's integrated-moment units also rescales its uncertainty.
    # Neither the renderer's mean step nor its standardised step should change.
    with float64():
        x = jnp.zeros((2, 16)).at[:, 0].set(1).at[0, 1].set(0.01).at[1, 5].set(-0.02)
        factor = jnp.array([3.0, 0.25])
        cov = jnp.broadcast_to(jnp.eye(16), (2, 16, 16)).at[1, 0, 5].set(0.4).at[1, 5, 0].set(0.4)
        old = jnp.broadcast_to(jnp.eye(3), (2, 3, 3))
        mean, invalid, absolute, sd = solve._update_mean(x, old, cov)
        rescaled = solve._update_mean(x * factor[:, None], old, cov * factor[:, None, None]**2)
    np.testing.assert_array_equal(mean, rescaled[0])
    np.testing.assert_array_equal(invalid, rescaled[1])
    np.testing.assert_allclose((absolute, sd), rescaled[2:], rtol=8 * np.finfo(float).eps, atol=0)


def test_zero_template_can_regain_volume():
    # Each window sees both a current contributor and one boundary template.
    # The same template must stay at zero for excess light and re-enter for a deficit.
    with float64():
        k = jnp.array([0, 1, 0, 2])
        unit = jnp.zeros((4, 5)).at[:, 0].set(1.)
        cache = {"column": unit, "jac": jnp.zeros((4, 5, 3)), "weight": jnp.zeros(4),
                 "source": jnp.arange(4), "pop": k, "g": jnp.ones((4, 3)), "dyad": jnp.ones((4, 6)),
                 "window": jnp.array([0, 0, 1, 1]), "inv_l": jnp.ones(2), "inv_l2": jnp.ones(2)}
        x = jnp.zeros((3, 16)).at[0, 0].set(1.)
        stats = jnp.zeros((2, 5)).at[:, 0].set(jnp.array([0.75, 1.5]))
        metric = jnp.broadcast_to(jnp.eye(5), (2, 5, 5))
        inverse = jnp.broadcast_to(jnp.eye(16), (3, 16, 16))
        damping = (jnp.zeros((3, 9)), jnp.zeros((3, 9)), jnp.zeros((3, 7)))
        proposal, info = solve._solve_cached(cache, metric, stats, x, inverse, None, 1e-8, 3, 32, damping)
        fitted = refmap._cached_forward(proposal, cache)
    assert info["converged"]
    assert proposal[1, 0] == 0 and proposal[2, 0] > 0
    np.testing.assert_allclose(fitted, stats)


def test_frozen_map_closure(record_property):
    with float64():
        bed = _map_inputs(0, 7, 400, (-180, 180), 0.25)
        # Two actual, adjacent bed positions and six independent 220 dyads. Give each population
        # a distinct proper deformation, and generate the readings at a frozen indexed anchor.
        idx = np.argsort(np.linalg.norm(bed["pos"], axis=1))[:2]
        refs = bed["reference_ubi"][idx]
        entries = {"pos": bed["pos"][idx], "ubi": refs, "density": np.ones(2)}
        hkls = 2 * np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]])
        system = catalogue.assemble(refs, entries, hkls, np.ones(6), bed["omega"], bed["dty"], bed["geom"],
                                    bed["det_shape"], (5, 5, 5), 1e-7, 8, 0.025, etacut=0)
        anchor = np.zeros((2, 15))
        rot = Rotation.from_rotvec([[0.002, 0, 0], [0, -0.003, 0]]).as_matrix()
        stretch = np.eye(3) + np.array([0.0004, -0.0003])[:, None, None] * np.diag([1, -0.5, 2])
        mean = rot @ np.linalg.inv(stretch)
        metric = mean.swapaxes(1, 2) @ mean - np.eye(3)
        packed = metric[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]
        truth = np.array([0.7, 1.4])[:, None] * np.column_stack((np.ones(2), (mean - np.eye(3)).reshape(2, 9), packed))
        stats = refmap.forward(truth, anchor, system, chunk=16)
        weights = jnp.broadcast_to(jnp.eye(5), (len(stats), 5, 5))
        normal = refmap.normal_blocks(anchor, system, 2, weights, chunk=16)
        inverse, nulls, *_ = solve._preconditioner(normal)
        operator = refmap._arrays(system)
        x0 = jnp.zeros_like(truth)
        rhs = solve._rhs(operator, anchor, weights, stats, x0, 16)
        args = operator, anchor, weights, rhs, x0, inverse, 1e-10, 16, 10, 2000
        before = solve._solve_frozen._cache_size()
        x, info = solve._solve_frozen(*args)
        solve._solve_frozen(*args)[0].block_until_ready()
        assert solve._solve_frozen._cache_size() - before <= 1
        hlo = solve._solve_frozen.lower(*args).compile().as_text()
        record_property("pcg_hlo_bytes", len(hlo))
        assert len(hlo) < 4_000_000
        # A dark population exercises a singular principal block and the padded group solve.
        n = len(x0) + 1
        indices = refmap._pair_indices(system["nbr"], 1 << 20, 16)
        count_var = weights[:, 0, 0]
        volume_stream, stream_ok = solve._starting_volume(operator, anchor, None, stats, count_var, 1e-10, 16, 10, 2000)
        volume_cache, cache_ok = solve._starting_volume(operator, anchor, indices, stats, count_var, 1e-10, 16, 10, 2000)
        assert stream_ok and cache_ok
        np.testing.assert_allclose(volume_stream, volume_cache, rtol=32 * np.finfo(float).eps)
        cache = refmap._pair_cache(operator, anchor, *indices)
        # A shared catalogue window groups the two measured populations for preconditioning.
        merged = {**system, "win": np.zeros_like(system["win"])}
        members, (ids, row, col), slots, tiles = solve._domain_plan(merged, indices, n, 1 << 20)
        factors = (row, col, solve._inverse_blocks(*solve._domain_factor(cache, weights, members, slots, tiles), ids))
        x_cached, cached_info = solve._solve_cached(
            cache, weights, stats, jnp.pad(x0, ((0, 1), (0, 0))), jnp.pad(inverse, ((0, 1), (0, 0), (0, 0))),
            factors, 1e-10, 10, 2000)
    assert info["converged"] and cached_info["converged"] and np.all(np.asarray(nulls) == 0)
    np.testing.assert_allclose(x, truth, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(x_cached)[:2], truth, atol=1e-10, rtol=0)
    assert not np.any(np.asarray(x_cached)[2:])


def _errors(rotation, strain, reference_rotation, reference_strain):
    # atan2 remains accurate at the grain-mean start, where some misorientations are exactly zero.
    delta = np.asarray(rotation) @ np.asarray(reference_rotation).swapaxes(-1, -2)
    skew = delta[:, (2, 0, 1), (1, 2, 0)] - delta[:, (1, 2, 0), (2, 0, 1)]
    angle = np.degrees(np.arctan2(np.linalg.norm(skew, axis=1), np.trace(delta, axis1=1, axis2=2) - 1))
    difference = (np.asarray(strain) - np.asarray(reference_strain)) * 1e6
    return angle, difference[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]


@pytest.fixture(scope="module")
def complete_bed(tmp_path_factory):
    path = tmp_path_factory.mktemp("solve") / "bed.h5"
    # Release the two-population closure's executables before simulating the disk.
    jax.clear_caches()
    # Keep one diameter of the n=7 microstructure and its original grain references.
    # Regenerating a smaller disk can put every population at its grain's mean.
    def diameter(*args, **kwargs):
        bed = _map_inputs(*args, **kwargs)
        keep = bed["pos"][:, 1] == 0
        for key in ("pos", "reference_ubi", "true_rotation", "true_strain", "grain", "cell"):
            bed[key] = bed[key][keep]
        bed["entries"] = {key: v[keep] for key, v in bed["entries"].items()}
        return bed

    with patch("tests.unit.refine.bed._map_inputs", diameter):
        bed = small_map(path, n=7, omega_range=(-90, 90), cut=0, pixels_in_spot=1)
    # The simulation's executables are no longer needed during the three fit validations.
    jax.clear_caches()
    return bed


def _fit_complete(bed, width, tolerance):
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    kernels = (solve.block._nodes, solve._render_lit, refmap._pair_cache, refmap._cached_blocks,
               solve._preconditioner, solve._domain_factor, solve._inverse_blocks, solve._solve_cached,
               solve._update_mean, solve._starting_volume, solve._intensive_step)
    before = np.array([fn._cache_size() for fn in kernels])
    chunks = stream_sparse(bed["path"], bed["ybinedges"], "rot_center", "dty", 4096, dtype=np.float64)
    fit = solve.refine_map(None, None, start, bed, bed["geom"], chunks=chunks, rel_width=width, reach=6,
                           tolerance=tolerance, epsilon=0.1, etacut=0, block_size=BLOCK)
    # After a rejection, backtracking computes only the objective. The renderer
    # has one fixed-shape program for values and one for values plus tangents.
    for fn, prior in zip(kernels, before):
        bound = 2 if fn is solve._render_lit and fit["rejected"] else 1
        assert fn._cache_size() - prior <= bound, fn.__name__
    return fit


@pytest.fixture(scope="module")
def complete_fit(complete_bed):
    return _fit_complete(complete_bed, 0.025, None)


def test_linear_from_truth(tmp_path, record_property):
    # Three rings span the metric. At fluence 8000 the strong 111 crossings
    # give order 5e4 photons. The one-count floor still matters in the tails.
    bed = small_map(tmp_path / "bright.h5", n=5, rings=3, fluence=8000, omega_range=(-90, 90))
    chunks = stream_sparse(bed["path"], bed["ybinedges"], "rot_center", "dty", 4096, dtype=np.float64)
    before = solve._beam_weights._cache_size()
    beam = patch.object(solve, "_beam_weights", wraps=solve._beam_weights)
    with beam as calls, patch.object(solve, "_render_lit", side_effect=AssertionError("re-rendered the catalogue")):
        fit = solve.refine_map(
            None, None, bed["entries"], bed, bed["geom"], chunks=chunks, response="linear",
            rel_width=0.0125, batch=32, chunk=128, block_size=BLOCK, max_iter=30000, return_linearisation=True,
        )
    assert calls.call_count == len(fit["pcg"]) + 1 and calls.call_count >= 3
    assert solve._beam_weights._cache_size() - before <= 1
    with float64():
        hlo = solve._beam_weights.lower(*calls.call_args.args).compile().as_text()
    record_property("beam_hlo_bytes", len(hlo))
    assert len(hlo) < 2_000_000
    n = len(bed["pos"])
    op = fit["linearisation"]["operator"]
    assert fit["response"] == "linear" and fit["converged"], fit["status"]
    assert not np.any(fit["flagged"])
    assert fit["x"].shape == (n, 16) and fit["local_mean_sd"].shape == (n, 3, 3)
    assert op["mass_gradient"].shape == (len(fit["src"]), 3)
    assert fit["residual"].shape == (len(fit["wrow"]), 5)
    assert fit["changes_sd"][-1] <= 0.1 and np.all(fit["damping"] == 0)
    assert all(step["converged"] and step["estimate_squared"] <= 0.1**2 for step in fit["pcg"])
    chi = fit["chi2"][-1] / fit["residual"].size
    record_property("linear_chi2_per_value", chi)
    print("linear chi2/value", chi, "steps in sd", fit["changes_sd"], "PCG", [p["iterations"] for p in fit["pcg"]])
    assert 0.5 < chi < 5


@pytest.mark.parametrize("width,tolerance", [(0.025, None), (0.050, None), (0.025, 1e-7)])
def test_complete_counts(complete_bed, complete_fit, width, tolerance):
    truth = complete_bed["true_rotation"], complete_bed["true_strain"]
    initial = _errors(np.broadcast_to(np.eye(3), truth[0].shape), np.zeros_like(truth[1]), *truth)
    fit = complete_fit if (width, tolerance) == (0.025, None) else _fit_complete(complete_bed, width, tolerance)
    print(f"width {width}, cap {tolerance}, outer steps {len(fit['changes'])}, final change "
          f"{fit['changes'][-1]:.5g} ({fit['changes_sd'][-1]:.5g} sd)")
    assert fit["converged"], fit["status"]
    assert fit["changes_sd"][-1] <= 0.1
    assert np.all(np.diff(fit["chi2"]) <= 0)
    np.testing.assert_allclose(fit["chi2"][-1], np.sum(np.asarray(fit["residual"])**2))
    if tolerance is not None:
        assert fit["changes"][-1] <= tolerance
    err = _errors(fit["polar_rotation"], fit["effective_strain"], *truth)
    assert np.median(err[0]) <= np.median(initial[0]) / 3
    assert np.mean(err[1] ** 2) < np.mean(initial[1] ** 2)


def test_paired_recording_fit(complete_bed, complete_fit, tmp_path, monkeypatch, record_property):
    """Same Poisson exposures through complete and grouped sparse files on the small disk."""
    full = complete_bed
    # Apply the bed's segmentation to the very same integer photons, one scan row at a time.
    path = copyfile(full["path"], tmp_path / "cut.h5")
    photons = 0
    with h5py.File(path, "r+") as scans:
        for r, (omega, dty) in enumerate(zip(full["omega"], full["dty"])):
            _, n = _finish_row(scans, r, 1, omega, dty, full["det_shape"], 1, 3)
            photons += n
    cut = {**full, "path": str(path), "photons": photons}
    start = {**full["entries"], "ubi": full["reference_ubi"]}
    truth = full["true_rotation"], full["true_strain"]
    table = {}
    fits = {}
    cost = {}
    models = []
    deficit = solve.recording.deficit_statistics

    def observe(entries, *args, **kwargs):
        models.append((np.asarray(entries["ubi"]), np.asarray(entries["density"])))
        return deficit(entries, *args, **kwargs)

    monkeypatch.setattr(solve.recording, "deficit_statistics", observe)
    for label, bed, threshold, pixels in (
        ("complete", full, 0, 1),
        ("cut_raw", cut, 0, 1),
        ("cut_corrected", cut, 1, 3),
    ):
        if label == "complete":
            fit = complete_fit
        else:
            chunks = stream_sparse(bed["path"], bed["ybinedges"], "rot_center", "dty", 4096, dtype=np.float64)
            fit = solve.refine_map(
                None, None, start, {**bed, "cut": threshold, "pixels_in_spot": pixels, "min_value": 1e-3},
                bed["geom"], chunks=chunks, rel_width=0.025, etacut=0, block_size=BLOCK,
            )
        assert fit["converged"] and not np.any(fit["flagged"]), (label, fit["status"])
        assert fit["deficit"].shape == fit["residual"].shape == (len(fit["wrow"]), 5)
        if threshold:
            assert len(models) == len(fit["timings"]["deficit"]) == 1 + np.isfinite(fit["trials"][:, 2]).sum()
            np.testing.assert_array_equal(models[0][1], np.ones(len(start["ubi"])))
            assert np.any(models[1][0] != models[0][0]) and np.any(models[1][1] != models[0][1])
            assert np.any(fit["deficit_fraction"] > 0)
        else:
            assert not models and not fit["timings"]["deficit"]
            np.testing.assert_array_equal(fit["deficit"], 0.0)
        fits[label] = fit["polar_rotation"], fit["effective_strain"]
        cost[label] = {**fit["timings"], "pcg": [item["iterations"] for item in fit["pcg"]], "photons": bed["photons"]}
        angle, strain = _errors(*fits[label], *truth)
        da, de = _errors(*fits[label], *fits["complete"])
        table[label] = {}
        for grain in [*np.unique(bed["grain"]), "all"]:
            ix = slice(None) if grain == "all" else bed["grain"] == grain
            table[label][str(grain)] = [float(np.sqrt(np.mean(a[ix] ** 2))) for a in (angle, strain, da, de)]
    print("Paired recording RMS [truth deg, truth microstrain, complete deg, complete microstrain]")
    print(json.dumps(table))
    print("Paired recording cost")
    print(json.dumps(cost))
    record_property("paired_recording_rms", json.dumps(table))
    assert table["cut_corrected"]["all"][2] < table["cut_raw"]["all"][2]
    assert table["cut_corrected"]["all"][3] < table["cut_raw"]["all"][3]


def test_whitening_slabs(monkeypatch, record_property):
    # A loss of rank in only the last slab must trigger projection for every slab.
    rng = np.random.default_rng(42)
    cov = rng.normal(size=(11, 5, 5))
    var = cov @ cov.swapaxes(1, 2)
    var[-1] = 1e20
    stats = np.ones((11, 5))
    centre = rng.normal(size=(11, 3))
    width = np.tile(np.eye(3) * .01, (11, 1, 1))
    with float64():
        args = tuple(map(jnp.asarray, (var, stats, centre, width)))
        expected = solve._whiten(*args)
        noise = solve._noise_whitener(expected[0], args[0])
        assert expected[1][-1] > 0
        monkeypatch.setattr(solve, "_SLAB", 4)
        solve._whiten.clear_cache()
        solve._noise_batch.clear_cache()
        try:
            actual = solve._whiten(*args)
            solve._whiten(*args)[0].block_until_ready()
            assert solve._whiten._cache_size() == 1
            hlo = solve._whiten.lower(*args).compile().as_text()
            record_property("whitening_hlo_bytes", len(hlo))
            assert len(hlo) < 1_500_000
            for x, y in zip(expected, actual):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(noise, solve._noise_whitener(actual[0], args[0]))
        finally:
            solve._whiten.clear_cache()
            solve._noise_batch.clear_cache()


def test_count_cache(record_property):
    """Count initialisation agrees across the streamed and padded scalar pair paths."""
    with float64():
        system = {
            "g0": np.eye(3)[:2],
            "centre": np.eye(3),
            "wcov": np.tile(np.eye(3), (3, 1, 1)),
            "mass": np.array([3., 1.]),
            "mean": np.eye(3)[:2],
            "cov": np.tile(np.eye(3), (2, 1, 1)),
            "pop": np.arange(2),
            "src": np.arange(2),
            "nbr": np.array([0, 0, 1, 0, 1], np.int32),
            "ptr": np.array([0, 1, 3, 5]),
        }
        op = refmap._arrays(system)
        start = jnp.zeros((2, 15))
        data = np.arange(1., 16.).reshape(3, 5)
        args = (data, np.ones(3), 0.01, 2, 3, 20)
        streamed, ok = solve._starting_volume(op, start, None, *args)
        assert ok
        indices = refmap._pair_indices(system["nbr"], 512, 4, 1, system["ptr"])
        assert indices is not None
        before = solve._starting_volume._cache_size()
        for scale in (1., 2.):
            cached, ok = solve._starting_volume(op, start, indices, data * scale, *args[1:])
            assert ok
            np.testing.assert_allclose(cached, streamed * scale)
        assert solve._starting_volume._cache_size() - before <= 1
        hlo = solve._starting_volume.lower(op, start, indices, *args).compile().as_text()
    record_property("count_cache_hlo_bytes", len(hlo))
    assert len(hlo) < 2_000_000
