"""Linear closure and complete-count validation of the fixed-window map solve."""

from time import perf_counter

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anri import utils
from anri.io.imaged11 import stream_sparse
from anri.maths.utils import float64
from anri.refine import catalogue, solve
from anri.refine import map as refmap
from tests.unit.refine.bed import _map_inputs, small_map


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
        # With identity preconditioning and zero start every iterate is in the row space.
        diagonal = jnp.diag(normal) if singular == "full" else 1
        x, info = solve.pcg(lambda v: normal @ v, rhs, lambda v: v / diagonal, np.zeros(8), epsilon=1e-10)
    x = np.asarray(x)
    assert info["converged"] and float(info["estimate_squared"]) <= 1e-20
    if singular == "mixed":
        # Forming this Gram and rhs separately rounds the exact dependencies differently.
        # Only the identifiable projection can be compared after iterating on that rounded system.
        rows = np.linalg.svd(a, full_matrices=False)[2][:6]
        np.testing.assert_allclose(rows @ x, rows @ want, atol=1e-10, rtol=0)
    else:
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


def test_frozen_map_closure():
    with float64():
        bed = _map_inputs(0, 7, 400, (-180, 180), 0.25)
        # Two actual, adjacent bed positions and six independent 220 dyads. Give each population
        # a distinct proper deformation, and generate the readings at a frozen indexed anchor.
        idx = np.argsort(np.linalg.norm(bed["pos"], axis=1))[:2]
        refs = bed["reference_ubi"][idx]
        entries = {"pos": bed["pos"][idx], "ubi": refs, "density": np.ones(2)}
        hkls = 2 * np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]])
        system = catalogue.assemble(refs, entries, hkls, np.ones(6), bed["omega"], bed["dty"], bed["geom"],
                                    bed["det_shape"], (5, 5, 5), 1e-7, 8, 0.025, 7, etacut=0)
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
        rhs = solve._rhs(operator, anchor, weights, stats, jnp.arange(len(stats)), x0, 16)
        x, info = solve._solve_frozen(operator, anchor, weights, rhs, x0, inverse, 1e-10, 16, 10, 2000)
        # An extra 63 dark populations put the same physical problem on the streaming normal path.
        n_dark = 63
        x_stream, stream_info = solve._solve_frozen(
            operator, np.pad(anchor, ((0, n_dark), (0, 0))), weights, jnp.pad(rhs, ((0, n_dark), (0, 0))),
            jnp.pad(x0, ((0, n_dark), (0, 0))), jnp.pad(inverse, ((0, n_dark), (0, 0), (0, 0))),
            1e-10, 16, 10, 2000,
        )
    assert info["converged"] and stream_info["converged"] and np.all(np.asarray(nulls) == 0)
    np.testing.assert_allclose(x, truth, atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.asarray(x_stream)[:2], truth, atol=1e-10, rtol=0)
    assert not np.any(np.asarray(x_stream)[2:])


def _errors(rotation, strain, reference_rotation, reference_strain):
    # atan2 remains accurate at the grain-mean start, where some misorientations are exactly zero.
    delta = np.asarray(rotation) @ np.asarray(reference_rotation).swapaxes(-1, -2)
    skew = delta[:, (2, 0, 1), (1, 2, 0)] - delta[:, (1, 2, 0), (2, 0, 1)]
    angle = np.degrees(np.arctan2(np.linalg.norm(skew, axis=1), np.trace(delta, axis1=1, axis2=2) - 1))
    difference = (np.asarray(strain) - reference_strain) * 1e6
    return angle, difference[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]


def _summary(errors, selection):
    r, e = (a[selection] for a in errors)
    return np.sqrt(np.mean(r**2)), np.max(r), np.sqrt(np.mean(e**2)), np.max(abs(e))


def _diagnose(bed, fit, errors):
    worst = np.argmax(np.max(abs(errors[1]), axis=1))
    print("Largest strain error: voxel", worst, "position", bed["pos"][worst], "grain", bed["grain"][worst])
    eig = np.asarray(fit["normal_eigenvalues"])[worst]
    direction = np.asarray(fit["weakest_direction"])[worst]
    print("Local min/max eigenvalue ratio", eig[0] / eig[-1], "weakest V, D, E norms",
          [np.linalg.norm(v) for v in (direction[:1], direction[1:10], direction[10:])])
    source = catalogue.sources(bed["reference_ubi"], bed["hkls"])
    src = fit["src"]
    reflection = source["refl"][src]
    group = bed["grain"][source["pop"][src]] == bed["grain"][worst]
    energy = np.sum(np.asarray(fit["residual"]) ** 2, axis=1)
    counts = np.bincount(reflection[group], minlength=len(bed["hkls"]))
    total = np.bincount(reflection[group], weights=energy[group], minlength=len(counts))
    order = np.argsort(total / np.maximum(counts, 1))[-3:][::-1]
    print("Largest mean whitened squared residual by hkl in that grain",
          [(bed["hkls"][i].tolist(), round(total[i] / max(counts[i], 1), 3)) for i in order])


def test_complete_counts(tmp_path):
    started = perf_counter()
    bed = small_map(tmp_path / "bed.h5", n=7, omega_range=(-90, 90), cut=0, pixels_in_spot=1)
    print(f"Bed simulation {perf_counter() - started:.2f} s, {bed['photons']} photons", flush=True)
    grain = bed["grain"]
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    truth = bed["true_rotation"], bed["true_strain"]
    initial = _errors(np.broadcast_to(np.eye(3), truth[0].shape), np.zeros_like(truth[1]), *truth)
    groups = [(str(i), grain == i) for i in np.unique(grain)] + [("all", np.ones(len(grain), bool))]
    fits, errors = [], []
    for width in (0.025, 0.050):
        kernels = (solve.block._nodes, solve._render_lit, refmap._accumulate, solve._preconditioner,
                   solve._rhs, solve._solve_frozen, solve._update_mean)
        before = np.array([fn._cache_size() for fn in kernels])
        compile_counts = []

        def log(message, kernels=kernels, before=before, compile_counts=compile_counts):
            print(message, flush=True)
            if "delayed energy" in message:
                compile_counts.append(np.array([fn._cache_size() for fn in kernels]) - before)

        chunks = stream_sparse(bed["path"], bed["ybinedges"], "rot_center", "dty", 4096, dtype=np.float64)
        fit = solve.refine_map(None, None, start, bed, bed["geom"], chunks=chunks, rel_width=width, reach=6,
                               tolerance=1e-7, epsilon=0.1, etacut=0, log=log)
        print("New outer JIT shapes (nodes, render, block normals, inverse, rhs, solve, update)", compile_counts[-1])
        assert np.all(compile_counts[-1] <= 1)
        err = _errors(fit["polar_rotation"], fit["effective_strain"], *truth)
        fits.append(fit)
        errors.append(err)
        print(f"Width {width}, {fit['status']}; {np.count_nonzero(fit['flagged'])} flagged")
        print("grain | start rotation rms/max (deg), strain rms/max (µε) | fit rotation rms/max, strain rms/max")
        for label, selection in groups:
            print(label, *(f"{v:.6g}" for v in (*_summary(initial, selection), *_summary(err, selection))))
        print("Median rotation error, start/fit (deg)", np.median(initial[0]), np.median(err[0]), flush=True)
        _diagnose(bed, fit, err)
    delta = _errors(fits[1]["polar_rotation"], fits[1]["effective_strain"], fits[0]["polar_rotation"],
                    np.asarray(fits[0]["effective_strain"]))
    print("Width difference: grain, rotation rms/max (deg), strain rms/max (µε)")
    for label, selection in groups:
        print(label, *(f"{v:.6g}" for v in _summary(delta, selection)))
    for fit, err in zip(fits, errors):
        assert fit["converged"], fit["status"]
        assert np.median(err[0]) <= np.median(initial[0]) / 3
        assert np.mean(err[1] ** 2) < np.mean(initial[1] ** 2)
