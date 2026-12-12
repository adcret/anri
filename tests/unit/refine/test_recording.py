"""Paired sparse-file validation of the cut and group deficit on a strained FCC disk."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from anri import utils
from anri.fwd.render import make_row, render_phases, to_device
from anri.geom.detector import det_to_lab
from anri.io.imaged11 import segment, stream_sparse
from anri.maths.utils import float64
from anri.refine import catalogue, moments, reading, recording
from tests.unit.refine.bed import small_map

REACH = 4.0
BLOCK = 256
SECTOR = {"n": 7, "omega_range": (-104.0, -101.0), "ostep": 0.25, "window": (9, 5, 5)}


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    from jax._src import xla_bridge

    if not xla_bridge.backends_are_initialized():
        utils.setup(2)
    path = tmp_path_factory.mktemp("recording")
    bed = small_map(path / "complete.h5", **SECTOR)
    cut = small_map(path / "cut.h5", **SECTOR, cut=1, pixels_in_spot=3)
    args = {k: bed[k] for k in ("hkls", "f2", "omega", "dty", "geom", "det_shape", "window")}
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    system = catalogue.assemble(
        bed["reference_ubi"], start, **args, min_mass=0.01, batch=32, rel_width=0.006, reach=REACH
    )
    # Release the simulator and catalogue executables before compiling the recording kernels.
    jax.clear_caches()
    return (
        {**bed, "cut_path": cut["path"]},
        start,
        dict(**args, system=system, reach=REACH, batch=32, block_size=BLOCK, min_value=1e-3),
    )


def test_complete_counts_have_zero_deficit(scan):
    bed, _, args = scan
    loss, share = recording.deficit_statistics(bed["entries"], **args, cut=0, pixels_in_spot=1)
    assert loss.shape == (len(args["system"]["wrow"]), 5) and share.shape == loss.shape[:1]
    np.testing.assert_array_equal(loss, 0)
    np.testing.assert_array_equal(share, 0)


@jax.jit
def _photon_weights(coords, geom, centre, covariance, branch):
    """Five readings of one photon, reused for all noise draws on this small bed."""
    slow, fast, omega = coords
    g, inv_lp = moments.cell_readings(slow, fast, omega, jnp.ones_like(slow), geom)
    det = (geom["det_trans"], geom["beam_cen_shift"], geom["x_distance_shift"])
    ray = jax.vmap(det_to_lab, (0, 0, None, None, None))(slow, fast, *det)
    terms = jax.vmap(reading._terms, (0, 0, None, None, None, None))
    whitener = jnp.linalg.inv(jnp.linalg.cholesky(covariance))
    values = terms(g, inv_lp, jnp.asarray(1.0), centre, whitener, jnp.asarray(REACH**2))
    return jnp.where((reading.branch_of(ray, geom) == branch)[:, None], values[:, :5], 0.0)


def _paired_noise(bed, system):
    """Independent Poisson realisations of the *lost* counts, including all within-group correlations."""
    rng = np.random.default_rng(591)
    size = 128
    samples = np.zeros((size, len(system["wrow"]), 5))
    expected = np.zeros(samples.shape[1:])
    shape = bed["det_shape"]
    with float64():
        phase = to_device(bed["entries"], bed["hkls"], bed["f2"])
        for r, (omega, dty) in enumerate(zip(bed["omega"], bed["dty"])):
            ids = np.flatnonzero(system["wrow"] == r)
            if not len(ids):
                continue
            # Match the two independent exposures rendered by small_map, including their common edge.
            for idx in np.array_split(np.arange(len(omega)), 2):
                fr, px, lam, _ = render_phases(
                    [phase],
                    bed["geom"],
                    make_row(omega[idx], dty[idx]),
                    shape,
                    window=bed["window"],
                    batch=32,
                    min_value=1e-3,
                )
                if not len(lam):
                    continue
                draws = rng.poisson(lam, (size, len(lam)))
                frames = fr + len(idx) * np.arange(size)[:, None]
                keep = segment(frames.ravel(), np.tile(px, size), draws.ravel(), shape, 1, 3)
                draws[keep.reshape(draws.shape)] = 0
                # The last stream is the complete expected light, read in the identical windows.
                values = np.vstack((draws, lam))
                coords = np.vstack((*np.divmod(px, shape[1]), omega[idx[fr]]))
                for a in range(0, len(lam), BLOCK):
                    b = min(a + BLOCK, len(lam))
                    pad = ((0, 0), (0, BLOCK - (b - a)))
                    block = np.pad(coords[:, a:b], pad, mode="edge")
                    for i in ids:
                        w = _photon_weights(
                            block,
                            bed["geom"],
                            system["centre"][i],
                            system["wcov"][i],
                            system["wbranch"][i],
                        )
                        result = values[:, a:b] @ np.asarray(w)[: b - a]
                        samples[:, i] += result[:-1]
                        expected[i] += result[-1]
    return samples, expected


@pytest.fixture(scope="module")
def corrections(scan):
    bed, _, args = scan
    loss, fraction = recording.deficit_statistics(bed["entries"], **args, cut=1, pixels_in_spot=3)
    draws, full = _paired_noise(bed, args["system"])
    return loss, fraction, draws, full


def test_cut_file_plus_truth_deficit(scan, corrections, record_property):
    bed, _, args = scan
    system = args["system"]

    def stats(path):
        chunks = stream_sparse(path, bed["ybinedges"], "rot_center", "dty", BLOCK, dtype=np.float64)
        return reading.map_statistics(chunks, bed["geom"], system, len(bed["dty"]), REACH, BLOCK)[0]

    loss, fraction, draws, full = corrections
    residual = stats(bed["cut_path"]) + loss - stats(bed["path"])
    # Separate the draws that set the scale from those that calibrate the joint acceptance
    # interval. Each replicate keeps shared-photon and overlapping-window correlations.
    calibration, comparison = np.array_split(draws, 2)
    sd = calibration.std(axis=0, ddof=1)
    assert np.all(sd > 0)
    z = residual / sd
    mean, rms = z.mean(0), np.sqrt(np.mean(z**2, axis=0))
    simulated = (loss - comparison) / sd
    sim_mean, sim_rms = simulated.mean(1), np.sqrt(np.mean(simulated**2, axis=1))
    # Compare each feature to the envelope from independent paired realisations.
    assert np.all(np.abs(mean) <= np.abs(sim_mean).max(axis=0))
    assert np.all(rms <= sim_rms.max(axis=0))
    # Also test the deterministic prediction against the mean over *all* independent draws.
    mean_error = (draws.mean(0) - loss) / sd
    assert np.max(np.sqrt(np.mean(mean_error**2, axis=0))) < 3 / np.sqrt(len(draws))
    # Check the fraction against the noise of the independently segmented draws. Its
    # denominator is the complete (noiseless) light from the simulator's two sweeps.
    assert np.all((fraction >= 0) & (fraction <= 1))
    error = (fraction * full[:, 0] - draws[:, :, 0].mean(0)) / sd[:, 0]
    assert np.max(abs(error)) < 5 / np.sqrt(len(draws))
    _, first = np.unique(system["win"], return_index=True)
    refl = system["refl"][system["src"][first]]
    rings = np.sum(bed["hkls"][refl] ** 2, axis=1)
    assert set(rings) == {3, 4, 8, 11, 12}
    by_ring = {int(h): float(loss[rings == h, 0].sum() / full[rings == h, 0].sum()) for h in np.unique(rings)}
    for key, value in (
        ("windows", len(z)),
        ("paired_mean_z", mean.tolist()),
        ("paired_rms_z", rms.tolist()),
        ("model_count_loss_by_hkl_squared", by_ring),
    ):
        record_property(key, str(value))


def test_grain_mean_start_deficit(scan, corrections, record_property):
    _, start, args = scan
    truth, _, draws, _ = corrections
    loss, _ = recording.deficit_statistics(start, **args, cut=1, pixels_in_spot=3)
    difference = loss - truth
    rms = np.sqrt(np.mean(difference**2, axis=0))
    rms_z = np.sqrt(np.mean((difference / draws.std(axis=0, ddof=1)) ** 2, axis=0))
    assert np.all(rms > 0)
    record_property("start_minus_truth_rms", str(rms.tolist()))
    record_property("start_minus_truth_rms_in_paired_sd", str(rms_z.tolist()))


def test_split_light_shared_window_and_monitor(scan, corrections):
    bed, _, args = scan
    loss, fraction, _, _ = corrections
    s = args["system"]
    i = loss[:, 0].argmax()
    r = s["wrow"][i]
    centres = np.stack((s["centre"][i], 5 * s["centre"][i]))
    windows = {
        "wrow": np.zeros(2, np.int32),
        "wbranch": np.full(2, s["wbranch"][i]),
        "wcov": np.repeat(s["wcov"][i : i + 1], 2, axis=0),
        "centre": centres,
    }
    omega = bed["omega"][r : r + 1]
    # Split each source's strength between two coincident phases. The cut sees their sum.
    # Read a shared window and an empty one with a different block boundary and monitor.
    split: dict = {
        **args,
        "system": windows,
        "omega": omega,
        "dty": bed["dty"][r : r + 1],
        "block_size": 31,
        "hkls": [bed["hkls"]] * 2,
        "f2": [bed["f2"] / 2] * 2,
        "monitor_scale": np.full(omega.shape, 2.0),
    }
    actual, shares = recording.deficit_statistics([bed["entries"]] * 2, **split, cut=1, pixels_in_spot=3)
    np.testing.assert_array_equal(actual[1], 0.0)
    assert shares[1] == 0
    # The different in-block sums have at most BLOCK additions. The absolute magnitude of
    # every feature is bounded by the count on this bed (reach times relative width = 0.024).
    np.testing.assert_allclose(actual[0], 2 * loss[i], rtol=0, atol=2 * BLOCK * np.spacing(actual[0, 0]))
    np.testing.assert_allclose(shares[0], fraction[i], rtol=2 * BLOCK * np.finfo(float).eps, atol=0)


def test_frame_chunks_match_whole_rows(scan, corrections):
    # The cut and group rule act within a frame (rec-reach): rendering a row in chunks of frames changes no sum.
    bed, _, args = scan
    loss, _, _, _ = corrections
    chunked, share = recording.deficit_statistics(bed["entries"], **args, cut=1, pixels_in_spot=3, frames_per_render=3)
    whole, whole_share = recording.deficit_statistics(bed["entries"], **args, cut=1, pixels_in_spot=3,
                                                      frames_per_render=None)
    scale = np.abs(whole).max()
    np.testing.assert_allclose(chunked, whole, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(share, whole_share, rtol=0, atol=1e-12)
    np.testing.assert_allclose(loss, whole, rtol=0, atol=1e-12 * scale)


def test_raw_batches_compile_once(scan, record_property):
    bed, _, args = scan
    with float64():
        ent, h, f = to_device(bed["entries"], args["hkls"], args["f2"])
        motors = recording.render._row_arrays(args["omega"][:1], args["dty"][:1])
        other = (np.zeros(2, np.int32), ent, h, f, args["geom"], motors, args["window"], args["det_shape"])
        before = recording._raw._cache_size()
        ids = np.arange(32, dtype=np.int32).reshape(2, 16)
        for live in (29, 32):
            jax.block_until_ready(recording._raw(np.where(ids < live, ids, -1), *other))
        assert recording._raw._cache_size() - before <= 1
        hlo = recording._raw.lower(ids, *other).compile().as_text()
    record_property("recording_hlo_bytes", len(hlo))
    assert len(hlo) < 6_000_000


def test_cut_bound_compile_once(record_property):
    with float64():
        frame = {"R_L": np.eye(3), "R_A": np.eye(3)}
        args = (np.ones((2, 4)), np.arange(6.), np.ones(6), frame, np.array([1., 0., 0.]),
                0.25, 1., 6., 1 / np.e, 5., np.ones(2), 128)
        before = recording._box_cut._cache_size()
        for value in (0.1, 0.2):
            centre = np.full((2, 4, 3), value)
            recording._box_cut(centre, *args).block_until_ready()
        assert recording._box_cut._cache_size() - before <= 1
        hlo = recording._box_cut.lower(centre, *args).compile().as_text()
    record_property("cut_bound_hlo_bytes", len(hlo))
    assert len(hlo) < 1_000_000
