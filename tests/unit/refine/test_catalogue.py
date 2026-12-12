"""A 3 x 3 cubic map compared with an exhaustive render, including rows sampling only a tail."""

from unittest import TestCase
from unittest.mock import patch

import jax
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anri.fwd.render import make_row, render_peaks
from anri.io.imaged11 import geom_from_pars
from anri.maths.utils import float64
from anri.refine import catalogue, moments, rays, solve
from tests.gonio import nscope_pars


def _scan():
    shape, window = (320, 192), (5, 5, 5)
    pars = {
        "y_center": 96.0,
        "z_center": 160.0,
        "y_size": 50.0,
        "z_size": 50.0,
        "distance": 20000.0,
        "tilt_x": 0.0,
        "tilt_y": 0.0,
        "tilt_z": 0.0,
        "o11": -1.0,
        "o12": 0.0,
        "o21": 0.0,
        "o22": -1.0,
        "wavelength": 0.2,
    }
    geom = geom_from_pars(
        *nscope_pars(pars), 0.1, 0.00015, 0.0004, 0.0004, 0.22, 0.5, pol_factor=0.9, sig_psf=0.45, sig_omega=0.12
    )
    x, y = np.mgrid[-4:5:4, -4:5:4]
    pos = np.column_stack((x.ravel(), y.ravel(), np.zeros(9)))
    ref = 4 * Rotation.from_euler("z", np.linspace(-1, 1, 9)[:, None], degrees=True).as_matrix()
    trial = ref @ Rotation.from_euler("z", 0.4, degrees=True).as_matrix()
    entries = {"ubi": trial, "pos": pos, "density": np.ones(9), "sig_rot": np.linspace(0.0003, 0.0008, 9)}
    # The last three reflections respectively fail etacut, miss the detector, and have no Bragg solution.
    hkls = np.array([[1, 0, 0], [0, 1, 1], [1, 0, 6], [7, 0, 0], [0, 0, 1]], float)
    f2 = np.array([3.0, 12.0, 1.0, 10.0, 2.0])
    turn = np.arange(-179.75, 180, 0.5)
    omega = np.stack((turn[::-1], turn + 360, turn / 2 + 90, turn))
    dty = np.array([-0.8, 0.0, 0.8, 35.0])[:, None] + 0.08 * np.sin(np.radians(omega))
    return {
        "reference_ubi": ref,
        "entries": entries,
        "hkls": hkls,
        "f2": f2,
        "omega": omega,
        "dty": dty,
        "geom": geom,
        "det_shape": shape,
        "window": window,
        "min_mass": 1e-7,
        "batch": 8,
        "rel_width": 0.09,
        "reach": 5.0,
    }


@pytest.fixture(scope="module")
def scan():
    with float64():
        options = _scan()
        spy = patch.object(catalogue, "_render_batches", wraps=catalogue._render_batches)
        with TestCase().assertLogs("jax", level="WARNING") as logs, jax.log_compiles(), spy as render:
            system = catalogue.assemble(**options)
        compiled = sum("Compiling" in msg and "_render_batches" in msg for msg in logs.output)
    return options, system, compiled, render.call_args_list


def test_fixed_render_shape(scan, record_property):
    args, system, compiled, calls = scan
    assert compiled == 1
    assert np.unique(system["row"]).size == 3
    rows = np.concatenate([call.args[0] for call in calls])
    ids = np.concatenate([call.args[1] for call in calls])
    assert len(np.unique(rows)) == 3
    assert ids.shape[1] == args["batch"]
    assert np.any(np.diff(ids, axis=1) == 0)  # repeated end padding
    # A distant fourth row and out-of-acceptance reflections never enter the expensive renderer.
    assert ids.size < len(args["omega"]) * len(system["pop"])
    assert set(system["refl"][ids].ravel()) == {0, 1}
    with float64():
        hlo = catalogue._render_batches.lower(*calls[0].args).compile().as_text()
    record_property("catalogue_hlo_bytes", len(hlo))
    assert len(hlo) < 6_000_000


def test_rendered_tangent_program(scan, record_property):
    options, system, _, calls = scan
    with float64():
        plan = solve._render_plan(system, options["omega"], options["dty"], options["batch"])
        source, entries, h, f, geom = calls[0].args[2:7]
        args = plan, source, entries, h, f, geom, options["window"], options["det_shape"]
        before = solve._render_lit._cache_size()
        for ubi in (entries["ubi"], jax.numpy.asarray(options["reference_ubi"])):
            jax.block_until_ready(solve._render_lit(*args, ubi, True))
        assert solve._render_lit._cache_size() - before <= 1
        hlo = solve._render_lit.lower(*args, entries["ubi"], True).compile().as_text()
    record_property("tangent_hlo_bytes", len(hlo))
    assert len(hlo) < 15_000_000


@pytest.fixture(scope="module")
def exhaustive(scan):
    # List triples independently, then render *every* triple in *every* row, at unit density.
    args, system, _, _ = scan
    entries, hkls = args["entries"], args["hkls"]
    pop, refl, branch = np.asarray(list(np.ndindex(len(entries["pos"]), len(hkls), 2)), dtype=np.int32).T
    np.testing.assert_array_equal(np.stack((system["pop"], system["refl"], system["branch"])), [pop, refl, branch])
    g0 = np.linalg.solve(args["reference_ubi"][pop], hkls[refl, :, None])[..., 0]
    np.testing.assert_allclose(system["g0"], g0, rtol=8 * np.finfo(float).eps, atol=0.0)
    g = np.linalg.solve(entries["ubi"][pop], hkls[refl, :, None])[..., 0]
    # For this z rotation g_lab.x = -lambda |g|^2/2; branch 0 has negative lab y.
    cosine = -args["geom"]["wavelength"] * (g * g).sum(axis=1) / (2 * np.maximum(np.hypot(*g[:, :2].T), 1e-30))
    angle = np.degrees((2 * branch - 1) * np.arccos(np.clip(cosine, -1, 1)) - np.arctan2(g[:, 1], g[:, 0]))
    rows = []
    with float64():
        geo = jax.tree_util.tree_map(jax.numpy.asarray, args["geom"])
        for om, dy in zip(args["omega"], args["dty"]):
            row = make_row(om, dy)
            batch, frames, pixels, values = args["batch"], [], [], []
            for i in range(0, len(pop), batch):
                ix = np.minimum(i + np.arange(batch), len(pop) - 1)
                fr, px, light, _ = render_peaks(
                    pop[ix],
                    refl[ix],
                    branch[ix],
                    entries,
                    hkls,
                    args["f2"],
                    geo,
                    row,
                    args["window"],
                    args["det_shape"],
                )
                n = min(len(pop) - i, batch)
                for dest, array in zip((frames, pixels, values), (fr, px, light)):
                    dest.append(np.asarray(array)[:n])
            cells = tuple(np.concatenate(a) for a in (frames, pixels, values))
            width = args["det_shape"][1]
            m = tuple(map(np.asarray, moments.rendered_sources(*cells, om, width, geo, g0)))
            vectors, corrected = map(np.asarray, moments.rendered_cells(*cells, om, width, geo))
            wrapped = (angle - row["omega_mid"] + 180.0) % 360.0 - 180.0 + row["omega_mid"]
            eligible = (refl < 2) & (wrapped >= row["omega_min"]) & (wrapped <= row["omega_max"])
            rows.append((np.where(eligible, m[0], 0), *m[1:], vectors, corrected * eligible[:, None]))
    return rows


def test_lit_entries_match_all_source_row_renders(scan, exhaustive):
    args, system, _, _ = scan
    mass = np.stack([r[0] for r in exhaustive])
    row, src = np.nonzero(mass > args["min_mass"] * mass.max(axis=0))
    np.testing.assert_array_equal(system["src"], src)
    np.testing.assert_array_equal(system["row"], row)
    # Some sources on this sparse scan have *only* tail measurements, even at their brightest row.
    assert np.any((mass.max(axis=0) > 0) & (mass.max(axis=0) < 1e-20))
    m, mean, cov = (np.stack([r[i] for r in exhaustive])[row, src] for i in range(3))
    # Different CPU batch widths can round the rotated difference k_out - k_in differently.
    # Bound coordinate error in incident wave-vector ulps, including the pairwise cell reduction.
    depth = int(np.ceil(np.log2(np.prod(args["window"]))))
    eps = np.finfo(float).eps
    dg = (16 + depth) * eps / args["geom"]["wavelength"]
    spread = np.sqrt(np.trace(cov, axis1=1, axis2=2))
    np.testing.assert_allclose(system["mass"], m, rtol=(16 + depth) * eps, atol=0.0)
    np.testing.assert_allclose(system["mean"], mean, rtol=0.0, atol=dg)
    assert np.all(np.abs(system["cov"] - cov) <= (4 * dg * (spread + dg))[:, None, None])
    for key in ("mass", "mean", "cov"):
        assert system[key].dtype == np.float64
    for i, centre in enumerate(system["centre"]):
        members = system["win"] == i
        expected = system["g0"][src[members]].mean(axis=0)
        np.testing.assert_allclose(centre, expected, atol=8*np.spacing(np.linalg.norm(expected)), rtol=0)
    width = np.linalg.norm(system["centre"], axis=1) * args["rel_width"]
    np.testing.assert_array_equal(system["wcov"], width[:, None, None] ** 2 * np.eye(3))


def test_zero_mass_cut_and_empty_scan(scan, exhaustive):
    args, system, _, _ = scan
    # Only the horizontal reflection survives this eta cut. Retain every positive tail, even
    # when another row of the same source is many orders of magnitude brighter.
    options: dict = {**args, "min_mass": 0.0, "etacut": 0.85}
    lit = catalogue.assemble(**options)
    m = np.stack([r[0] for r in exhaustive])
    expected = np.nonzero((m > 0) & (system["refl"] == 0))
    np.testing.assert_array_equal((lit["row"], lit["src"]), expected)
    empty = catalogue.assemble(**{**options, "dty": args["dty"] + 100})
    assert empty["nbr"].shape == (0, 0) and empty["wcov"].shape == (0, 3, 3)
    assert empty["row"].dtype == np.int32 and empty["mass"].shape == (0,)


def test_neighbours_match_all_pairs():
    # Two ellipsoids with tilted principal axes; one source's own mean lies outside its window.
    row = np.array([0, 0, 1, 1, 1, 1, 1])
    src = np.array([1, 0, 3, 1, 0, 2, 4])
    branches = np.array([0, 0, 0, 1, 1])
    c = np.array([[1, 1, 0]] * len(row), float)
    means = c + np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 1, 0], [-1, 1, 0], [2, 2, 0], [4, 4, 4]])
    w = np.tile(np.eye(3), (len(c), 1, 1))
    w[3:5, :2, :2] = [[2, 1.8], [1.8, 2]]
    win = {"centre": c, "wcov": w, "wrow": row, "wbranch": branches[src]}
    nbr = catalogue.neighbours({"mean": means, "row": row, "src": src}, {"branch": branches}, win, 1.0)
    expected = []
    for i in range(len(row)):
        group = []
        for j in range(len(row)):
            d = means[j] - c[i]
            if row[i] == row[j] and branches[src[i]] == branches[src[j]] and d @ np.linalg.solve(w[i], d) <= 1:
                group.append(j)
        expected.append(group)
    assert nbr.dtype == np.int32 and nbr.shape == (len(row), max(map(len, expected)))
    for a, group in zip(nbr, expected):
        np.testing.assert_array_equal(a[: len(group)], group)
        assert (a[len(group) :] == -1).all()
    empty = {"row": row[:0], "src": src[:0], "mean": means[:0]}
    assert catalogue.neighbours(empty, {"branch": branches}, {k: v[:0] for k, v in win.items()}, 1.0).shape == (0, 0)


def test_identical_indexed_grain_has_one_window_per_lit_reflection(scan):
    args, _, _, _ = scan
    ubi = np.repeat(args["reference_ubi"][:1], len(args["entries"]["pos"]), axis=0)
    options: dict = {**args, "entries": {**args["entries"], "ubi": ubi}, "reference_ubi": ubi}
    s = catalogue.assemble(**options)
    src, win = s["src"], s["win"]
    keys = np.column_stack((s["row"], s["branch"][src], s["refl"][src]))
    distinct, first = np.unique(keys, axis=0, return_index=True)
    assert len(distinct) == len(s["centre"]) < len(src)
    np.testing.assert_array_equal(np.sort(win[first]), np.arange(len(distinct)))
    np.testing.assert_array_equal(s["centre"][win], s["g0"][src])
    np.testing.assert_array_equal(s["wbranch"][win], s["branch"][src])
    np.testing.assert_array_equal(s["wrow"][win], s["row"])


def test_merge_pitch_and_membership():
    # Three entries in one grid cell (including two identical ones), two close
    # neighbours across a grid edge, and the same vectors on another branch and row.
    h = np.array([[1.0, 0, 0], [1.0, 0.001, 0], [1.0, 0.008, 0], [1.0, 0, 0]])
    source = {"g0": h, "branch": np.array([0, 0, 0, 1])}
    lit = {"src": np.array([0, 0, 1, 2, 3, 0]), "row": np.array([0, 0, 0, 0, 0, 1])}
    w = catalogue.windows(lit, source, rel_width=0.1)
    np.testing.assert_array_equal(w["win"], [0, 0, 0, 1, 2, 3])
    np.testing.assert_array_equal(w["centre"][0], [1, 0.001 / 3, 0])
    exact = catalogue.windows(lit, source, rel_width=0.1, merge=0)
    np.testing.assert_array_equal(exact["centre"][exact["win"]], h[lit["src"]])


def test_gaussian_response_against_rendered_cells(scan, exhaustive):
    args, s, _, _ = scan
    # Nonunit volumes and the actual intensive anchor of the trial make each dense block act on
    # the same population as the rendered photons. Direct sums include even the faint dropped rows.
    F = np.linalg.solve(args["entries"]["ubi"], args["reference_ubi"])
    E = F.swapaxes(1, 2) @ F - np.eye(3)
    anchor = np.column_stack(((F - np.eye(3)).reshape(-1, 9), E[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]))
    volume = np.linspace(0.6, 1.4, len(F))
    x = volume[:, None] * np.column_stack((np.ones(len(F)), anchor))
    errors = []
    with float64():
        for i, (b, branch) in enumerate(zip(s["wrow"], s["wbranch"])):
            centre, w = s["centre"][i], s["wcov"][i]
            pred = np.zeros(5)
            for j in s["nbr"][i]:
                if j >= 0:
                    source = s["src"][j]
                    pop = s["pop"][source]
                    block = rays.window_design(
                        s["g0"][source], centre, w, s["mass"][j], s["mean"][j], s["cov"][j], anchor[pop]
                    )
                    pred += np.asarray(block) @ x[pop]
            vectors, counts = exhaustive[b][3:]
            corrected = counts * (volume[s["pop"]] * (s["branch"] == branch))[:, None]
            g = vectors.reshape(-1, 3)
            delta = g - centre
            distance = np.einsum("ij,jk,ik->i", delta, np.linalg.inv(w), delta)
            weight = np.exp(-0.5 * distance)
            window = np.where(distance <= args["reach"] ** 2, weight, 0.0)
            reading = np.asarray(moments.window_statistics(g, corrected.ravel(), centre, window))
            errors.append(np.abs(pred - reading) / reading[0])

            # rf-render-equiv bounds replacement of each included source by a moment-matched Gaussian.
            # Add the actual omitted light from the neighbour/row cut and the explicit cell aperture.
            lit = s["nbr"][i, s["nbr"][i] >= 0]
            ix = s["src"][lit]
            width = np.sqrt(w[0, 0])
            radial = np.linalg.norm(vectors[ix] - s["mean"][lit, None], axis=2) / width
            cov = s["cov"][lit] / width**2
            fourth = np.trace(cov, axis1=1, axis2=2) ** 2 + 2 * np.sum(cov**2, axis=(1, 2))
            mass = volume[s["pop"][ix]] * s["mass"][lit]
            third = (corrected[ix] * radial**3).sum() + mass @ fourth**0.75
            rel = width / np.linalg.norm(centre)
            l0, l1, l2 = 1.3801, 3.0, 4.4560
            l_first = rel * (np.exp(-0.5) * l0 + l1)
            l_metric = 2 * l_first + rel**2 * (2 / np.e * l0 + 2 * np.exp(-0.5) * l1 + l2)
            bound = third / 6 * np.array([l0, l_first, l_first, l_first, l_metric])
            included = np.zeros(len(s["pop"]), bool)
            included[ix] = True
            omitted = np.abs(window.reshape(counts.shape) - included[:, None] * weight.reshape(counts.shape))
            features = np.column_stack(
                (
                    np.ones(len(g)),
                    delta / np.linalg.norm(centre),
                    np.sum(delta * (g + centre), axis=1) / (centre @ centre),
                )
            )
            bound += (omitted * corrected).ravel() @ np.abs(features)
            assert np.all(np.abs(pred - reading) <= bound)
    err = np.max(errors, axis=0)
    print("Maximum absolute error per window count [count, g_x, g_y, g_z, metric]:", err)
