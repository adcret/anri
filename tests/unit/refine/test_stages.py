"""Refinement from indexed files through both stage entry points."""

import h5py
import jax
import numpy as np
import pytest
from jax._src import xla_bridge

from anri import utils
from anri.crystal.structure import B_matrix
from anri.geom.detector import detector_from_basis
from anri.geom.scan import recon_positions
from anri.io import params, provenance
from anri.maths.utils import fwhm_to_sigma
from anri.refine import __main__ as cli
from anri.refine import diagnostics, report, solve, stages, start
from tests.gonio import nscope_gonio
from tests.unit.refine.bed import small_map


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    if not xla_bridge.backends_are_initialized():
        utils.setup(2)
    root = tmp_path_factory.mktemp("refine")
    hist, fit, pop, sparse, ds = [root / (s + ".h5") for s in ("hist", "fit", "populations", "counts", "scan")]
    bed = small_map(sparse, n=3, rings=2, ostep=1.0, omega_range=(-90, 90))
    geo, omega, dty = bed["geom"], bed["omega"], bed["dty"]
    with h5py.File(ds, "w") as h:
        h.attrs.update(omegamotor="rot_center", dtymotor="dty", sparsefile=str(sparse))
        h["scans"] = [f"{i + 1}.1".encode() for i in range(len(omega))]
        h["omega"], h["dty"] = omega, dty
        h["ybincens"], h["ybinedges"], h["obinedges"] = dty[:, 0], bed["ybinedges"], np.r_[omega[0] - 0.5, 90]
    with h5py.File(sparse, "r+") as h:
        for i in range(len(omega)):
            h[f"{i + 1}.1/measurement/i0"] = np.ones(omega.shape[1])
    lattice = np.array([3.5966] * 3 + [90.0] * 3)
    pars = detector_from_basis(geo["s_step_lab"], geo["f_step_lab"], geo["det_origin_lab"], bed["det_shape"])
    pars["wavelength"] = float(geo["wavelength"])
    q = params.quantity
    with h5py.File(hist, "w") as h:
        provenance.write_provenance(
            h,
            "histogram",
            None,
            {"monitor": "i0"},
            {
                "phase": "Fe",
                "lattice": lattice,
                "space_group": 225,
                "dataset_file": str(ds),
                "sparsefile": str(sparse),
                "polarisation": 0.9,
            },
        )
        provenance.write_gonio(h, nscope_gonio())
        provenance.write_attrs(h.create_group("geometry"), pars)
        h["rings/hkls"], h["rings/F2"] = bed["hkls"], bed["f2"]
        h["provenance"].attrs["geometry_file"] = params.dumps_tables(
            {
                "beam": {"profile": "gaussian", "fwhm": q(1.0, "um"), "bandwidth": q(0.0004 / fwhm_to_sigma(1.0), "1")},
                "optics": {"lens": {"convergence": q([80e-6, 80e-6], "rad")}},
                "detector": {"sim": {"shape": list(bed["det_shape"]), "psf": {"core": q(0.6, "px")}}},
            }
        )
    pos = np.asarray(recon_positions(3, 1.0), np.float32)
    present = np.linalg.norm(pos, axis=1) <= 1
    v = np.flatnonzero(present)
    np.testing.assert_array_equal(pos[v], bed["pos"])
    ubi = bed["reference_ubi"]
    with h5py.File(fit, "w") as h:
        provenance.write_provenance(h, "fit", str(hist), {}, {"y0": 0.0, "voxel_size": 1.0})
        h["pos"], h["f"], h["seen"] = pos, present[:, None].astype(float), np.ones(len(pos))
    with h5py.File(pop, "w") as h:
        provenance.write_provenance(h, "populations", str(fit), {}, {})
        h["present"], h["frac"] = present[:, None], present[:, None].astype(float)
        h["phase_ids"] = np.where(present, 7, -1).astype(np.int32)
        for key, values in {
            "U_pop": np.linalg.inv(ubi) @ np.linalg.inv(B_matrix(lattice)),
            "spread": np.degrees(bed["entries"]["sig_rot"]) * np.sqrt(3),
            "grain_id": bed["grain"],
        }.items():
            a = np.zeros((len(pos), 1, *values.shape[1:]), dtype=values.dtype)
            a[v, 0] = values
            h[key] = a
    np.savez(
        root / "populations_entries.npz",
        voxel=v,
        population=np.zeros_like(v),
        pos=pos[v],
        ubi=ubi,
        density=np.ones(len(v)),
        sig_rot=bed["entries"]["sig_rot"],
        seen=np.ones(len(v)),
        phase="Fe",
        lattice=lattice,
        space_group=225,
        voxel_size=1.0,
    )
    opts = {
        "rel_width": 0.025,
        "window": bed["window"],
        "response": "unit",
        "batch": 8,
        "chunk": 32,
        "block_size": 128,
        "max_outer": 1,
    }
    # Release the simulator's compiled kernels before compiling the inverse problem on a laptop.
    jax.clear_caches()
    return pop, sparse, opts


def test_check_and_source(files, tmp_path):
    pop, sparse, options = files
    path = tmp_path / "check.h5"
    lines = []
    assert stages.refine(pop, sparse, path, **options, check=True, log=lines.append) == ""
    assert not path.exists()
    assert all(
        any(name in line for line in lines)
        for name in (
            "populations=5",
            "sources=",
            "lit_entries=",
            "windows=",
            "live_pairs=",
            "pair_cache_bytes=",
            "render_batch_bytes=",
        )
    )
    with pytest.raises(ValueError, match="sparse file differs"):
        stages.refine(pop, pop, path, **options)
    with pytest.raises(ValueError, match="output"):
        stages.refine(pop, sparse, pop, **options)


def test_linear_options():
    args = cli.parse_args(["refine", "populations.h5", "counts.h5", "--response", "linear", "--max-iter", "30000"])
    assert args.response == "linear" and args.max_iter == 30000
    with pytest.raises(ValueError, match="fixed boxes"):
        stages.refine("populations.h5", "counts.h5", rel_width=0.025, response="linear", rebuild_after=1)
    with pytest.raises(ValueError, match="bound_cut"):
        stages.refine("populations.h5", "counts.h5", rel_width=0.025, response="linear", cut=1)


@pytest.mark.parametrize("response", ["unit", "linear"])
def test_stage_and_cli(files, tmp_path, monkeypatch, capsys, response):
    pop, sparse, options = files
    if response == "linear":
        options = dict(options, response=response, max_iter=30000)
    path = stages.refine(pop, sparse, tmp_path / "python.h5", **options)
    # The test process already owns its two CPU devices.
    monkeypatch.setattr(cli.utils, "setup", lambda n: None)
    argfile = tmp_path / "options.toml"
    argfile.write_text(params.dumps_tables({"refine": options}), encoding="utf-8")
    other = tmp_path / "cli.h5"
    cli.main(["refine", str(pop), str(sparse), "--out", str(other), "--params", str(argfile)])
    with h5py.File(path) as a, h5py.File(other) as b:
        for name, shape in {
            "pos": (5, 3),
            "polar_rotation": (5, 3, 3),
            "ubi": (5, 3, 3),
            "effective_strain": (5, 6),
            "rotation_sd": (5, 3),
            "strain_sd": (5, 6),
            "x": (5, 16),
            "volume": (5,),
            "volume_sd": (5,),
        }.items():
            assert a[name].shape == shape and a[name].dtype == np.float64
            np.testing.assert_array_equal(a[name][:], b[name][:])
        for name in (
            "voxel",
            "population",
            "phase_id",
            "grain_id",
            "history/changes",
            "history/trials",
            "history/pcg/iterations",
            "windows/residual",
            "uncertainty/matrix",
        ):
            np.testing.assert_array_equal(a[name][:], b[name][:])
        assert a["empty"].dtype == a["unresolved"].dtype == a["not_converged"].dtype == np.bool_
        np.testing.assert_equal(a["empty"][:], b["empty"][:])
        np.testing.assert_array_equal(a["phase_id"][:], np.full(5, 7))
        assert a["not_converged"][:].all() == (not a["provenance/results"].attrs["converged"])
        assert a["uncertainty"].attrs["rank"] == 80
        assert np.isfinite(a["strain_sd"][:]).all()
    p = provenance.read_provenance(str(other))
    assert p["source_id"] == provenance.read_provenance(str(pop))["id"]
    assert p["sources"]["rel_width"] == "file" and p["options"]["response"] == response
    assert p["results"]["status"] and p["log"]
    cli.main(["show", str(other), "--log"])
    shown = capsys.readouterr().out
    assert all(f"[{stage}]" in shown for stage in ("histogram", "fit", "populations", "refine"))
    maps = diagnostics.maps(path)
    assert maps["rotation_angle"].shape == (3, 3, 1) and maps["present"].sum() == 5
    assert np.isnan(maps["effective_strain"][~maps["present"]]).all()
    with h5py.File(path) as a:
        np.testing.assert_equal(maps["empty"][maps["present"]], a["empty"][:])
        np.testing.assert_equal(maps["volume_sd"][maps["present"]], a["volume_sd"][:])
    res = diagnostics.resolution_map(path, 2, target=1e8)
    np.testing.assert_equal(res[maps["present"]], 1)
    with h5py.File(pop.parent / "hist.h5", "r+") as h:
        old = h["provenance"].attrs["id"]
        h["provenance"].attrs["id"] = "remade"
    try:
        with pytest.raises(ValueError, match="remade or replaced"):
            stages.refine(pop, sparse, tmp_path / "stale.h5", **options)
        with pytest.raises(ValueError, match="remade or replaced"):
            diagnostics.maps(path)
    finally:
        with h5py.File(pop.parent / "hist.h5", "r+") as h:
            h["provenance"].attrs["id"] = old


def test_final_linearisation(files, monkeypatch):
    pop, _, opts = files
    options = dict(opts)
    indexed = start.from_index(pop, window=options.pop("window"))
    study = []
    original = solve._fit_catalogue

    def capture(*args, **kwargs):
        fit, frozen = original(*args, **kwargs)
        study.append(frozen)
        return fit, frozen

    monkeypatch.setattr(solve, "_fit_catalogue", capture)
    args = (None, None, indexed, indexed["scan"], indexed["geom"])
    default = solve.refine_map(*args, chunks=indexed["chunks"], **options)
    opt = solve.refine_map(*args, chunks=start.from_index(pop)["chunks"], return_linearisation=True, **options)
    frozen = opt.pop("linearisation")
    assert set(default) == set(opt) and "linearisation" not in default
    for k in default.keys() - {"timings"}:
        for a, b in zip(jax.tree_util.tree_leaves(default[k]), jax.tree_util.tree_leaves(opt[k])):
            np.testing.assert_equal(np.asarray(a), np.asarray(b))
    old = report.covariance(*study[0])
    new = report.covariance(frozen["operator"], frozen["anchor"], frozen["metric"])
    for k in old:
        np.testing.assert_equal(old[k], new[k])


def test_solve_width():
    # Only lengths and the CSR byte count matter. No layer-sized allocation.
    frozen = {"operator": {"nbr": np.arange(2, dtype=np.int32)}, "pair_bytes": 1, "buckets": {32: [0]}}
    assert stages._solve_width(dict(frozen, inverse=range(4261)), 33, 256) == 33
    layer = dict(frozen, inverse=range(62875))
    assert stages._solve_width(layer, 22, 256) == 22
    assert stages._solve_width(layer, 33, 256) == 17


@pytest.mark.parametrize("paged", [False, True])
def test_probe_report(files, tmp_path, monkeypatch, paged):
    pop, sparse, options = files
    if paged:
        # Force the entire path, including the saved operator read back by diagnostics.
        monkeypatch.setattr(solve.catalogue, "_DENSE_SLOTS", 0)
        monkeypatch.setattr(solve.catalogue, "_NEIGHBOUR_BYTES", 8)
        monkeypatch.setattr(solve.refmap, "_RESIDENT", 8)
        monkeypatch.setattr(solve.reading, "_PROBE_BYTES", 8)
        monkeypatch.setattr(report, "_PROBE_BYTES", 8)
        options = dict(options, cache_bytes=0)
    path = stages.refine(pop, sparse, tmp_path / "probe.h5", **options, dense_bytes=0, probes=4)
    with h5py.File(path) as h:
        if paged:
            assert "ptr" in h["uncertainty/operator"]
        assert "matrix" not in h["uncertainty"]
        assert h["uncertainty"].attrs["solves_passed"]
        assert h["uncertainty"].attrs["test_contrast_variance"] > 0
        assert np.isfinite(h["strain_sd"][:]).all()
        assert np.isfinite(h["volume_sd"][:]).all()
    res = diagnostics.resolution_map(path, 2, target=1e8)
    assert np.isfinite(res).sum() == 5


def test_rebuild_reads_each_measurement(files, tmp_path, monkeypatch):
    pop, sparse, opts = files
    options = dict(opts)
    indexed = start.from_index(pop, window=options.pop("window"))
    options.update(rebuild_after=1, max_outer=3)
    original = solve.reading.map_statistics
    centres = []
    reference = solve.catalogue.sources(indexed["ubi"], indexed["scan"]["hkls"])

    def observe(chunks, geom, system, *args, **kwargs):
        centres.append(np.copy(system["centre"]))
        np.testing.assert_array_equal(reference["g0"], system["g0"])
        return original(chunks, geom, system, *args, **kwargs)

    monkeypatch.setattr(solve.reading, "map_statistics", observe)
    args = (None, None, indexed, indexed["scan"], indexed["geom"])
    with pytest.raises(ValueError, match="fresh sparse cell reader"):
        solve.refine_map(*args, chunks=indexed["chunks"], **options)
    path = stages.refine(pop, sparse, tmp_path / "restarted.h5", window=opts["window"], **options)
    with h5py.File(path) as h:
        passes = h["history/passes"]
        assert len(centres) == len(passes) >= 2
        assert sum(len(p["changes_sd"]) for p in passes.values()) <= options["max_outer"]
        np.testing.assert_array_equal(centres[-1], h["windows/centre"][:])


def test_sliced_monitor_and_raw_pixel_mask(tmp_path):
    ds, sparse = (tmp_path / name for name in ("dataset.h5", "sparse.h5"))
    with h5py.File(ds, "w") as h:
        h.attrs.update(omegamotor="rot", dtymotor="dty", sparsefile=str(sparse))
        h["scans"] = [b"1.1::[1:3]"]
        h["omega"], h["dty"] = [[-0.5, 0.5]], [[0.0, 0.0]]
        h["ybincens"], h["ybinedges"], h["obinedges"] = [0.0], [-0.5, 0.5], [-1, 0, 1]
    with h5py.File(sparse, "w") as h:
        h["1.1/measurement/i0"] = [2.0, 1.0, 4.0, 1.0]
        h["1.1/nnz"] = [0, 2, 1, 0]
        h["1.1/row"], h["1.1/col"], h["1.1/intensity"] = [0, 1, 0], [1, 1, 1], [4, 9, 8]
    indexed = {"dataset_file": str(ds), "sparsefile": str(sparse)}
    layout = stages.imaged11.read_dataset(str(ds))
    scan = stages._monitor(indexed, "i0")
    np.testing.assert_equal(scan["transmission"], [[0.5, 2.0]])
    np.testing.assert_equal(scan["monitor_scale"], [[2.0, 0.5]])
    mask = np.array([[False, False], [False, True]])
    maps = (np.full((2, 2), 0.125), np.full((2, 2), -0.25))
    cells = list(start._chunks(layout, str(sparse), "i0", {}, chunk=2, maps=maps, mask=mask))
    np.testing.assert_equal(np.concatenate([raw for _, raw in cells]), [4, 8])
    for column, expected in enumerate(([-0.25, -0.25], [1.125, 1.125], [-0.5, 0.5], [0, 0], [8, 4])):
        np.testing.assert_equal(np.concatenate([c[column] for c, _ in cells]), expected)


def test_catalogue_uses_indexed_raw_mask(files, tmp_path):
    from fabio.edfimage import EdfImage

    pop, sparse, options = files
    with h5py.File(sparse) as s:
        shape = (s["1.1"].attrs["shape0"], s["1.1"].attrs["shape1"])
    mask = str(tmp_path / "masked.edf")
    EdfImage(data=np.ones(shape, np.uint8)).write(mask)
    with h5py.File(pop.parent / "hist.h5", "r+") as h:
        h["provenance/resolved"].attrs["detector_mask"] = mask
    try:
        lines = []
        stages.refine(pop, sparse, **options, check=True, log=lines.append)
        assert any("lit_entries=0, windows=0, live_pairs=0" in line for line in lines)
    finally:
        with h5py.File(pop.parent / "hist.h5", "r+") as h:
            del h["provenance/resolved"].attrs["detector_mask"]


def test_bound_cut(files, tmp_path, monkeypatch):
    pop, sparse, options = files
    options = dict(options, response="rendered")
    control = stages.refine(pop, sparse, tmp_path / "zero.h5", **options)
    monkeypatch.setattr(cli.utils, "setup", lambda n: None)
    argfile = tmp_path / "bound.toml"
    argfile.write_text(params.dumps_tables({"refine": options}), encoding="utf-8")
    out = tmp_path / "bound.h5"
    cli.main(["refine", str(pop), str(sparse), "--out", str(out), "--params", str(argfile),
              "--cut", "1", "--pixels-in-spot", "3", "--bound-cut"])
    with h5py.File(control) as a, h5py.File(out) as b:
        for key in ("x", "history/chi2", "history/trials", "windows/residual"):
            np.testing.assert_array_equal(a[key][:], b[key][:])
        w = b["windows"]
        assert "deficit_fraction" in a["windows"] and "cut_bound" not in a["windows"]
        assert "deficit_fraction" not in w and w.attrs["group_bound"] == np.inf
        assert w["cut_bound"].shape == w["residual"].shape
        assert np.all(np.isfinite(w["cut_bound"][:]) & (w["cut_bound"][:] > 0))
        assert not len(b["history/timings/deficit"])
        assert b["provenance/options"].attrs["bound_cut"]
        assert b["provenance/options"].attrs["cut"] == 1
