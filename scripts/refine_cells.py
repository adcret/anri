"""Reproduce the synthetic cell disk. See the validation section of the refinement theory."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from anri import phantom, utils
from anri.fwd import render
from anri.index import data
from anri.io import imaged11, params, phases, provenance
from anri.maths.utils import float64
from anri.simulate import stages

_GEOMETRY = Path(__file__).resolve().with_suffix(".toml")
_INSTRUMENT = "ESRF_ID11_NSCOPE"
_WINDOW = (9, 13, 31)
_PITCH = 0.5
_STEP = 0.05
_RINGS = 10
_CUT = 4
_GROUP = 3


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def _paths() -> dict:
    """Resolve the CIF against the checkout even when the working directory is elsewhere."""
    table = phases.parse(str(_GEOMETRY))
    if not table:
        raise ValueError("missing phase table")
    return {name: str(_GEOMETRY.parents[1] / path) for name, path in table.items()}


def _aperture(p: dict) -> dict:
    """Predict the omega window classes before rendering, for this axial scan (rf-profile-aperture)."""
    ((entries, hkls, _),) = p["phases"]
    geom = p["geom"]
    np.testing.assert_array_equal(geom["k_in_lab"], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(geom["frame"]["R_A"], np.eye(3))
    if geom["sig_ky"] != geom["sig_kz"] or geom.get("sig_omega", 0) != 0:
        raise ValueError("the aperture check requires equal convergence and no extra omega spread")
    g = np.einsum("bij,hj->bhi", np.linalg.inv(entries["ubi"]), hkls)
    r2 = np.sum(g**2, axis=2)
    s2 = r2 * (geom["wavelength"] / 2) ** 2
    sine2 = 1 - g[:, :, 2] ** 2 / (r2 * (1 - s2))
    good = sine2 > 0
    rel = geom["sig_wavelength"] / geom["wavelength"]
    var = (entries["sig_rot"][:, None] ** 2 + geom["sig_ky"] ** 2 + rel**2 * s2 / (1 - s2))[good] / sine2[good]
    sigma = np.sqrt(np.degrees(np.sqrt(var)) ** 2 + render._VAR_FLOOR[2])
    need = 2 * np.ceil(3.5 * sigma / _STEP + 0.5) + 1
    cap = _WINDOW[0]
    while cap < need.max():
        cap = 2 * cap + 1
    classes = render._window_classes(_WINDOW, cap)
    hist = np.bincount(np.searchsorted(classes, need), minlength=len(classes))
    return {
        "sites": len(entries["pos"]),
        "hkls": len(hkls),
        "valid_hkl": int(good.sum()),
        "max_sigma_deg": float(sigma.max()),
        "min_eta_deg": float(np.degrees(np.arcsin(np.sqrt(sine2[good].min())))),
        "nominal_max_frames": int(need.max()),
        "max_frames": int(cap),
        "classes": list(map(int, classes)),
        "class_counts": hist.tolist(),
    }


def _prepare(root: Path, n: int, command: str) -> None:
    """Generate an ImageD11 TensorMap, separate validation labels and the scan on main."""
    from anri.calib.fit import lattice_strain
    from anri.crystal.structure import B_matrix

    if n < 3 or n % 2 != 1:
        raise ValueError("use an odd side of at least three")
    phase = phases.load(_paths())["Al"]
    lattice, sg = phase["lattice"], phase["space_group"]
    wavelength = params.load_geometry(str(_GEOMETRY), instrument=_INSTRUMENT, omega="rot", dty="dty")["pars"][
        "wavelength"
    ]
    tth = data.ring_table(lattice, sg, wavelength, _RINGS + 1)["tth"]
    f2 = phases.structure_factors(phase, np.array([[1.0, 1.0, 1.0]]), wavelength)
    ph = phantom.polycrystal(
        n,
        _PITCH,
        (n - 1) * _PITCH / 2,
        n_grains=8,
        cell_size=1.5,
        cell_spread_deg=0.2,
        cell_walk_deg=0.2,
        cell_sig_deg=0.1,
        twin_grains=0,
        bend_grains=0,
        strain_rms=3e-4,
        seed=0,
    )
    inside = ph["inside"]
    pos = ph["pos"][inside.ravel()]
    grain = ph["grain"][inside]
    rotation, strain = ph["U"][inside], ph["strain"][grain]
    root.mkdir(parents=True, exist_ok=True)
    source, prepared = root / "map.h5", root / "prepare.h5"
    if source.exists() or prepared.exists() or (root / "truth.npz").exists():
        raise FileExistsError(root)
    tm = phantom.tensormap(ph, lattice, sg, "Al", _PITCH, chunk=4096, ipf=False)
    tm.to_h5(str(source))
    stages.stage_prepare(
        str(source),
        str(_GEOMETRY),
        str(prepared),
        phases=_paths(),
        omega_range=(-90.0, 90.0),
        omega_step=_STEP,
        dty_step=_PITCH,
        margin=2.0,
        density=760 / float(f2[0]),
        tth_max=float(np.mean(tth[-2:])),
        absorption=False,
        command=command,
        log=_log,
        instrument=_INSTRUMENT,
        omega="rot",
        dty="dty",
    )
    p = stages.load_prepare(str(prepared))
    ((entries, _, _),) = p["phases"]
    loc = {tuple(point): k for k, point in enumerate(entries["pos"])}
    order = [loc[tuple(point)] for point in pos]
    np.testing.assert_array_equal(entries["pos"][order], pos)
    np.testing.assert_array_equal(entries["sig_rot"][order], ph["sig_rot"][inside])
    e, u = lattice_strain(entries["ubi"][order], np.asarray(B_matrix(lattice)))
    # As in test_tensormap_3d_and_strain, the factors of the deformation are of order one.
    for actual, expected in ((u, rotation), (e, strain)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=16 * np.finfo(float).eps)
    grid = np.rint(pos[:, :2] / _PITCH).astype(int)
    np.savez_compressed(
        root / "truth.npz",
        grid=grid,
        pos=pos,
        grain=grain,
        cell=ph["cell"][inside],
        twin=ph["twin"][inside],
        orientation=rotation,
        strain=strain,
        frame_deg=_STEP,
    )
    prediction = _aperture(p)
    _log(f"Scan {p['omega'].shape}, predicted aperture {prediction}")
    (root / "aperture.json").write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")


_LIGHT = np.dtype([("frame", "i4"), ("pixel", "i4"), ("mean", "f8")])
_BLOCK = 18


def _spool(p: dict, row: int, cap: int, folder: Path, log: Callable) -> dict:
    """Use main's full row windows. Spool sparse batches by frame so just one block has to be sorted at once."""
    mesh = utils.mesh()
    sweep = render.make_row(p["omega"][row], p["dty"][row])
    (phase,) = p["phases"]
    entries, hkls, f2, geom, motors = render._as_jax(*render.to_device(*phase), p["geom"], sweep)
    if p["good"] is not None or geom.get("psf_mix") is not None or "sensor" in geom:
        raise ValueError("this benchmark requires the ideal detector and single Gaussian core in refine_cells.toml")
    shape = p["det_shape"]
    e, h, b, cls, sizes = render.row_peaks(entries, hkls, geom, motors, shape, _WINDOW, cap, mesh)
    stats = {
        "captured": np.zeros(len(e)),
        "in_range": np.zeros(len(e)),
        "face_light": np.zeros((len(e), 6)),
        "face_decay": np.zeros((len(e), 6)),
    }
    edges = np.arange(0, p["omega"].shape[1], _BLOCK)
    with ExitStack() as stack:
        streams = [stack.enter_context((folder / str(a)).open("xb")) for a in edges]
        for k, size in enumerate(sizes):
            sel = np.flatnonzero(cls == k)
            if not len(sel):
                continue
            window = (size, *_WINDOW[1:])
            batch = max(1, (2**21) // int(np.prod(window))) * mesh.size
            log(f"row {row}, {len(sel)} peaks with {size} frames, batch {batch}")
            for first in range(0, len(sel), batch):
                parts = render._render_windows(
                    sel[first : first + batch],
                    window,
                    (e, h, b),
                    entries,
                    hkls,
                    f2,
                    geom,
                    motors,
                    shape,
                    mesh,
                    batch,
                    stats,
                )
                for frame, pixel, mean in parts:
                    a = np.empty(len(frame), dtype=_LIGHT)
                    a["frame"], a["pixel"], a["mean"] = frame, pixel, mean
                    if np.any(frame[1:] < frame[:-1]):
                        a = a[np.argsort(frame, kind="stable")]
                    cuts = np.append(np.searchsorted(a["frame"], edges), len(a))
                    for j in np.flatnonzero(np.diff(cuts)):
                        a[cuts[j] : cuts[j + 1]].tofile(streams[j])
    inside = stats["in_range"] >= 0.5
    fraction = stats["captured"][inside] / stats["in_range"][inside]
    return {"n_peaks": len(e), "n_outside": int((~inside).sum()), "captured_min": float(np.min(fraction, initial=1.0))}


def _record(p: dict, row: int, folder: Path) -> tuple:
    """Merge all sources before drawing counts. Each key uses its absolute frame."""
    shape = p["det_shape"]
    recorded = []
    for first in range(0, p["omega"].shape[1], _BLOCK):
        a = np.fromfile(folder / str(first), dtype=_LIGHT)
        fr, px, mu = render._merge_host(a["frame"], a["pixel"], a["mean"], int(np.prod(shape)))
        counts, keep = stages.record(fr - first, px, mu, shape, _CUT, _GROUP, "poisson", (0, row), first)
        recorded.append((fr[keep], px[keep], counts[keep]))
    return tuple(np.concatenate(x) for x in zip(*recorded))


def _render(root: Path, rows: str | None, command: str) -> None:
    """Write one complete render part per row. Reuse it only if its source and row match."""
    prep = str(root / "prepare.h5")
    p = stages.load_prepare(prep)
    prediction = _aperture(p)
    cap = prediction["max_frames"]
    opts = {
        "window": list(_WINDOW),
        "max_frames": cap,
        "cut": _CUT,
        "pixels_in_spot": _GROUP,
        "seed": 0,
        "noise": "poisson",
        "record_block": _BLOCK,
    }
    for row in stages.parse_rows(rows, len(p["omega"])):
        start = time.perf_counter()
        dest = root / f"prepare_render_{row:04d}-{row:04d}.h5"
        if dest.exists():
            old = provenance.read_provenance(str(dest))
            if (
                old["stage"] != "render"
                or old["source_id"] != p["prov"]["id"]
                or old["resolved"] != {"first_row": row, "last_row": row}
                or any(old["options"].get(k) != v for k, v in opts.items() if k != "record_block")
            ):
                raise ValueError(f"{dest} has a different source, row or recording model")
            _log(f"row {row} already written")
            continue
        log, lines = provenance.recorder(_log)
        with TemporaryDirectory(dir=root) as tmp:
            stats = _spool(p, row, cap, Path(tmp), log)
            log(f"row {row} recording")
            fr, px, counts = _record(p, row, Path(tmp))
            part = str(Path(tmp) / "render.h5")
            with h5py.File(part, "x") as h:
                resolved = {"first_row": row, "last_row": row}
                provenance.write_provenance(h, "render", prep, opts, resolved, command)
                stats["n_pixels"] = imaged11.write_scan(
                    h, f"{row + 1}.1", fr, px, counts, p["omega"][row], p["dty"][row], p["det_shape"]
                )
                h["stats/rows"] = [row]
                for name, val in stats.items():
                    h[f"stats/{name}"] = [val]
            stats["photons"] = int(counts.sum())
            stats["seconds"] = time.perf_counter() - start
            provenance.write_results(part, stats)
            log(f"row {row} finished {stats}")
            provenance.write_log(part, lines)
            Path(part).rename(dest)


def _index(root: Path, command: str) -> None:
    """Index the assembled scan and write the populations with the ordinary Anri stages."""
    from anri.index import stages as index

    def path(name: str) -> str:
        return str(root / (name + ".h5"))

    censor = (_CUT + 1) * _GROUP
    hist = index.stage_histogram(
        str(root),
        "bed",
        "scan",
        out=path("histogram"),
        parfile=str(_GEOMETRY),
        phases=_paths(),
        rings=_RINGS,
        gridstep=1,
        tth_tol=0.16,
        fit_factor=(1, 1),
        bins=(0.5, 0.5),
        workers=1,
        command=command,
        log=_log,
        instrument=_INSTRUMENT,
        omega="rot",
        dty="dty",
    )
    search = index.stage_search(hist, out=path("search"), grid=3.0, lit=0.3, etacut=0.2, command=command, log=_log)
    filtered = index.stage_filter(
        search,
        out=path("filter"),
        min_comp=0.35,
        min_lr=25.0,
        keep=100000,
        censor=censor,
        rtol=0.001,
        max_iter=256,
        command=command,
        log=_log,
    )
    fit = index.stage_fit(
        filtered,
        out=path("fit"),
        cand=432,
        levels=2,
        price_rounds=1,
        per_voxel=16,
        max_iter=256,
        mask="disc",
        beam=_PITCH,
        absorption=False,
        block_gb=0.4,
        censor=censor,
        rtol=0.001,
        command=command,
        log=_log,
    )
    index.stage_populations(fit, out=path("populations"), command=command, log=_log)


def _profile_fit(root: Path, steps: int, side: int) -> None:
    """Dense reference solve for a small disk. Only the known footprint and scan parameters enter the fit."""
    from anri.calib.fit import lattice_strain
    from anri.crystal.structure import B_matrix
    from anri.refine import _profile, start

    out = root / "estimates.npz"
    if out.exists():
        raise FileExistsError(out)
    idx = start.from_index(root / "populations.h5", detector_support=True)
    order = np.argsort(-idx["density"], kind="stable")
    use = order[np.unique(idx["voxel"][order], return_index=True)[1]]
    points = np.rint(idx["pos"][use, :2] / _PITCH).astype(int)
    inside = (2 * points) ** 2
    keep = inside.sum(axis=1) <= (side - 1) ** 2
    for name in ("pos", "ubi", "density", "sig_rot"):
        idx[name] = idx[name][use[keep]]
    grid = points[keep]
    _, initial = lattice_strain(idx["ubi"], np.asarray(B_matrix(np.asarray(idx["lattice"]))))
    _log(f"{len(grid)} positions, one dense normal matrix requires {8 * (16 * len(grid)) ** 2 / 2**30:.3g} GiB")
    with TemporaryDirectory(dir=root) as tmp:
        plan = _profile._plan(
            idx, cut=_CUT, group=_GROUP, support=(161, 37, 77), tile=(3, 3, 3), batch=1024, scratch=Path(tmp), log=_log
        )
        result = _profile._fit(plan, _profile._start(idx, spread=True), tol=1e-6, max_steps=steps, log=_log)
    keys = ("x", "history", "converged", "valid", "reason", "min_eigenvalue", "decrement2", "boundary")
    arrays = {key: result[key] for key in keys}
    if result["valid"]:
        arrays.update(refined=result["Q"] @ initial, strain=result["strain"])
    np.savez_compressed(out, grid=grid, index=initial, **arrays)
    if not result["valid"]:
        raise RuntimeError(f"No converged estimate. See {out} for the history and index.")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "render", "assemble", "index", "profile"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--side", type=int, default=53, help="odd grid size for prepare and profile")
    parser.add_argument("--rows", help="render selected rows, e.g. 28:29")
    parser.add_argument("--steps", type=int, default=30, help="iteration budget for the dense reference fit")
    args = parser.parse_args()
    command = " ".join(sys.argv)
    root = args.root.resolve()
    utils.setup()
    if args.action == "index":
        _index(root, command)
        return
    with float64():
        if args.action == "prepare":
            _prepare(root, args.side, command)
        elif args.action == "profile":
            _profile_fit(root, args.steps, args.side)
        elif args.action == "render":
            _render(root, args.rows, command)
        elif args.action == "assemble":
            stages.stage_assemble(str(root / "prepare.h5"), str(root), "bed", "scan", command=command, log=_log)


if __name__ == "__main__":
    _main()
