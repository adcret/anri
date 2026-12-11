"""Read an indexed phase and its original scan for map refinement."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from pathlib import Path

import h5py
import numpy as np

from anri.crystal.lattice import U_B_to_UBI
from anri.crystal.structure import B_matrix
from anri.io import imaged11, params, provenance, spatial
from anri.maths.utils import float64, fwhm_to_sigma
from anri.simulate.stages import _psf_mix


def _entries(populations: Path, entries: str | Path, fit: str, resolved: dict, min_frac: float) -> dict:
    """Check the ID-less NPZ against its HDF5 populations and fit, in voxel slabs."""
    basis = B_matrix(resolved["lattice"])
    voxel_size = provenance.read_provenance(fit)["resolved"]["voxel_size"]
    with np.load(entries, allow_pickle=False) as archive, h5py.File(populations) as p, h5py.File(fit) as f:
        if (
            archive["phase"].item() != resolved["phase"]
            or archive["space_group"].item() != resolved["space_group"]
            or not np.array_equal(archive["lattice"], resolved["lattice"])
            or archive["voxel_size"] != voxel_size
        ):
            raise ValueError("entries and indexed phase or voxel size disagree")
        data = {key: archive[key] for key in ("voxel", "population", "pos", "ubi", "density", "sig_rot", "seen")}
        v, q = data["voxel"], data["population"]
        n = len(v)
        shapes = {"pos": (n, 3), "ubi": (n, 3, 3)}
        if any(a.shape != shapes.get(key, (n,)) for key, a in data.items()):
            raise ValueError("entries must contain one indexed position, UBI and set of weights per population")
        frac = np.empty(n)
        orientations = np.empty((n, 3, 3))
        cursor = 0
        # The stage emits one row per nonzero 'present', in row-major order.
        for lo in range(0, len(p["present"]), 8192):
            slab = slice(lo, lo + 8192)
            vi, qi = np.nonzero(p["present"][slab])
            part = slice(cursor, cursor + len(vi))
            cursor += len(vi)
            if not (np.array_equal(v[part], vi + lo) and np.array_equal(q[part], qi)):
                raise ValueError("entries do not match the populations stage's voxel and population IDs")
            if not len(vi):
                continue
            fraction = p["frac"][slab][vi, qi]
            frac[part] = fraction
            u = p["U_pop"][slab][vi, qi].astype(float)
            # The indexer's NPZ uses a float32 B matrix. Bound its inverse residual
            # in absolute product units, then form the reference in float64 below.
            ub = u @ basis
            residual = data["ubi"][part] @ ub - np.eye(3)
            bound = (
                32
                * np.finfo(np.float32).eps
                * np.linalg.norm(data["ubi"][part], axis=(1, 2))
                * np.linalg.norm(ub, axis=(1, 2))
            )
            if not np.all(np.linalg.norm(residual, axis=(1, 2)) <= bound):
                raise ValueError("entries UBI does not match the indexed orientation and lattice")
            spread = np.radians(p["spread"][slab][vi, qi]) / np.sqrt(3)
            if not (
                np.array_equal(data["pos"][part], f["pos"][slab][vi])
                and np.array_equal(data["seen"][part], f["seen"][slab][vi])
                and np.allclose(data["sig_rot"][part], spread, rtol=4 * np.finfo(np.float32).eps, atol=0)
                and np.array_equal(data["density"][part], f["f"][slab].sum(1)[vi] * fraction)
            ):
                raise ValueError("entries position, density, seen fraction or sig_rot disagrees with stage files")
            orientations[part] = u
        if cursor != n:
            raise ValueError("extra entries after the last indexed population")
    keep = frac >= min_frac
    # Undo rounding of the indexed rotation before forming the unstrained UB.
    left, _, right = np.linalg.svd(orientations[keep])
    rotation = left @ right
    if np.any(np.linalg.det(rotation) <= 0):
        raise ValueError("the indexed orientation must be a proper rotation")
    with float64():
        ubi = np.asarray(U_B_to_UBI(rotation, basis))
    return {
        **{k: data[k][keep].astype(float) for k in ("pos", "density", "sig_rot", "seen")},
        "ubi": ubi,
        "voxel": v[keep],
        "population": q[keep],
        "fraction": frac[keep],
    }


def _chunks(ds: dict, sparsefile: str, monitor: str | None, detector: dict, *,
            chunk: int = 32768, maps: tuple | None = None, mask: np.ndarray | None = None) -> Iterator:  # fmt: skip
    """Stream cells labelled by acquisition row, including raw counts for a monitored scan."""
    groups = list(dict.fromkeys(s.partition("::")[0] for s in ds["scans"]))
    # Each scan or scan slice uses its own frame trajectory in the renderer.
    # Encode its index for stream_sparse, including repeated or reversed dty rows.
    row_index = np.broadcast_to(np.arange(len(ds["scans"]))[:, None], ds["omega"].shape)
    stream = partial(
        imaged11.stream_sparse,
        sparsefile,
        np.arange(len(row_index) + 1) - 0.5,
        ds["omegamotor"],
        ds["dtymotor"],
        chunk,
        groups=groups,
        scans=ds["scans"],
        dataset_omega=ds["omega"],
        dataset_dty=row_index,
        masterfile=ds["masterfile"],
        dtype=np.float64,
    )
    if maps is None and "spatial" in detector:
        maps = spatial.read(detector["spatial"])
    cells = stream(spatial=maps, monitor=monitor)
    if mask is not None:
        # Test the raw pixel index, before its spatial correction. When neither
        # coordinates nor counts changed, the corrected chunk is already raw.
        pairs = zip(cells, stream()) if monitor or maps is not None else ((c, c) for c in cells)
        for corrected, raw in pairs:
            keep = ~mask[raw[0].astype(np.intp), raw[1].astype(np.intp)]
            yield tuple(a[keep] for a in corrected), raw[-1][keep]
    elif monitor:
        for corrected, raw in zip(cells, stream()):
            yield corrected, raw[-1]
    else:
        yield from cells


def from_index(
    populations_file: str | Path,
    entries_file: str | Path | None = None,
    *,
    min_frac: float = 0.0,
    window: tuple = (3, 7, 7),
    intensity_scale: float = 1.0,
    sparse_chunk: int = 32768,
    detector_support: bool = False,
) -> dict:
    """Read renderer entries for one indexed phase, with the original frame motors and geometry.

    Pass the populations HDF5 and its renderer NPZ (defaults to the companion named
    by the indexer). All HDF5 source IDs are checked. The NPZ has no file ID, so
    check its contents against the source stages. Keep reported populations whose
    fraction of the original voxel occupancy is at least min_frac.

    The result is the start argument to solve.refine_map, with its scan and geom
    keys as the next two arguments and its single-pass chunks as the measured cells.
    Pass open_chunks for a restart that re-reads those cells for a new catalogue.
    Set the scan's recording model for censored data. Positions are in µm, UBIs in angstrom, and
    sig_rot is the per-axis standard deviation in radians. The histogram stores
    mean-normalised squared structure factors. Multiply by a calibrated intensity_scale
    for absolute fitted volumes. The numerical renderer window is (frames, slow
    pixels, fast pixels), as in render_row. Choose it to cover the spreads in
    these entries. The fitted y0, original row edges and per-frame dty are
    independent of any coarsening of the indexing grid. The beam profile,
    convergence, bandwidth and detector PSF come from the histogram's archived
    parameter file. A fit with per-row sample drift needs a moving-sample
    model, which the current map renderer does not implement.
    sparse_chunk bounds the number of pixel records per file read. With detector_support,
    the measured and rendered light share the indexed detector distortion and raw mask.
    """
    if not np.isfinite(min_frac) or not 0 <= min_frac <= 1:
        raise ValueError("min_frac must be a fraction in [0, 1]")
    if not np.isfinite(intensity_scale) or intensity_scale <= 0:
        raise ValueError("intensity_scale must be finite and positive")
    if len(window) != 3 or any(not isinstance(k, (int, np.integer)) or k < 1 or k % 2 == 0 for k in window):
        raise ValueError("window must give three positive odd sizes (frames, slow, fast)")
    path = Path(populations_file)
    if provenance.read_provenance(str(path))["stage"] != "populations":
        raise ValueError("supply the populations stage file")
    stages = {provenance.read_provenance(src)["stage"]: src for src in reversed(provenance.chain(str(path)))}
    fit, hist = stages["fit"], stages["histogram"]
    histogram = provenance.read_provenance(hist)
    resolved = histogram["resolved"]
    fitted = provenance.read_provenance(fit)
    entries = _entries(path, entries_file or path.with_name(path.stem + "_entries.npz"), fit, resolved, min_frac)
    with h5py.File(hist) as h:
        hkls, f2 = (h["rings"][key][()].astype(float) for key in ("hkls", "F2"))
        pars = provenance.read_attrs(h["geometry"])
    tables = params.tomllib.loads(histogram["geometry_file"])
    response = params.response(tables)
    sensor = response["sensor"]
    profile = params.given("profile", None, response)
    if profile not in ("gaussian", "box"):
        raise ValueError(f"unknown beam profile {profile!r}")
    with float64():
        geometry = imaged11.geom_from_pars(
            pars,
            provenance.read_gonio(hist),
            fitted["resolved"]["y0"],
            pars["wavelength"] * fwhm_to_sigma(params.given("bandwidth", None, response)),
            *params.given("convergence", None, response),
            fwhm_to_sigma(params.given("fwhm", None, response)),
            fitted["resolved"]["voxel_size"],
            pol_factor=params.given("polarisation", resolved.get("polarisation"), response),
            sig_psf=params.given("psf", None, response),
            psf_mix=_psf_mix(response),
            sensor=None if sensor is None else (1 / sensor[0], sensor[1]),
            width_beam=params.given("size", None, response)[0] if profile == "box" else 0.0,
        )
    # A Python stage call can record relative input paths. Resolve those from its
    # recorded working directory even when refinement runs elsewhere.
    cwd = Path(histogram["cwd"])
    dataset_file = str(cwd / resolved["dataset_file"])
    ds = imaged11.read_dataset(dataset_file)
    sparse = str(cwd / resolved["sparsefile"])
    if ds["omega"] is None or ds["dty"] is None or not ds["scans"]:
        raise ValueError("refinement needs the original frame omega, dty and scan names")
    dty = imaged11.read_frame_dty(ds, sparse)
    with h5py.File(sparse) as h:
        attrs = h[ds["scans"][0].partition("::")[0]].attrs
        shape = (int(attrs["shape0"]), int(attrs["shape1"]))
    if response["shape"] is not None and shape != response["shape"]:
        raise ValueError("sparse frame shape disagrees with the indexed detector")
    if fitted["options"].get("drift") is not None:
        raise ValueError("the map refiner cannot render the fit stage's per-row drift")
    scan = {
        "hkls": hkls,
        "f2": f2 * intensity_scale,
        "omega": np.asarray(ds["omega"], float),
        "dty": dty,
        "ybinedges": ds["ybinedges"],
        "det_shape": shape,
        "window": tuple(window),
    }
    detector = params.detector(tables)[1]
    maps = mask = None
    if detector_support:
        if "spatial" in detector:
            maps = spatial.read(detector["spatial"], shape=shape)
            geometry["spatial"] = maps
        if resolved.get("detector_mask"):
            mask = ~imaged11.read_mask(str(cwd / resolved["detector_mask"]))
            if mask.shape != shape:
                raise ValueError("indexed detector mask must match the frame shape")
            geometry["detector_mask"] = scan["mask"] = mask
    open_chunks = partial(_chunks, ds, sparse, histogram["options"].get("monitor"), detector,
                          chunk=sparse_chunk, maps=maps, mask=mask)
    return {
        **entries,
        "scan": scan,
        "geom": geometry,
        "phase": resolved["phase"],
        "lattice": resolved["lattice"],
        "space_group": resolved["space_group"],
        "sparsefile": sparse,
        "dataset_file": dataset_file,
        "chunks": open_chunks(),
        "open_chunks": open_chunks,
    }
