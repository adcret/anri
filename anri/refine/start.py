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


def _acquisition(ds: dict, sparsefile: str, monitor: str | None, monitor_average: str) -> tuple:
    """Return the indexer's frame lookup and relative raw exposure for both data and predictions."""
    from anri.index.data import frame_flux
    from anri.index.raw import dataset_frames

    frames = dataset_frames(ds, ds["dty"], ds["ybinedges"], 1)
    groups = list(dict.fromkeys(s.partition("::")[0] for s in ds["scans"]))
    if monitor:
        readings = imaged11.read_monitor(sparsefile, groups, monitor, ds["masterfile"])
        values = np.array([readings[g][f] for g, f in zip(frames["group"], frames["frame"])])
        if monitor_average == "scan":
            flux = frame_flux(values, frames["scan"], ds["scans"], monitor, lambda _: None)
        else:
            flux = values / np.mean(np.concatenate(list(readings.values())))
    else:
        flux = np.ones(len(frames["frame"]))

    return frames, flux


def _chunks(ds: dict, sparsefile: str, monitor: str | None, detector: dict, *,
            chunk: int = 32768, maps: tuple | None = None, mask: np.ndarray | None = None,
            monitor_average: str = "frame", acquisition: tuple | None = None) -> Iterator:  # fmt: skip
    """Use the indexer's acquisition frames. Keep motors and corrected positions in float64."""
    if chunk <= 0:
        raise ValueError("sparse_chunk must be positive")
    if maps is None and "spatial" in detector:
        maps = spatial.read(detector["spatial"])
    frames, flux = _acquisition(ds, sparsefile, monitor, monitor_average) if acquisition is None else acquisition
    # stream_sparse rounds omega to float32. At a full turn this is already comparable
    # to the smallest shifts of interest. Read the original cells by offset instead.
    order = np.argsort(frames["group"], kind="stable")
    with h5py.File(sparsefile) as h:
        names = frames["group"][order]
        for indices in np.split(order, np.flatnonzero(names[1:] != names[:-1]) + 1):
            if not len(indices):
                continue
            group = h[frames["group"][indices[0]]]
            end = np.cumsum(group["nnz"][()], dtype=np.int64)
            lookup = np.full(len(end), -1, dtype=np.intp)
            lookup[frames["frame"][indices]] = indices
            for first in range(0, int(end[-1]), chunk):
                block = slice(first, min(first + chunk, int(end[-1])))
                idx = lookup[np.searchsorted(end, np.arange(block.start, block.stop), side="right")]
                i, j = group["row"][block], group["col"][block]
                keep = (idx >= 0) & (flux[idx] > 0)
                if mask is not None:
                    keep &= ~mask[i, j]
                idx, i, j = idx[keep], i[keep], j[keep]
                slow, fast = i.astype(float), j.astype(float)
                if maps is not None:
                    slow += maps[1][i, j]
                    fast += maps[0][i, j]
                raw = group["intensity"][block][keep].astype(float)
                cell = (slow, fast, frames["omega"][idx], frames["scan"][idx], raw / flux[idx])
                yield (cell, raw) if monitor else cell


def _frame_dty(ds: dict, sparsefile: str) -> np.ndarray:
    """Preserve exactly stationary encoder rows, retaining the indexed offsets and every measured motion."""
    values = imaged11.read_frame_dty(ds, sparsefile)
    # A least-squares line through constant readings can acquire a tiny slope by rounding.
    # Do not decide stationarity by a tolerance on dty, which would discard a real slow scan.
    if np.any(np.ptp(values, axis=1)):
        with h5py.File(sparsefile) as h:
            for name, parts in imaged11._scan_slices(ds["scans"]).items():
                encoder = h[name].get("measurement/" + ds["dtymotor"])
                if encoder is None or encoder.ndim == 0:
                    continue
                for i, a, b in parts:
                    row = encoder[a:b][: values.shape[1]]
                    if row.size and np.all(row == row[0]):
                        values[i] = ds["dty"][i]
    return values


def from_index(
    populations_file: str | Path,
    entries_file: str | Path | None = None,
    *,
    min_frac: float = 0.0,
    intensity_scale: float = 1.0,
    sparse_chunk: int = 32768,
    detector_support: bool = False,
) -> dict:
    """Read the populations of one indexed phase, with the original frame motors, geometry and sparse cells.

    Pass the populations HDF5 and its NPZ (defaults to the companion named by the indexer). All HDF5 source IDs are
    checked. The NPZ has no file ID, so its contents are checked against the source stages. Keep reported populations
    whose fraction of the original voxel occupancy is at least min_frac.

    Positions are in µm, UBIs in angstrom, and sig_rot is the per-axis standard deviation in radians. The histogram
    stores mean-normalised squared structure factors; a calibrated intensity_scale gives absolute volumes. The fitted
    y0, original row edges and per-frame dty are independent of any coarsening of the indexing grid. The beam profile,
    convergence, bandwidth and detector point spread come from the histogram's archived parameter file. A fit with
    per-row sample drift is refused. ``chunks`` is a single pass over the measured cells; ``open_chunks`` starts
    another. sparse_chunk bounds the number of pixel records per file read. With detector_support, the cells carry
    the indexed detector distortion and raw mask. The scan includes raw exposure factors and the measured
    omega ranges when present.
    """
    if not np.isfinite(min_frac) or not 0 <= min_frac <= 1:
        raise ValueError("min_frac must be a fraction in [0, 1]")
    if not np.isfinite(intensity_scale) or intensity_scale <= 0:
        raise ValueError("intensity_scale must be finite and positive")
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
    dty = _frame_dty(ds, sparse)
    with h5py.File(sparse) as h:
        attrs = h[ds["scans"][0].partition("::")[0]].attrs
        shape = (int(attrs["shape0"]), int(attrs["shape1"]))
    if response["shape"] is not None and shape != response["shape"]:
        raise ValueError("sparse frame shape disagrees with the indexed detector")
    if fitted["options"].get("drift") is not None:
        raise ValueError("the refiner has no model of the fit stage's per-row drift")
    scan: dict = {
        "hkls": hkls,
        "f2": f2 * intensity_scale,
        "omega": np.asarray(ds["omega"], float),
        "dty": dty,
        "ybinedges": ds["ybinedges"],
        "det_shape": shape,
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
    ranges = imaged11.read_omega_ranges(ds, delay=response.get("shutter_delay"))
    if ranges is not None:
        scan["omega_range"] = ranges
    monitor = histogram["options"].get("monitor")
    acquisition = _acquisition(ds, sparse, monitor, histogram["options"].get("monitor_average", "frame"))
    frames, flux = acquisition
    if monitor:
        scan["flux"] = np.full_like(scan["omega"], np.nan, dtype=float)
        scan["flux"][frames["scan"], frames["index"]] = flux
    open_chunks = partial(_chunks, ds, sparse, monitor, detector, chunk=sparse_chunk, maps=maps, mask=mask,
                          acquisition=acquisition)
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
