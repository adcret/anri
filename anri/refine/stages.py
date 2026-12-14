"""Refine an indexed phase from its original sparse detector cells."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from anri.io import imaged11, params, provenance
from anri.maths.utils import float64
from anri.refine import catalogue, diagnostics, report, solve
from anri.refine import map as refmap

_INPUTS = ("populations", "sparse")
_PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))


def _sizes(system: dict, n: int, window: tuple, batch: int, chunk: int, response: str) -> dict:
    nbr = system["nbr"]
    rows, slots = len(system["centre"]), catalogue._width(system)
    live = 0
    stride = max(1, 2**18 // max(1, slots))
    if "ptr" in system:
        live = nbr.size
    elif isinstance(nbr, jax.Array):
        with float64():
            live = int(jnp.sum(nbr >= 0, dtype=jnp.int64))
    else:
        for lo in range(0, rows, stride):
            live += np.count_nonzero(nbr[lo : lo + stride] >= 0)
    width = max(1, min(live, chunk))
    padded = ((live + width - 1) // width) * width
    coefficients = 6 if response == "unit" else 21
    pair = 8 * (padded * coefficients + 2 * rows)
    # Cell-local frame, pixel, intensity, vector and corrected weight; the rendered
    # derivative has three further directions. XLA fusion/workspaces are device-specific.
    render = batch * math.prod(window) * (8 + 5 * 8) * (4 if response == "rendered" else 1)
    dim = 16 * n
    # Eigensolver/SVD copies, two 128-window response slabs and their sparse pair blocks.
    dense = 8 * (8 * dim**2 + 3 * 640 * dim + 4 * min(128, rows) * slots * 5 * 16)
    return {
        "populations": n,
        "sources": len(system["pop"]),
        "lit_entries": len(system["src"]),
        "windows": rows,
        "live_pairs": live,
        "pair_cache_bytes": pair,
        "render_batch_bytes": render,
        "dense_report_bytes": dense,
    }


def _monitor(indexed: dict, counter: str) -> dict:
    """Return the raw exposure and post-recording multiplier in acquisition order."""
    ds = imaged11.read_dataset(indexed["dataset_file"])
    parts = imaged11._scan_slices(ds["scans"])
    values = imaged11.read_monitor(indexed["sparsefile"], list(parts), counter, ds["masterfile"])
    reference = np.mean(np.concatenate(list(values.values())))
    transmission = np.empty(ds["omega"].shape, np.float64)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("the indexer's monitor reference must be finite and positive")
    for group, slices in parts.items():
        for row, a, b in slices:
            frames = values[group][a:b][: transmission.shape[1]]
            if len(frames) != transmission.shape[1]:
                raise ValueError("monitor and motor frame counts disagree")
            transmission[row] = frames / reference
    if not np.all(np.isfinite(transmission) & (transmission > 0)):
        raise ValueError("the map renderer requires positive finite monitor readings on every fitted frame")
    return {"transmission": transmission, "monitor_scale": 1 / transmission}


def _write_arrays(group: h5py.Group, arrays: dict) -> None:
    for key, value in arrays.items():
        if isinstance(value, jax.Array) and value.nbytes > 64 << 20:
            dataset = group.create_dataset(key, shape=value.shape, dtype=value.dtype, compression="lzf")
            size = max(1, (64 << 20) // (value.nbytes // len(value)))
            for sl, block in solve._blocks(value, size):
                dataset[sl] = np.asarray(block)[-(sl.stop - sl.start):]
        else:
            a = np.asarray(value)
            group.create_dataset(key, data=a, compression="lzf" if a.size > 1000 else None)


def _entry_ids(keys: tuple, files: tuple, archive: np.lib.npyio.NpzFile, voxel: np.ndarray,
               slot: np.ndarray) -> np.ndarray | None:  # fmt: skip
    """Read optional labels on the voxel grid, indexed slots or companion entry rows."""
    for source in files:
        for key in keys:
            if key in source:
                values = source[key][:]
                if values.shape == files[0]["present"].shape:
                    return values[voxel, slot]
                if values.shape == files[0]["present"].shape[:1]:
                    return values[voxel]
                raise ValueError(f"{source.filename}: {key} must label indexed voxels or population slots")
    for key in keys:
        if key in archive:
            values = archive[key]
            if values.shape != voxel.shape:
                raise ValueError(f"the companion NPZ's {key} must label each indexed entry")
            return values
    return None


def _solve_width(frozen: dict, columns: int, chunk: int) -> int:
    """Budget additional float64 vectors, separately from the fixed operator and input slabs."""
    n = len(frozen["inverse"])
    per_column = 12 * 16 * n  # RHS, loop carry, preconditioned and final residuals, solution and work
    budget = 2 << 30
    cache = frozen.get("cache")
    op = frozen["operator"]
    if cache is not None:
        # Cached forward and transpose can materialise source, pair and window vectors.
        per_column += 32 * len(cache["pop"]) + 20 * len(cache["source"]) + 15 * len(op["centre"])
    elif frozen.get("buckets"):
        if op["nbr"].nbytes <= frozen["pair_bytes"]:
            # Projected input and output per source. Only one transpose scratch column at a time.
            per_column += 10 * len(op["pop"])
            budget = 10 << 30
    else:
        # General operator gathers and scatters at most one tile of pairs at a time.
        per_column += 48 * min(32768, op["nbr"].size) + 15 * chunk
    limit = max(1, budget // (8 * per_column))
    # Balance the fewest possible groups. Masked padding still costs a full product column.
    groups = (columns + limit - 1) // limit
    return (columns + groups - 1) // groups


def _uncertainty(
    group: h5py.Group, fit: dict, frozen: dict, use_dense: bool, probes: int, chunk: int, log: Callable
) -> tuple:
    x = np.asarray(fit["x"])
    physical = np.isfinite(np.asarray(fit["polar_rotation"])).all(axis=(1, 2))
    physical &= np.isfinite(np.asarray(fit["effective_strain"])).all(axis=(1, 2))
    # Derivatives at an invalid population are undefined. Other populations keep
    # their own Jacobians and their full covariance with the rest of the fit.
    safe = x.copy()
    safe[~physical] = 0
    safe[~physical, 0] = 1
    samples = frozen.get("noise_samples")
    if samples is not None:
        group.attrs["covariance"] = ("sandwich under the recorded counts' variance, photons shared between windows "
                                     f"included, from {samples.shape[2]} cell-level samples (rf-cell-probes)")
    elif frozen.get("noise_whitener") is not None:
        group.attrs["covariance"] = "sandwich under the recorded counts' variance, by window (rf-sandwich-floor)"
    if use_dense:
        noise = frozen.get("noise_whitener")
        noise = None if noise is None else np.asarray(noise).swapaxes(1, 2) @ np.asarray(noise)
        cov = report.covariance(frozen["operator"], frozen["anchor"], frozen["metric"], noise,
                                frozen.get("noise_samples"))
        _write_arrays(group, {k: cov[k] for k in ("matrix", "null")})
        group.attrs["rank"] = cov["rank"]
        sd = report.region_means({"x": safe}, np.arange(len(x)), cov)["mean_sd"]
        volumes = report.volume_report(x, cov)
        log(f"Coupled rank {cov['rank']} of {x.size} integrated moments")
    else:
        operators = diagnostics._operators(frozen, chunk)
        w = frozen["whitener"]
        # Whiten directly into the output. Keep complete individual probes
        # contiguous within each slab for bounded reads by the solve and diagnostics.
        whitened = None
        if samples is not None:
            block = min(32768, len(w))
            whitened = group.create_dataset("noise_samples", shape=samples.shape, dtype=np.float64,
                                            compression="lzf", chunks=(block, 5, 1))
            for sl, weight in solve._blocks(w, block):
                whitened[sl] = np.asarray(weight)[-(sl.stop - sl.start):] @ samples[sl]
        # Data-space sign probes have no component along a joint null direction.
        # Test an independent, continuous moment-space contrast against the true
        # residual first. A successful solve is a numerical check, not a rank proof.
        contrast = np.random.default_rng(0).standard_normal((1, *x.shape))
        if "boundary" in frozen["operator"]:
            # At zero the amplitude is the sole parameter of the retained template.
            contrast[:, np.asarray(frozen["operator"]["boundary"]), 1:] = 0
        group.attrs.update(chunk=chunk, probes=probes, relative_variance_se_bound=np.sqrt(2 / probes))
        width = _solve_width(frozen, probes + 1, chunk)
        variance, sample = report._stage_probes(safe, contrast, operators, w.shape[:2], probes, whitened, width, log)
        if variance is not None:
            group.attrs["test_contrast_variance"] = variance
        group.attrs["solves_passed"] = sample is not None
        if sample is None:
            sd = np.full((len(x), 9), np.inf)
            volumes = report.volume_report(x, {"volume_variance": np.full(len(x), np.inf)})
            log("Unresolved coupled uncertainty: covariance PCG failed its convergence or relative residual test")
        else:
            sd = np.sqrt(sample["variance"])
            volumes = report.volume_report(x, sample)
        _write_arrays(group, {"whitener": w, "inverse": frozen["inverse"]})
        if frozen.get("noise_whitener") is not None:
            _write_arrays(group, {"noise_whitener": frozen["noise_whitener"]})
        if frozen["cache"] is None:
            _write_arrays(group, {"anchor": frozen["anchor"]})
            _write_arrays(group.create_group("operator"), frozen["operator"])
        else:
            _write_arrays(group.create_group("cache"), frozen["cache"])
    sd[~physical] = np.inf
    unresolved = ~np.all(np.isfinite(sd), axis=1) | ~np.isfinite(volumes["volume_sd"]) | np.asarray(fit["flagged"])
    return sd, unresolved, volumes


def refine(
    populations: str, sparse: str, out: str | None = None, *, rel_width: float | None = None,
    reach: float = 6, merge: float = 0.25, tolerance: float | None = None, epsilon: float = 0.1,
    max_outer: int = 50, rebuild_after: int = 0, min_mass: float = 1e-7, etacut: float = 0.2, cut: float = 0,
    pixels_in_spot: int = 1, bound_cut: bool = False, response: str = "rendered", batch: int = 1024, chunk: int = 256,
    block_size: int = 4096, sparse_chunk: int = 32768, cache_bytes: int = 256 << 20, pair_bytes: int = 0,
    delay: int = 10, max_iter: int = 2000,
    window: tuple = (3, 7, 7), intensity_scale: float = 1.0, dense_bytes: int = 256 << 20,
    probes: int = 32, check: bool = False, command: str | None = None, origin: dict | None = None,
    log: Callable = lambda msg: None,
) -> str:  # fmt: skip
    """Refine the indexer's populations and write one HDF5 stage, returning its path.

    Parameters
    ----------
    populations, sparse
        Index populations HDF5 (with its companion entries NPZ) and the indexed sparse pixel file.
    out
        Output file, default the populations path with the refine stage suffix.
    rel_width
        Required Gaussian window SD divided by indexed reciprocal-vector length.
    reach
        Truncate readings at this many window SDs.
    merge
        Merge grid fraction of the narrowest window in each row and branch.
    tolerance
        Optional absolute cap on a component change in mean reciprocal deformation.
    epsilon
        Inner energy stopping tolerance and outer change in local standard deviations.
    max_outer
        Maximum recentring steps.
    rebuild_after
        Check the measurement catalogue after this many steps and at convergence. Zero keeps fixed windows.
    min_mass
        Retain rows above this fraction of the strongest row of each source.
    etacut
        Minimum absolute sine of eta for a source.
    cut, pixels_in_spot
        Raw segmentation count threshold and minimum connected group size (up to three).
    bound_cut
        Fit recorded statistics directly and report per-window cut bias bounds.
        The default adds a model estimate of missing light.
    response
        Rendered tangent ("rendered"), unit-slope comparison ("unit") or fixed boxes
        with a moving beam and window derivatives ("linear"). For linear use max_iter=30000,
        rebuild_after=0 and bound_cut for censored counts.
    batch, chunk, block_size
        Sources per render batch, windows per operator chunk, cells per reading block.
    sparse_chunk
        Maximum pixel records per HDF5 read from the sparse file.
    cache_bytes
        Budget in bytes for cached pair coefficients and grouped factors. Zero streams.
    pair_bytes
        Device residency limit for CSR neighbour indices. Positive enables fused rendered
        products on supported NVIDIA GPUs when the cache does not fit. Zero keeps the
        original operator. Allow separate memory for pages and source projections.
    delay, max_iter
        Delayed decrement look-ahead and maximum inner PCG iterations.
    window
        Odd renderer support in frames, slow pixels and fast pixels.
    intensity_scale
        Multiplier on archived squared structure factors for unit fitted volume.
    dense_bytes
        Host workspace budget in bytes for the dense coupled uncertainty report. Zero uses probes.
    probes
        Number of data-space sign probes for the matrix-free marginal variances.
    check
        Build the fixed catalogue, log counts and byte estimates and return an empty string.
    """
    from anri.refine.start import from_index

    log, lines = provenance.recorder(log)
    options, sources, parameter_file = params.record(refine, locals(), origin, skip=_INPUTS)
    if rel_width is None or not np.isfinite(rel_width) or rel_width <= 0:
        raise ValueError("supply a finite positive rel_width from the measured peak widths")
    if min(batch, chunk, block_size, sparse_chunk, probes) < 1 or min(cache_bytes, pair_bytes, dense_bytes) < 0:
        raise ValueError(
            "batch, chunk, block_size, sparse_chunk and probes must be positive and byte budgets nonnegative"
        )
    solve._check_response(response, rebuild_after, cut, pixels_in_spot, bound_cut)
    if not isinstance(rebuild_after, (int, np.integer)) or rebuild_after < 0:
        raise ValueError("rebuild_after must be a nonnegative integer")
    populations, sparse = str(populations), str(sparse)
    path = provenance.stage_path(populations, "refine", str(out) if out is not None else None)
    chain = provenance.chain(populations)
    upstream = {provenance.read_provenance(src)["stage"]: src for src in reversed(chain)}
    source = provenance.read_provenance(populations)
    if source["stage"] != "populations":
        raise ValueError("supply the populations stage file")
    source_id = source["id"]
    histogram = provenance.read_provenance(upstream["histogram"])
    fitted = upstream["fit"]
    entries_path = Path(populations).with_name(Path(populations).stem + "_entries.npz")
    inputs = [
        Path(histogram["cwd"]) / value
        for key, value in histogram["resolved"].items()
        if key in ("dataset_file", "sparsefile", "masterfile", "parfile", "phase_file", "detector_mask") and value
    ]
    provenance.check_out(path, [*chain, sparse, entries_path, *inputs])
    indexed = from_index(
        populations, window=window, intensity_scale=intensity_scale, sparse_chunk=sparse_chunk, detector_support=True
    )
    if not os.path.samefile(sparse, indexed["sparsefile"]):
        raise ValueError("sparse file differs from the one recorded by the index histogram")
    scan, geom = indexed["scan"], indexed["geom"]
    scan.update(cut=cut, pixels_in_spot=pixels_in_spot)
    monitor = histogram["options"].get("monitor")
    if monitor and not check:
        scan.update(_monitor(indexed, monitor))
    entries = {k: indexed[k] for k in ("ubi", "pos", "density", "sig_rot")}
    n = len(entries["ubi"])
    v, q = indexed["voxel"], indexed["population"]
    with h5py.File(populations) as p, h5py.File(fitted) as f, np.load(entries_path, allow_pickle=False) as archive:
        nv, slots = p["present"].shape
        side = math.isqrt(nv)
        if side * side != nv:
            raise ValueError("the indexed voxel grid must be square")
        position_dtype = f["pos"].dtype.str
        grain = _entry_ids(("grain_id", "grain_ids", "grain"), (p, f), archive, v, q)
        phase = _entry_ids(("phase_id", "phase_ids"), (p, f), archive, v, q)
        if phase is None:
            phase = np.zeros(n, np.int32)
        elif np.unique(phase).size != 1:
            raise ValueError("the index's population labels must identify a single phase")
    if check:
        system = catalogue.assemble(
            entries["ubi"],
            entries,
            scan["hkls"],
            scan["f2"],
            scan["omega"],
            scan["dty"],
            geom,
            scan["det_shape"],
            window,
            min_mass,
            batch,
            rel_width,
            reach,
            etacut,
            merge,
        )
        sizes = _sizes(system, n, window, batch, chunk, response)
        catalogue_bytes = sum(a.nbytes for a in system.values())
        cached = 0 < sizes["live_pairs"] and sizes["pair_cache_bytes"] <= cache_bytes
        # Exact trials drop the previous state. Allow room for data,
        # prediction, correction, residuals, whitener and metric.
        rendered = response == "rendered"
        trial = (30 if rendered else 13) * 8 * sizes["lit_entries"]
        if response == "linear":
            # Indexed beam, old/new mass, mean and gradient, plus the moving beam and shift.
            trial = (1 + 2 * 7 + 4) * 8 * sizes["lit_entries"]
        resident = catalogue_bytes
        paged = "ptr" in system and system["nbr"].nbytes > (pair_bytes or refmap._RESIDENT)
        if paged:
            offsets = system["ptr"][::chunk]
            maximum = int(np.diff(offsets, append=sizes["live_pairs"]).max())
            resident += 4 * (refmap._PAGE + maximum) - system["nbr"].nbytes
        if pair_bytes and rendered and not cached:
            buckets = refmap._pair_plan(system)
            if buckets:
                # One int32 per window. Paged products project inline without per-source scratch.
                resident += 4 * sizes["windows"] + (0 if paged else 208 * sizes["sources"])
            log(f"Neighbour indices {system['nbr'].nbytes} bytes, residency limit {pair_bytes} bytes, "
                f"{len(buckets or {})} fused width buckets")
        fit_bytes = (
            resident + trial
            + (2 * 25 + 6 * 5) * 8 * sizes["windows"]
            + 2 * 16**2 * 8 * n
            + sizes["render_batch_bytes"]
            + (cache_bytes if cached else 0)
        )
        log(f"Cell samples {8 * 5 * probes * sizes['windows']} bytes before compression, "
            "temporary file above 512 MiB")
        log(", ".join(f"{key}={value}" for key, value in sizes.items()))
        log(
            f"Catalogue {catalogue_bytes} bytes. Estimated fit arrays {fit_bytes} bytes "
            f"({'cached' if cached else 'streaming'}, pair cache budget {cache_bytes} bytes). "
            f"Dense report budget {dense_bytes} bytes. Allow additional compiler, reader and runtime workspace."
        )
        return ""

    fit = solve.refine_map(
        None,
        None,
        entries,
        scan,
        geom,
        chunks=indexed["open_chunks"] if rebuild_after else indexed["chunks"],
        rel_width=rel_width,
        reach=reach,
        merge=merge,
        tolerance=tolerance,
        epsilon=epsilon,
        max_outer=max_outer,
        rebuild_after=rebuild_after,
        min_mass=min_mass,
        etacut=etacut,
        batch=batch,
        chunk=chunk,
        block_size=block_size,
        delay=delay,
        max_iter=max_iter,
        cache_bytes=cache_bytes,
        pair_bytes=pair_bytes,
        response=response,
        bound_cut=bound_cut,
        probes=probes,
        log=log,
        return_linearisation=True,
    )
    frozen = fit.pop("linearisation")
    resolved = _sizes(frozen["operator"], n, window, batch, chunk, response)
    dense = resolved["dense_report_bytes"] <= dense_bytes
    method = "dense" if dense else "probes"
    resolved.update(sparsefile=os.path.abspath(sparse), phase=indexed["phase"], uncertainty=method, monitor=monitor)
    log(f"Dense report estimate {resolved['dense_report_bytes']} bytes, budget {dense_bytes} bytes: using {method}")
    if jax.process_index() != 0:
        return path
    with TemporaryDirectory(dir=Path(path).parent) as tmp:
        pending = str(Path(tmp) / "refine.h5")
        with h5py.File(pending, "w") as h, float64():
            sd, unresolved, volumes = _uncertainty(h.create_group("uncertainty"), fit, frozen, dense, probes, chunk, log)
            rotation, strain = (np.asarray(fit[k]) for k in ("polar_rotation", "effective_strain"))
            ubi = indexed["ubi"] @ (np.eye(3) + strain) @ rotation.swapaxes(1, 2)
            _write_arrays(
                h,
                {
                    "voxel": v,
                    "population": q,
                    "pos": indexed["pos"],
                    "phase_id": phase,
                    "ubi": ubi,
                    "polar_rotation": rotation,
                    "effective_strain": strain[:, _PACK[0], _PACK[1]],
                    "rotation_sd": sd[:, :3],
                    "strain_sd": sd[:, 3:],
                    "x": fit["x"],
                    **volumes,
                    "unresolved": unresolved,
                    "not_converged": np.full(n, not fit["converged"]),
                },
            )
            if grain is not None:
                h["grain_id"] = grain
            h["empty"].attrs["test"] = "one-sided 5% volume test with the coupled working covariance"
            zero = volumes["volume"] == 0
            if zero.any():
                h["boundary_template"] = report._boundary_template(fit, zero)
                h["boundary_template"].attrs["rows"] = "zero-volume populations in x order"
            h["pos"].attrs.update(units="um", indexed_dtype=position_dtype)
            h["ubi"].attrs["units"] = "angstrom"
            h["rotation_sd"].attrs.update(components="rx ry rz", units="rad")
            for key in ("effective_strain", "strain_sd"):
                h[key].attrs.update(components="xx yy zz yz xz xy", units="1")
            h.attrs.update(phase=indexed["phase"], grid_shape=(side, side, slots), voxel_size=float(geom["voxel_size"]))
            history = h.create_group("history")
            _write_arrays(history, {k: fit[k] for k in ("chi2", "changes", "changes_sd", "trials", "damping")})
            history["trials"].attrs["columns"] = "outer_step step_fraction chi2"
            _write_arrays(history.create_group("pcg"), {k: [row[k] for row in fit["pcg"]] for k in fit["pcg"][0]})
            _write_arrays(history.create_group("timings"), fit["timings"])
            if "passes" in fit:
                passes = history.create_group("passes")
                for i, record in enumerate(fit["passes"]):
                    _write_arrays(passes.create_group(str(i)), record)
            windows = h.create_group("windows")
            loss = "cut_bound" if bound_cut else "deficit_fraction"
            _write_arrays(windows, {k: fit[k] for k in ("wrow", "wbranch", "residual", loss)})
            if bound_cut:
                windows["cut_bound"].attrs.update(components="count gx gy gz metric", units="unwhitened rf-round")
                windows.attrs["group_bound"] = fit["group_bound"]
            if rebuild_after or bound_cut:
                h["windows/centre"] = frozen["operator"]["centre"]
                h["windows/centre"].attrs["units"] = "1/angstrom"
            provenance.write_provenance(h, "refine", populations, options, resolved, command, sources, parameter_file)
            if h["provenance"].attrs["source_id"] != source_id:
                raise ValueError("populations were remade during refinement")
        provenance.chain(pending)
        provenance.write_results(
            pending,
            {
                "status": fit["status"],
                "converged": fit["converged"],
                "outer_steps": sum(len(p["changes_sd"]) for p in fit.get("passes", [fit])),
                "chi2": fit["chi2"][-1],
                "accepted": sum(p["accepted"] for p in fit.get("passes", [fit])),
                "rejected": sum(p["rejected"] for p in fit.get("passes", [fit])),
                "empty": int(volumes["empty"].sum()),
                "unresolved": int(unresolved.sum()),
            },
        )
        log(f"{fit['status']}, {unresolved.sum()} unresolved populations. Writing {path}")
        provenance.write_log(pending, lines)
        os.replace(pending, path)
    return path
