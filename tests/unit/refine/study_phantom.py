"""Deformed Al phantoms matched to the 2026-04 ID11 green_dot_5h scans, for indexer-then-refiner validation.

python -m tests.unit.refine.study_phantom ACTION PRESET --work DIR [--n N]

ACTION is ``peaks`` (render one row without noise and count the maxima of each peak: are they arcs or ladders) or
``prepare`` (write the sparse file, truth and indexer inputs, as study_index.prepare does for the fine bed).
PRESET is ``moderate``, ``heavy`` or ``ladder`` (the moderate phantom without intrinsic spread: a control that should
show ladders). The scan: Al, 43.6 keV, 135.4 mm, Eiger 2162 x 2068 with that beamtime's beam centre and tilts, 0.05
degree frames over half a turn, 1.9 um voxels and dty step, segmentation cut 4 and groups of 3 on raw counts.
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from anri import utils
from anri.maths.utils import float64

# PROCESSED_DATA/Adam/Al.par of the beamtime (distance and centre in micrometres and pixels).
SCAN = {
    "wavelength": 0.28438687835690285,
    "distance": 135434.75266402867,
    "y_center": 1065.9427577513065,
    "z_center": 1114.204256031303,
    "tilt_x": -0.0006057990745386569,
    "tilt_y": -0.0007444215181082387,
    "tilt_z": 0.003169922376474547,
    "det_shape": (2162, 2068),
}
STEP = 1.9  # um, the real dty step; voxels and beam FWHM the same
RINGS = 17
PRESETS = {
    # def316l-like, with cells a little over a voxel so neighbouring voxels share some.
    "moderate": {"n_grains": 8, "cell_size": 3.0, "cell_spread_deg": 0.1, "cell_walk_deg": 0.1, "cell_sig_deg": 0.1,
                 "twin_grains": 1, "twin_period": 5.0, "twin_thickness": 2.0, "bend_grains": 1, "bend_deg": 1.0},
    # 18% tensile Al: sub-voxel cells, a large intrinsic spread, strong bends (5 deg per 50 um).
    "heavy": {"n_grains": 8, "cell_size": 1.5, "cell_spread_deg": 0.3, "cell_walk_deg": 0.3, "cell_sig_deg": 0.5,
              "twin_grains": 0, "bend_grains": 2, "bend_deg": 5.0},
    # an annealed, undeformed polycrystal like 0N: one orientation and one elastic strain per grain, sharp boundaries,
    # no cells, no spread, no twins, no bends (grain strains of 1e-4 rms, about ImageD11's spread on 0N)
    "undeformed": {"n_grains": 8, "cell_size": 1e4, "cell_spread_deg": 0.0, "cell_walk_deg": 0.0, "cell_sig_deg": 0.0,
                   "twin_grains": 0, "bend_grains": 0, "strain_rms": 1e-4},
    "ladder": {"n_grains": 8, "cell_size": 3.0, "cell_spread_deg": 0.1, "cell_walk_deg": 0.1, "cell_sig_deg": 0.0,
               "twin_grains": 1, "twin_period": 5.0, "twin_thickness": 2.0, "bend_grains": 1, "bend_deg": 1.0},
}


LIMIT_GB = 16.0  # host memory: exit cleanly rather than let LSF kill the interactive session


def memory_guard():
    """Exit the process if its resident memory passes LIMIT_GB (checked every second)."""
    import os
    from time import sleep

    page = os.sysconf("SC_PAGE_SIZE")
    while True:
        sleep(1)
        with open("/proc/self/statm") as f:
            rss = int(f.read().split()[1]) * page / 2**30
        if rss > LIMIT_GB:
            log(f"resident memory {rss:.1f} GiB above the {LIMIT_GB} GiB limit: stopping")
            os._exit(75)


def log(msg):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {perf_counter() - BEGIN:8.2f}s {msg}", flush=True)


def options(preset, n):
    radius = (n - 1) * STEP / 2
    o = {"strain_rms": 3e-4, **PRESETS[preset]}
    if o.get("bend_grains"):
        o["bend_deg"] = o["bend_deg"] * radius / 50.0  # polycrystal's bend is per radius of distance
    return {"step": STEP, "material": "Al", "phantom_options": o, "scan": SCAN}


def support(bed):
    """Window classes of 9 frames doubling to at most 161 (8 degrees), and at most 31 x 31 pixels.

    Peaks near the rotation axis (small sin eta) are smeared over many degrees by the intrinsic spread; they are
    truncated here, and the indexer and refiner leave them out with their eta cut.
    """
    from tests.unit.refine.bed import _render_window

    widest = _render_window(bed, 0.05)
    return (min(9, widest[0]), min(31, widest[1]), min(31, widest[2])), min(161, widest[0])


def peaks(preset, n, work):
    """Render the centre row's expected light and count each peak's maxima (26-neighbourhood, at least half its max)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from anri.fwd.render import make_row, render_row
    from tests.unit.refine.bed import _map_inputs

    with float64():
        bed = _map_inputs(0, n, 400, (-90, 90), 0.05, rings=RINGS, dty_step=STEP, **options(preset, n))
        bed["window"], max_frames = support(bed)
        log(f"{preset}: {len(bed['grain'])} voxels, {len(bed['hkls'])} reflections, render support {bed['window']}, "
            f"up to {max_frames} frames")
        r = len(bed["omega"]) // 2
        ny, nx = bed["det_shape"]
        omega, dty = bed["omega"][r], bed["dty"][r]
        keys, values = [], []
        # Render 180 frames at a time (a peak split between chunks is summed below), keeping cells above 0.5 photons.
        for lo in range(0, len(omega), 180):
            sl = slice(lo, lo + 180)
            frame, pixel, lam, _ = render_row(bed["entries"], bed["hkls"], bed["f2"], bed["geom"],
                                              make_row(omega[sl], dty[sl]), bed["det_shape"], bed["window"],
                                              batch=32, min_value=1e-3, max_frames=max_frames)
            frame, pixel, lam = (np.asarray(a) for a in (frame, pixel, lam))
            k, inv = np.unique((frame.astype(np.int64) + lo) * (ny * nx) + pixel, return_inverse=True)
            v = np.bincount(inv, weights=lam)
            keys.append(k[v > 0.05])
            values.append(v[v > 0.05])
            del frame, pixel, lam, k, inv, v
    key, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    value = np.bincount(inverse, weights=np.concatenate(values))
    # Join 26-neighbours above 0.5 photons into peaks with sparse matching.
    lit = value > 0.5
    key, value = key[lit], value[lit]
    f, rest = np.divmod(key, ny * nx)
    y, x = np.divmod(rest, nx)
    best = value.copy()  # largest value among each cell's neighbours, itself included
    rows, cols = [], []
    for df, dy, dx in itertools.product((-1, 0, 1), repeat=3):
        if (df, dy, dx) == (0, 0, 0):
            continue
        other = ((f + df) * ny + y + dy) * nx + x + dx
        j = np.searchsorted(key, other)
        hit = (j < len(key)) & (key[np.minimum(j, len(key) - 1)] == other)
        hit &= (y + dy >= 0) & (y + dy < ny) & (x + dx >= 0) & (x + dx < nx)
        best[hit] = np.maximum(best[hit], value[j[hit]])
        rows.append(np.flatnonzero(hit))
        cols.append(j[hit])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(key), len(key)))
    _, label = connected_components(graph, directed=False)
    total = np.bincount(label, weights=value)
    peak = np.zeros(label.max() + 1)
    np.maximum.at(peak, label, value)
    major = (value >= best) & (value >= 0.5 * peak[label])
    majors_all = np.bincount(label, weights=major)
    cells = np.bincount(label, weights=value > 0.1 * peak[label])
    use = total >= 200
    majors, sizes = majors_all[use].astype(int), cells[use]
    majors = np.asarray(majors)
    share = {k: float(np.mean(majors == k)) for k in (1, 2)} | {"3+": float(np.mean(majors >= 3))}
    result = {"preset": preset, "voxels": len(bed["grain"]), "peaks": len(majors), "major_maxima_share": share,
              "median_cells_above_10pct": float(np.median(sizes)), "window": bed["window"]}
    log(json.dumps(result))
    out = work / "peaks.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    data[preset] = result
    out.write_text(json.dumps(data, indent=1))


def prepare(preset, n, work, cut=4, pixels_in_spot=3):
    from anri.geom.detector import detector_from_basis
    from anri.io import imaged11, params
    from anri.maths.utils import fwhm_to_sigma
    from tests.gonio import ROLES
    from tests.unit.refine.bed import _map_inputs, small_map
    from tests.unit.refine.study_index import clean

    sparse = work / "bed_sparse.h5"
    log(f"Rendering {preset}, n={n}, {RINGS} rings, 0.05 deg frames over half a turn, cut {cut}, groups of {pixels_in_spot}")
    with float64():
        probe = _map_inputs(0, n, 400, (-90.0, 90.0), 0.05, rings=RINGS, dty_step=STEP, **options(preset, n))
        window, max_frames = support(probe)
        bed = small_map(sparse, n=n, cut=cut, pixels_in_spot=pixels_in_spot, rings=RINGS, dty_step=STEP, ostep=0.05,
                        omega_range=(-90.0, 90.0), window=window, max_frames=max_frames, min_capture=0.0,
                        frames_per_sweep=180,
                        **options(preset, n))
    geo = bed["geom"]
    log(f"Recorded {bed['photons']} photons, support {bed['window']}, capture {bed['stats']['captured_min'].min():.6f}")
    np.savez(work / "truth.npz", **{k: bed[k] for k in ("pos", "reference_ubi", "grain", "true_rotation", "true_strain",
                                                         "hkls", "f2", "window")},
             sig_rot=bed["entries"]["sig_rot"], cell=bed["cell"])
    (work / "scan.json").write_text(json.dumps(clean({
        "preset": preset, "n": n, "rings": RINGS, "frame_deg": 0.05, "omega_range_deg": [-90.0, 90.0],
        "dty_step_um": STEP, "window": bed["window"], "photons": bed["photons"],
        "captured_min": bed["stats"]["captured_min"].min(), "max_frames": max_frames, "cut": cut,
        "pixels_in_spot": pixels_in_spot})))
    imaged11.write_dataset(str(sparse), str(work), "bed", "scan", y0=geo["y0"])
    det = detector_from_basis(geo["s_step_lab"], geo["f_step_lab"], geo["det_origin_lab"], bed["det_shape"])
    detector = params.detector_table(det, bed["det_shape"], "simulation")
    detector["psf"] = {"core": params.quantity(geo["sig_psf"], "px")}
    tables = {
        "beam": {
            "wavelength": params.quantity(geo["wavelength"], "angstrom"),
            "bandwidth": params.quantity(geo["sig_wavelength"] / geo["wavelength"] / fwhm_to_sigma(1.0), "1"),
            "profile": "gaussian",
            "fwhm": params.quantity(geo["sig_beam"] / fwhm_to_sigma(1.0), "um"),
            "polarisation": params.quantity(geo["pol_factor"], "1"),
        },
        "optics": {"synthetic": {"convergence": params.quantity([geo["sig_ky"], geo["sig_kz"]], "rad")}},
        "detector": {"synthetic": detector},
        "gonio": {**ROLES, "offsets": {"dty": params.quantity(-geo["y0"], "um")}},
        "phases": {"Al": str(Path(__file__).resolve().parents[2] / "data/cif/Al.cif")},
    }
    (work / "geometry.toml").write_text(params.dumps_tables(tables))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("peaks", "prepare"))
    p.add_argument("preset", choices=tuple(PRESETS))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--n", type=int, default=41, help="voxels across the disk (default 41: about 1,300 voxels)")
    p.add_argument("--cut", type=float, default=4, help="segmentation threshold on raw counts (0N: 1)")
    p.add_argument("--pixels-in-spot", type=int, default=3, help="smallest group kept (0N: 1)")
    args = p.parse_args()
    utils.setup(2)
    BEGIN = perf_counter()
    from threading import Thread

    Thread(target=memory_guard, daemon=True).start()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action == "peaks":
        peaks(args.preset, args.n, args.work)
    else:
        prepare(args.preset, args.n, args.work, args.cut, args.pixels_in_spot)
