"""Error bars with photons shared between overlapping windows, on the fine-frame indexer study.

python -m tests.unit.refine.study_overlap WORK LABEL [LABEL ...]

For each fitted start (study_index's files in WORK) compute three covariances of the integrated moments, all at
the saved final linearisation, and score each against the truth with study_index's own measurement code:

- ``weighted``: H^+, the inverse normal of the working weights (what study_index reports);
- ``diagonal``: the sandwich H^+ (sum_k A_k^T W_k V_kk W_k A_k) H^+ with each window's own plug-in covariance
  (rf-sandwich-floor, what the refiner now reports);
- ``full``: the same with the covariance between windows that share cells (rf-box-cov): each cell p with raw count
  N_p adds a_kp a_lp^T / N_p to windows k and l, so the middle term is sum_p g_p g_p^T / N_p, g_p = sum_k
  A_k^T W_k a_kp.
"""

from __future__ import annotations

import argparse
import json
import shutil
from itertools import groupby
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from anri import utils
from anri.geom.detector import det_to_lab
from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import moments, reading, report


def log(msg):
    print(f"{perf_counter() - BEGIN:8.2f}s {msg}", flush=True)


@jax.jit
def _slots(block, geom, grid, reach2):
    """reading._read_block up to the per-window terms: window ids [c, M] and unweighted feature sums a [c, M, 5]."""
    slow, fast, omega, value, count = block
    origin, edge, keys, table, centre, whitener = grid
    g, v = moments.cell_readings(slow, fast, omega, value, geom)
    det = (geom["det_trans"], geom["beam_cen_shift"], geom["x_distance_shift"])
    ray = jax.vmap(det_to_lab, (0, 0, None, None, None))(slow, fast, *det)
    xyz = jnp.clip(jnp.floor((g - origin) / edge + 1), 0, reading._SIDE - 1).astype(jnp.int64)
    key = reading._key(xyz, reading.branch_of(ray, geom))
    pos = jnp.minimum(jnp.searchsorted(keys, key), keys.size - 1)
    ids = jnp.where((keys[pos] == key)[:, None], table[pos], -1)
    safe = jnp.maximum(ids, 0)
    terms = jax.vmap(jax.vmap(reading._terms, (None, None, None, 0, 0, None)), (0, 0, 0, 0, 0, None))(
        g, v, count, centre[safe], whitener[safe], reach2)
    return ids, jnp.where((ids >= 0)[..., None], terms[..., :5], 0.0), count


@jax.jit
def _accumulate(meats, ids, a, count, bt):
    """Add one block's cells: per-window (diagonal) and shared (full) middle terms."""
    h = jnp.einsum("cmf,cmfj->cmj", a, bt[jnp.maximum(ids, 0)])  # A_k^T W_k a_kp for each slot
    inv = jnp.where(count > 0, 1 / jnp.where(count > 0, count, 1), 0.0)
    g = h.sum(axis=1)
    diag, full = meats
    diag = diag + jnp.einsum("cmi,cmj,c->ij", h, h, inv)
    full = full + jnp.einsum("ci,cj,c->ij", g, g, inv)
    return diag, full


def run(work, label):
    from tests.unit.refine import study_index

    with np.load(work / f"{label}_frozen.npz") as saved:
        operator = {k: saved[k] for k in saved.files if k not in ("anchor", "precision")}
        anchor, metric = saved["anchor"], saved["precision"]
    with np.load(work / f"{label}_windows.npz") as win:
        wrow, wbranch = win["row"], win["branch"]
    n = len(anchor)
    dim = 16 * n
    log(f"{label}: {len(metric)} windows, {dim} moment coordinates")
    with float64():
        cov = report.covariance(operator, anchor, metric)
        hinv = cov["matrix"]
        op = refmap._arrays(operator)
        bt = np.zeros((len(metric), 5, dim))
        for lo, a in report._responses(op, jnp.asarray(anchor), np.asarray(operator["nbr"])):
            rows = a.shape[0] // 5
            dense = a.toarray().reshape(rows, 5, dim)
            bt[lo : lo + rows] = metric[lo : lo + rows] @ dense  # W_k A_k
        bt = jax.device_put(bt)
        start = study_index.initial(work, label)
        geom = start["geom"]
        geo = {k: jnp.asarray(geom[k], jnp.float64) for k in ("det_trans", "beam_cen_shift", "x_distance_shift",
                                                               "k_in_lab", "pol_factor", "wavelength")}
        geo["frame"] = {k: jnp.asarray(geom["frame"][k], jnp.float64) for k in ("R_L", "R_A")}
        n_rows = len(start["scan"]["omega"])
        bounds = np.searchsorted(wrow, np.arange(n_rows + 1))
        meats = (jnp.zeros((dim, dim)), jnp.zeros((dim, dim)))
        reach = study_index.OPTIONS["reach"]
        cells = 0
        for r, parts in groupby(reading._row_chunks(start["chunks"], n_rows), key=lambda t: t[0]):
            a, b = bounds[r : r + 2]
            if a == b:
                continue
            grid = jax.device_put(reading._row_grid(operator["centre"][a:b], operator["wcov"][a:b], wbranch[a:b], reach))
            # This small dense study needs all of a cell's slots simultaneously.
            ptr, ids = map(np.asarray, grid[3])
            width = np.diff(ptr).max()
            slot = ptr[:-1, None] + np.arange(width)
            table = np.where(slot < ptr[1:, None], ids[np.minimum(slot, len(ids) - 1)], -1)
            grid = (*grid[:3], jax.device_put(table), *grid[4:])
            for block in reading._cell_blocks(parts, 128):
                ids, terms, count = _slots(jnp.asarray(block), geo, grid, np.float64(reach**2))
                ids = jnp.where(ids >= 0, ids + a, -1)
                meats = _accumulate(meats, ids, terms, count, bt)
                cells += block.shape[1]
        diag, full = (np.asarray(m) for m in meats)
    log(f"{label}: {cells} cells read")
    out = {}
    original = work / f"{label}_cov.npz"
    backup = work / f"{label}_cov_weighted.npz"
    if not backup.exists():
        shutil.copy(original, backup)
    _, truth, truth_y = study_index.scan_results(work)
    # The library's estimate: 256 cell-level noise samples from the reader, through report.covariance.
    system = {"wrow": wrow, "wbranch": wbranch, "centre": operator["centre"], "wcov": operator["wcov"]}
    with float64():
        start = study_index.initial(work, label)
        _, _, noise = reading.map_statistics(start["chunks"], start["geom"], system, n_rows, reach, 4096, probes=256)
        probed = report.covariance(operator, anchor, metric, samples=noise)["matrix"]
    for name, matrix in (("weighted", hinv), ("diagonal", hinv @ diag @ hinv), ("full", hinv @ full @ hinv),
                         ("cell probes", probed)):
        np.savez(original, matrix=matrix, null=cov["null"], rank=cov["rank"])
        _, y, sd = study_index.measurements(work, label, truth, truth_y)
        valid = np.isfinite(y).all(axis=1) & np.isfinite(sd).all(axis=1)
        err = study_index.errors(y[valid], truth_y[valid])
        angle, sd_angle = np.linalg.norm(err[:, :3], axis=1), np.linalg.norm(sd[valid, :3], axis=1)
        rot = [np.sqrt(np.mean(angle**2)), np.sqrt(np.mean(sd_angle**2))]
        strain = [np.sqrt(np.mean(err[:, 3:] ** 2)), np.sqrt(np.mean(sd[valid, 3:] ** 2))]
        out[name] = {"rotation_rms_sd_ratio": [*rot, rot[0] / rot[1]], "strain_rms_sd_ratio": [*strain, strain[0] / strain[1]],
                     "voxels": int(valid.sum())}
        log(f"{label} {name}: " + json.dumps(out[name]))
    shutil.copy(backup, original)
    path = work / "overlap.json"
    doc = json.loads(path.read_text()) if path.exists() else {}
    doc[label] = out
    path.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("labels", nargs="+")
    args = p.parse_args()
    utils.setup(2)
    BEGIN = perf_counter()
    for lab in args.labels:
        run(args.work, lab)
