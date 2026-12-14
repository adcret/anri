"""Experimental reference orientations for the zero-spread undeformed phantom.

Run python -m tests.unit.refine.study_pooled INPUT_populations.h5 OUTPUT_populations.h5.
Feed the new populations file to the ordinary rendered refiner. No truth file is read.
"""

from __future__ import annotations

import shlex
import sys
from datetime import datetime
from pathlib import Path

import h5py
import jax
import numpy as np
from scipy.spatial import KDTree

from anri import utils
from anri.crystal import lattice, orientation, structure
from anri.io import provenance
from anri.maths import rotation
from anri.maths.utils import float64
from anri.refine import moments, reading, start


def _groups(indexed, basis, radius):
    """Align the equivalents of all entries within radius degrees of each seed."""
    ops = orientation.laue_rotations(structure.symmetry_matrices(indexed["space_group"]), basis)
    u = np.linalg.inv(indexed["ubi"]) @ np.linalg.inv(basis)
    labels = np.full(len(u), -1)
    means = []
    align = jax.jit(orientation.closest_equivalent)
    average = jax.jit(rotation.mean_rotation)
    for i in range(len(u)):
        if labels[i] >= 0:
            continue
        aligned, angle = align(u[i], u, ops)
        group = (labels < 0) & (np.asarray(angle) < np.radians(radius))
        labels[group] = len(means)
        means.append(np.asarray(average(aligned, group.astype(float))))
    return labels, np.stack(means)


def _pool(indexed, basis, means, gate, log):
    """Accumulate the two sides of rf-pooled-start by reflection in one sparse pass."""
    scan = indexed["scan"]
    b = scan["hkls"] @ basis.T
    predicted = (means @ b.T).swapaxes(1, 2).reshape(-1, 3)
    tree = KDTree(predicted)
    limits = gate * np.linalg.norm(predicted, axis=1)
    sums = np.zeros((4, len(predicted)))
    chunks = reading._row_chunks(indexed["chunks"], len(scan["omega"]))
    blocks = 0
    for blocks, block in enumerate(reading._cell_blocks(chunks, 65536), 1):
        g, w = jax.device_get(moments.cell_readings(*block[:4], indexed["geom"]))
        distance, idx = tree.query(g)
        weight = np.where(distance <= limits[idx], w, 0)
        sums[0] += np.bincount(idx, weight, len(predicted))
        for k in range(3):
            sums[k + 1] += np.bincount(idx, weight * g[:, k], len(predicted))
    data = sums.reshape(4, len(means), len(b))
    gram = b.T @ (data[0, :, :, None] * b)
    log(f"{blocks} cell blocks, Gram condition numbers {np.linalg.cond(gram)}")
    a = (data[1:].transpose(1, 0, 2) @ b) @ np.linalg.inv(gram)
    if np.any(np.linalg.det(a) <= 0):
        raise ValueError("Invalid pooled deformation")
    left, _, right = np.linalg.svd(a)
    return left @ right


def _seed(source, out, log):
    radius, gate = 2.0, 0.012
    log, lines = provenance.recorder(log)
    indexed = start.from_index(source, detector_support=True)
    basis = structure.B_matrix(indexed["lattice"])
    labels, means = _groups(indexed, basis, radius)
    log(f"Group sizes {np.bincount(labels)}")
    fitted = _pool(indexed, basis, means, gate, log)
    log(f"Changes in degrees {np.degrees(rotation.rotation_angle(fitted @ means.transpose(0, 2, 1)))}")
    with np.load(source.with_name(source.stem + "_entries.npz")) as archive:
        entries = dict(archive)
    u = fitted[labels]
    entries.update(ubi=np.asarray(lattice.U_B_to_UBI(u, basis)), sig_rot=np.zeros(len(u)))
    with h5py.File(source) as src, h5py.File(out, "x") as dest:
        for name in src:
            if name != "provenance":
                src.copy(name, dest)
        dest.attrs.update(src.attrs)
        present = dest["present"][()].astype(bool)
        orientations = dest["U_pop"][()]
        orientations[present] = u
        dest["U_pop"][...] = orientations
        dest["spread"][...] = 0.0
        dest["pooled_group"] = labels
        provenance.write_provenance(
            dest,
            "populations",
            str(source),
            {"radius_deg": radius, "gate": gate, "spread": 0.0},
            {"sparsefile": indexed["sparsefile"]},
            shlex.join([sys.executable, *sys.argv]),
        )
    with out.with_name(out.stem + "_entries.npz").open("xb") as file:
        np.savez(file, **entries)
    log(f"Wrote {out} and its entries")
    provenance.write_results(str(out), {"groups": len(means), "populations": len(labels)})
    provenance.write_log(str(out), lines)


if __name__ == "__main__":
    utils.setup(2)
    with float64():
        _seed(Path(sys.argv[1]), Path(sys.argv[2]), lambda msg: print(datetime.now().isoformat(), msg, flush=True))
