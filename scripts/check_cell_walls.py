"""Audit cubic cell walls against a simulated disk. No truth is passed to the fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _edges(grid: np.ndarray, grain: np.ndarray, twin: np.ndarray) -> tuple:
    """Return each within-variant face once, including faces missing from the index."""
    by_site = {tuple(p): j for j, p in enumerate(grid)}
    if len(by_site) != len(grid):
        raise ValueError("use one entry per site in the simulation")
    edges = []
    for i, (x, y) in enumerate(grid):
        for point in ((x + 1, y), (x, y + 1)):
            j = by_site.get(point)
            if j is not None and grain[i] == grain[j] and twin[i] == twin[j]:
                edges.append((i, j))
    if not edges:
        raise ValueError("no within-variant edges")
    return tuple(np.asarray(edges, dtype=int).T)


def _auc(wall: np.ndarray, score: np.ndarray) -> float | None:
    """Area for a ranking of all wall and interior edges, with half credit for ties."""
    if not np.any(wall) or np.all(wall):
        return None
    unique, rank = np.unique(score, return_inverse=True)
    rank = rank.ravel()
    p = np.bincount(rank[wall], minlength=len(unique))
    q = np.bincount(rank[~wall], minlength=len(p))
    return float(p @ (np.cumsum(q) - q / 2) / (p.sum() * q.sum()))


def _project(x: np.ndarray, y: np.ndarray) -> float | None:
    """Projection of the estimated rotation differences onto the imposed ones."""
    total = np.sum(x * x)
    return float(np.sum(x * y) / total) if total > 0 else None


def _rms(x: np.ndarray) -> float | None:
    return float(np.sqrt(np.sum(x * x) / len(x))) if len(x) else None


def _compose(left: Rotation, *right: Rotation) -> Rotation:
    """Compose the rotations in order, including vectorised pairs."""
    for r in right:
        value = left * r
        if not isinstance(value, Rotation):
            raise TypeError("expected rotations")
        left = value
    return left


def _reduce(left: Rotation, right: Rotation, sym: Rotation) -> tuple:
    """Return a disorientation and the cubic representative attaining it."""
    pair = _compose(left.inv(), right).reduce(right=sym, return_indices=True)
    if not isinstance(pair, tuple):
        raise TypeError("expected rotation and symmetry indices")
    return pair[0], pair[2]


def _audit(
    grid: np.ndarray,
    grain: np.ndarray,
    twin: np.ndarray,
    cell: np.ndarray,
    truth: np.ndarray,
    at: np.ndarray,
    estimates: dict,
    threshold: float,
) -> tuple:
    """Use matched pairs for every estimate. All angles reported are in degrees."""
    sites = np.full(len(grid), -1, int)
    if len(at) != len(np.unique(at)) or np.any(at < 0) or np.any(at >= len(sites)):
        raise ValueError("each fitted population needs a distinct matching site")
    sites[at] = np.arange(len(at))
    i, j = _edges(grid, grain, twin)
    good = (sites[i] >= 0) & (sites[j] >= 0)
    wall = cell[i] != cell[j]
    summary = {
        "sites": len(grid),
        "matched": len(at),
        "edges": len(i),
        "walls": int(wall.sum()),
        "missing_edges": int((~good).sum()),
        "missing_walls": int((wall & ~good).sum()),
        "threshold_deg": float(threshold),
    }
    if not np.any(good):
        raise ValueError("no complete edges to audit")
    i, j, wall = i[good], j[good], wall[good]
    contact = np.column_stack((grain[i], twin[i], np.minimum(cell[i], cell[j]), np.maximum(cell[i], cell[j])))
    _, group, counts = np.unique(contact[wall], axis=0, return_inverse=True, return_counts=True)

    def contacts(jump: np.ndarray) -> np.ndarray:
        return np.bincount(group.ravel(), weights=jump[wall]) / counts

    sym = Rotation.create_group("O")
    real = Rotation.from_matrix(truth)
    _, key = _reduce(real[j], real[i], sym)
    target = np.degrees(_compose(real[i], sym[key], real[j].inv()).as_rotvec())
    angle = np.linalg.norm(target, axis=1)
    summary.update(
        contacts=len(counts),
        true_wall_deg=_rms(angle[wall]),
        true_inside_deg=_rms(angle[~wall]),
        true_contact_deg=_rms(contacts(angle)),
        true_auc=_auc(wall, angle),
        walls_below_or_equal=int((wall & (angle <= threshold)).sum()),
    )
    data = {"at": at, "grid": grid, "i": i, "j": j, "wall": wall, "truth": target, "angle": angle}
    for name, state in estimates.items():
        fit = Rotation.from_matrix(np.asarray(state, dtype=float))
        if len(fit) != len(at):
            raise ValueError("missing entries in estimate")
        # Score wall presence with symmetry reduction on the estimates alone.
        jump = np.degrees(_reduce(fit[sites[j]], fit[sites[i]], sym)[0].magnitude())
        # For vector differences transport the same crystal representatives as the truth.
        _, op = _reduce(fit, real[at], sym)
        aligned = _compose(fit, sym[op].inv())
        error = np.degrees(_compose(aligned, real[at].inv()).magnitude())
        bound = error[sites[i]] + error[sites[j]]
        delta = np.degrees(_compose(aligned[sites[i]], sym[key], aligned[sites[j]].inv()).as_rotvec())
        # Quaternion operations have absolute roundoff on the unit scale, also at tiny turns.
        if np.max(abs(jump - angle) - bound) > np.degrees(128 * np.finfo(float).eps):
            raise ArithmeticError("endpoint error bound failed")
        positive = jump > threshold
        tp = int(np.sum(wall & positive))
        small = angle < 3.0
        summary[name] = {
            "orientation_deg": _rms(error),
            "wall_auc": _auc(wall, jump),
            "true_positive": tp,
            "false_positive": int((~wall & positive).sum()),
            "false_negative": int((wall & ~positive).sum()),
            "true_negative": int((~wall & ~positive).sum()),
            "at_risk": int((abs(angle - threshold) <= bound).sum()),
            "above_missed": int((wall & ~positive & (angle > threshold)).sum()),
            "precision": tp / int(positive.sum()) if positive.any() else None,
            "recall": tp / int(wall.sum()) if wall.any() else None,
            "wall_jump_rmse_deg": _rms((jump - angle)[wall]),
            "interior_jump_deg": _rms(jump[~wall]),
            "contact_jump_rmse_deg": _rms(contacts(jump - angle)),
            "wall_vector_rmse_deg": _rms((delta - target)[wall]),
            "wall_slope": _project(target[wall], delta[wall]),
            "pitch_slope": _project(target[small], delta[small]),
            "pitch_edges": int(small.sum()),
            "pitch_vector_rmse_deg": _rms((delta - target)[small]),
        }
        data[name + "_vector"] = delta
        data[name + "_jump"] = jump
        data[name + "_error"] = error
    return summary, data


def _run(simulation: str, estimates: str, destination: str) -> None:
    """Match by integer site coordinates. Write only new validation files."""
    with np.load(simulation, allow_pickle=False) as t, np.load(estimates, allow_pickle=False) as f:
        ids = {tuple(v): j for j, v in enumerate(t["grid"])}
        at = np.array([ids[tuple(point)] for point in f["grid"]], dtype=int)
        states = {key: f[key] for key in ("index", "refined") if key in f}
        summary, data = _audit(
            t["grid"], t["grain"], t["twin"], t["cell"], t["orientation"], at, states, float(t["frame_deg"])
        )
    info = json.dumps(summary, indent=2, allow_nan=False)
    prefix = Path(destination)
    if prefix.with_suffix(".json").exists() or prefix.with_suffix(".npz").exists():
        raise FileExistsError(destination)
    with prefix.with_suffix(".npz").open("xb") as h:
        np.savez_compressed(h, **data)
    with prefix.with_suffix(".json").open("x") as h:
        h.write(info + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation", help="reference truth.npz")
    parser.add_argument("estimates", help="NPZ with grid and indexed or refined rotations")
    parser.add_argument("destination", help="prefix for new JSON and NPZ score files")
    args = parser.parse_args()
    _run(args.simulation, args.estimates, args.destination)
