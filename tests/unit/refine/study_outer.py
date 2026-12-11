"""The outer iteration on the 317-population noisy bed: what rejects full steps, what remains, when to stop.

python -m tests.unit.refine.study_outer OUT.json

1. Per trial, the terms of rf-outer-split (from the solver's trace), the strength, the step fraction, whether the
   patches are held, and the raw, projected and tried steps' norms in whitened units.
2. At the final state, the scaled dense normal's spectrum and each mode's remaining undamped step in its own sd.
3. A stopping rule on each reported readout's change against its own error bar, replayed over the accepted steps
   (a study: the fit itself stops on rf-outer-stop).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from scipy import linalg

from anri import utils
from anri.maths.utils import float64
from anri.refine import reading, solve
from tests.unit.refine import study_bed
from tests.unit.refine.bed import _map_inputs, _render_window, expected_cells
from tests.unit.refine.study_floor import readout_jacobian, sds


def main(out):
    study_bed.BEGIN = perf_counter()
    log = study_bed.log
    bed = _map_inputs(0, 21, 400, (-180, 180), 0.05)
    bed["window"] = _render_window(bed, 0.05)
    cells = list(study_bed.poisson(expected_cells(bed), 0))
    system = study_bed.make_catalogue(bed, 0.025, 6)
    stats, var = reading.map_statistics(iter(cells), bed["geom"], system, len(bed["omega"]), 6, 4096)
    trials = []

    def trace(t):
        trials.append(t)
        log("trial " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.items() if k != "x"}))

    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    fit, frozen = solve._fit_catalogue(
        system, start, bed, bed["geom"], stats, var, None, begin=perf_counter(), report=log, reach=6, epsilon=0.1,
        tolerance=None, batch=32, chunk=256, block_size=4096, delay=10, max_iter=2000, max_outer=50, trace=trace)
    log(f"{fit['status']} after {len(fit['changes'])} outer steps")
    operator, anchor, metric = frozen
    x = np.asarray(fit["x"])

    # 2. Spectrum and the undamped step at the final state.
    h = study_bed.coupled_normal(frozen)
    b = np.asarray(solve._rhs(operator, anchor, metric, jnp.asarray(stats), jnp.asarray(x), 256)).ravel()
    scale = 1 / np.sqrt(np.where(np.diag(h) > 0, np.diag(h), 1))
    lam, v = linalg.eigh(h * scale[:, None] * scale[None, :])
    keep = lam > lam[-1] * len(lam) * np.finfo(float).eps
    coords = v.T @ (b * scale)  # scaled gradient along each mode
    step_sd = np.where(keep, coords / np.sqrt(np.where(keep, lam, 1)), 0.0)  # each mode's undamped step in its sd
    gain = float(np.sum(step_sd**2))
    decades = {}
    for lo in range(-9, 1):
        sel = keep & (lam >= 10.0**lo) & (lam < 10.0 ** (lo + 1))
        if sel.any():
            decades[f"1e{lo}"] = {"modes": int(sel.sum()), "max_step_sd": float(np.abs(step_sd[sel]).max()),
                                  "gain": float(np.sum(step_sd[sel] ** 2))}
    final = {"modes": int(keep.sum()), "null": int((~keep).sum()), "lambda_min": float(lam[keep].min()),
             "below_1e-4": int((keep & (lam < 1e-4)).sum()), "undamped_gain": gain,
             "max_mode_step_sd": float(np.abs(step_sd).max()), "modes_above_0.1_sd": int((np.abs(step_sd) > 0.1).sum()),
             "decades": decades}
    log("final " + json.dumps(final))

    # 3. Each readout's change between accepted steps against its own error bar (sandwich at the final state).
    w = np.asarray(solve._whiten(jnp.asarray(var), jnp.asarray(stats), operator["centre"], operator["wcov"])[0])
    meat = w.swapaxes(1, 2) @ (w @ var @ w.swapaxes(1, 2)) @ w
    hinv = linalg.pinvh(h)
    g = study_bed.coupled_normal((operator, anchor, jnp.asarray(meat)))
    sd = sds(hinv @ g @ hinv, readout_jacobian(x, bed))  # [n, 9]: rotation (deg), strain (microstrain)
    accepted = [t["x"] for t in trials if t["change"] < 0]
    readouts = []
    with float64():
        for xk in accepted:
            phys = solve._read_physical(jnp.asarray(xk), jnp.ones_like(jnp.asarray(xk), bool))
            readouts.append(study_bed.readouts(phys, bed))
    readouts = np.asarray(readouts)
    ratios = np.abs(np.diff(readouts, axis=0)) / sd[None]
    worst = ratios.reshape(len(ratios), -1).max(axis=1)
    rule = {"worst_change_over_sd_per_step": worst.tolist()}
    stop = next((k + 1 for k, r in enumerate(worst) if r <= 0.1), None)
    if stop is not None:
        rule.update(stop_step=stop, error_at_stop=list(study_bed.rms(readouts[stop])),
                    error_final=list(study_bed.rms(readouts[-1])),
                    stop_to_final_over_sd=float(np.max(np.abs(readouts[-1] - readouts[stop]) / sd)))
    log("rule " + json.dumps({k: v for k, v in rule.items() if k != "worst_change_over_sd_per_step"}))
    out.write_text(json.dumps({"trials": [{k: v for k, v in t.items() if k != "x"} for t in trials],
                               "final": final, "rule": rule, "status": fit["status"],
                               "lambda": lam.tolist(), "mode_step_sd": step_sd.tolist()}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    utils.setup(2)
    with float64():
        main(args.out)
