"""The outer iteration on the 317-population noisy bed: what rejects full steps, what remains, when to stop.

python -m tests.unit.refine.study_outer OUT.json

1. Per trial, the terms of rf-outer-split (from the solver's trace), the strength, the step fraction, whether the
   patches are held, and the raw, projected and tried steps' norms in whitened units.
2. At the final state, the scaled dense normal's spectrum and each mode's remaining undamped step in its own sd.
3. A stopping rule on each reported readout's change against its own error bar, replayed over the accepted steps
   (a study: the fit itself stops on rf-outer-stop), and the error over the predicted sd at chosen outer steps.

--quick (with --batch): no trace, spectrum or rule; seconds per outer step (render, inner solve), compile seconds,
peak device memory and chi2 per step, to compare the solver's render chunk sizes on the same draw.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from anri import utils
from anri.maths.utils import float64
from anri.refine import reading, solve
from tests.unit.refine import study_bed
from tests.unit.refine.bed import _map_inputs, _render_window, expected_cells
from tests.unit.refine.study_floor import readout_jacobian, sds


def main(out, batch=32, quick=False, steps=(11, 50)):
    study_bed.BEGIN = perf_counter()
    log = study_bed.log
    bed = _map_inputs(0, 21, 400, (-180, 180), 0.05)
    bed["window"] = _render_window(bed, 0.05)
    cells = list(study_bed.poisson(expected_cells(bed), 0))
    system = study_bed.make_catalogue(bed, 0.025, 6)
    stats, var = reading.map_statistics(iter(cells), bed["geom"], system, len(bed["omega"]), 6, 4096)
    trials = []
    compile_seconds: dict = {}

    def listen(event, duration, **_):
        if "compile" in event or "trace" in event or "lower" in event:
            compile_seconds[event] = compile_seconds.get(event, 0.0) + duration

    jax.monitoring.register_event_duration_secs_listener(listen)

    def trace(t):
        trials.append(t)
        log("trial " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.items() if k != "x"}))

    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    fit, frozen = solve._fit_catalogue(
        system, start, bed, bed["geom"], stats, var, None, begin=perf_counter(), report=log, reach=6, epsilon=0.1,
        tolerance=None, batch=batch, chunk=256, block_size=4096, delay=10, max_iter=2000, max_outer=50,
        trace=None if quick else trace)
    log(f"{fit['status']} after {len(fit['changes'])} outer steps")
    t = fit["timings"]
    memory = jax.devices()[0].memory_stats() or {}
    timing = {"batch": batch, "outer": t["outer"], "render": t["render"], "inner": t["inner"],
              "chi2": [float(c) for c in fit["chi2"]], "compile_seconds": compile_seconds,
              "peak_bytes": memory.get("peak_bytes_in_use"), "status": fit["status"]}
    log("timing " + json.dumps({k: v for k, v in timing.items() if k not in ("outer", "render", "inner", "chi2")}))
    if quick:
        out.write_text(json.dumps(timing, indent=1))
        return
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

    # The error over the predicted sd (the sandwich at the final state) at the end of chosen outer steps.
    taken = [tr for tr in trials if tr["change"] < 0]
    at_step = {}
    for k in steps:
        last = [i for i, tr in enumerate(taken) if tr["step"] <= k]
        if last:
            e = readouts[last[-1]] / sd
            at_step[str(k)] = {"accepted_index": last[-1], "rotation_rms_over_sd": float(np.sqrt(np.mean(e[:, :3] ** 2))),
                               "strain_rms_over_sd": float(np.sqrt(np.mean(e[:, 3:] ** 2))),
                               "error": list(study_bed.rms(readouts[last[-1]])),
                               "sd_rms": [float(np.sqrt(np.mean(np.sum(sd[:, :3] ** 2, 1)))),
                                          float(np.sqrt(np.mean(sd[:, 3:] ** 2)))]}
    rule["at_step"] = at_step
    log("at_step " + json.dumps(at_step))
    out.write_text(json.dumps({"trials": [{k: v for k, v in t.items() if k != "x"} for t in trials],
                               "final": final, "rule": rule, "status": fit["status"], "timing": timing,
                               "lambda": lam.tolist(), "mode_step_sd": step_sd.tolist()}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=32, help="the solver's lit entries per render chunk")
    p.add_argument("--quick", action="store_true", help="timing only: no trace, spectrum or rule")
    args = p.parse_args()
    utils.setup(2)
    with float64():
        main(args.out, args.batch, args.quick)
