"""Error bars against the weights' floor, on the 29-voxel bed (8 Poisson draws).

python -m tests.unit.refine.study_floor OUT.json [--scale 1 0]

For each floor scale s (weights W = (V + s^2 F)^+, V the plug-in counting covariance, F the one-count floor),
fit every draw and compare three error bars with the scatter over the draws:
``weighted``, the inverse coupled normal H^+ (what the refiner reported); ``sandwich``,
H^+ A^T W V W A H^+ (the covariance of this estimator under the counting variance, rf-stop-col).
Also reports chi2 per degree of freedom under W and under V.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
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


@partial(jax.jit, static_argnames="scale")
def _whiten_scaled(var, stats, centre, wcov, scale):
    """solve._whiten with the floor multiplied by scale; an all-zero window gets zero weight."""
    counts = stats[:, 0]
    c0 = jnp.nanmedian(jnp.where(counts > 0, var[:, 0, 0] / jnp.where(counts > 0, counts, 1), jnp.nan))
    c0 = jnp.where(jnp.isfinite(c0) & (c0 > 0), c0, 1.0)
    t = jnp.sqrt(wcov[:, 0, 0]) / jnp.linalg.norm(centre, axis=1)
    floor_sd = scale * c0 * jnp.stack((jnp.ones_like(t), t, t, t, 2 * t**2), axis=1)
    idx = jnp.arange(5)
    sigma = var.at[:, idx, idx].add(floor_sd**2)
    diag = sigma[:, idx, idx]
    sd = jnp.sqrt(jnp.where(diag > 0, diag, 1.0))
    lam, u = jnp.linalg.eigh(sigma / sd[:, :, None] / sd[:, None, :])
    keep = (lam >= 1e-12 * lam[:, -1:]) & (lam > 0) & (diag.max(axis=1, keepdims=True) > 0)
    w = jnp.where(keep, jax.lax.rsqrt(jnp.where(keep, lam, 1)), 0)[:, :, None] * u.swapaxes(1, 2) / sd[:, None, :]

    def project():
        q, _ = jnp.linalg.qr((sd[:, :, None] * u)[:, :, ::-1])
        q = q * keep[:, None, ::-1]
        return (w @ q) @ q.swapaxes(1, 2)

    return jax.lax.cond(jnp.all(keep), lambda: w, project), (~keep).sum(axis=1)


def readout_jacobian(x, bed):
    """Centred differences of the nine readouts (study_bed.predicted), per population: [n, 16, 9]."""
    n = len(x)
    delta = np.cbrt(np.finfo(float).eps) * np.maximum(1, np.abs(x))
    perturbed = np.concatenate(
        [x[:, None, :] + sign * np.eye(16)[None, :, :] * delta[:, None, :] for sign in (1, -1)], axis=1
    ).reshape(-1, 16)
    phys = solve._read_physical(perturbed, np.ones_like(perturbed, bool))
    truth = {key: np.repeat(bed[key], 32, axis=0) for key in ("true_rotation", "true_strain")}
    values = study_bed.readouts(phys, truth).reshape(n, 32, 9)
    return (values[:, :16] - values[:, 16:]) / (2 * delta[:, :, None])


def sds(cov, jac):
    n = len(jac)
    out = np.empty((n, 9))
    for k in range(n):
        ix = slice(16 * k, 16 * k + 16)
        out[k] = np.sqrt(np.maximum(0, np.einsum("ia,ij,ja->a", jac[k], cov[ix, ix], jac[k])))
    return out


def main(out, scales, bound):
    study_bed.BEGIN = BEGIN
    bed = _map_inputs(0, 7, 400, (-90, 90), 0.05)
    bed["window"] = _render_window(bed, 0.05)
    cells = list(expected_cells(bed))
    system = study_bed.make_catalogue(bed, 0.025, 6)
    draws = [list(study_bed.poisson(iter(cells), seed)) for seed in range(8)]
    stats_var = [reading.map_statistics(iter(d), bed["geom"], system, len(bed["omega"]), 6, 4096) for d in draws]
    result = json.loads(out.read_text()) if out.exists() else {}
    if bound:
        # Best attainable precision: weights from the true Poisson covariance of the expected light, at the
        # first draw's final linearisation. No noise enters these weights, so H^+ is this estimator's covariance.
        stats_e, var_e = reading.map_statistics(iter(cells), bed["geom"], system, len(bed["omega"]), 6, 4096)
        fit, frozen = study_bed.fit(bed, system, iter(draws[0]), 6)
        operator, anchor, metric = frozen
        w = _whiten_scaled(jnp.asarray(var_e), jnp.asarray(stats_e), operator["centre"], operator["wcov"], 0.0)[0]
        h_opt = study_bed.coupled_normal((operator, anchor, w.swapaxes(1, 2) @ w))
        stats, var = stats_var[0]
        w = np.asarray(solve._whiten(jnp.asarray(var), jnp.asarray(stats), operator["centre"], operator["wcov"])[0])
        meat = w.swapaxes(1, 2) @ (w @ var_e @ w.swapaxes(1, 2)) @ w
        h = study_bed.coupled_normal(frozen)
        hinv = linalg.pinvh(h)
        jac = readout_jacobian(np.asarray(fit["x"]), bed)
        floor_sd = sds(hinv @ study_bed.coupled_normal((operator, anchor, jnp.asarray(meat))) @ hinv, jac)
        optimal_sd = sds(linalg.pinvh(h_opt), jac)
        table = {}
        for label, ix in study_bed.groups(bed):
            table[label] = {
                name: {"floor_weights": float(np.sqrt(np.mean(floor_sd[ix][:, cols] ** 2))),
                       "optimal_weights": float(np.sqrt(np.mean(optimal_sd[ix][:, cols] ** 2)))}
                for name, cols in (("rotation", slice(0, 3)), ("strain", slice(3, 9)))
            }
            study_bed.log(f"bound grain {label}: " + json.dumps(table[label]))
        result["bound"] = table
        out.write_text(json.dumps(result, indent=1))
    for scale in scales:
        solve._whiten = partial(_whiten_scaled, scale=float(scale))
        errors, weighted, sandwich, chi = [], [], [], []
        for seed, (stats, var) in enumerate(stats_var):
            fit, frozen = study_bed.fit(bed, system, iter(draws[seed]), 6)
            if not fit["converged"]:
                raise RuntimeError(f"scale {scale} seed {seed}: {fit['status']}")
            operator, anchor, metric = frozen
            w = np.asarray(solve._whiten(jnp.asarray(var), jnp.asarray(stats), operator["centre"], operator["wcov"])[0])
            meat = w.swapaxes(1, 2) @ (w @ var @ w.swapaxes(1, 2)) @ w  # W V W per window
            h = study_bed.coupled_normal(frozen)
            g = study_bed.coupled_normal((operator, anchor, jnp.asarray(meat)))
            hinv = linalg.pinvh(h)
            jac = readout_jacobian(np.asarray(fit["x"]), bed)
            weighted.append(sds(hinv, jac))
            sandwich.append(sds(hinv @ g @ hinv, jac))
            errors.append(study_bed.readouts(fit, bed))
            r = np.asarray(fit["residual"])  # whitened residual, w (prediction - data)
            dof = r.size - 16 * len(anchor)
            # Under V: whitened residual's covariance is w V w^T; its trace is the expectation of chi2_W.
            chi.append([float(np.sum(r**2) / dof), float(np.trace(w @ var @ w.swapaxes(1, 2), axis1=1, axis2=2).sum() / r.size)])
            study_bed.log(f"scale {scale} seed {seed}: rms {study_bed.rms(errors[-1])}, chi2/dof {chi[-1][0]:.4f}")
        errors, weighted, sandwich = map(np.asarray, (errors, weighted, sandwich))
        scatter = errors.std(axis=0, ddof=1)
        table = {}
        for label, ix in study_bed.groups(bed):
            def pool(a, cols):
                return float(np.sqrt(np.mean(a[..., ix, :][..., cols] ** 2)))

            row = {}
            for name, cols in (("rotation", slice(0, 3)), ("strain", slice(3, 9))):
                row[name] = {
                    "scatter": pool(scatter, cols),
                    "rms_error": pool(errors, cols),
                    "bias": pool(errors.mean(axis=0), cols),
                    "weighted": pool(weighted, cols),
                    "sandwich": pool(sandwich, cols),
                }
            table[label] = row
            study_bed.log(f"scale {scale} grain {label}: " + json.dumps(row))
        result[str(scale)] = {"table": table, "chi2": chi}
        out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--scale", type=float, nargs="*", default=[1.0, 0.0])
    p.add_argument("--bound", action="store_true", help="also the precision with expected-light weights")
    args = p.parse_args()
    utils.setup(2)
    BEGIN = perf_counter()
    with float64():
        main(args.out, args.scale, args.bound)
