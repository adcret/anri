"""Profile the first frozen map, recover its CG Ritz modes, and time the seed-zero fit.

Run as ``python -m tests.unit.refine.study_solver --n 21 --directory DIR --task fit --output FILE``.
Use an empty directory to generate the study's fixed seed-zero and noiseless readings. The
profile and kernels tasks reuse them. The seed and control tasks can run the two fits separately.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg, sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from anri import utils
from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import reading, solve
from tests.unit.refine import study_bed as study


def inputs(n, directory):
    angle = 90 if n == 7 else 180
    bed = study._map_inputs(0, n, 400, (-angle, angle), 0.05)
    bed["window"] = study._render_window(bed, 0.05)
    path = directory / f"solver-bed-{n}.npz"
    if path.exists():
        with np.load(path) as arrays:
            return (
                bed,
                {key: arrays[key] for key in arrays if not key.startswith("data_")},
                [arrays["data_" + key] for key in ("stats", "var", "expected", "evar")],
            )
    system = study.make_catalogue(bed, 0.025, 6)
    with ExitStack() as stack:
        sweeps = []
        for cells in study.expected_cells(bed):
            file = stack.enter_context(TemporaryFile())
            np.savez(file, *cells)
            sweeps.append(file)
        photons = 0

        def counts():
            nonlocal photons
            for cells in study.poisson(study.stored_chunks(sweeps), 0):
                photons += cells[-1].sum()
                yield cells

        args = bed["geom"], system, len(bed["dty"]), 6, 4096
        stats, var = reading.map_statistics(counts(), *args)
        expected, evar = reading.map_statistics(study.stored_chunks(sweeps), *args)
    np.savez(path, **system, data_stats=stats, data_var=var, data_expected=expected, data_evar=evar)
    study.log(f"{photons} seed-zero photons, saved {path}")
    return bed, system, (stats, var, expected, evar)


def timed(name, fn, *args):
    """Report separate cold and median warmed, synchronised product times."""
    seconds = []
    for _ in range(5):
        start = perf_counter()
        result = jax.block_until_ready(fn(*args))
        seconds.append(perf_counter() - start)
    study.log(f"{name} cold {seconds[0]:.4f} s, warm {np.median(seconds[1:]):.6f} s")
    return result


@jax.jit
def streaming(x, anchor, system, metric):
    y = refmap._forward(x, anchor, system, 256)
    return refmap._accumulate(solve._mv(metric, y), anchor, system, len(x), None, 256)


def describe(mode, blocks, bed):
    """Local-block energy fractions for V, skew(D), sym(D), E, with their cross terms excluded."""
    d = mode[:, 1:10].reshape(-1, 3, 3)
    skew = (d - d.swapaxes(1, 2)) / 2
    parts = np.zeros((4, *mode.shape))
    parts[0, :, 0] = mode[:, 0]
    parts[1, :, 1:10] = skew.reshape(-1, 9)
    parts[2, :, 1:10] = (d - skew).reshape(-1, 9)
    parts[3, :, 10:] = mode[:, 10:]
    energy = np.einsum("fpi,pij,fpj->f", parts, blocks, parts)
    energy /= energy.sum()
    # Correlation of the dominant physical component over same-grain single-pitch pairs.
    coords = np.column_stack(
        (mode[:, 0], skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0], (d - skew).reshape(-1, 9), -mode[:, 10:] / 2)
    )
    names = [
        "V",
        "rx",
        "ry",
        "rz",
        *[f"symD{i}{j}" for i in "xyz" for j in "xyz"],
        *["e" + s for s in ("xx", "yy", "zz", "yz", "xz", "xy")],
    ]
    fields = [slice(0, 1), slice(1, 4), slice(4, 13), slice(13, 19)]
    ix = np.arange(len(names))[fields[np.argmax(energy)]]
    col = ix[np.argmax((coords[:, ix] ** 2).sum(axis=0))]
    v = coords[:, col]
    a, b = cKDTree(bed["pos"]).query_pairs(1.01, output_type="ndarray").T
    same = bed["grain"][a] == bed["grain"][b]
    a, b = a[same], b[same]
    inner = np.bincount(np.r_[a, b], minlength=len(v)) == 4
    corr = 2 * (v[a] @ v[b]) / (v[a] @ v[a] + v[b] @ v[b])
    return {
        "local_fraction": energy.round(4).tolist(),
        "component": names[col],
        "neighbour_corr": round(corr, 4),
        "interior_power": round(np.sum(v[inner] ** 2) / (v @ v), 4),
        "interior_area": round(inner.mean(), 4),
    }


def spectrum(normal, rhs, blocks, bed, steps):
    """PCG is Lanczos in local-block units. In x coordinates q_i = (-1)^i z_i/sqrt(r_i.z_i).

    Eliminating p_i from the CG residual and search-direction recurrences gives the tridiagonal
    with diagonal 1/alpha_i + beta_(i-1)/alpha_(i-1) and off-diagonal sqrt(beta_i)/alpha_i.
    Recombining the q's returns the Ritz vectors in the physical integrated-moment coordinates.
    """
    matrix = sparse.csr_matrix(normal)
    inv = np.linalg.inv(blocks)
    r = rhs.copy()
    p = z = (inv @ r[..., None])[..., 0]
    rz = np.vdot(r, z)
    alpha, beta = [], []
    basis = np.empty((steps, r.size))
    for i in range(steps):
        basis[i] = (-1) ** i * z.ravel() / np.sqrt(rz)
        ap = (matrix @ p.ravel()).reshape(p.shape)
        a = rz / np.vdot(ap, p)
        r -= a * ap
        z = (inv @ r[..., None])[..., 0]
        rz_new = np.vdot(r, z)
        b = rz_new / rz
        p = z + b * p
        rz = rz_new
        alpha.append(a)
        beta.append(b)
    alpha, beta = np.array(alpha), np.array(beta)
    diag = 1 / alpha
    diag[1:] += beta[:-1] / alpha[:-1]
    off = np.sqrt(beta[:-1]) / alpha[:-1]
    low, vectors = linalg.eigh_tridiagonal(diag, off, select="i", select_range=(0, 2))
    high = linalg.eigvalsh_tridiagonal(diag, off, select="i", select_range=(steps - 1, steps - 1))[0]
    study.log(f"Ritz ({steps} PCG steps) {low} ... {high:.7g}; condition >= {high / low[0]:.6g}")
    for value, vector in zip(low, vectors.T):
        mode = (vector @ basis).reshape(rhs.shape)
        bm = (blocks @ mode[..., None])[..., 0]
        err = (matrix @ mode.ravel()).reshape(mode.shape) - value * bm
        residual = np.sqrt(np.einsum("pi,pij,pj->", err, inv, err) / np.vdot(mode, bm))
        study.log(f"Ritz {value:.6g}, abs residual {residual:.3g}, {describe(mode, blocks, bed)}")
    # A finite CG history can miss the bottom of the spectrum. Check its lower endpoint with
    # independent inverse iteration in the same local-block units (study-sized matrices only).
    root = np.linalg.cholesky(blocks)
    factor = linalg.cho_factor(normal.T, lower=True, overwrite_a=True)

    def inverse_action(v):
        y = (root @ v.reshape(-1, 16, 1)).ravel()
        y = linalg.cho_solve(factor, y, check_finite=False).reshape(-1, 16, 1)
        return (root.swapaxes(1, 2) @ y).ravel()

    op = sparse.linalg.LinearOperator(matrix.shape, matvec=inverse_action, dtype=float)
    values, vectors = sparse.linalg.eigsh(op, k=3, which="LA", v0=basis[0], tol=1e-10)
    for inv_value, vector in zip(values[::-1], vectors.T[::-1]):
        mode = np.linalg.solve(root.swapaxes(1, 2), vector.reshape(-1, 16, 1))[..., 0]
        bm = (blocks @ mode[..., None])[..., 0]
        err = (matrix @ mode.ravel()).reshape(mode.shape) - bm / inv_value
        residual = np.sqrt(np.einsum("pi,pij,pj->", err, inv, err) / np.vdot(mode, bm))
        study.log(
            f"shift-invert {1 / inv_value:.7g}, abs residual {residual:.3g}, "
            f"max/value {high * inv_value:.5g}, {describe(mode, blocks, bed)}"
        )


def profile(bed, system, data):
    n = len(bed["grain"])
    op = refmap._arrays(system)
    order = np.argsort((system["nbr"] >= 0).sum(axis=1), kind="stable")
    op = {**op, **{k: op[k][order] for k in ("centre", "wcov", "nbr")}}
    w = solve.whiteners(data[1][order], data[0][order], op["centre"], op["wcov"])
    m = w.swapaxes(1, 2) @ w
    anchor = jnp.zeros((n, 15))
    x = jnp.zeros((n, 16)).at[:, 0].set(1)
    y = timed("forward", refmap._forward, x, anchor, op, 256)
    my = timed("metric", jax.jit(solve._mv), m, y)
    timed("transpose", refmap._accumulate, my, anchor, op, n, None, 256)
    timed("normal", streaming, x, anchor, op, m)
    blocks = refmap.normal_blocks(anchor, op, n, m, 256)
    rhs = solve._rhs(op, anchor, m, data[0][order], x, 256)
    gram = study.coupled_normal((op, anchor, m))
    study.log(f"CG spectrum, {np.count_nonzero(gram)} nonzero Gram entries")
    spectrum(gram, np.asarray(rhs), np.asarray(blocks), bed, 2000 if n > 100 else 358)


@jax.jit
def cached_normal(x, cache, metric):
    def forward(v):
        return refmap._cached_forward(v, cache)

    return jax.linear_transpose(forward, x)(solve._mv(metric, forward(x)))[0]


def initial_cache(bed, system, data):
    op = refmap._arrays(system)
    cap = 256 << 20
    indices = refmap._pair_indices(system["nbr"], cap, 256)
    n = len(bed["pos"])
    anchor = jnp.zeros((n, 15))
    cache = refmap._pair_cache(op, anchor, *indices)
    x = jnp.asarray(np.random.default_rng(42).normal(size=(n, 16)))
    w = solve.whiteners(data[1], data[0], op["centre"], op["wcov"])
    return op, anchor, cache, x, w.swapaxes(1, 2) @ w, indices


def render_batches(bed, system):
    """Time the current renderer on up to 2,048 sources from the central scan row."""
    i = len(bed["dty"]) // 2
    in_row = system["src"][system["row"] == i]
    ids = in_row[np.linspace(0, len(in_row) - 1, min(2048, len(in_row)), dtype=int)]
    row = {"src": ids, "row": np.zeros_like(ids)}
    source = jax.device_put({k: system[k] for k in ("pop", "g0", "branch", "refl")})
    entries = {**bed["entries"], "ubi": bed["reference_ubi"], "density": np.ones(len(bed["pos"]))}
    entries, hkls, f2 = solve._phase_jax(entries, bed["hkls"], bed["f2"])
    args = source, entries, hkls, f2, jax.device_put(bed["geom"]), bed["window"], bed["det_shape"]
    reference = None
    for batch in (32, 16, 8, 64, 128):
        plan = solve._render_plan(row, bed["omega"][i : i + 1], bed["dty"][i : i + 1], batch)
        values = timed(f"{len(ids)} lit entries, batch {batch}", solve._render_lit, plan, *args)
        if reference is None:
            reference = values
        else:
            differences = [float(jnp.max(abs(a - b))) for a, b in zip(values, reference)]
            study.log(f"max absolute mass, mean, covariance differences {differences}")


def kernels(bed, system, data):
    """Time the grouped triangular solves separately and inspect optimized programs outside the measurement."""
    op, anchor, cache, x, metric, indices = initial_cache(bed, system, data)
    members, (ids, row, col), slots, tiles = solve._domain_plan(system, indices, len(x), 256 << 20)
    lower, scale = jax.block_until_ready(solve._domain_factor(cache, metric, members, slots, tiles))
    factors = jax.device_put((row, col, solve._inverse_blocks(lower, scale, ids)))
    timed("domain inverse", jax.jit(solve._apply_domains), x, factors)
    timed("cached normal", cached_normal, x, cache, metric)
    order = np.argsort((system["nbr"] >= 0).sum(axis=1), kind="stable")
    ordered = {**op, **{k: op[k][order] for k in ("centre", "wcov", "nbr")}}
    timed("streaming normal", streaming, x, anchor, ordered, metric[order])
    inverse = jnp.zeros((len(x), 16, 16))
    for fn, args in [
        (cached_normal, (x, cache, metric)),
        (solve._solve_cached, (cache, metric, data[0], x, inverse, factors, 0.1, 10, 2000)),
    ]:
        program = fn.lower(*args).compile().as_text()
        study.log(f"{fn.__name__} optimized HLO {len(program.splitlines())} lines, {len(program.encode())} bytes")


def fit(bed, system, data, cap, *, control=False, batch=32):
    start = {**bed["entries"], "ubi": bed["reference_ubi"]}
    result, frozen = solve._fit_catalogue(
        system,
        start,
        bed,
        bed["geom"],
        *data,
        None,
        begin=perf_counter(),
        report=study.log,
        reach=6,
        epsilon=0.1,
        tolerance=None,
        batch=batch,
        chunk=256,
        block_size=4096,
        delay=10,
        max_iter=2000,
        max_outer=50,
        cache_bytes=cap,
    )
    jax.block_until_ready(result["residual"])
    study.log(
        f"{result['status']}, {sum(result['timings']['outer']):.3f}s outer, "
        f"PCG {[d['iterations'] for d in result['pcg']]}, "
        f"{np.count_nonzero(result['flagged'])} flagged, peak {study.peak_gib():.3f} GiB"
    )
    if not control and (not result["converged"] or np.any(result["flagged"])):
        raise RuntimeError(result["status"])
    return result, frozen


def direct_step(operator, anchor, metric, rhs, x, *_):
    """Unpreconditioned reference for the two small disks. Factor the independent full normal."""
    normal = study.coupled_normal((operator, anchor, metric))
    dx = linalg.cho_solve(linalg.cho_factor(normal), np.asarray(rhs).ravel())
    return x + dx.reshape(x.shape), {
        "converged": np.bool_(True),
        "iterations": np.int32(0),
        "estimate_squared": np.float64(0),
    }


def compare_answers(result, other, frozen, bed, sd, label):
    delta = np.asarray(result["x"] - other["x"])
    y = refmap.forward(delta, frozen[1], frozen[0], 256)
    difference = study.readouts(result, bed) - study.readouts(other, bed)
    energy = np.sqrt(np.einsum("wi,wij,wj", y, frozen[2], y))
    study.log(
        f"{label} final difference: joint energy {energy:.6g}, "
        f"max physical component {np.max(abs(difference) / sd):.6g} coupled sd"
    )


def save(output, doc):
    if output:
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(doc, allow_nan=False) + "\n")
        temporary.replace(output)


def control_table(bed, system, data, output, doc):
    np.testing.assert_array_equal(doc["position_um"], bed["pos"])
    np.testing.assert_array_equal(doc["truth_strain_microstrain"], study.strains_microstrain(bed["true_strain"]))
    expected, _ = fit(bed, system, data[2:], 256 << 20, control=True, batch=doc.get("render_batch", 32))
    doc["noiseless_status"] = expected["status"]
    doc["noiseless_changes_sd"] = expected["changes_sd"].tolist()
    errors = np.asarray(doc["errors"])
    noiseless = study.readouts(expected, bed)
    if not expected["converged"] or np.any(expected["flagged"]):
        if np.all(np.isfinite(noiseless)):
            doc["noiseless_unconverged_rms_by_grain"] = {
                k: list(study.rms(noiseless[ix])) for k, ix in study.groups(bed)
            }
        noiseless = np.full_like(errors, np.nan)
    doc.update(study.noise_table(bed, noiseless, [errors], [np.asarray(doc["predicted_sd"])]))
    save(output, doc)


def run_fit(bed, system, data, output, task, batch):
    cap = 256 << 20
    op, a, cache, x, m, _ = initial_cache(bed, system, data)
    ac = timed("cached normal", cached_normal, x, cache, m)
    original = streaming(x, a, op, m)
    study.log(
        f"normal relative difference {float(jnp.linalg.norm(ac - original) / jnp.linalg.norm(original)):.3g}, "
        f"{np.count_nonzero(system['nbr'] >= 0)} pairs"
    )
    result, frozen = fit(bed, system, data[:2], cap, batch=batch)
    errors = study.readouts(result, bed)
    doc = {
        "position_um": bed["pos"].tolist(),
        "grain": bed["grain"].tolist(),
        "rotation_deg": Rotation.from_matrix(np.asarray(result["polar_rotation"])).as_rotvec(degrees=True).tolist(),
        "strain_microstrain": study.strains_microstrain(result["effective_strain"]).tolist(),
        "truth_rotation_deg": Rotation.from_matrix(bed["true_rotation"]).as_rotvec(degrees=True).tolist(),
        "truth_strain_microstrain": study.strains_microstrain(bed["true_strain"]).tolist(),
        "components_order": ["rx", "ry", "rz", "xx", "yy", "zz", "yz", "xz", "xy"],
        "seed": 0,
        "epsilon": 0.1,
        "render_batch": batch,
        "timings": result["timings"],
        "pcg": result["pcg"],
        "status": result["status"],
        "changes_sd": result["changes_sd"].tolist(),
        "seed_0_rms_by_grain": {k: list(study.rms(errors[ix])) for k, ix in study.groups(bed)},
        "errors": errors.tolist(),
    }
    save(output, doc)
    sd = study.predicted(result, frozen, bed)
    doc["predicted_sd"] = sd.tolist()
    save(output, doc)
    if task == "seed":
        return
    if task == "compare":
        if len(x) > 100:
            raise ValueError("the direct comparison is for n=7 and n=11")
        previous, _ = fit(bed, system, data[:2], 0, batch=batch)
        compare_answers(result, previous, frozen, bed, sd, "group versus population PCG")
        with patch.object(solve, "_solve_frozen", direct_step):
            direct, _ = fit(bed, system, data[:2], 0, batch=batch)
        compare_answers(result, direct, frozen, bed, sd, "group versus unpreconditioned direct")
        return
    control_table(bed, system, data, output, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(7, 11, 21), required=True)
    parser.add_argument("--directory", type=Path, required=True, help="directory for reusable study statistics")
    parser.add_argument(
        "--task", choices=("profile", "fit", "compare", "kernels", "seed", "control", "render"), default="profile"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--render-batch", type=int, default=32, help="lit sources per batch when re-rendering the map")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    utils.setup(2)
    study.BEGIN = perf_counter()
    with float64():
        problem = inputs(args.n, args.directory)
        if args.task == "profile":
            profile(*problem)
        elif args.task == "kernels":
            kernels(*problem)
        elif args.task == "render":
            render_batches(*problem[:2])
        elif args.task == "control":
            if not args.output:
                parser.error("--task control needs the --output JSON from --task seed")
            control_table(*problem, args.output, json.loads(args.output.read_text()))
        else:
            run_fit(*problem, args.output, args.task, args.render_batch)
