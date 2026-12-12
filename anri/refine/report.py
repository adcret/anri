"""Coupled uncertainties of physical readouts, block means and region contrasts."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation
from jax.typing import ArrayLike
from scipy import linalg, sparse
from scipy.special import ndtri

from anri.maths.rotation import skew
from anri.maths.utils import float64
from anri.refine import catalogue, rays, solve
from anri.refine import map as refmap

_PROBE_BYTES = 512 << 20
_PAIRS = jax.jit(refmap._pairs)
_PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))


def _responses(operator: dict, anchor: jax.Array, nbr: np.ndarray) -> Iterator[tuple]:
    n = len(anchor)
    length = len(operator["centre"])
    table = {"nbr": nbr}
    if "ptr" in operator:
        table["ptr"] = np.asarray(operator["ptr"])
    for lo in range(0, length, 128):
        rows = catalogue._dense_rows(table, np.arange(lo, min(lo + 128, length)))
        local, slot = np.nonzero(rows >= 0)
        if not len(slot):
            continue
        blocks, columns = [], []
        for live, ids in catalogue._batches(np.arange(len(slot)), min(1024, nbr.size)):
            k, pair = _PAIRS(operator, anchor, (lo + local[ids]).astype(np.int32), rows[local[ids], slot[ids]])
            blocks.append(np.asarray(pair)[: len(live)])
            columns.append(np.asarray(k)[: len(live)])
        offsets = np.r_[0, np.cumsum(np.bincount(local, minlength=len(rows)))]
        a = sparse.bsr_matrix(
            (np.concatenate(blocks), np.concatenate(columns), offsets), shape=(5 * len(rows), 16 * n)
        ).tocsr()
        a.sum_duplicates()
        a.eliminate_zeros()
        yield lo, a


def _whitened_svd(operator: dict, anchor: jax.Array, nbr: np.ndarray, metric: np.ndarray, scale: np.ndarray) -> tuple:
    """Resolve ambiguous Gram eigenvalues with the singular values of the original design."""
    dim = len(scale)
    # QR of stacked row blocks retains only R. Pad a short final block to square
    # to obtain every right singular vector of an underdetermined system.
    a = np.empty((dim + max(640, dim), dim), order="F")
    used = 0
    with float64():
        for lo, response in _responses(operator, anchor, nbr):
            count = response.shape[0] // 5
            m = metric[lo : lo + count]
            sd = np.sqrt(np.where(m.diagonal(axis1=1, axis2=2) > 0, m.diagonal(axis1=1, axis2=2), 1))
            lam, u = np.linalg.eigh(m / sd[:, :, None] / sd[:, None, :])
            tol = 5 * np.finfo(float).eps * lam[:, -1:]
            if np.any(lam < -tol):
                raise ValueError("a window precision is indefinite")
            w = np.sqrt(np.where(lam > tol, lam, 0))[:, :, None] * u.swapaxes(1, 2) * sd[:, None, :]
            rows = response.toarray().reshape(count, 5, dim)
            if used + count * 5 > len(a):
                a[:dim] = linalg.qr(a[:used], mode="raw", check_finite=False)[1]
                used = dim
            a[used : used + count * 5] = (w @ rows).reshape(-1, dim) / scale
            used += count * 5
    a[used:dim] = 0
    r = linalg.qr(a[: max(dim, used)], mode="raw", check_finite=False)[1]
    del a
    _, singular, vt = linalg.svd(r, full_matrices=False, overwrite_a=True, check_finite=False)
    tolerance = max(5 * len(operator["centre"]), dim) * np.finfo(float).eps * singular[0]
    return singular, vt.T, tolerance


def covariance(system: dict, anchor: ArrayLike, metric: ArrayLike, noise: ArrayLike | None = None,
               samples: ArrayLike | None = None) -> dict:
    """Return the dense coupled covariance, numerical rank and orthonormal null vectors (columns).

    ``system``, ``anchor`` and the per-window precision ``metric`` are the final frozen
    linearisation. Sum sources reaching the same window and population *before* taking
    cross products. Without ``noise``, ``matrix`` is the inverse normal under the fit's
    working noise model, including its count floor. With the per-window ``noise`` = W V W
    (V the counting covariance), ``matrix`` is the sandwich of :eq:`rf-sandwich-floor` and
    ``weighted`` keeps the inverse normal. With data-space noise ``samples`` [windows, 5, P]
    (:eq:`rf-cell-probes`) the middle term is their sample covariance, which includes photons
    shared between windows; ``noise`` then is ignored. All exclude systematic errors.

    Rank is measured after diagonal equilibration, at dimension times machine epsilon
    times the largest scaled eigenvalue (``normal_rank``). When the Gram loses rank,
    QR and SVD of the whitened design decide ``rank`` before squaring its condition
    number, at the same dimension-times-roundoff rule in singular-value units.
    ``matrix`` is the Moore-Penrose inverse in the original integrated-moment
    coordinates of that retained normal. Its zeros on
    discarded directions express the projection in :eq:`rf-null-bias`. Pass the whole
    result to :func:`region_means` to diagnose nonestimable contrasts. Small maps only.
    """
    with float64():
        operator = refmap._arrays(system)
        anchor = jnp.asarray(anchor, jnp.float64)
        metric = np.asarray(metric, np.float64)
        nbr = np.asarray(system["nbr"])
        n = len(anchor)
        if n == 0 or anchor.shape != (n, 15) or metric.shape != (len(system["centre"]), 5, 5):
            raise ValueError("supply a nonempty population anchor and one precision per window")
        if noise is not None and np.shape(noise) != metric.shape:
            raise ValueError("supply one noise matrix per window")
        normal = sparse.csc_matrix((16 * n, 16 * n))
        if samples is not None:
            samples = np.asarray(samples, np.float64)
            if samples.shape[:2] != metric.shape[:2]:
                raise ValueError("supply noise samples for every window")
            noise = None
            sampled = np.zeros((16 * n, samples.shape[2]))
        meat = None if noise is None else sparse.csc_matrix((16 * n, 16 * n))
        for lo, a in _responses(operator, anchor, nbr):
            weight = sparse.block_diag(metric[lo : lo + a.shape[0] // 5], format="csr")
            normal += (a.T @ (weight @ a)).tocsc()
            if meat is not None:
                inner = sparse.block_diag(np.asarray(noise, np.float64)[lo : lo + a.shape[0] // 5], format="csr")
                meat += (a.T @ (inner @ a)).tocsc()
            if samples is not None:
                rows = a.shape[0] // 5
                sampled += a.T @ (metric[lo : lo + rows] @ samples[lo : lo + rows]).reshape(5 * rows, -1)
    gram = normal.toarray()
    del normal
    scale = np.sqrt(np.where(gram.diagonal() > 0, gram.diagonal(), 1))
    scaled = (gram + gram.T) * 0.5 / scale[:, None] / scale
    del gram
    eig, axes = linalg.eigh(scaled, driver="evd", overwrite_a=True)
    tolerance = len(eig) * np.finfo(float).eps * eig[-1]
    if eig[0] < -tolerance:
        raise ValueError("the coupled normal has a negative eigenvalue beyond numerical roundoff")
    keep = eig > tolerance
    normal_rank = int(keep.sum())
    singular = np.sqrt(np.maximum(eig, 0))
    sv_tolerance = None
    if normal_rank != len(eig):
        del axes, scaled
        singular, axes, sv_tolerance = _whitened_svd(operator, anchor, nbr, metric, scale)
        keep = singular > sv_tolerance
    null = axes[:, ~keep] / scale[:, None]
    factors = axes[:, keep] / scale[:, None] / singular[keep]
    if null.shape[1]:
        null = linalg.qr(null, mode="economic")[0]
        factors -= null @ (null.T @ factors)
    weighted = factors @ factors.T
    result = {"matrix": weighted}
    if samples is not None:
        # rf-cell-probes: the middle term from samples with the statistics' full covariance.
        side = factors.T @ sampled
        middle = side @ side.T / samples.shape[2]
        result.update(matrix=factors @ middle @ factors.T, weighted=weighted, probes=samples.shape[2])
    elif meat is not None:
        # rf-sandwich-floor: H^+ (A^T W V W A) H^+ with H^+ = F F^T.
        middle = factors.T @ (meat @ factors)
        result.update(matrix=factors @ ((middle + middle.T) * 0.5) @ factors.T, weighted=weighted)
    return {
        **result,
        "rank": int(keep.sum()),
        "null": null,
        "scaled_tolerance": tolerance,
        "normal_rank": normal_rank,
        "design_tolerance": sv_tolerance,
    }


@jax.custom_jvp
def _tensors(x: jax.Array) -> tuple:
    physical = rays._physical(x, jnp.ones(16, bool))
    return physical["polar_rotation"], physical["effective_strain"]


@_tensors.defjvp
def _tensor_jvp(primals: tuple, tangents: tuple) -> tuple:
    # Differentiate the polar and inverse-square-root equations. Singular/eigenvector
    # derivatives separately are undefined at repeated stretches, including the identity.
    (x,), (dx,) = primals, tangents
    rotation, strain = _tensors(x)
    intensive = x[1:] / x[0]
    delta = (dx[1:] - intensive * dx[0]) / x[0]
    eye = jnp.eye(3, dtype=x.dtype)
    h = rotation.T @ (eye + intensive[:9].reshape(3, 3))
    a = rotation.T @ delta[:9].reshape(3, 3)
    spin = a - a.T
    # For F=RH, R.T dF - dF.T R = [v]H + H[v], with dR = R[v].
    v = jnp.linalg.solve(jnp.trace(h) * eye - h, spin[jnp.array([2, 0, 1]), jnp.array([1, 2, 0])])
    xx, yy, zz, yz, xz, xy = delta[9:]
    dc = jnp.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    # S C S = I, S = I + strain. In S's eigenbasis each Sylvester equation is scalar.
    s, q = jnp.linalg.eigh(eye + strain)
    ds = -(s[:, None] * (q.T @ dc @ q) * s) / (1 / s[:, None] + 1 / s)
    return (rotation, strain), (rotation @ skew(v), q @ ds @ q.T)


def _readout(x: jax.Array) -> jax.Array:
    rotation, strain = _tensors(x)
    quat = Rotation.from_matrix(rotation).as_quat()
    # At identity d log(R) = 2 d quaternion_xyz. Avoid differentiating norm(0).
    rotvec = jax.lax.cond(
        jnp.all(quat[:3] == 0), lambda q: 2 * q[:3], lambda q: Rotation.from_quat(q).as_rotvec(), quat
    )
    return jnp.concatenate((rotvec, strain[_PACK]))


_readouts = jax.jit(jax.vmap(_readout))
_jacobians = jax.jit(jax.vmap(jax.jacfwd(_readout)))


def readout_jacobian(x: ArrayLike) -> jax.Array:
    """Return [population, 9, 16] derivatives of the indexed-reference physical readout.

    The first three rows are the principal rotation vector in sample axes (radians),
    then the effective strain in xx, yy, zz, yz, xz, xy order. Supply valid moments
    with positive volume, a proper mean and positive metric. The principal rotation
    vector is differentiable for angles strictly below pi.
    """
    with float64():
        return _jacobians(jnp.asarray(x, jnp.float64))


def _known(c: np.ndarray, indices: np.ndarray, null: np.ndarray | None, dimension: int) -> np.ndarray:
    if null is None or not null.shape[1]:
        return np.ones(len(c), bool)
    return np.linalg.norm(c @ null[indices], axis=1) <= dimension * np.finfo(float).eps * np.linalg.norm(c, axis=1)


def volume_report(x: ArrayLike, covariance: dict) -> dict:
    """Fitted volume, coupled SD and one-sided 5% empty flag (:eq:`rf-volume-test`).

    Supply the integrated moments and the result of covariance or probe_diagonal.
    An unmeasurable volume has infinite SD and an undecided test (empty is false).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 16:
        raise ValueError("supply one row of 16 fitted moments per population")
    if "volume_variance" in covariance:
        variance = np.asarray(covariance["volume_variance"])
    else:
        matrix = np.asarray(covariance["matrix"])
        if matrix.shape != (x.size, x.size):
            raise ValueError("the coupled covariance must match the fitted moments")
        variance = matrix.diagonal()[::16]
        null = np.asarray(covariance["null"])
        known = np.linalg.norm(null[::16], axis=1) <= x.size * np.finfo(float).eps
        variance = np.where(known, variance, np.inf)
    if variance.shape != (len(x),):
        raise ValueError("supply one coupled volume variance per population")
    sd = np.sqrt(np.maximum(0, variance))
    volume = x[:, 0]
    return {"volume": volume, "volume_sd": sd, "empty": np.isfinite(sd) & (volume <= ndtri(0.95) * sd)}


def _boundary_template(fit: dict, zero: np.ndarray) -> np.ndarray:
    if "boundary_template" in fit:
        return np.asarray(fit["boundary_template"])
    if "render_mean" not in fit or "template_metric" not in fit:
        raise ValueError("a regional contrast containing zero volume requires the retained boundary template")
    d = np.asarray(fit["render_mean"])[zero] - np.eye(3)
    return np.column_stack((d.reshape(-1, 9), np.asarray(fit["template_metric"])[zero]))


def _readout_moments(x: np.ndarray, fit: dict) -> np.ndarray:
    zero = x[:, 0] == 0
    if zero.any():
        x = x.copy()
        x[zero, 0], x[zero, 1:] = 1, _boundary_template(fit, zero)
    return x


def _mean_contrast(x: np.ndarray, y: np.ndarray, jac: np.ndarray | None, present: np.ndarray) -> tuple:
    # Leading axes enumerate blocks, the penultimate axis of y their (possibly padded) members.
    volume = np.where(present, x[..., 0], 0)
    total = volume.sum(axis=-1, keepdims=True)
    present = present & (total > 0)
    total = np.where(total > 0, total, 1)
    weight = volume / total
    mean = np.einsum("...k,...ki->...i", weight, y)
    if jac is None:
        return mean, None
    c = weight[..., None, None] * jac
    c[..., 0] += (y - mean[..., None, :]) * (present / total)[..., None]
    return mean, c.swapaxes(-3, -2)


def region_means(fit: dict, labels: ArrayLike | Sequence, covariance: dict | ArrayLike) -> dict:
    """Volume-weighted region means and population deviations in the units of :func:`readout_jacobian`.

    ``fit['x']`` contains the integrated moments. Each population carries one region label.
    ``mean``, ``mean_sd`` and ``mean_cov`` follow the returned sorted ``labels``. ``deviation``
    and ``deviation_sd`` follow population order. The mean is an arithmetic mean of rotation
    vectors relative to the indexed references. The linearisation includes fitted-volume
    uncertainty and all cross-population terms. Supply :func:`covariance`'s result or a
    known full-rank covariance matrix. Nonestimable components have infinite sd and NaN
    covariance entries. Their point values describe the supplied fit's projection only.
    For a zero-volume population pass its retained template from the fit. Its
    conditional amplitude enters the regional SD; its own deviation is undefined.
    """
    x = np.asarray(fit["x"], np.float64)
    groups, membership = np.unique(labels, return_inverse=True)
    if x.shape != (len(x), 16) or np.shape(labels) != (len(x),) or np.any(x[:, 0] < 0):
        raise ValueError("supply one label and a nonnegative fitted volume per population")
    cov = np.asarray(covariance["matrix"] if isinstance(covariance, dict) else covariance, np.float64)
    null = covariance.get("null") if isinstance(covariance, dict) else None
    if cov.shape != (x.size, x.size):
        raise ValueError("covariance must have one row and column per integrated moment")
    with float64():
        moments = _readout_moments(x, fit)
        y = np.asarray(_readouts(jnp.asarray(moments)))
        jac = np.asarray(readout_jacobian(moments))
    if not (np.isfinite(y).all() and np.isfinite(jac).all()):
        raise ValueError("population readouts must be defined at the supplied moments")

    means, mean_cov, mean_sd = [], [], []
    deviation_sd = np.empty_like(y)
    for group in range(len(groups)):
        ids = np.flatnonzero(membership == group)
        if not np.any(x[ids, 0] > 0):
            means.append(np.full(9, np.nan))
            mean_cov.append(np.full((9, 9), np.nan))
            mean_sd.append(np.full(9, np.inf))
            deviation_sd[ids] = np.inf
            continue
        mean, c = _mean_contrast(x[ids], y[ids], jac[ids], np.ones(len(ids), bool))
        contrast = c.reshape(9, -1)
        indices = (16 * ids[:, None] + np.arange(16)).ravel()
        local = cov[np.ix_(indices, indices)]
        projected = contrast @ local
        region_cov = projected @ contrast.T
        known = _known(contrast, indices, null, x.size)
        means.append(mean)
        mean_cov.append(np.where(known[:, None] & known, region_cov, np.nan))
        mean_sd.append(np.where(known, np.sqrt(np.maximum(0, region_cov.diagonal())), np.inf))
        for j, i in enumerate(ids):
            if x[i, 0] == 0:
                deviation_sd[i] = np.inf
                continue
            if len(ids) == 1:
                deviation_sd[i] = 0
                continue
            block = slice(16 * j, 16 * (j + 1))
            difference = -contrast.copy()
            difference[:, block] += jac[i]
            variance = np.sum(difference * (jac[i] @ local[block] - projected), axis=1)
            deviation_sd[i] = np.where(
                _known(difference, indices, null, x.size), np.sqrt(np.maximum(0, variance)), np.inf
            )
    means = np.asarray(means)
    return {
        "labels": groups,
        "mean": means,
        "mean_cov": np.asarray(mean_cov),
        "mean_sd": np.asarray(mean_sd),
        "deviation": np.where(x[:, :1] > 0, y - means[membership], np.nan),
        "deviation_sd": deviation_sd,
    }


def _operator(fn: Callable) -> Callable:
    # Partial lets operators carry device arrays as dynamic jit arguments.
    return fn if isinstance(fn, jax.tree_util.Partial) else jax.tree_util.Partial(fn)


def _solver_options(null: ArrayLike | None, size: int, rtol: float, max_iter: int) -> jax.Array | None:
    if not (0 < rtol < 1) or max_iter < 1:
        raise ValueError("rtol must be between zero and one and max_iter positive")
    if null is None:
        return None
    basis = jnp.asarray(null, jnp.float64)
    if basis.ndim != 2 or basis.shape[0] != size:
        raise ValueError("null must contain orthonormal columns in flattened moment coordinates")
    return basis if basis.shape[1] else None


def _inverse_action(
    rhs: jax.Array, normal: Callable, precondition: Callable, null: jax.Array | None, rtol: float, max_iter: int
) -> tuple:
    def project(v: jax.Array) -> jax.Array:
        return v if null is None else v - (null @ (null.T @ v.ravel())).reshape(v.shape)

    if null is None:
        product, pre, b = normal, precondition, rhs
    else:
        # Complete the projected system by an identity on the known null space.
        # Roundoff in a Krylov residual can otherwise encounter zero curvature,
        # especially when the preconditioner mixes range and null coordinates.
        def product(v: jax.Array) -> jax.Array:
            return project(normal(project(v))) + (null @ (null.T @ v.ravel())).reshape(v.shape)

        def pre(v: jax.Array) -> jax.Array:
            return project(precondition(project(v))) + (null @ (null.T @ v.ravel())).reshape(v.shape)

        b = project(rhs)
        floor = rhs.size * jnp.finfo(rhs.dtype).eps * jnp.linalg.norm(rhs)
        b = jnp.where(jnp.linalg.norm(b) <= floor, 0, b)
    # pcg's energy tolerance is absolute. Normalise each right-hand side in the
    # preconditioned norm, then check the true residual in the original coordinates.
    norm2 = jnp.vdot(b, pre(b))
    scale = jnp.sqrt(jnp.where(norm2 > 0, norm2, 1))
    v, info = solve.pcg(product, b / scale, pre, jnp.zeros_like(b), rtol, 6, max_iter)
    v = project(v * scale)
    residual = jnp.linalg.norm(b - normal(v))
    good = info["converged"] & (residual <= rtol * jnp.linalg.norm(b))
    return v, good, info["iterations"]


@partial(jax.jit, static_argnames="max_iter")
def _variances(
    c: jax.Array, normal: Callable, precondition: Callable, null: jax.Array | None, rtol: float, max_iter: int
) -> tuple:
    def one(row: jax.Array) -> tuple:
        v, good, _ = _inverse_action(row, normal, precondition, null, rtol, max_iter)
        return jnp.vdot(row, v), good

    return jax.lax.map(one, c)


def _check_solve(good: ArrayLike) -> None:
    if not np.all(np.asarray(good)):
        raise ArithmeticError("covariance PCG failed its convergence or relative residual test")


def contrast_variance(
    contrasts: ArrayLike, apply_normal: Callable, precondition: Callable, *, null: ArrayLike | None = None,
    rtol: float = 1e-8, max_iter: int = 2000,
) -> jax.Array:  # fmt: skip
    """Return one deterministic inverse-normal quadratic form per contrast.

    Each row of the batch has the shape accepted by the two PCG operators (usually
    population × 16). One converged solve gives each exact linearised variance up to
    numerical solve error. Supply a positive-definite normal, or its complete orthonormal
    null basis. In the latter case the result is the projected Moore-Penrose quadratic
    form even for a nonestimable row. :func:`block_means` flags such rows in physical units.
    Both operators must be JAX-traceable. Large operator arrays can be bound as dynamic
    arguments with ``jax.tree_util.Partial``. An unsuccessful solve raises ArithmeticError.
    """
    with float64():
        rows = jnp.asarray(contrasts, jnp.float64)
        if rows.ndim < 2:
            raise ValueError("supply a leading batch of contrasts")
        basis = _solver_options(null, int(np.prod(rows.shape[1:])), rtol, max_iter)
        variance, good = _variances(rows, _operator(apply_normal), _operator(precondition), basis, rtol, max_iter)
        _check_solve(good)
        return variance


def _probe_square(x: jax.Array, v: jax.Array, groups: tuple | None = None) -> jax.Array:
    """One physical readout JVP, retaining the shared probe for populations in a group."""
    _, dy = jax.jvp(_readouts, (x,), (v,))
    if groups is None:
        return jnp.concatenate((v[:, :1], dy), axis=1) ** 2
    member, volume, offset, weights = groups
    dm = jax.ops.segment_sum(weights * dy + offset * v[:, :1], member, len(volume)) / volume[:, None]
    return dm[:, :, None] * dm[:, None, :]


@partial(jax.jit, static_argnames=("data_shape", "width"))
def _probe_rhs(
    rhs: jax.Array,
    adjoint: Callable,
    data_shape: tuple,
    width: int,
    start: int,
    offset: int,
    count: int,
    samples: jax.Array | None,
) -> jax.Array:
    """Compress one fixed-width input slab to moment coordinates before PCG."""
    ids = jnp.arange(width)
    if samples is None:
        key = jax.random.PRNGKey(0)

        def one(i: jax.Array) -> jax.Array:
            return adjoint(jax.random.rademacher(jax.random.fold_in(key, i), data_shape, dtype=jnp.float64))

        block = jax.vmap(one)(start + ids)
    else:
        block = jax.vmap(adjoint, in_axes=2)(samples)
    return rhs.at[jnp.where(ids < count, offset + ids, len(rhs))].set(block, mode="drop")


@partial(jax.jit, static_argnames="max_iter")
def _solve_columns(rhs: jax.Array, normal: Callable, pre: Callable, max_iter: int = 2000) -> tuple:
    """Map PCG so that vmap masks the entire loop state at each column's own exit."""
    return jax.vmap(lambda b: _inverse_action(b, normal, pre, None, 1e-8, max_iter))(rhs)


@jax.jit
def _sum_columns(x: jax.Array, v: jax.Array, first: int, stop: int, total: jax.Array) -> jax.Array:
    # Preserve the left-to-right sum, skipping the contrast and any padding.
    return jax.lax.fori_loop(first, stop, lambda i, acc: acc + _probe_square(x, v[i]), total)


def _stage_probes(
    x: np.ndarray,
    contrast: np.ndarray,
    operators: tuple,
    data_shape: tuple,
    probes: int,
    samples: ArrayLike | None,
    width: int,
    log: Callable,
) -> tuple:
    """Solve the test contrast and noise probes in bounded groups, keeping data-space slabs separate."""
    normal, pre, adjoint = operators
    batch = min(probes, width, max(1, _PROBE_BYTES // (8 * int(np.prod(data_shape)))))
    zero = x[:, 0] == 0
    safe = x.copy()
    safe[zero] = 0
    safe[zero, 0] = 1
    moments = jnp.asarray(safe, jnp.float64)
    total = jnp.zeros((len(x), 10), moments.dtype)
    variance = None
    log(f"Uncertainty PCG, {width} columns per solve, {batch} per adjoint")
    for start in range(0, probes + 1, width):
        count = min(width, probes + 1 - start)
        first = int(start == 0)
        rhs = jnp.zeros((width, *x.shape), moments.dtype)
        if first:
            rhs = rhs.at[0].set(contrast[0])
        for i in range(first, count, batch):
            lo = start + i - 1
            size = min(batch, count - i)
            slab = None
            if samples is not None:
                part = cast(np.ndarray, samples)[..., lo : lo + size]
                if size < batch:
                    part = np.pad(part, ((0, 0), (0, 0), (0, batch - size)))
                slab = jnp.asarray(part, jnp.float64)
                del part
            rhs = _probe_rhs(rhs, adjoint, data_shape, batch, lo, i, size, slab)
            # Bound outstanding transfers too. A layer-sized slab can exceed a GiB.
            if i + batch < count:
                rhs.block_until_ready()
            del slab
        v, good, iterations = _solve_columns(rhs, normal, pre)
        passed, steps = jax.device_get((good, iterations))
        log(f"Uncertainty PCG iterations from column {start} (0 is contrast) {steps[:count].tolist()}")
        if first and passed[0]:
            variance = float(jnp.vdot(rhs[0], v[0]))
        if not passed[:count].all():
            return variance, None
        total = _sum_columns(moments, v, first, count, total)
    values = np.asarray(total / probes)
    physical = values[:, 1:].copy()
    if not np.isfinite(physical).all():
        raise ValueError("population readouts must be defined at the supplied moments")
    physical[zero] = np.inf
    return variance, {"variance": physical, "volume_variance": values[:, 0]}


@partial(jax.jit, static_argnames=("data_shape", "probes", "max_iter"))
def _probe(
    x: jax.Array, normal: Callable, precondition: Callable, adjoint: Callable, data_shape: tuple, key: jax.Array,
    probes: int, null: jax.Array | None, rtol: float, max_iter: int, groups: tuple | None = None,
    samples: jax.Array | None = None, initial: jax.Array | None = None,
) -> tuple:  # fmt: skip
    shape = (len(x), 10) if groups is None else (len(groups[1]), 9, 9)
    group_data = None
    if groups is not None:
        member, volume, mean, weights = groups
        group_data = member, volume, _readouts(x) - mean[member], weights

    def accumulate(i: int, state: tuple) -> tuple:
        total, good = state
        if samples is None:
            signs = jax.random.rademacher(jax.random.fold_in(key, i), data_shape, dtype=x.dtype)
        else:  # whitened noise samples with the statistics' full covariance (rf-cell-probes)
            signs = jax.lax.dynamic_index_in_dim(samples, i, axis=samples.ndim - 1, keepdims=False)
        v, ok, _ = _inverse_action(adjoint(signs), normal, precondition, null, rtol, max_iter)
        sample = _probe_square(x, v, group_data)
        return total + sample, good & ok

    start = jnp.zeros(shape, x.dtype) if initial is None else initial
    total, good = jax.lax.fori_loop(0, probes, accumulate, (start, jnp.bool_(True)))
    return total / probes, good


def _probes(x: jax.Array, normal: Callable, precondition: Callable, adjoint: Callable, data_shape: tuple,
            key: jax.Array, probes: int, null: jax.Array | None, rtol: float, max_iter: int,
            groups: tuple | None = None, samples: ArrayLike | None = None) -> jax.Array:
    """Keep only one data-space column on the device for large sample sets."""
    args = (x, normal, precondition, adjoint, data_shape, key)
    if samples is None or 8 * np.prod(data_shape) * probes <= _PROBE_BYTES:
        batch = None if samples is None else jnp.asarray(samples, jnp.float64)
        value, good = _probe(*args, probes, null, rtol, max_iter, groups, batch)
        _check_solve(good)
        return value

    # Preserve the order of the unscaled sum in _probe.
    total = jnp.zeros((len(x), 10) if groups is None else (len(groups[1]), 9, 9), x.dtype)
    for i in range(probes):
        column = jnp.asarray(cast(np.ndarray, samples)[..., i:i + 1], jnp.float64)
        total, good = _probe(*args, 1, null, rtol, max_iter, groups, column, total)
        _check_solve(good)
    return total / probes


def probe_diagonal(
    fit: dict, apply_normal: Callable, precondition: Callable, whitened_transpose: Callable, data_shape: tuple, *,
    probes: int = 32, seed: int = 0, null: ArrayLike | None = None, rtol: float = 1e-8, max_iter: int = 2000,
    samples: ArrayLike | None = None,
) -> dict:  # fmt: skip
    """Estimate volume and all nine physical variances per population with one solve per sign probe.

    With ``samples`` [*data_shape, P], whitened noise samples of the statistics (:eq:`rf-cell-probes`), each solve
    takes one sample in place of a sign probe, and the variances are those of the full sandwich.

    With B = WA, supply the adjoint of B acting on ``data_shape`` whitened readings
    and the normal B.T B. Each independent Rademacher draw z gives dy = J H⁺ B.T z.
    Its elementwise square averages to diag(J H⁺ J.T). For exact solves the relative
    standard error of each positive *variance* is at most sqrt(2/probes), by
    :eq:`rf-probe`. This is a one-standard-error bound, not a simultaneous confidence
    interval. The result uses the fit's working noise model. As for :func:`contrast_variance`,
    supply the complete null basis for a singular normal. Nonestimable variances are infinite.
    A zero-volume template retains its amplitude variance and has undefined physical readouts.
    """
    if samples is not None:
        probes = int(np.shape(samples)[-1])
    if not isinstance(probes, (int, np.integer)) or probes < 1:
        raise ValueError("probes must be a positive integer")
    with float64():
        x = jnp.asarray(fit["x"], jnp.float64)
        if x.ndim != 2 or x.shape[1] != 16 or not len(x):
            raise ValueError("supply a nonempty population by 16 fit")
        basis = _solver_options(null, x.size, rtol, max_iter)
        zero = x[:, 0] == 0
        # The amplitude contrast is independent of the physical readout Jacobian.
        # Evaluate that Jacobian at identity on zero-volume rows and discard it below.
        safe = jnp.where(zero[:, None], jnp.zeros_like(x).at[:, 0].set(1), x)
        value = _probes(safe, _operator(apply_normal), _operator(precondition), _operator(whitened_transpose),
                        tuple(data_shape), jax.random.PRNGKey(seed), probes, basis, rtol, max_iter, samples=samples)
        volume_variance, variance = np.array(value[:, 0]), np.array(value[:, 1:])
        if not np.isfinite(variance).all():
            raise ValueError("population readouts must be defined at the supplied moments")
        variance[np.asarray(zero)] = np.inf
        if basis is not None:
            directions = np.asarray(basis)
            volume_variance[np.linalg.norm(directions[::16], axis=1) > x.size * np.finfo(float).eps] = np.inf
            for ids, padded in catalogue._batches(np.arange(len(x)), min(256, len(x))):
                jac = np.asarray(readout_jacobian(safe[padded]))[: len(ids)]
                for i, c in zip(ids, jac):
                    known = _known(c, 16 * i + np.arange(16), directions, x.size)
                    variance[i, ~known] = np.inf
    return {"variance": variance, "volume_variance": volume_variance,
            "relative_se_bound": np.sqrt(2 / probes), "probes": probes}


@partial(jax.jit, static_argnames=("n", "max_iter"))
def _block_solves(
    indices: jax.Array, contrasts: jax.Array, n: int, normal: Callable, precondition: Callable,
    null: jax.Array | None, rtol: float, max_iter: int,
) -> tuple:  # fmt: skip
    def one(args: tuple) -> tuple:
        ids, c = args

        def column(row: jax.Array) -> tuple:
            rhs = jnp.zeros((n, 16), row.dtype).at[ids].add(row)
            v, good, _ = _inverse_action(rhs, normal, precondition, null, rtol, max_iter)
            return jnp.einsum("ikd,kd->i", c, v[ids]), good

        return jax.lax.map(column, c)

    return jax.lax.map(one, (indices, contrasts))


def _block_layouts(pos: np.ndarray, labels: np.ndarray, block: int | Sequence[int], voxel_size: ArrayLike) -> Iterator:
    eps = np.finfo(pos.dtype).eps if pos.dtype.kind == "f" else np.finfo(float).eps
    pos = np.asarray(pos, np.float64)
    pitch = np.asarray(voxel_size, float)
    if (
        pitch.shape not in ((), (2,))
        or not np.isfinite(pitch).all()
        or np.any(pitch <= 0)
        or not np.isfinite(pos).all()
    ):
        raise ValueError("positions must be finite and voxel_size a positive finite scalar or xy pair")
    origin = pos[:, :2].min(axis=0)
    grid = (pos[:, :2] - origin) / pitch
    # A translated physical map may already have rounded both coordinates to
    # float32. Propagate their precision through the subtraction and division.
    rounding = eps * (np.abs(pos[:, :2]) + np.abs(origin)) / pitch + 4 * np.finfo(float).eps * (1 + np.abs(grid))
    distance = np.abs(grid - np.rint(grid))
    if np.any(distance > rounding) or np.any(1 - distance <= rounding):
        raise ValueError("positions must identify unique sites on the specified voxel lattice")
    xy = np.rint(grid).astype(np.int64)
    z, layer = np.unique(pos[:, 2] if pos.shape[1] == 3 else np.zeros(len(pos)), return_inverse=True)
    names, region = np.unique(labels, return_inverse=True)
    scalar = isinstance(block, (int, np.integer))
    widths = [block] if scalar else list(block)
    if any(not isinstance(b, (int, np.integer)) or b < 1 or int(b) & (int(b) - 1) for b in widths):
        raise ValueError("block widths must be positive powers of two")
    widths = [1 << i for i in range(int(widths[0]).bit_length())] if scalar else sorted({1, *widths})

    for width in widths:
        keys = np.column_stack((region.ravel(), layer.ravel(), xy // width))
        tiles, membership, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        yield (
            width,
            {
                "labels": names[tiles[:, 0]],
                "slice": z[tiles[:, 1]],
                "tile": tiles[:, 2:],
                "membership": membership.ravel(),
                "count": count,
            },
        )


def _member_batches(membership: np.ndarray, count: np.ndarray) -> Iterator:
    # Each block gathers only its own populations. Bucket the ragged edge
    # blocks so the readout and PCG kernels reuse their compiled shapes.
    order = np.argsort(membership, kind="stable")
    starts = np.cumsum(count) - count
    capacity = np.left_shift(1, np.ceil(np.log2(count)).astype(int))
    for k in np.unique(capacity):
        groups = np.flatnonzero(capacity == k)
        batch = min(len(groups), 64, max(1, 1024 // int(k)))
        offset = np.arange(k)
        for live, padded in catalogue._batches(groups, batch):
            present = offset < count[padded, None]
            ids = order[starts[padded, None] + np.where(present, offset, 0)]
            yield live, ids, present


def block_means(
    fit: dict, positions: ArrayLike | Sequence, labels: Sequence | ArrayLike, block: int | Sequence[int],
    covariance_or_solver: dict | ArrayLike | tuple, *, voxel_size: ArrayLike = 1.0,
    null: ArrayLike | None = None, rtol: float = 1e-8, max_iter: int = 2000,
    voxel_probes: int = 0, whitened_transpose: Callable | None = None, data_shape: tuple | None = None, seed: int = 0,
    samples: ArrayLike | None = None,
) -> dict:  # fmt: skip
    """Return region-restricted square block means and their full linearised 9 × 9 covariances.

    An integer requests dyadic widths from 1 through that width. A sequence selects
    individual dyadic widths. The lattice starts at the map's minimum x and y. Supply
    planar coordinates in voxel units or give their physical pitch (scalar or xy pair).
    An optional third coordinate identifies distinct slices. Each occupied (tile, slice,
    region label) has its own mean, including partial tiles and repeated populations.
    Labels must distinguish phases and grains. Rotations use the indexed references,
    in radians, and strain uses xx, yy, zz, yz, xz, xy as in :func:`readout_jacobian`.

    For each width the result contains mean, mean_cov, mean_sd, labels, tile (xy
    indices), slice (coordinate), count (populations) and membership (block index for
    every input population). The contrast differentiates both the physical readouts
    and their fitted volume weights. Give the dense :func:`covariance` result, a known
    full-rank covariance, or (apply_normal, precondition) for nine exact contrast solves
    per block. For a singular normal supply its orthonormal null columns. Nonestimable
    components have infinite sd and NaN covariance entries.

    At zero volume the retained template supplies the one-sided amplitude
    contrast. A tile with zero total volume has undefined mean and infinite SD.

    With a solver, optional ``voxel_probes`` independent sign solves estimate every
    b = 1 covariance together. Supply the whitened adjoint and its data shape as in
    :func:`probe_diagonal`. The voxel level records the probe count and relative
    standard-error bound on its variances. Wider blocks still use exact solves.

    **Filter:** A block mean removes variation finer than the block within its region.
    The b = 1 voxel values are always reported beside it. All widths report contrasts
    of the same unfiltered fitted population moments.
    """
    x = np.asarray(fit["x"], np.float64)
    pos, labels = np.asarray(positions), np.asarray(labels)
    if (
        x.ndim != 2
        or x.shape[1] != 16
        or not len(x)
        or np.any(x[:, 0] < 0)
        or labels.shape != (len(x),)
        or pos.shape not in ((len(x), 2), (len(x), 3))
    ):
        raise ValueError("supply planar positions, one label and nonnegative fitted volume per population")

    solver = (
        isinstance(covariance_or_solver, tuple) and len(covariance_or_solver) == 2 and callable(covariance_or_solver[0])
    )
    dense = None
    if not isinstance(voxel_probes, (int, np.integer)) or voxel_probes < 0:
        raise ValueError("voxel_probes must be a nonnegative integer")
    if voxel_probes and (not solver or whitened_transpose is None or data_shape is None):
        raise ValueError("voxel probes require a solver pair, whitened_transpose and data_shape")
    if solver:
        normal, pre = map(_operator, covariance_or_solver)
    else:
        cov = covariance_or_solver
        if isinstance(cov, dict):
            null = cov.get("null", null)
            cov = cov["matrix"]
        dense = np.asarray(cov, np.float64)
        if dense.shape != (x.size, x.size):
            raise ValueError("covariance must have one row and column per integrated moment")

    result = {}
    readouts = _readout_moments(x, fit)
    with float64():
        basis = _solver_options(null, x.size, rtol, max_iter)
        directions = None if basis is None else np.asarray(basis)
        for width, layout in _block_layouts(pos, labels, block, voxel_size):
            probing = width == 1 and voxel_probes > 0
            membership, count = layout["membership"], layout["count"]
            mean = np.empty((len(count), 9))
            covs = np.empty((0 if probing else len(count), 9, 9))
            known = np.ones_like(mean, bool)
            for live, ids, present in _member_batches(membership, count):
                local = x[ids]
                moments = jnp.asarray(readouts[ids].reshape(-1, 16))
                y = np.asarray(_readouts(moments)).reshape(*ids.shape, 9)
                jac = (
                    None
                    if probing and directions is None
                    else np.asarray(_jacobians(moments)).reshape(*ids.shape, 9, 16)
                )
                m, c = _mean_contrast(local, y, jac, present)
                if not np.isfinite(m).all() or (c is not None and not np.isfinite(c).all()):
                    raise ValueError("population readouts must be defined at the supplied moments")
                mean[live] = m[: len(live)]
                if solver and not probing:
                    values, good = _block_solves(ids, c, len(x), normal, pre, basis, rtol, max_iter)
                    _check_solve(good)
                    covs[live] = np.asarray(values)[: len(live)]
                if dense is not None or directions is not None:
                    for j, g in enumerate(live):
                        size = count[g]
                        ix = (16 * ids[j, :size, None] + np.arange(16)).ravel()
                        row = c[j, :, :size].reshape(9, -1)
                        known[g] = _known(row, ix, directions, x.size)
                        if dense is not None:
                            covs[g] = (row @ dense[np.ix_(ix, ix)]) @ row.T
            sampling = {}
            total = np.bincount(membership, weights=x[:, 0])
            if probing:
                assert whitened_transpose is not None and data_shape is not None
                values = _probes(
                    jnp.asarray(readouts),
                    normal,
                    pre,
                    _operator(whitened_transpose),
                    data_shape,
                    jax.random.PRNGKey(seed),
                    voxel_probes,
                    basis,
                    rtol,
                    max_iter,
                    (membership, np.where(total > 0, total, 1), mean, x[:, :1]),
                    samples=samples,
                )
                covs = np.array(values)
                sampling = {"probes": voxel_probes, "relative_variance_se_bound": np.sqrt(2 / voxel_probes)}
            else:
                for start in range(0, len(covs), 1024):
                    tile = covs[start : start + 1024]
                    tile[:] = (tile + tile.swapaxes(1, 2)) * 0.5
            mean[total == 0] = np.nan
            known[total == 0] = False
            sd = np.sqrt(np.maximum(0, covs.diagonal(axis1=1, axis2=2)))
            if not known.all():
                covs[~known] = np.nan
                covs.swapaxes(1, 2)[~known] = np.nan
                sd[~known] = np.inf
            result[width] = {
                **sampling,
                **layout,
                "mean": mean,
                "mean_cov": covs,
                "mean_sd": sd,
            }
    return result


def resolution_map(blocks: dict, target: float = 1e-4) -> np.ndarray:
    """Smallest tested width meeting a strict SD target in all six strains, in input population order.

    Each width uses its own region-restricted support and reported SDs. A voxel-level
    decision made with sign probes inherits their sampling uncertainty. Returns NaN
    where no tested block qualifies. Coincident populations in distinct regions
    retain their respective resolutions.
    """
    if not np.isfinite(target) or target <= 0 or 1 not in blocks:
        raise ValueError("supply block_means output including b=1 and a finite positive target")
    resolution = np.full(len(blocks[1]["membership"]), np.nan)
    for width, level in sorted(blocks.items()):
        qualifies = np.all(level["mean_sd"][:, 3:] < target, axis=1)
        choose = np.isnan(resolution) & qualifies[level["membership"]]
        resolution[choose] = width
    return resolution
