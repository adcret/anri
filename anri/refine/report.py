"""Coupled uncertainties of physical readouts and region contrasts on small maps."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation
from jax.typing import ArrayLike
from scipy import linalg, sparse

from anri.maths.rotation import skew
from anri.maths.utils import float64
from anri.refine import catalogue, rays
from anri.refine import map as refmap

_PAIRS = jax.jit(refmap._pairs)
_PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))


def _responses(operator: dict, anchor: jax.Array, nbr: np.ndarray) -> Iterator[tuple]:
    n = len(anchor)
    for lo in range(0, len(nbr), 128):
        rows = nbr[lo : lo + 128]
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
    tolerance = max(5 * len(nbr), dim) * np.finfo(float).eps * singular[0]
    return singular, vt.T, tolerance


def covariance(system: dict, anchor: ArrayLike, metric: ArrayLike) -> dict:
    """Return the dense coupled inverse normal, numerical rank and orthonormal null vectors (columns).

    ``system``, ``anchor`` and the per-window precision ``metric`` are the final frozen
    linearisation. Sum sources reaching the same window and population *before* taking
    cross products. The result uses the fit's working noise model, including its count
    floor and independent-window approximation. It excludes systematic errors.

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
        if n == 0 or anchor.shape != (n, 15) or metric.shape != (len(nbr), 5, 5):
            raise ValueError("supply a nonempty population anchor and one precision per window")
        normal = sparse.csc_matrix((16 * n, 16 * n))
        for lo, a in _responses(operator, anchor, nbr):
            weight = sparse.block_diag(metric[lo : lo + a.shape[0] // 5], format="csr")
            normal += (a.T @ (weight @ a)).tocsc()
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
    return {
        "matrix": factors @ factors.T,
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


def region_means(fit: dict, labels: ArrayLike | Sequence, covariance: dict | ArrayLike) -> dict:
    """Volume-weighted region means and population deviations in the units of :func:`readout_jacobian`.

    ``fit['x']`` contains the integrated moments. Each population carries one region label.
    ``mean``, ``mean_sd`` and ``mean_cov`` follow the returned sorted ``labels``. ``deviation``
    and ``deviation_sd`` follow population order. The mean is an arithmetic mean of rotation
    vectors relative to the indexed references. The linearisation includes fitted-volume
    uncertainty and all cross-population terms. Supply :func:`covariance`'s result or a
    known full-rank covariance matrix. Nonestimable components have infinite sd and NaN
    covariance entries. Their point values describe the supplied fit's projection only.
    """
    x = np.asarray(fit["x"], np.float64)
    groups, membership = np.unique(labels, return_inverse=True)
    if x.shape != (len(x), 16) or np.shape(labels) != (len(x),) or np.any(x[:, 0] <= 0):
        raise ValueError("supply one label and a positive fitted volume per population")
    cov = np.asarray(covariance["matrix"] if isinstance(covariance, dict) else covariance, np.float64)
    null = covariance.get("null") if isinstance(covariance, dict) else None
    if cov.shape != (x.size, x.size):
        raise ValueError("covariance must have one row and column per integrated moment")
    with float64():
        y = np.asarray(_readouts(jnp.asarray(x)))
        jac = np.asarray(readout_jacobian(x))
    if not (np.isfinite(y).all() and np.isfinite(jac).all()):
        raise ValueError("population readouts must be defined at the supplied moments")

    def determined(c: np.ndarray, indices: np.ndarray) -> np.ndarray:
        if null is None or not null.shape[1]:
            return np.ones(9, bool)
        return np.linalg.norm(c @ null[indices], axis=1) <= x.size * np.finfo(float).eps * np.linalg.norm(c, axis=1)

    means, mean_cov, mean_sd = [], [], []
    deviation_sd = np.empty_like(y)
    for group in range(len(groups)):
        ids = np.flatnonzero(membership == group)
        weight = x[ids, 0] / x[ids, 0].sum()
        mean = weight @ y[ids]
        c = weight[:, None, None] * jac[ids]
        c[:, :, 0] += (y[ids] - mean) / x[ids, 0].sum()
        contrast = c.transpose(1, 0, 2).reshape(9, -1)
        indices = (16 * ids[:, None] + np.arange(16)).ravel()
        local = cov[np.ix_(indices, indices)]
        projected = contrast @ local
        region_cov = projected @ contrast.T
        known = determined(contrast, indices)
        means.append(mean)
        mean_cov.append(np.where(known[:, None] & known, region_cov, np.nan))
        mean_sd.append(np.where(known, np.sqrt(np.maximum(0, region_cov.diagonal())), np.inf))
        for j, i in enumerate(ids):
            if len(ids) == 1:
                deviation_sd[i] = 0
                continue
            block = slice(16 * j, 16 * (j + 1))
            difference = -contrast.copy()
            difference[:, block] += jac[i]
            variance = np.sum(difference * (jac[i] @ local[block] - projected), axis=1)
            deviation_sd[i] = np.where(determined(difference, indices), np.sqrt(np.maximum(0, variance)), np.inf)
    means = np.asarray(means)
    return {
        "labels": groups,
        "mean": means,
        "mean_cov": np.asarray(mean_cov),
        "mean_sd": np.asarray(mean_sd),
        "deviation": y - means[membership],
        "deviation_sd": deviation_sd,
    }
