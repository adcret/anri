"""Voxel maps and region-restricted resolution from a refinement stage file."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from anri.io import provenance
from anri.maths.utils import float64
from anri.refine import map as refmap
from anri.refine import report


def _product(matrix: jax.Array, v: jax.Array) -> jax.Array:
    return (matrix @ v[..., None])[..., 0]


def _adjoint(forward: Callable, y: jax.Array, *, n: int) -> jax.Array:
    return jax.linear_transpose(forward, jnp.zeros((n, 16), y.dtype))(y)[0]


def _weighted_transpose(transpose: Callable, w: jax.Array, z: jax.Array) -> jax.Array:
    return transpose(_product(w.swapaxes(1, 2), z))


def _normal(forward: Callable, wt: Callable, w: jax.Array, x: jax.Array) -> jax.Array:
    return wt(_product(w, forward(x)))


def _streamed_product(
    w: jax.Array, x: jax.Array, *, anchor: jax.Array, system: dict, chunk: int, adjoint: bool = False
) -> jax.Array:
    if "buckets" not in system:
        return refmap._stream(system, anchor, chunk, x=x, whitener=w)
    # Mapping a Pallas call directly would launch one window program per RHS.
    # Pass the operator explicitly so the batching rule captures no tracers.
    from jax.custom_batching import custom_vmap

    def product(op: dict, a: jax.Array, weight: jax.Array, v: jax.Array) -> jax.Array:
        return refmap._projected_normal(op, a, op["buckets"], v, chunk, weight, True, adjoint)

    batched = custom_vmap(product)

    @batched.def_vmap
    def columns(size: int, mapped: list, op: dict, a: jax.Array, weight: jax.Array, v: jax.Array) -> tuple:
        return product(op, a, weight, v), True

    return batched(system, anchor, w, x)


def _operators(frozen: dict, chunk: int) -> tuple:
    """Bind the final undamped normal, population preconditioner and the adjoint that the probes use.

    With a noise whitener in ``frozen`` the probes' adjoint applies it, so probe variances are the sandwich.
    """
    bind = jax.tree_util.Partial
    w, inverse = frozen["whitener"], frozen["inverse"]
    n = len(inverse)
    # Cell samples already include the full counting noise. Otherwise apply the
    # per-window noise factor for the sandwich, falling back to the working model.
    noise = None if frozen.get("noise_samples") is not None else frozen.get("noise_whitener")
    weight = w if noise is None else noise
    pre = bind(_product, inverse)
    if frozen.get("cache") is None:
        op = frozen["operator"]
        budget = frozen.get("pair_bytes", 0)
        if "ptr" in op and op["nbr"].nbytes > (budget or refmap._RESIDENT):
            with float64():
                op = refmap._arrays(op, chunk, budget)
        if frozen.get("buckets"):
            op = {**op, "buckets": frozen["buckets"]}
        args = {"anchor": frozen["anchor"], "system": op}
        normal = bind(partial(_streamed_product, chunk=chunk), w, **args)
        if "buckets" in op:
            probe = bind(partial(_streamed_product, chunk=chunk, adjoint=True), weight, **args)
            return normal, pre, probe
        transpose = bind(partial(refmap.transpose, n_populations=n, chunk=chunk), **args)
    else:
        forward = bind(refmap._cached_forward, cache=frozen["cache"])
        transpose = bind(partial(_adjoint, n=n), forward)
        normal = bind(_normal, forward, bind(_weighted_transpose, transpose, w), w)
    return normal, pre, bind(_weighted_transpose, transpose, weight)


def _grid(h: h5py.File, values: np.ndarray, fill: bool | float) -> np.ndarray:
    shape = tuple(h.attrs["grid_shape"])
    out = np.full((shape[0] * shape[1], shape[2], *values.shape[1:]), fill, dtype=values.dtype)
    out[h["voxel"][:], h["population"][:]] = values
    return out.reshape(*shape, *values.shape[1:])


def maps(path: str) -> dict:
    """Return index-grid arrays [row, column, population slot, ...], with angles and rotation SDs in radians.

    Empty sites have NaN numerical values. Consult present before interpreting boolean flags.
    Strain and strain_sd use xx, yy, zz, yz, xz, xy in the indexed sample axes.
    """
    provenance.chain(path)
    with h5py.File(path) as h:
        rotation = h["polar_rotation"][:]
        valid = np.isfinite(rotation).all(axis=(1, 2))
        angle = np.full(len(rotation), np.nan)
        if valid.any():
            angle[valid] = Rotation.from_matrix(rotation[valid]).magnitude()
        fields = {k: _grid(h, h[k][:], np.nan) for k in ("effective_strain", "rotation_sd", "strain_sd", "volume")}
        if "volume_sd" in h:  # Older stage files predate the volume detection test.
            fields.update(volume_sd=_grid(h, h["volume_sd"][:], np.nan), empty=_grid(h, h["empty"][:], False))
        return {
            **fields,
            "rotation_angle": _grid(h, angle, np.nan),
            "present": _grid(h, np.ones(len(angle), bool), False),
            **{k: _grid(h, h[k][:], False) for k in ("unresolved", "not_converged")},
        }


def resolution_map(
    path: str, block: int | Sequence[int], *, labels: Sequence | np.ndarray | None = None, target: float = 1e-4
) -> np.ndarray:
    """Smallest tested dyadic width meeting target SD in every strain, on the same grid as maps.

    Supply a grain/region label per population if the index has no grain IDs. At width
    one without labels each population is evaluated separately. Every mean uses the full
    coupled covariance or the stored matrix-free operator. NaN marks unqualified sites.
    """
    provenance.chain(path)
    with h5py.File(path) as h, float64():
        x = h["x"][:]
        if labels is None:
            if "grain_id" in h:
                labels = np.asarray(h["grain_id"])
            elif np.all(np.asarray(block) == 1):
                labels = np.arange(len(x))
            else:
                raise ValueError("supply one region label per population for block means across voxels")
        source = h["uncertainty"]
        kwargs: dict = {}
        if "matrix" in source:
            covariance = {k: source[k][:] for k in ("matrix", "null")}
        else:
            if not source.attrs["solves_passed"]:
                raise ValueError("the matrix-free covariance failed its inverse-solve check")
            frozen = {k: source[k][:] for k in ("whitener", "inverse") if k in source}
            if "noise_samples" in source:
                frozen["noise_samples"] = source["noise_samples"]
            elif "noise_whitener" in source:
                frozen["noise_whitener"] = source["noise_whitener"][:]
            if "cache" in source:
                frozen["cache"] = {k: arr[:] for k, arr in source["cache"].items()}
            else:
                frozen["anchor"] = source["anchor"][:]
                frozen["operator"] = {k: arr[:] for k, arr in source["operator"].items()}
            normal, pre, wt = _operators(frozen, int(source.attrs["chunk"]))
            covariance = (normal, pre)
            kwargs = {
                "voxel_probes": int(source.attrs["probes"]),
                "whitened_transpose": wt,
                "data_shape": frozen["whitener"].shape[:2],
                "samples": frozen.get("noise_samples"),
            }
        # The lattice-membership rounding bound uses the precision of the original coordinates.
        pos = h["pos"][:].astype(h["pos"].attrs["indexed_dtype"], copy=False)
        fit = {"x": x}
        if "boundary_template" in h:
            fit["boundary_template"] = h["boundary_template"][:]
        blocks = report.block_means(fit, pos, labels, block, covariance, voxel_size=h.attrs["voxel_size"], **kwargs)
        return _grid(h, report.resolution_map(blocks, target), np.nan)
