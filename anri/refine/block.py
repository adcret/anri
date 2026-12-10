"""Joint small-block refinement with fixed soft windows and an explicit starting distribution."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.fwd.render import make_row, render_peaks
from anri.maths.utils import float64

from . import moments, rays


@partial(jax.jit, static_argnames="n")
def _nodes(
    mean: jax.Array, relative: jax.Array, reference_ubi: jax.Array, group: jax.Array, share: jax.Array, n: int
) -> tuple:
    """Place each population's source nodes at its trial mean and read their intensive anchor moments."""
    F = mean[group] @ relative
    ubi = reference_ubi[group] @ jnp.linalg.inv(F)
    D = F - jnp.eye(3, dtype=F.dtype)
    dt = D.swapaxes(-1, -2)
    E = D + dt + dt @ D
    delta = jnp.concatenate((D.reshape(-1, 9), E[:, (0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]), axis=1)
    return ubi, jax.ops.segment_sum(share[:, None] * delta, group, num_segments=n)


def refine(
    statistics: ArrayLike,
    centres: ArrayLike,
    covariances: ArrayLike,
    reference_ubi: ArrayLike,
    entries: dict,
    population: ArrayLike,
    hkls: ArrayLike,
    f2: ArrayLike,
    sources: ArrayLike,
    omega: ArrayLike,
    dty: ArrayLike,
    geom: dict,
    det_shape: tuple[int, int],
    window: tuple[int, int, int],
    *,
    tolerance: float,
    max_steps: int = 50,
    whitener: ArrayLike | None = None,
    callback: Callable | None = None,
) -> dict:
    """Refine the volumes, polar rotations and effective strains of an explicitly indexed small scan block.

    Parameters
    ----------
    statistics
        [rows, windows, 5] from :func:`anri.refine.moments.soft_windows` on calibrated cells.
        Use complete counts, or supply statistics already corrected for censoring, background and
        any other recording effects. Predicted and observed detector support must agree.
    centres, covariances
        Fixed [windows, 3] window centres and [windows, 3, 3] positive definite Gaussian covariances in
        reciprocal space. All windows see the whole block. Include all sources illuminating those windows.
    reference_ubi
        [populations, 3, 3] inverse unstrained indexed UB, one reference per population of its own phase.
    entries, population
        Renderer nodes with [nodes, 3, 3] ``ubi``, [nodes, 3] ``pos``, [nodes] nonnegative ``density``
        and [nodes] integer population membership. Densities specify the relative node weights within each
        population; the fit frees each population's total. Supply angular/strain distributions as explicit nodes.
        A single node represents a sharp starting population. Optional ``optical_depth`` as for the renderer.
    hkls, f2, sources
        Reflection table [reflections, 3] and its calibrated intensities [reflections]. Each row of the integer
        [sources, 3] catalogue is (node, reflection, Ewald branch 0 or 1). Reflection tables of different phases
        may be concatenated with their own indices. Include each contributing physical source exactly once.
    omega, dty
        [rows, frames] motor readings at frame centres, in file order. Each row has at least two distinct frames.
    geom, det_shape, window
        Calibrated renderer geometry, detector shape and finite source render window (frames, slow, fast).
        Supply sufficient render support for every included source, including any intrinsic spread.
        The dense reference method keeps one row's source cells on device and the small response matrix in memory.
    whitener
        Optional fixed per-window weighting matrices [rows, windows, 5, 5], as for :func:`anri.refine.rays.fit`.
    tolerance, max_steps, callback
        Numerical tolerance on the largest change in mean-deformation entries, a cap on outer steps, and an
        optional callable receiving (one-based step, change). No neighbouring populations are tied together.

    Returns
    -------
    dict
        :func:`anri.refine.rays.fit`'s projected moments and physical readouts plus ``converged``, ``status``
        and ``changes``. Physical tensors use the indexed sample axes. This local instrument-response iteration
        checks arithmetic convergence. Its result also depends on the supplied quadrature, calibration, spectrum
        and recording bias. The result is a small-block estimate conditional on those inputs.
    """
    refs = np.asarray(reference_ubi, dtype=float)
    n = len(refs)
    group = np.asarray(population)
    hkl, strengths = np.asarray(hkls, float), np.asarray(f2, float)
    catalogue = np.asarray(sources)
    om, dy = np.asarray(omega, float), np.asarray(dty, float)
    centres, widths = np.asarray(centres, float), np.asarray(covariances, float)
    data = np.asarray(statistics, float)
    weights = np.asarray(entries["density"], float)
    initial, pos = np.asarray(entries["ubi"], float), np.asarray(entries["pos"], float)
    if not n or refs.shape != (n, 3, 3) or group.ndim != 1 or len(group) == 0 or group.dtype.kind not in "iu":
        raise ValueError("supply reference UBIs and an integer population index per node")
    if (
        group.min() < 0
        or group.max() >= n
        or weights.shape != group.shape
        or np.any(~np.isfinite(weights) | (weights < 0))
    ):
        raise ValueError("invalid population index or density")
    total = np.bincount(group, weights, minlength=n)
    if np.any(total <= 0) or initial.shape != (len(group), 3, 3) or pos.shape != (len(group), 3):
        raise ValueError("each population needs positive total weight and a UBI and position per node")
    if set(entries) - {"ubi", "pos", "density", "optical_depth"}:
        raise ValueError("supply explicit source nodes with ubi, pos, density and optional optical_depth")
    if catalogue.ndim != 2 or catalogue.shape[1] != 3 or len(catalogue) == 0 or catalogue.dtype.kind not in "iu":
        raise ValueError("sources must list integer (node, reflection, branch) triples")
    if (
        np.any(catalogue < 0)
        or np.any(catalogue >= [len(group), len(hkl), 2])
        or len(np.unique(catalogue, axis=0)) != len(catalogue)
    ):
        raise ValueError("invalid or duplicate source indices")
    if (
        om.ndim != 2
        or dy.shape != om.shape
        or not len(om)
        or om.shape[1] < 2
        or np.any(np.diff(np.sort(om), axis=1) <= 0)
    ):
        raise ValueError("supply at least two distinct frame readings per scan row and matching dty")
    if not len(centres) or centres.shape != (len(centres), 3) or widths.shape != (len(centres), 3, 3):
        raise ValueError("supply one centre and 3 x 3 covariance per window")
    if np.any(np.linalg.norm(centres, axis=1) == 0) or not np.allclose(widths, widths.swapaxes(-1, -2), rtol=0, atol=0):
        raise ValueError("window centres must be nonzero and covariances symmetric")
    np.linalg.cholesky(widths)
    if data.shape != (len(om), len(centres), 5) or hkl.shape != (len(hkl), 3) or strengths.shape != (len(hkl),):
        raise ValueError("statistics or reflection table has the wrong shape")
    if not np.all([np.isfinite(x).all() for x in (initial, pos, refs, om, dy, widths, centres, data, hkl, strengths)]):
        raise ValueError("the block contains a nonfinite input")
    if not np.isfinite(tolerance) or tolerance <= 0 or max_steps < 1:
        raise ValueError("tolerance and max_steps must be positive")

    share = weights / total[group]
    start = np.linalg.solve(initial, refs[group])
    mean = np.zeros((n, 3, 3))
    np.add.at(mean, group, share[:, None, None] * start)
    if np.any(np.linalg.det(mean) <= 0):
        raise ValueError("a starting mean is singular or orientation-reversing")
    relative = np.linalg.solve(mean[group], start)
    node, reflection, branch = catalogue.T
    source_pop = group[node]
    reference = np.linalg.solve(refs[source_pop], hkl[reflection, :, None])[..., 0]
    changes = []
    status = "iteration limit"
    with float64():
        rows = [make_row(o, y) for o, y in zip(om, dy)]
        dev_entries = {"pos": jnp.asarray(pos), "density": jnp.asarray(share)}
        if "optical_depth" in entries:
            dev_entries["optical_depth"] = jnp.asarray(entries["optical_depth"])
        dev_geom = jax.tree_util.tree_map(jnp.asarray, geom)
        node, reflection, branch, source_pop = map(jnp.asarray, (node, reflection, branch, source_pop))
        h, f = jnp.asarray(hkl), jnp.asarray(strengths)
        relative, refs, group, share = map(jnp.asarray, (relative, refs, group, share))
        reference, centres, widths = map(jnp.asarray, (reference, centres, widths))
        motors = [jnp.asarray(o) for o in om]
        if whitener is not None and np.shape(whitener) != data.shape + (5,):
            raise ValueError("whitener must have shape [rows, windows, 5, 5]")
        factors = None if whitener is None else jnp.asarray(whitener, jnp.float64).reshape(-1, 5, 5)
        state = jnp.asarray(mean)
        for iteration in range(1, max_steps + 1):
            ubi, anchor = _nodes(state, relative, refs, group, share, n)
            source_anchor = anchor[source_pop]
            blocks = []
            for row, motor in zip(rows, motors):
                frame, pixel, light, _ = render_peaks(
                    node, reflection, branch, {**dev_entries, "ubi": ubi}, h, f, dev_geom, row, window, det_shape
                )
                cells = moments.rendered_cells(frame, pixel, light, motor, det_shape[1], dev_geom)
                blocks.append(rays.cell_blocks(reference, cells, source_anchor, source_pop, centres, widths, n))
            result = rays.fit(jnp.concatenate(blocks), data.reshape(-1, 5), factors)
            updated = result["mean_deformation"]
            # A single scalar transfer per outer iteration. Undefined or improper means cannot recenter nodes.
            change = float(jnp.where(jnp.all(jnp.linalg.det(updated) > 0), jnp.max(jnp.abs(updated - state)), jnp.nan))
            changes.append(change)
            if callback is not None:
                callback(iteration, change)
            if not np.isfinite(change):
                status = "unresolved or nonphysical mean"
                break
            if change <= tolerance:
                status = "converged"
                break
            state = updated
    return {**result, "converged": status == "converged", "status": status, "changes": np.asarray(changes)}
