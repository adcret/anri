"""A small-block reference inversion of integrated ray moments (:eq:`rf-complete-ray`)."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import polar
from jax.typing import ArrayLike

from anri.diffract.factors import lorentz_polarisation
from anri.diffract.scatter import q_lab_to_k_out, scale_norm_k
from anri.geom.detector import detector_basis_vectors_lab, raytrace_to_det
from anri.geom.gonio import scan_rotation
from anri.maths.utils import float64

from .moments import _soft_window, cell_readings


@jax.jit
def _design(
    reference: jax.Array, weight: jax.Array, centre: jax.Array, apparent: jax.Array | None = None
) -> jax.Array:
    g, c = jnp.broadcast_arrays(reference, centre)
    length = jnp.linalg.norm(c, axis=-1)
    seen = g if apparent is None else apparent
    delta = seen - c
    block = jnp.zeros(g.shape[:-1] + (5, 16), dtype=g.dtype)
    block = block.at[..., 0, 0].set(1)
    block = block.at[..., 1:4, 0].set(delta / length[..., None])
    block = block.at[..., 4, 0].set(jnp.sum(delta * (seen + c), axis=-1) / length**2)
    # D is row-major: row i of D affects only component i of the first moment.
    first = jnp.einsum("ij,...k->...ijk", jnp.eye(3, dtype=g.dtype), g / length[..., None])
    block = block.at[..., 1:4, 1:10].set(first.reshape(g.shape[:-1] + (3, 9)))
    return block.at[..., 4, 10:].set(_dyad(g / length[..., None])) * weight[..., None, None]


def _dyad(g: jax.Array) -> jax.Array:
    """Coefficients of the packed quadratic form in the six metric coordinates."""
    x, y, z = jnp.moveaxis(g, -1, 0)
    return jnp.stack(_packed_dyad(x, y, z), axis=-1)


def _packed_dyad(x: jax.Array, y: jax.Array, z: jax.Array) -> tuple:
    return x * x, y * y, z * z, 2 * y * z, 2 * x * z, 2 * x * y


def design(reference: ArrayLike, weight: ArrayLike, centre: ArrayLike) -> jax.Array:
    """Return each ray source's [5, 16] complete-moment response, in float64.

    The leading dimensions broadcast. A source contributes the reference vector ``reference[..., 3]``
    of its own phase and reflection. Its ``weight`` includes illumination, transmission and structure
    factor, per unit volume. The nonzero ``centre[..., 3]`` is shared with the measured window.
    Sum the blocks of all sources of the same population in one reading. These coefficients apply
    to complete, corrected ray moments; illumination variation, finite windows and recording effects
    enter the full model as described in :eq:`rf-linear` and :eq:`rf-render-equiv`.
    """
    with float64():
        return _design(*(jnp.asarray(x, jnp.float64) for x in (reference, weight, centre)))


@jax.jit
def _position_design(
    h: jax.Array, w: jax.Array, c: jax.Array, origins: jax.Array, om: jax.Array, geom: dict
) -> jax.Array:
    k_in = scale_norm_k(geom["k_in_lab"], geom["wavelength"])
    detector = detector_basis_vectors_lab(geom["det_trans"], geom["beam_cen_shift"], geom["x_distance_shift"])

    def project(ref: jax.Array, origin: jax.Array, omega: jax.Array) -> tuple:
        k_out = q_lab_to_k_out(scan_rotation(geom["frame"], omega) @ ref, k_in)
        slow, fast = raytrace_to_det(k_out, origin, *detector)
        lp = lorentz_polarisation(k_in, k_out, geom["frame"], geom["pol_factor"])
        return slow, fast, lp

    slow, fast, lp = jax.vmap(project)(h, origins, om)
    apparent, ratio = cell_readings(slow, fast, om, lp, geom)
    return _design(h, w * ratio, c, apparent)


def position_design(reference: ArrayLike, weight: ArrayLike, centre: ArrayLike, origins_lab: ArrayLike,
                    omega: ArrayLike, geom: dict) -> jax.Array:  # fmt: skip
    """Complete-ray response anchored at each indexed source's expected detector position.

    Supply [sources, 3] physical reference vectors, [sources] illumination weights before LP,
    a common [3] window centre or one per source, [sources, 3] diffraction origins in lab
    coordinates (including the scan translation), and [sources] indexed Bragg angles in degrees.
    The calibrated plane and source positions share length units. Supply branches intersecting
    the detector in the forward direction with finite, nonzero LP at both readings. Geometry
    is as for :func:`anri.refine.moments.cell_readings`; the projection uses ideal calibrated
    detector coordinates. Read measured cells with their spatial corrections as usual.

    Returns [sources, 5, 16] blocks of :eq:`rf-position-anchor`. Position and LP are evaluated
    at the reference. For variation through a peak or finite measurement support use :func:`cell_blocks`.
    """
    with float64():
        keys = ("det_trans", "beam_cen_shift", "x_distance_shift", "k_in_lab", "wavelength", "pol_factor")
        calibration: dict = {key: jnp.asarray(geom[key], jnp.float64) for key in keys}
        calibration["frame"] = {key: jnp.asarray(geom["frame"][key], jnp.float64) for key in ("R_L", "R_A")}
        arrays = (reference, weight, centre, origins_lab, omega)
        return _position_design(*(jnp.asarray(x, jnp.float64) for x in arrays), calibration)


def _eliminate(rows: jax.Array) -> tuple:
    """Partial-pivot elimination of a three-row augmented matrix, including log absolute determinant.

    Do the three fixed pivots elementwise across the batch. Calling a general
    LU kernel for every tiny solve dominates the streamed rendered tangent.
    """
    a, b, c = rows
    swap = jnp.abs(b[0]) > jnp.abs(a[0])
    a, b = jnp.where(swap, b, a), jnp.where(swap, a, b)
    swap = jnp.abs(c[0]) > jnp.abs(a[0])
    a, c = jnp.where(swap, c, a), jnp.where(swap, a, c)
    b = b[1:] - (b[0] / a[0]) * a[1:]
    c = c[1:] - (c[0] / a[0]) * a[1:]
    swap = jnp.abs(c[0]) > jnp.abs(b[0])
    b, c = jnp.where(swap, c, b), jnp.where(swap, b, c)
    c = c[1:] - (c[0] / b[0]) * b[1:]
    logdet = jnp.log(jnp.abs(a[0])) + jnp.log(jnp.abs(b[0])) + jnp.log(jnp.abs(c[0]))
    return logdet, a, b, c


@jax.jit
def _window_design(
    reference: jax.Array,
    centre: jax.Array,
    window: jax.Array,
    mass: jax.Array,
    mean: jax.Array,
    covariance: jax.Array,
    anchor: jax.Array,
) -> jax.Array:
    delta = mean - centre
    total = covariance + window
    # One factorisation of H for the determinant and all four right sides.
    logdet, a, b, c = _eliminate(jnp.column_stack((total, delta, covariance)))
    z = c[1:] / c[0]
    y = (b[2:] - b[1] * z) / b[0]
    x = (a[3:] - a[2] * z - a[1] * y) / a[0]
    solution = jnp.stack((x, y, z))
    solved = solution[:, 0]
    log_ratio = _eliminate(window)[0] - logdet
    weight = mass * jnp.exp(0.5 * (log_ratio - delta @ solved))
    shift = window @ solved  # pulled mean minus the window centre
    scatter = window @ solution[:, 1:]
    norm2 = centre @ centre
    target = jnp.concatenate(
        (
            jnp.ones(1, centre.dtype),
            shift / jnp.sqrt(norm2),
            ((shift @ (2 * centre + shift) + jnp.trace(scatter)) / norm2)[None],
        )
    )
    block = _design(reference, weight, centre)
    # x_* has volume one. Use the difference columns directly to avoid subtracting the base twice.
    return block.at[:, 0].set(weight * target - block[:, 1:] @ anchor)


def window_design(
    reference: ArrayLike,
    centre: ArrayLike,
    window_covariance: ArrayLike,
    mass: ArrayLike,
    mean: ArrayLike,
    covariance: ArrayLike,
    anchor: ArrayLike,
) -> jax.Array:
    """Build a [5, 16] response for one source in one overlapping Gaussian window (:eq:`rf-window-block`).

    The source scatters the indexed vector ``reference``. The measurement window has nonzero
    ``centre`` and symmetric positive definite 3 x 3 covariance, in squared reciprocal angstroms.
    ``mass, mean, covariance`` come from :func:`anri.refine.moments.source_moments` on its rendered
    light per unit volume. ``anchor`` is the current 15 intensive entries (D/V, E/V) in
    :func:`fit`'s order. All zeros denote the undeformed single-orientation reference.
    Add contributions from every source reaching the window. Use ``jax.vmap`` inside a float64
    context to process a fixed batch. The Gaussian approximation, truncation and the frozen
    kernel's linearisation are described in :eq:`rf-kernel-exact` and :eq:`rf-render-equiv`.
    """
    with float64():
        return _window_design(
            *(
                jnp.asarray(x, jnp.float64)
                for x in (reference, centre, window_covariance, mass, mean, covariance, anchor)
            )
        )


@partial(jax.jit, static_argnames="n_populations")
def _blocks(
    reference: jax.Array,
    mass: jax.Array,
    mean: jax.Array,
    covariance: jax.Array,
    anchor: jax.Array,
    population: jax.Array,
    centres: jax.Array,
    windows: jax.Array,
    n_populations: int,
) -> jax.Array:
    def one(args: tuple) -> jax.Array:
        centre, window = args
        blocks = jax.vmap(_window_design, (0, None, None, 0, 0, 0, 0))(
            reference, centre, window, mass, mean, covariance, anchor
        )
        return jax.ops.segment_sum(blocks, population, num_segments=n_populations)

    return jax.lax.map(one, (centres, windows))


def window_blocks(
    reference: ArrayLike,
    moments: tuple,
    anchor: ArrayLike,
    population: ArrayLike,
    centres: ArrayLike,
    covariances: ArrayLike,
    n_populations: int,
) -> jax.Array:
    """Assemble [windows, populations, 5, 16] coefficients for one small acquisition block.

    Supply the [sources, 3] reference vectors, the three arrays from
    :func:`anri.refine.moments.rendered_sources`, [sources, 15] intensive anchor moments,
    and [sources] integer population indices in ``[0, n_populations)``. Each reflection of each
    phase has its own source. A source contributes to every Gaussian window, including windows centred
    on a different population. For a common cell fade, weight the renderer's cells before computing
    their moments. Compare against direct cell sums to quantify kernel and aperture errors.
    """
    with float64():
        args = (reference, *moments, anchor)
        return _blocks(
            *(jnp.asarray(x, jnp.float64) for x in args),
            jnp.asarray(population),
            jnp.asarray(centres, jnp.float64),
            jnp.asarray(covariances, jnp.float64),
            n_populations,
        )


@partial(jax.jit, static_argnames="n_populations")
def _cell_blocks(
    reference: jax.Array,
    g: jax.Array,
    light: jax.Array,
    anchor: jax.Array,
    population: jax.Array,
    centres: jax.Array,
    windows: jax.Array,
    n_populations: int,
) -> jax.Array:
    def one(args: tuple) -> jax.Array:
        centre, window = args

        def source(ref: jax.Array, cells: jax.Array, counts: jax.Array, x: jax.Array) -> jax.Array:
            target = _soft_window(cells, counts, centre, window)
            block = _design(ref, target[0], centre)
            return block.at[:, 0].set(target - block[:, 1:] @ x)

        blocks = jax.vmap(source)(reference, g, light, anchor)
        return jax.ops.segment_sum(blocks, population, num_segments=n_populations)

    return jax.lax.map(one, (centres, windows))


def cell_blocks(
    reference: ArrayLike,
    cells: tuple,
    anchor: ArrayLike,
    population: ArrayLike,
    centres: ArrayLike,
    covariances: ArrayLike,
    n_populations: int,
) -> jax.Array:
    """Build the small-block response from each rendered cell directly (:eq:`rf-direct-anchor`).

    Arguments as for :func:`window_blocks`, with the two arrays from
    :func:`anri.refine.moments.rendered_cells` in place of the Gaussian source moments.
    The [windows, populations, 5, 16] blocks add over fixed batches of sources in the acquisition.
    Cell weights and masks must match those of the measured windows.
    """
    with float64():
        return _cell_blocks(
            *(jnp.asarray(x, jnp.float64) for x in (reference, *cells, anchor)),
            jnp.asarray(population),
            jnp.asarray(centres, jnp.float64),
            jnp.asarray(covariances, jnp.float64),
            n_populations,
        )


def _physical(pop: jax.Array, determined: jax.Array) -> dict:
    """Read identified moments in the indexed reference axes (rf-effective-stretch)."""
    volume = jnp.where(determined[0], pop[0], jnp.nan)
    valid = determined[0] & (pop[0] > 0)
    scale = jnp.where(valid, pop[0], 1)
    eye = jnp.eye(3, dtype=pop.dtype)
    mean = eye + pop[1:10].reshape(3, 3) / scale
    xx, yy, zz, yz, xz, xy = pop[10:] / scale
    delta = jnp.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    mean_known = valid & jnp.all(determined[1:10])
    metric_known = valid & jnp.all(determined[10:])
    axes, basis = jnp.linalg.eigh(delta)
    positive = axes[0] > -1
    # (1 + e)**(-1/2) - 1 in difference form, including when e is a microstrain.
    root = jnp.sqrt(jnp.where(positive, 1 + axes, 1))
    strain = (basis * (-axes / (root * (1 + root)))) @ basis.T
    rotation, _ = polar(mean, method="svd")
    return {
        "volume": volume,
        "mean_deformation": jnp.where(mean_known, mean, jnp.nan),
        "reciprocal_metric": jnp.where(metric_known, eye + delta, jnp.nan),
        "polar_rotation": jnp.where(mean_known & (jnp.linalg.det(mean) > 0), rotation, jnp.nan),
        "effective_strain": jnp.where(metric_known & positive, strain, jnp.nan),
    }


def _determined(vt: jax.Array, measured: jax.Array, populations: int) -> jax.Array:
    """Find coordinates whose unit vector lies in the retained row space."""
    rows = jnp.where(measured[:, None], vt, 0)
    n = 16 * populations

    def population(i: jax.Array) -> jax.Array:
        indices = i * 16 + jnp.arange(16)
        # Explicit residual: 1 - leverage would lose half the available precision near zero.
        residual = rows.T @ rows[:, indices] - (jnp.arange(n)[:, None] == indices)
        return jnp.linalg.norm(residual, axis=0) <= max(vt.shape) * jnp.finfo(vt.dtype).eps

    return jax.lax.cond(
        measured.sum() == n,
        lambda: jnp.ones((populations, 16), bool),
        lambda: jax.lax.map(population, jnp.arange(populations)),
    )


@jax.jit
def _fit(response: jax.Array, data: jax.Array, whitener: jax.Array | None) -> dict:
    rows, populations = response.shape[:2]
    matrix = response.transpose(0, 2, 1, 3).reshape(rows, 5, populations * 16)
    if whitener is not None:
        matrix = whitener @ matrix
        data = (whitener @ data[..., None])[..., 0]
    matrix = matrix.reshape(rows * 5, populations * 16)
    u, s, vt = jnp.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * jnp.finfo(s.dtype).eps * s[0]
    measured = s > tolerance
    # A numerical null has no measured coefficient. Preserve all remaining directions, including weak ones.
    inverse = (vt.T * jnp.where(measured, 1 / jnp.where(measured, s, 1), 0)) @ u.T
    projected = (inverse @ data.ravel()).reshape(populations, 16)
    estimator = inverse.reshape(populations * 16, rows, 5)
    if whitener is not None:
        estimator = jnp.einsum("prf,rfg->prg", estimator, whitener)
    determined = _determined(vt, measured, populations)
    return {
        "projected": projected,
        "estimator": estimator.reshape(populations, 16, rows, 5),
        "determined": determined,
        "rank": measured.sum(),
        "singular_values": s,
        "right_vectors": vt,
        "numerical_tolerance": tolerance,
        "residual": (matrix @ projected.ravel()).reshape(rows, 5) - data,
        **jax.vmap(_physical)(projected, determined),
    }


def fit(response: ArrayLike, statistics: ArrayLike, whitener: ArrayLike | None = None) -> dict:
    """Fit the independent volumes, first moments and metrics of a small block of populations together.

    Parameters
    ----------
    response
        [rows, populations, 5, 16] coefficient blocks in the basis of :eq:`rf-round`.
        :func:`design` builds them for complete, corrected ray measurements. May include multiple phases.
    statistics
        [rows, 5] unnormalised measured sums, in the same centred basis as ``response``.
    whitener
        Optional [rows, 5, 5] left factors applied to the data and response. With no factors the
        residual is in the input feature units. This dense diagnostic is for small reference problems.

    Returns
    -------
    dict
        "projected" [populations, 16] is the minimum-norm solution in the units of the supplied
        basis: V, the nine row-major entries of the integrated first deformation moment minus V I,
        and the integrated reciprocal metric minus V I (xx, yy, zz, yz, xz, xy). In a numerical
        null space the data determine only the projection. "rank", "singular_values", "right_vectors"
        (rows in decreasing singular-value order) and "numerical_tolerance" describe that projection.
        "residual" is the predicted minus measured statistic after optional whitening. The numerical
        rank describes arithmetic precision; statistical resolution needs the noise and bias in :eq:`rf-smin`.

        "estimator" [populations, 16, rows, 5] maps the original measurements to the fitted projection.
        "determined" flags the individually estimable coordinates. "volume", "mean_deformation",
        "reciprocal_metric", "polar_rotation" and "effective_strain" describe each population in the
        sample axes of its indexed reference (:eq:`rf-effective-stretch`). Left-multiply the indexed
        orientation by the polar rotation. Unresolved or undefined tensor readouts are NaN.
    """
    shape = np.shape(response)
    if len(shape) != 4 or shape[2:] != (5, 16) or min(shape[:2]) == 0:
        raise ValueError("response must have shape [rows, populations, 5, 16] with at least one row and population")
    if np.shape(statistics) != (shape[0], 5):
        raise ValueError("statistics must have shape [rows, 5]")
    if whitener is not None and np.shape(whitener) != (shape[0], 5, 5):
        raise ValueError("whitener must have shape [rows, 5, 5]")
    with float64():
        w = None if whitener is None else jnp.asarray(whitener, jnp.float64)
        return _fit(jnp.asarray(response, jnp.float64), jnp.asarray(statistics, jnp.float64), w)


def contrast(result: dict, coefficients: ArrayLike, covariance: ArrayLike, bias_bound: ArrayLike) -> dict:
    """Propagate measurement noise and systematic bounds to a specified linear contrast (:eq:`rf-linear`).

    Supply :func:`fit`'s result, [populations, 16] coefficients, the full measurement covariance
    [rows, 5, rows, 5] and nonnegative [rows, 5] absolute bias bounds, both before optional whitening.
    A nonestimable contrast has NaN estimate, standard error and bias bound. This tests only the
    specified contrast. Its uncertainty depends on the covariance and bias information supplied.
    """
    with float64():
        q = jnp.asarray(coefficients, jnp.float64)
        est = result["estimator"]
        if (
            q.shape != est.shape[:2]
            or np.shape(covariance) != est.shape[2:] * 2
            or np.shape(bias_bound) != est.shape[2:]
        ):
            raise ValueError("coefficients, measurement covariance or bias bounds have incompatible dimensions")
        bound = np.asarray(bias_bound, float)
        if not np.all(np.isfinite(bound) & (bound >= 0)):
            raise ValueError("bias bounds must be finite and nonnegative")
        vt = result["right_vectors"]
        keep = result["singular_values"] > result["numerical_tolerance"]
        target = q.ravel()
        residual = target - vt.T @ jnp.where(keep, vt @ target, 0)
        known = jnp.linalg.norm(residual) <= np.finfo(float).eps * max(vt.shape) * jnp.linalg.norm(target)
        w = jnp.einsum("ij,ijrf->rf", q, est)
        variance = jnp.einsum("rf,rfsg,sg->", w, jnp.asarray(covariance, jnp.float64), w)
        return {
            "determined": known,
            "estimate": jnp.where(known, jnp.sum(q * result["projected"]), jnp.nan),
            "standard_error": jnp.where(known, jnp.sqrt(variance), jnp.nan),
            "bias_bound": jnp.where(known, jnp.sum(jnp.abs(w) * bound), jnp.nan),
        }
