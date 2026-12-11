"""Catalogue of indexed sources and their illuminated scan rows for map refinement."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.spatial import KDTree

from anri.diffract.factors import lorentz_polarisation
from anri.diffract.scatter import k_out_to_tth_eta
from anri.fwd.peak import hkl_to_k_omega
from anri.fwd.render import _phase_jax, _undistort, make_row, render_peaks
from anri.geom.beam import beam_basis
from anri.geom.detector import raytrace_to_det
from anri.geom.gonio import find_dty_for_beam_xy, nearest_omega, origin_lab
from anri.maths.utils import float64
from anri.refine import moments


def _geometry(geom: dict) -> dict:
    """Put the geometry on device with float64 calibrations and integral indices."""
    def cast(value: ArrayLike) -> jax.Array:
        array = jnp.asarray(value)
        if jnp.issubdtype(array.dtype, jnp.floating) and array.dtype != jnp.float64:
            return array.astype(jnp.float64)
        return array

    return jax.tree_util.tree_map(cast, geom)


def sources(reference_ubi: ArrayLike, hkls: ArrayLike) -> dict:
    """List (population, reflection, branch) in that order, with the indexed sample-frame g0."""
    ubi, h = np.asarray(reference_ubi, float), np.asarray(hkls, float)
    if ubi.ndim != 3 or ubi.shape[1:] != (3, 3) or h.ndim != 2 or h.shape[1] != 3:
        raise ValueError("supply [populations, 3, 3] reference UBIs and [reflections, 3] hkls")
    g = np.linalg.solve(ubi, np.broadcast_to(h.T, (len(ubi), 3, len(h)))).swapaxes(1, 2)
    return {
        "pop": np.repeat(np.arange(len(ubi), dtype=np.int32), 2 * len(h)),
        "refl": np.tile(np.repeat(np.arange(len(h), dtype=np.int32), 2), len(ubi)),
        "branch": np.tile(np.array([0, 1], np.int32), len(ubi) * len(h)),
        "g0": np.repeat(g.reshape(-1, 3), 2, axis=0),
    }


@jax.jit
def _predict(pop: jax.Array, refl: jax.Array, branch: jax.Array, entries: dict, hkls: jax.Array, geom: dict) -> tuple:
    """Bragg omega, dty on the beam, eta and LP of the current trial, before choosing rows."""
    frame, beam = geom["frame"], geom["k_in_lab"]

    def one(p: jax.Array, h: jax.Array, b: jax.Array) -> tuple:
        ki, ko, om, valid = hkl_to_k_omega(
            entries["ubi"][p], hkls[h], 1 - 2 * b, geom["wavelength"], beam, 0.0, 0.0, frame
        )
        dy = find_dty_for_beam_xy(entries["pos"][p], beam, om, frame)
        _, eta = k_out_to_tth_eta(ko, ki)
        lp = lorentz_polarisation(ki, ko, frame, geom["pol_factor"])
        return om, dy, jnp.where(valid, jnp.abs(jnp.sin(jnp.radians(eta))), -1), lp

    return jax.vmap(one)(pop, refl, branch)


@jax.jit
def _hits(pop: jax.Array, refl: jax.Array, branch: jax.Array, entries: dict, hkls: jax.Array, geom: dict,
          y: float, shape: tuple) -> jax.Array:  # fmt: skip
    """Intersect forward rays from their actual row origins with the active rectangle of raw pixels."""
    frame, beam = geom["frame"], geom["k_in_lab"]
    ds, df, corner = (geom[k] for k in ("s_step_lab", "f_step_lab", "det_origin_lab"))
    normal = jnp.cross(ds, df)

    def one(p: jax.Array, h: jax.Array, b: jax.Array) -> jax.Array:
        _, ko, om, _ = hkl_to_k_omega(entries["ubi"][p], hkls[h], 1 - 2 * b, geom["wavelength"], beam, 0.0, 0.0, frame)
        origin = origin_lab(entries["pos"][p], beam, om, frame, y, jnp.logical_not(geom["voxel_3d"]))
        sc, fc = raytrace_to_det(ko, origin, ds, df, corner)
        if "spatial" in geom:
            (sc, fc), _ = _undistort(jnp.array([sc, fc]), geom)
        forward = ((corner - origin) @ normal) * (ko @ normal) > 0
        return forward & (sc >= -0.5) & (sc < shape[0] - 0.5) & (fc >= -0.5) & (fc < shape[1] - 0.5)

    return jax.vmap(one)(pop, refl, branch)


def _batches(indices: np.ndarray, size: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Give the live indices and a fixed-size copy padded by repeating the last live index."""
    for start in range(0, len(indices), size):
        live = indices[start : start + size]
        yield live, np.pad(live, (0, size - len(live)), mode="edge") if len(live) < size else live


@partial(jax.jit, static_argnames=("window", "det_shape"))
def _render_read(pop: jax.Array, refl: jax.Array, branch: jax.Array, entries: dict, hkls: jax.Array,
                 f2: jax.Array, geom: dict, row: dict, window: tuple, det_shape: tuple, omega: jax.Array,
                 reference: jax.Array, origins: tuple | None = None) -> tuple:  # fmt: skip
    """Render a batch and read its ten moments without returning its raw pixels to the host."""
    fr, px, light, _ = render_peaks(pop, refl, branch, entries, hkls, f2, geom, row, window, det_shape, origins)
    if "detector_mask" in geom:
        light = jnp.where(geom["detector_mask"][px // det_shape[1], px % det_shape[1]], 0, light)
    return moments.rendered_sources(fr, px, light, omega, det_shape[1], geom, reference)


def _row_moments(candidates: np.ndarray, sources: dict, entries: dict, hkls: jax.Array, f2: jax.Array, geom: dict,
                 row: dict, omega: np.ndarray, det_shape: tuple, window: tuple, batch: int) -> Iterator[tuple]:  # fmt: skip
    """Screen candidate centres, then render and read fixed batches entirely on device."""
    pop, refl, branch, g0 = (sources[k] for k in ("pop", "refl", "branch", "g0"))
    screen_batch = min(len(pop), max(256, batch), 16384)
    motor = jnp.asarray(omega)
    for live, ix in _batches(candidates, screen_batch):
        hits = _hits(pop[ix], refl[ix], branch[ix], entries, hkls, geom, row["dty_mid"], det_shape)
        detected = live[np.asarray(hits)[: len(live)]]
        for selected, padded in _batches(detected, batch):
            values = _render_read(pop[padded], refl[padded], branch[padded], entries, hkls, f2, geom, row,
                                  window, det_shape, motor, g0[padded])
            mass, mean, cov = jax.device_get(values)
            n = len(selected)
            yield selected, mass[:n], mean[:n], cov[:n]


@jax.jit
def _row_range(row: dict) -> tuple:
    """Bound dty over both ends of every exposure using make_row's within-frame rates."""
    om, edges = row["omega_sorted"], row["omega_edges"]
    y, rate = row["dty_sorted"], row["dty_rate_sorted"]
    left = y + rate * (edges[:-1] - om)
    right = y + rate * (edges[1:] - om)
    return jnp.minimum(left.min(), right.min()), jnp.maximum(left.max(), right.max()), jnp.all(jnp.diff(om) > 0)


def _tail_margin(
    maximum: np.ndarray, strength: np.ndarray, orbit: np.ndarray, geom: dict, min_mass: float
) -> np.ndarray:
    """Across-beam distance beyond which the renderer cannot pass the measured relative mass cut."""
    sigma, size = float(geom["sig_beam"]), float(geom["voxel_size"])
    support = float(geom["width_beam"]) / 2 + size / np.sqrt(2)
    # int-chord: the voxel has area size**2, and the beam's flat top and the voxel's half diagonal
    # shift the closest Gaussian ordinate by at most 'support'. A cube's vertical illuminated share is <= 1.
    beam = np.asarray(geom["k_in_lab"])
    peak = size**2 / (np.sqrt(2 * np.pi) * sigma) * np.linalg.norm(beam) / np.hypot(*beam[:2])
    # L >= 1. P >= (1-|p|)/2 for mixed polarisation. For pure polarisation a nonzero 1-dot**2
    # is at least half an ulp at one. As for cell_readings, used detector cells must have nonzero LP.
    p = abs(float(geom["pol_factor"]))
    pmin = (1 - p) / 2 if p < 1 else np.finfo(float).eps / 2
    # render._beam_fold caps beta*sd at 3 and only narrows the variance. The frame residual in
    # _render_peaks is capped at exp(30), so even a folded peak gains at most exp(9/2 + 30)
    # over max(beam at Bragg omega, tiny). The integrated pixel fractions sum to at most one.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_cut = np.log(min_mass) + np.log(maximum) - np.log(strength) + np.log(pmin) - (4.5 + 30 + np.log(2.0))
        nsigma = np.sqrt(2 * np.maximum(0, np.log(peak) - log_cut))
    # Below the log-beam floor even the brightest row may be a tail. Any omega moves the voxel
    # by at most its orbit diameter. Beyond another 40 sigma all float64 Gaussian ordinates in
    # beam_weight underflow, so the renderer's explicit (frame weight > 0) mask is false.
    return support + np.where(log_cut > np.log(np.finfo(float).tiny), sigma * nsigma, 2 * orbit + 40 * sigma)


def lit_entries(entries: dict, sources: dict, hkls: ArrayLike, f2: ArrayLike, omega: ArrayLike, dty: ArrayLike,
                geom: dict, det_shape: tuple[int, int], window: tuple[int, int, int], min_mass: float, batch: int,
                etacut: float = 0.2) -> dict:  # fmt: skip
    """Render unit-density light and retain rows strictly above each source's relative mass cut.

    ``entries`` contains one trial UBI and position per population, with optional renderer ``sig_rot``
    and ``optical_depth``. The predicted Bragg centre must be on the detector, inside the row's frame
    edges and at or above the eta cut. Frame motion and LP correction use the same paths as the block refiner.
    A first pass covers the flat top, the voxel half diagonal and ten beam sigmas (4.25 FWHM).
    A second pass covers any further rows that can exceed the measured per-source cut.
    ``window`` is the renderer's odd (frames, slow, fast) support. ``batch`` bounds its live source cells.
    Indices are int32 in (row, source) order. Mass, mean and covariance are host float64 arrays.
    """
    om, dy = np.asarray(omega, float), np.asarray(dty, float)
    if om.ndim != 2 or dy.shape != om.shape or om.shape[1] < 2 or not (np.isfinite(om).all() and np.isfinite(dy).all()):
        raise ValueError("supply finite matching [rows, frames] motors with at least two frames per row")
    if not isinstance(batch, (int, np.integer)) or batch < 1 or not np.isfinite(min_mass) or min_mass < 0:
        raise ValueError("batch must be a positive integer and min_mass must be finite and nonnegative")
    if not 0 <= etacut <= 1:
        raise ValueError("etacut must be between zero and one")
    pop, refl, branch = (np.asarray(sources[k], np.int32) for k in ("pop", "refl", "branch"))
    table = {"pop": pop, "refl": refl, "branch": branch, "g0": np.asarray(sources["g0"], float)}
    empty = {
        "row": np.empty(0, np.int32),
        "src": np.empty(0, np.int32),
        "mass": np.empty(0),
        "mean": np.empty((0, 3)),
        "cov": np.empty((0, 3, 3)),
    }
    if not len(pop) or not len(om) or min_mass >= 1:
        return empty
    pos = np.asarray(entries["pos"], float)
    hkls, f2 = np.asarray(hkls, float), np.asarray(f2, float)
    if pos.shape != (len(pos), 3) or np.shape(entries["ubi"]) != (len(pos), 3, 3):
        raise ValueError("supply one three-dimensional position and one trial UBI per population")
    if f2.ndim != 1 or hkls.shape != (len(f2), 3):
        raise ValueError("supply one structure factor squared per reflection")
    if (
        refl.shape != pop.shape
        or branch.shape != pop.shape
        or table["g0"].shape != (len(pop), 3)
        or pop.min() < 0
        or pop.max() >= len(pos)
        or refl.min() < 0
        or refl.max() >= len(f2)
        or branch.min() < 0
        or branch.max() > 1
    ):
        raise ValueError("inconsistent source table or invalid population, reflection or branch index")
    det_shape, window = tuple(det_shape), tuple(window)
    frame = geom["frame"]
    orbit = np.linalg.norm((pos @ np.asarray(frame["R_A"]).T + np.asarray(frame["t_A"]))[:, :2], axis=1)
    chunks = []
    with float64():
        ent, h, f = _phase_jax(
            {**entries, "ubi": jnp.asarray(entries["ubi"], jnp.float64), "density": np.ones(len(pos))}, hkls, f2
        )

        geo = _geometry(geom)
        across = abs(float(beam_basis(geo["k_in_lab"])[1] @ geo["frame"]["d"]))
        # Projection is cheap compared with rendering. Compile one bounded shape for each.
        project_batch = min(len(pop), 16384)
        predictions = np.empty((4, len(pop)))
        for live, ids in _batches(np.arange(len(pop), dtype=np.int32), project_batch):
            pred = _predict(pop[ids], refl[ids], branch[ids], ent, h, geo)
            predictions[:, live] = np.asarray(jax.device_get(pred))[:, : len(live)]
        angle, required, sin_eta, lp = predictions
        with np.errstate(invalid="ignore"):  # A zero-strength or invalid tangent source cannot contribute.
            emission = np.asarray(f2)[refl] * lp
        visible = (sin_eta >= etacut) & np.isfinite(emission) & (emission > 0)
        if not across:  # dty parallel to the beam: it cannot select a row horizontally
            required[:] = 0
        near = float(geom["width_beam"]) / 2 + float(geom["voxel_size"]) / np.sqrt(2) + 10 * float(geom["sig_beam"])
        maximum = np.zeros(len(pop))
        # Keep scalar ranges between passes; only the current row's motors are needed on device.
        ranges = []
        for tails in (False, True):
            margin = _tail_margin(maximum, emission, orbit[pop], geom, min_mass) if tails else np.full(len(pop), near)
            use = np.flatnonzero(visible & ((margin > near) if tails else True))
            if not len(use) or (tails and not across):
                continue
            order = use[np.argsort(required[use])]
            sorted_dty = required[order]
            widest = margin[use].max() / across if across else np.inf
            for b, (o, y) in enumerate(zip(om, dy)):
                if tails:
                    lo, hi, mid, start, end = ranges[b]
                else:
                    row = make_row(o, y)
                    lo, hi, distinct = jax.device_get(_row_range(row))
                    if not distinct:
                        raise ValueError("frame readings within a row must have distinct omega")
                    mid, start, end = row["omega_mid"], row["omega_min"], row["omega_max"]
                    ranges.append((lo, hi, mid, start, end))
                left, right = (
                    np.searchsorted(sorted_dty, lo - widest),
                    np.searchsorted(sorted_dty, hi + widest, "right"),
                )
                ids = order[left:right]
                distance = across * np.maximum(np.maximum(lo - required[ids], required[ids] - hi), 0)
                unwrapped = nearest_omega(angle[ids], mid)
                keep = (distance <= margin[ids]) & (unwrapped >= start) & (unwrapped <= end)
                if tails:
                    keep &= distance > near
                    if not keep.any():
                        continue
                    row = make_row(o, y)
                for live, mass, mean, cov in _row_moments(
                    ids[keep], table, ent, h, f, geo, row, o, det_shape, window, batch
                ):
                    keep = mass > min_mass * maximum[live]
                    maximum[live] = np.maximum(maximum[live], mass)
                    if keep.any():
                        chunks.append((np.full(keep.sum(), b, np.int32), live[keep], mass[keep], mean[keep], cov[keep]))
    if not chunks:
        return empty
    row_id, src, mass, mean, cov = map(np.concatenate, zip(*chunks))
    use = np.flatnonzero(mass > min_mass * maximum[src])
    use = use[np.lexsort((src[use], row_id[use]))]
    return {"row": row_id[use], "src": src[use].astype(np.int32), "mass": mass[use], "mean": mean[use], "cov": cov[use]}


def windows(lit: dict, sources: dict, rel_width: float, merge: float = 0.25) -> dict:
    """Partition indexed vectors in each row and branch on the grid of :eq:`rf-map-operator`."""
    if not np.isfinite(rel_width) or rel_width <= 0:
        raise ValueError("rel_width must be finite and positive")
    if not np.isfinite(merge) or merge < 0:
        raise ValueError("merge must be finite and nonnegative")
    g = np.asarray(sources["g0"], float)[lit["src"]]
    length = np.linalg.norm(g, axis=1)
    if np.any(~np.isfinite(length) | (length == 0)):
        raise ValueError("lit indexed vectors must be finite and nonzero")
    row = np.asarray(lit["row"], np.int32)
    branch = np.asarray(sources["branch"], np.int32)[lit["src"]]
    group = 2 * row.astype(np.int64) + branch
    key = g
    if merge and len(g):
        occupied, index = np.unique(group, return_inverse=True)
        index = index.ravel()
        smallest = np.full(len(occupied), np.inf)
        np.minimum.at(smallest, index, length)
        pitch = merge * rel_width * smallest[index] / np.sqrt(3)
        key = np.rint(g / pitch[:, None])
    _, first, win, count = np.unique(
        np.column_stack((group, key)), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    win = win.ravel().astype(np.int32)
    # Sum offsets so a set of identical indexed vectors keeps its centre bit for bit.
    offset = np.zeros((len(first), 3))
    np.add.at(offset, win, g - g[first][win])
    centre = g[first] + offset / count[:, None]
    variance = (rel_width * np.linalg.norm(centre, axis=1)) ** 2
    if np.any(~np.isfinite(variance) | (variance == 0)):
        raise ValueError("the merged window must have a finite, positive width")
    return {
        "win": win,
        "wrow": row[first],
        "wbranch": branch[first],
        "centre": centre,
        "wcov": variance[:, None, None] * np.eye(3),
    }


def neighbours(lit: dict, sources: dict, windows: dict, reach: float) -> np.ndarray:
    """Find lit means inside each same-row, same-branch ellipsoid, in ascending lit-entry order."""
    if not np.isfinite(reach) or reach < 0:
        raise ValueError("reach must be finite and nonnegative")
    c, w = windows["centre"], windows["wcov"]
    mean, row = np.asarray(lit["mean"], float), np.asarray(lit["row"])
    branch = np.asarray(sources["branch"])[lit["src"]]
    group = 2 * row + branch
    order = np.argsort(group, kind="stable")
    wgroup = 2 * windows["wrow"] + windows["wbranch"]
    members = [np.empty(0, np.int32)] * len(c)
    for window_ids in np.split(np.arange(len(c)), np.flatnonzero(np.diff(wgroup)) + 1):
        if not len(window_ids):
            continue
        key = wgroup[window_ids[0]]
        lo, hi = np.searchsorted(group, [key, key + 1], sorter=order)
        ids = order[lo:hi]
        tree = KDTree(mean[ids])
        # Bounding sphere from the largest principal variance, then the window's exact ellipsoid.
        radius = reach * np.sqrt(np.linalg.eigvalsh(w[window_ids])[:, -1])
        radius *= 1 + 8 * np.finfo(float).eps  # round the bounding sphere outwards; the ellipsoid decides
        whiten = np.linalg.inv(np.linalg.cholesky(w[window_ids]))
        for i, r, transform in zip(window_ids, radius, whiten):
            cand = ids[tree.query_ball_point(c[i], np.nextafter(r, np.inf))]
            delta = (mean[cand] - c[i]) @ transform.T
            members[i] = np.sort(cand[np.einsum("ij,ij->i", delta, delta) <= reach**2]).astype(np.int32)
    nbr = np.full((len(c), max(map(len, members), default=0)), -1, np.int32)
    for i, group in enumerate(members):
        nbr[i, : len(group)] = group
    return nbr


def assemble(reference_ubi: ArrayLike, entries: dict, hkls: ArrayLike, f2: ArrayLike, omega: ArrayLike, dty: ArrayLike,
             geom: dict, det_shape: tuple[int, int], window: tuple[int, int, int], min_mass: float, batch: int,
             rel_width: float, reach: float = 6, etacut: float = 0.2, merge: float = 0.25) -> dict:  # fmt: skip
    """Build the source, lit-entry and measurement tables before reading data.

    Each lit entry (``row``, ``src``) contributes unit-volume ``mass``, ``mean`` and ``cov``.
    Its ``win`` index identifies one fixed measurement (``wrow``, ``wbranch``, ``centre``, ``wcov``).
    The centre uses the indexed vectors and the merge grid of :eq:`rf-map-operator`. Read
    cells out to ``reach`` window widths. Each measurement's ``nbr`` lists lit-entry indices
    out to one further width, padded with -1.
    """
    if not np.isfinite(reach) or reach < 0:
        raise ValueError("reach must be finite and nonnegative")
    source = sources(reference_ubi, hkls)
    lit = lit_entries(entries, source, hkls, f2, omega, dty, geom, det_shape, window, min_mass, batch, etacut)
    measurement = windows(lit, source, rel_width, merge)
    return {**source, **lit, **measurement, "nbr": neighbours(lit, source, measurement, reach + 1)}
