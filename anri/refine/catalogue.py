"""Catalogue of indexed sources and their illuminated scan rows for map refinement."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from tempfile import SpooledTemporaryFile

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.spatial import KDTree

from anri.diffract.factors import lorentz_polarisation
from anri.diffract.scatter import k_out_to_tth_eta
from anri.fwd.peak import hkl_to_k_omega
from anri.fwd.render import _phase_jax, _row_arrays, _undistort, render_peaks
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
          y: jax.Array, shape: tuple) -> jax.Array:  # fmt: skip
    """Intersect forward rays from their actual row origins with the active rectangle of raw pixels."""
    frame, beam = geom["frame"], geom["k_in_lab"]
    ds, df, corner = (geom[k] for k in ("s_step_lab", "f_step_lab", "det_origin_lab"))
    normal = jnp.cross(ds, df)

    def one(p: jax.Array, h: jax.Array, b: jax.Array, y: jax.Array) -> jax.Array:
        _, ko, om, _ = hkl_to_k_omega(entries["ubi"][p], hkls[h], 1 - 2 * b, geom["wavelength"], beam, 0.0, 0.0, frame)
        origin = origin_lab(entries["pos"][p], beam, om, frame, y, jnp.logical_not(geom["voxel_3d"]))
        sc, fc = raytrace_to_det(ko, origin, ds, df, corner)
        if "spatial" in geom:
            (sc, fc), _ = _undistort(jnp.array([sc, fc]), geom)
        forward = ((corner - origin) @ normal) * (ko @ normal) > 0
        return forward & (sc >= -0.5) & (sc < shape[0] - 0.5) & (fc >= -0.5) & (fc < shape[1] - 0.5)

    return jax.vmap(one)(pop, refl, branch, y)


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


def _pack_rows(row: np.ndarray, src: np.ndarray, batch: int) -> tuple:
    """Pack sorted row/source pairs into single-row batches with repeated end padding."""
    counts = np.bincount(row)
    batches = (counts + batch - 1) // batch
    row_ids = np.repeat(np.arange(len(counts), dtype=np.int32), batches)
    pad = np.r_[np.int32(0), np.cumsum(batches * batch - counts, dtype=np.int32)[:-1]]
    take = np.arange(len(row), dtype=np.int32) + pad[row]
    ends = np.cumsum(counts, dtype=np.int32)
    ids = np.arange(len(row_ids) * batch, dtype=np.int32).reshape(-1, batch)
    ids -= pad[row_ids, None]
    return row_ids, src[np.minimum(ids, ends[row_ids, None] - 1)], take


@partial(jax.jit, static_argnames=("window", "det_shape"))
def _render_batches(row: jax.Array, ids: jax.Array, sources: dict, ent: dict, h: jax.Array, f: jax.Array,
                    geo: dict, motors: dict, omega: jax.Array, window: tuple, det_shape: tuple) -> tuple:
    """Read several single-row batches with one dispatch and no host pixels."""
    def one(args: tuple) -> tuple:
        r, s = args
        motor = jax.tree_util.tree_map(lambda x: x[r], motors)
        return _render_read(sources["pop"][s], sources["refl"][s], sources["branch"][s], ent,
                            h, f, geo, motor, window, det_shape, omega[r], sources["g0"][s])
    return jax.lax.map(one, (row, ids))


def _ranges(left: np.ndarray, right: np.ndarray, size: int) -> Iterator[tuple]:
    """Expand integer ranges in bounded blocks, preserving the order of the ranges."""
    ends = np.cumsum(right - left, dtype=np.int64)
    shift = right - ends
    for start in range(0, int(ends[-1]), size):
        pos = np.arange(start, min(start + size, ends[-1]))
        i = np.searchsorted(ends, pos, side="right").astype(np.int32)
        yield i, pos + shift[i]


@jax.jit
@jax.vmap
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
        project_batch = min(len(pop), 2**17)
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
        motors = _row_arrays(om, dy)
        motor, angles, device_table = jax.device_put((motors, om, table))
        lo, hi, distinct = jax.device_get(_row_range(motor))
        if not distinct.all():
            raise ValueError("frame readings within a row must have distinct omega")
        # A range query per source avoids applying the largest possible tail
        # (often an off-detector source) to every row of every reflection.
        mid = motors["dty_mid"]
        order = np.argsort(mid)
        extra = np.maximum(mid - lo, hi - mid).max()
        screen = min(len(pop) * len(om), 2**17)
        group = min(64, max(1, (len(pop) + batch - 1) // batch))
        for tails in (False, True):
            margin = _tail_margin(maximum, emission, orbit[pop], geom, min_mass) if tails else np.full(len(pop), near)
            use = np.flatnonzero(visible & ((margin > near) if tails else True)).astype(np.int32)
            if not len(use) or (tails and not across):
                continue
            width = margin[use] / across + extra if across else np.full(len(use), np.inf)
            guard = 8 * np.finfo(float).eps * (np.abs(required[use]) + np.max(np.abs(mid)) + width)
            left = np.searchsorted(mid[order], required[use] - width - guard)
            right = np.searchsorted(mid[order], required[use] + width + guard, side="right")
            for ix, ri in _ranges(left, right, 2**22):
                r, ids = order[ri].astype(np.int32), use[ix]
                distance = across * np.maximum(np.maximum(lo[r] - required[ids], required[ids] - hi[r]), 0)
                om0 = nearest_omega(angle[ids], motors["omega_mid"][r])
                keep = (distance <= margin[ids]) & (om0 >= motors["omega_min"][r]) & (om0 <= motors["omega_max"][r])
                if tails:
                    keep &= distance > near
                r, ids = r[keep], ids[keep]
                detected = np.empty(len(ids), bool)
                for live, padded in _batches(np.arange(len(ids)), screen):
                    s = ids[padded]
                    hits = _hits(pop[s], refl[s], branch[s], ent, h, geo, motors["dty_mid"][r[padded]], det_shape)
                    detected[live] = np.asarray(hits)[:len(live)]
                if not detected.any():
                    continue
                r, ids = r[detected], ids[detected]
                perm = np.argsort(r, kind="stable")
                r, ids = r[perm], ids[perm]
                rows, packed, take = _pack_rows(r, ids, batch)
                for live, padded in _batches(np.arange(len(rows)), group):
                    values = _render_batches(rows[padded], packed[padded], device_table, ent, h, f, geo,
                                             motor, angles, window, det_shape)
                    first = live[0] * batch
                    a, b = np.searchsorted(take, [first, first + len(live) * batch])
                    pick = take[a:b] - first
                    m, mu, cov = jax.device_get(values)
                    mass = m.ravel()[pick]
                    src = ids[a:b]
                    np.maximum.at(maximum, src, mass)
                    kept = mass > min_mass * maximum[src]
                    if kept.any():
                        chunks.append((r[a:b][kept], src[kept], mass[kept],
                                       mu.reshape(-1, 3)[pick[kept]], cov.reshape(-1, 3, 3)[pick[kept]]))
    if not chunks:
        return empty
    # Sort just the keys. Copy each batch's large moment columns directly
    # to their final positions, releasing that batch as it goes.
    row_id, src, mass = (np.concatenate([part[k] for part in chunks]) for k in range(3))
    use = np.flatnonzero(mass > min_mass * maximum[src])
    use = use[np.lexsort((src[use], row_id[use]))]
    target = np.full(len(src), -1, np.int32)
    target[use] = np.arange(len(use), dtype=np.int32)
    mean, cov = np.empty((len(use), 3)), np.empty((len(use), 3, 3))
    end = len(src)
    while chunks:
        _, _, _, mu, covariance = chunks.pop()
        index = target[end - len(mu):end]
        keep = index >= 0
        mean[index[keep]], cov[index[keep]] = mu[keep], covariance[keep]
        end -= len(mu)
    return {"row": row_id[use], "src": src[use], "mass": mass[use], "mean": mean, "cov": cov}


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
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0], group))
    change = group[order[1:]] != group[order[:-1]]
    for axis in range(3):
        change |= key[order[1:], axis] != key[order[:-1], axis]
    starts = np.flatnonzero(np.r_[True, change][:len(g)])
    first = order[starts]
    count = np.diff(starts, append=len(g))
    win = np.empty(len(g), np.int32)
    win[order] = np.repeat(np.arange(len(first), dtype=np.int32), count)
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


def _neighbours(lit: dict, sources: dict, windows: dict, reach: float) -> dict:
    """Return CSR offsets and ascending lit indices. Bound the scratch space of each ball query."""
    if not np.isfinite(reach) or reach < 0:
        raise ValueError("reach must be finite and nonnegative")
    c, w = windows["centre"], windows["wcov"]
    mean = np.asarray(lit["mean"], float)
    group = 2 * np.asarray(lit["row"], np.int64) + np.asarray(sources["branch"])[lit["src"]]
    wgroup = 2 * windows["wrow"].astype(np.int64) + windows["wbranch"]
    counts = np.zeros(len(c), np.int64)
    # Roll large catalogues onto temporary storage as the queries finish.
    # This avoids keeping two copies of all pairs during concatenation.
    with SpooledTemporaryFile(max_size=_NEIGHBOUR_BYTES) as file:
        for part in _neighbour_blocks(mean, group, c, w, wgroup, reach, counts):
            file.write(part.tobytes())
        size = file.tell()
        file.seek(0)
        if size > _NEIGHBOUR_BYTES:
            nbr = np.memmap(file, dtype=np.int32, mode="r+", shape=(size // 4,))
        else:
            nbr = np.frombuffer(file.read(), np.int32).copy()
    return {"ptr": np.r_[0, counts.cumsum()], "nbr": nbr}


_NEIGHBOUR_BYTES = 512 << 20
_DENSE_SLOTS = 2**18


def _neighbour_blocks(mean: np.ndarray, group: np.ndarray, c: np.ndarray, w: np.ndarray, wgroup: np.ndarray,
                      reach: float, counts: np.ndarray) -> Iterator[np.ndarray]:
    """Fill counts and yield the ordered neighbours of complete window blocks."""
    # Separate scan rows and branches by more than any query diameter
    # in a fourth coordinate. A block can span many groups, or part of one.
    order = np.argsort(group, kind="stable")
    sorted_groups = group[order]
    for start in range(0, len(c), 65536):
        stop = min(start + 65536, len(c))
        g = wgroup[start:stop]
        lo, hi = np.searchsorted(sorted_groups, [g.min(), g.max() + 1])
        ids = order[lo:hi]
        if not len(ids):
            continue
        cov = w[start:stop]
        radius = reach * np.sqrt(np.linalg.eigvalsh(cov)[:, -1])
        radius = np.nextafter(radius * (1 + 8 * np.finfo(float).eps), np.inf)
        gap = max(1., 2 * radius.max())
        tree = KDTree(np.column_stack((mean[ids], gap * (sorted_groups[lo:hi] - g.min()))))
        centres = np.column_stack((c[start:stop], gap * (g - g.min())))
        whiten = np.linalg.inv(np.linalg.cholesky(cov))
        # Count before listing. One dense window can exceed the target,
        # but no other window then needs to be held alongside it.
        sizes = tree.query_ball_point(centres, radius, return_length=True)
        ends = np.cumsum(sizes)
        cuts = np.flatnonzero(np.diff((ends - sizes) // 2**19)) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(g)]):
            if ends[b - 1] == (ends[a - 1] if a else 0):
                continue
            candidates = tree.query_ball_point(centres[a:b], radius[a:b], return_sorted=True)
            j = ids[np.concatenate(candidates).astype(np.intp)]
            i = np.repeat(np.arange(a, b), sizes[a:b])
            delta = (whiten[i] @ (mean[j] - c[start + i])[..., None])[..., 0]
            use = np.einsum("ij,ij->i", delta, delta) <= reach**2
            counts[start + a:start + b] = np.bincount(i[use] - a, minlength=b - a)
            yield j[use].astype(np.int32)


def _width(system: dict) -> int:
    if "ptr" not in system:
        return system["nbr"].shape[1]
    ptr = system["ptr"]
    if isinstance(ptr, jax.Array):
        with float64():
            return int(jnp.max(jnp.diff(ptr), initial=0))
    return int(np.max(np.diff(ptr), initial=0))


def _dense_rows(system: dict, index: np.ndarray) -> np.ndarray:
    """Expand a small selection of CSR rows for dense diagnostics and comparisons."""
    if "ptr" not in system:
        return system["nbr"][index]
    ptr = system["ptr"]
    length = ptr[index + 1] - ptr[index]
    width = int(np.max(length, initial=0))
    out = np.full((len(index), width), -1, np.int32)
    row = np.repeat(np.arange(len(index)), length)
    slot = np.arange(len(row)) - (length.cumsum() - length)[row]
    out[row, slot] = system["nbr"][ptr[index[row]] + slot]
    return out


def neighbours(lit: dict, sources: dict, windows: dict, reach: float) -> np.ndarray:
    """Find lit means inside each same-row, same-branch ellipsoid, in ascending lit-entry order."""
    return _dense_rows(_neighbours(lit, sources, windows, reach), np.arange(len(windows["centre"])))


def assemble(reference_ubi: ArrayLike, entries: dict, hkls: ArrayLike, f2: ArrayLike, omega: ArrayLike, dty: ArrayLike,
             geom: dict, det_shape: tuple[int, int], window: tuple[int, int, int], min_mass: float, batch: int,
             rel_width: float, reach: float = 6, etacut: float = 0.2, merge: float = 0.25) -> dict:  # fmt: skip
    """Build the source, lit-entry and measurement tables before reading data.

    Each lit entry (``row``, ``src``) contributes unit-volume ``mass``, ``mean`` and ``cov``.
    Its ``win`` index identifies one fixed measurement (``wrow``, ``wbranch``, ``centre``, ``wcov``).
    The centre uses the indexed vectors and the merge grid of :eq:`rf-map-operator`. Read
    cells out to ``reach`` window widths. Each measurement's ``nbr`` lists lit-entry indices
    out to one further width. Above 1 MiB padded, ``ptr`` gives offsets into the flat
    ``nbr`` array. Small tables keep their two-dimensional layout padded with -1.
    """
    if not np.isfinite(reach) or reach < 0:
        raise ValueError("reach must be finite and nonnegative")
    source = sources(reference_ubi, hkls)
    lit = lit_entries(entries, source, hkls, f2, omega, dty, geom, det_shape, window, min_mass, batch, etacut)
    measurement = windows(lit, source, rel_width, merge)
    pairs = _neighbours(lit, source, measurement, reach + 1)
    n = len(measurement["centre"])
    if n * int(np.max(np.diff(pairs["ptr"]), initial=0)) <= _DENSE_SLOTS:
        pairs = {"nbr": _dense_rows(pairs, np.arange(n))}
    return {**source, **lit, **measurement, **pairs}
