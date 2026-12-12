"""Matrix-free map of population moments into overlapping Gaussian windows (:eq:`rf-map-operator`)."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.maths.utils import float64
from anri.refine.rays import _design, _window_design

_PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))


def _arrays(system: dict) -> dict:
    """Take only the operator inputs from the system, keeping indices integral."""
    data = {key: jnp.asarray(system[key], jnp.float64) for key in ("g0", "centre", "wcov", "mass", "mean", "cov")}
    data.update({key: jnp.asarray(system[key], jnp.int32) for key in ("pop", "src", "nbr")})
    if "ptr" in system:
        data["ptr"] = jnp.asarray(system["ptr"], jnp.int64)
    for key in ("response", "metric_offset"):
        if key in system:
            data[key] = jnp.asarray(system[key], jnp.float64)
    if "boundary" in system:
        data["boundary"] = jnp.asarray(system["boundary"], bool)
    return data


def _chunks(length: int, chunk: int) -> jax.Array:
    if chunk < 1:
        raise ValueError("chunk must be positive")
    return jnp.arange((length + chunk - 1) // chunk, dtype=jnp.int32)


def _window_chunk(system: dict, batch: jax.Array, chunk: int) -> tuple:
    """Pad the final chunk with absent neighbours and valid window geometry."""
    length = system["nbr"].shape[0]
    index = batch * chunk + jnp.arange(chunk, dtype=jnp.int32)
    window = jnp.minimum(index, length - 1)
    neighbours = jnp.where(index[:, None] < length, system["nbr"][window], -1)
    return window, neighbours.T


def _response_pair(g: jax.Array, c: jax.Array, window: jax.Array, mass: jax.Array, mean: jax.Array,
                   cov: jax.Array, anchor: jax.Array, offset: jax.Array, response: jax.Array,
                   boundary: jax.Array | bool = False) -> tuple:  # fmt: skip
    """Five features differentiated in the three coordinates of the deformed source vector."""
    def statistic(da: jax.Array) -> tuple:
        dm = response @ da
        symmetric = dm[4:][jnp.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])]
        base = _window_design(g, c, window, mass + dm[0], mean + dm[1:4], cov + symmetric, jnp.zeros_like(anchor))
        target = base[:, 0].at[4].add(base[4, 10:] @ offset)
        return target, base

    jac, design = jax.jacfwd(statistic, has_aux=True)(jnp.zeros_like(g))
    d = anchor[:9].reshape(3, 3) @ g
    w = design[0, 0]
    jac = jac.at[4].add(-2 * w * (g + d) / (c @ c))
    column = design[:, 0] - jac @ d
    column = column.at[4].add(-design[4, 10:] @ anchor[9:])
    template = design[:, 0].at[4].add(design[4, 10:] @ offset)
    return jnp.where(boundary, template, column), jnp.where(boundary, 0, jac), jnp.where(boundary, 0, w)


def _pair_terms(system: dict, anchor: jax.Array, window: jax.Array, entries: jax.Array) -> tuple:
    """Evaluate a tile of window-entry pairs using the reference Gaussian block."""
    j = jnp.maximum(entries, 0)
    s = system["src"][j]
    k = system["pop"][s]
    mass = system["mass"][j]
    active = (entries >= 0) & (mass != 0)
    c, W = system["centre"][window], system["wcov"][window]
    # Empty light has no moments. Give absent pairs a regular solve even for unspecified mean/covariance.
    mean = jnp.where(active[:, None], system["mean"][j], c)
    cov = jnp.where(active[:, None, None], system["cov"][j], 0)
    g = system["g0"][s]
    args = g, c, W, jnp.where(active, mass, 0), mean, cov, anchor[k]
    if "response" in system:
        response = jnp.where(active[:, None, None], system["response"][j], 0)
        boundary = system["boundary"][k] if "boundary" in system else jnp.zeros_like(k, bool)
        column, jac, w = jax.vmap(_response_pair)(*args, system["metric_offset"][k], response, boundary)
        return k, g, column, jac, w
    design = jax.vmap(_window_design)(*args)
    return k, g, design[:, :, 0], None, design[:, 0, 0]


def _expand(g: jax.Array, c: jax.Array, column: jax.Array, jac: jax.Array | None, w: jax.Array) -> jax.Array:
    design = _design(g, w, c).at[..., 0].set(column)
    if jac is not None:
        first = (jac[..., None] * g[..., None, None, :]).reshape(*g.shape[:-1], 5, 9)
        design = design.at[..., 1:10].set(first)
    return design


def _pairs(system: dict, anchor: jax.Array, window: jax.Array, entries: jax.Array) -> tuple:
    k, g, column, jac, w = _pair_terms(system, anchor, window, entries)
    return k, _expand(g, system["centre"][window], column, jac, w)


def _stream(
    system: dict, anchor: jax.Array, chunk: int, *, x: jax.Array | None = None,
    r: jax.Array | None = None, metric: jax.Array | None = None, whitener: jax.Array | None = None,
    n_populations: int | None = None,
) -> jax.Array:
    """Apply A, A.T, A.T M A, or accumulate the separate local blocks, in bounded pair tiles.

    In a normal product the last forward tile is also the first adjoint tile. Most
    chunks fit in one tile. For a crowded chunk walk back over earlier tiles only
    after forming the complete window sums, including all cross terms.
    """
    length = len(system["centre"])
    batches = _chunks(length, chunk)
    nbr = system["nbr"]
    normal = x is not None and (metric is not None or whitener is not None)
    forward = x is not None and not normal
    blocks = x is None and r is None
    n = len(anchor) if n_populations is None else n_populations
    shape = (length, 5) if forward else (n, 16, 16) if blocks else (n, 16)
    result = jnp.zeros(shape, anchor.dtype)
    if not length or not nbr.size:
        return result

    # For dense inputs the stride already includes padding. CSR needs room
    # for fluctuations about the mean, independent of the longest row.
    sparse = "ptr" in system
    width = (nbr.size + length - 1) // length
    size = min(nbr.size, 32768, chunk * width * (2 if sparse else 1))
    lane = jnp.arange(size, dtype=jnp.int32)
    flat = nbr.ravel()

    def one(total: jax.Array, batch: jax.Array) -> tuple:
        lo = batch * chunk
        rows = lo + jnp.arange(chunk, dtype=jnp.int32)
        window = jnp.minimum(rows, length - 1)
        if sparse:
            start = system["ptr"][lo]
            ends = system["ptr"][jnp.minimum(rows + 1, length)] - start
            count = ends[-1]
        else:
            start = lo * width
            count = jnp.minimum(chunk, length - lo) * width
        tiles = (count + size - 1) // size

        def tile(i: jax.Array, state: tuple) -> tuple:
            acc, y = state
            t = jnp.minimum(i, 2 * tiles - 2 - i) if normal else i
            pos = t * size + lane
            local = jnp.searchsorted(ends, pos, side="right") if sparse else pos // width
            local = jnp.minimum(local, chunk - 1).astype(jnp.int32)
            w = window[local]
            entries = jnp.where(pos < count, flat[jnp.minimum(start + pos, flat.size - 1)], -1)
            k, design = _pairs(system, anchor, w, entries)
            if x is not None:
                values = (design @ x[k, :, None])[..., 0]
                y = y.at[local].add(jnp.where(i < tiles, values, 0))
            if forward:
                return acc, y
            jt = design.swapaxes(1, 2)
            if blocks:
                values = jt @ (design if metric is None else metric[w] @ design)
            elif normal:
                if whitener is not None:
                    b = whitener[window]
                    z = b.swapaxes(1, 2) @ (b @ y[..., None])
                else:
                    assert metric is not None
                    z = metric[window] @ y[..., None]
                values = jnp.where(i >= tiles - 1, (jt @ z[local])[..., 0], 0)
            else:
                assert r is not None
                values = (jt @ r[w, :, None])[..., 0]
            return acc.at[k].add(values), y

        total, y = jax.lax.fori_loop(jnp.zeros_like(tiles), 2 * tiles - 1 if normal else tiles, tile,
                                     (total, jnp.zeros((chunk, 5), anchor.dtype)))
        if forward:
            total = total.at[rows].set(y, mode="drop")
        return total, None

    return jax.lax.scan(one, result, batches)[0]


@partial(jax.jit, static_argnames="chunk")
def _forward(x: jax.Array, anchor: jax.Array, system: dict, chunk: int) -> jax.Array:
    return _stream(system, anchor, chunk, x=x)


def forward(x: ArrayLike, anchor: ArrayLike, system: dict, chunk: int = 4096) -> jax.Array:
    """Return [windows, 5] predicted statistics in float64 (:eq:`rf-map-operator`).

    Supply [populations, 16] integrated moments in :func:`anri.refine.rays.fit`'s order and
    [populations, 15] intensive anchor moments. In ``system``, ``pop`` maps sources to populations,
    ``g0`` holds their indexed vectors and ``src`` maps lit entries to sources. Each entry supplies
    its light's corrected ``mass``, ``mean`` and ``cov`` per unit population volume. Each distinct
    window supplies a nonzero ``centre`` and positive definite ``wcov``. Its ``nbr`` row lists entries of its own
    translation row and branch inside the reach, padded with -1. Zero mass contributes no light.
    For the rendered Jacobian, ``response[j]`` is the [10, 3] derivative of mass, mean and packed
    covariance with respect to the deformed source vector. Multiplication by the indexed vector
    supplies the nine deformation columns. ``metric_offset[k]`` is the six-component difference
    between fitted and rendered intensive metrics at the linearisation (:eq:`rf-response`).
    Alternatively, ``ptr`` holds the offsets into a flat ``nbr`` without padding.
    Evaluate at most ``chunk`` windows at once, in tiles of at most 32768 pairs.
    """
    with float64():
        return _forward(jnp.asarray(x, jnp.float64), jnp.asarray(anchor, jnp.float64), _arrays(system), chunk)


@partial(jax.jit, static_argnames="chunk")
def _rendered_value(x: jax.Array, anchor: jax.Array, system: dict, chunk: int) -> jax.Array:
    """Evaluate the rendered constant and the independent metric residual at this state."""
    residual = x[:, 10:] - x[:, :1] * anchor[:, 9:]
    value = jnp.column_stack((x[:, 0], jnp.zeros_like(x[:, 1:10]), residual))
    return _forward(value, jnp.zeros_like(anchor), system, chunk)


@partial(jax.jit, static_argnames=("n_populations", "chunk"))
def _accumulate(
    r: jax.Array | None, anchor: jax.Array, system: dict, n_populations: int, metric: jax.Array | None, chunk: int
) -> jax.Array:
    return _stream(system, anchor, chunk, r=r, metric=metric, n_populations=n_populations)


def transpose(r: ArrayLike, anchor: ArrayLike, system: dict, n_populations: int, chunk: int = 4096) -> jax.Array:
    """Apply the adjoint of :func:`forward` to [windows, 5] readings at the same frozen anchor.

    Return [n_populations, 16] in float64. Each window contributes to the population of every
    listed source; repeated population indices add. Arguments and chunking are as for :func:`forward`.
    """
    with float64():
        return _accumulate(
            jnp.asarray(r, jnp.float64), jnp.asarray(anchor, jnp.float64), _arrays(system), n_populations, None, chunk
        )


def normal_blocks(
    anchor: ArrayLike, system: dict, n_populations: int, metric: ArrayLike | None = None, chunk: int = 4096
) -> jax.Array:
    """Sum each window-source pair's weighted normal matrix into its population's block.

    Return [n_populations, 16, 16] in float64. Supply a [windows, 5, 5] metric directly, or
    leave it at the identity. Each pair enters separately as in :eq:`rf-map-operator`, including
    when several sources of one population reach the same window. Other arguments are as for :func:`forward`.
    """
    with float64():
        m = None if metric is None else jnp.asarray(metric, jnp.float64)
        return _accumulate(None, jnp.asarray(anchor, jnp.float64), _arrays(system), n_populations, m, chunk)


def _pair_indices(nbr: np.ndarray, cache_bytes: int, chunk: int, coefficients: int = 6) -> tuple | None:
    """Budget pair coefficients and two inverse-length powers per window."""
    left = cache_bytes - 16 * len(nbr)
    if left <= 0 or not nbr.size:
        return None
    # Count before allocating the indices. Bound the scratch mask even on the streaming path.
    stride = max(1, 2**18 // nbr.shape[1])
    counts = []
    for lo in range(0, len(nbr), stride):
        counts.append(np.count_nonzero(nbr[lo : lo + stride] >= 0, axis=1))
        left -= 8 * coefficients * int(counts[-1].sum())
        if left < 0:
            return None
    counts = np.concatenate(counts)
    live = int(counts.sum())
    if not live:
        return None
    batch = min(chunk, live)
    pad = -live % batch
    if 8 * coefficients * pad > left or live + pad > np.iinfo(np.int32).max:
        return None
    windows = np.pad(np.repeat(np.arange(len(nbr), dtype=np.int32), counts), (0, pad))
    entries = np.full(live + pad, -1, np.int32)
    offset = 0
    for lo in range(0, len(nbr), stride):
        rows = nbr[lo : lo + stride]
        active = rows[rows >= 0]
        entries[offset : offset + len(active)] = active
        offset += len(active)
    return windows.reshape(-1, batch), entries.reshape(-1, batch)


@jax.jit
def _pair_cache(system: dict, anchor: jax.Array, windows: jax.Array, entries: jax.Array) -> dict:
    """Cache pair coefficients of :eq:`rf-window-block` or :eq:`rf-response`.

    Subtracting the anchor here folds w*tau and its correction into five numbers. All other
    unit-slope columns factor into a source projection and a window normalisation.
    The rendered response also stores its five by three derivative and the separate weight.
    """

    def terms(pair: tuple) -> tuple:
        _, _, col, jac, w = _pair_terms(system, anchor, *pair)
        return col, jac, w if jac is not None else None

    source = system["src"][jnp.maximum(entries.ravel(), 0)]
    g, pop = system["g0"], system["pop"]
    if len(g) > len(source):
        # A narrowly illuminated scan can have far more indexed sources than lit pairs.
        # Bound the projection table by the number of pairs even in that case.
        g, pop = g[source], pop[source]
        source = jnp.arange(len(source), dtype=jnp.int32)
    # Unit normalisation exposes the six coefficients of the packed quadratic form in rays._design.
    dyad = _design(g, jnp.ones(len(g)), jnp.array([1.0, 0.0, 0.0]))[:, 4, 10:]
    inv_l = 1 / jnp.linalg.norm(system["centre"], axis=1)
    col, jac, w = jax.lax.map(terms, (windows, entries))
    response = {} if jac is None else {"jac": jac.reshape(-1, 5, 3), "weight": w.ravel()}
    return {
        **response, "column": col.reshape(-1, 5),
        "window": windows.ravel(),
        "source": source,
        "pop": pop,
        "g": g,
        "dyad": dyad,
        "inv_l": inv_l,
        "inv_l2": inv_l**2,
        "centre": system["centre"],
    }


@jax.jit
def _cached_forward(x: jax.Array, cache: dict) -> jax.Array:
    """Apply the cached response, projecting each population only once per source."""
    window, source = cache["window"], cache["source"]
    z = x[cache["pop"]]
    u = jnp.einsum("sij,sj->si", z[:, 1:10].reshape(-1, 3, 3), cache["g"])
    q = jnp.sum(z[:, 10:] * cache["dyad"], axis=1)
    col = cache["column"]
    w = cache.get("weight", col[:, 0])
    if "jac" in cache:
        first = (cache["jac"] @ u[source, :, None])[..., 0]
        values = (col * z[source, :1] + first).at[:, 4].add(q[source] * w * cache["inv_l2"][window])
        return jax.ops.segment_sum(values, window, len(cache["inv_l"]))
    delta = jnp.column_stack(
        (
            jnp.zeros_like(w),
            u[source] * (w * cache["inv_l"][window])[:, None],
            q[source] * (w * cache["inv_l2"][window]),
        )
    )
    return jax.ops.segment_sum(col * z[source, :1] + delta, window, len(cache["inv_l"]))


def _cached_design(cache: dict, pair: jax.Array) -> tuple:
    """Expand only a tile of pair columns for the preconditioner and local diagnostics."""
    idx = jnp.maximum(pair, 0)
    s = cache["source"][idx]
    col = jnp.where((pair >= 0)[..., None], cache["column"][idx], 0)
    jac = None
    weight = col[..., 0]
    if "jac" in cache:
        jac = jnp.where((pair >= 0)[..., None, None], cache["jac"][idx], 0)
        weight = jnp.where(pair >= 0, cache["weight"][idx], 0)
    return cache["pop"][s], _expand(cache["g"][s], cache["centre"][cache["window"][idx]], col, jac, weight)


@partial(jax.jit, static_argnames=("n", "chunk"))
def _cached_blocks(cache: dict, metric: jax.Array, n: int, chunk: int) -> jax.Array:
    def add(blocks: jax.Array, pair: jax.Array) -> tuple:
        k, design = _cached_design(cache, pair)
        weighted = metric[cache["window"][pair]] @ design
        return blocks.at[k].add(design.swapaxes(1, 2) @ weighted), None

    pairs = jnp.arange(len(cache["window"]), dtype=jnp.int32).reshape(-1, chunk)
    return jax.lax.scan(add, jnp.zeros((n, 16, 16), metric.dtype), pairs)[0]
