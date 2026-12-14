"""Matrix-free map of population moments into overlapping Gaussian windows (:eq:`rf-map-operator`)."""

from __future__ import annotations

from functools import partial
from weakref import ref

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from anri.maths.utils import float64
from anri.refine.rays import _design, _dyad, _packed_dyad, _window_design

_PACK = ((0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1))


_PAGE = 2**23  # 32 MiB of int32 indices, plus one final window chunk
_RESIDENT = 512 << 20


def _dot(x: tuple, y: tuple) -> jax.Array:
    return sum(a * b for a, b in zip(x, y))


def _symmetric(packed: tuple) -> tuple:
    x, y, z, yz, xz, xy = packed
    return (x, xy, xz), (xy, y, yz), (xz, yz, z)


def _projected_pair(
    c: tuple,
    h: jax.Array,
    a: tuple,
    u: tuple,
    q: jax.Array,
    offset: jax.Array,
    theta: tuple,
    response: tuple,
    boundary: jax.Array,
) -> tuple:
    """Columns in five source coordinates (rf-pair-tangent).

    Fixed tuples keep the three-coordinate algebra elementwise across pairs.
    In a Pallas program each scalar is a lane vector, including each tangent.
    """
    mass, rest = theta[0], theta[1:]
    delta = tuple(m - v for m, v in zip(rest[:3], c))
    xx, yy, zz, yz, xz, xy = rest[3:]
    # LDL^T of S + hI. Invert the unit lower triangle, then K = L^-T D^-1 L^-1.
    d0 = xx + h
    l10, l20 = xy / d0, xz / d0
    d1 = yy + h - xy * l10
    off = yz - xz * l10
    l21 = off / d1
    d2 = zz + h - xz * l20 - off * l21
    t = l10 * l21 - l20
    ix, iy, iz = 1 / d0, 1 / d1, 1 / d2
    kxx = ix + l10 * l10 * iy + t * t * iz
    kyy = iy + l21 * l21 * iz
    kxy = -l10 * iy - t * l21 * iz
    kxz, kyz = t * iz, -l21 * iz
    k = _symmetric((kxx, kyy, iz, kyz, kxz, kxy))
    r = tuple(_dot(row, delta) for row in k)
    logdet = jnp.log(d0) + jnp.log(d1) + jnp.log(d2)
    e = jnp.exp(0.5 * (3 * jnp.log(h) - logdet - _dot(delta, r)))
    w = mass * e
    s = tuple(h * v for v in r)
    l2 = _dot(c, c)
    length = jnp.sqrt(l2)
    trace = (kxx, kyy, iz, 2 * kyz, 2 * kxz, 2 * kxy)
    square = tuple((1 if i == j else 2) * _dot(k[i], k[j]) for i, j in zip(*_PACK))
    radial = (_dot(s, tuple(2 * v + z for v, z in zip(c, s))) + h * _dot(trace, rest[3:])) / l2
    first = tuple(v / length for v in s)
    weight = jnp.where(boundary, 0.0, w)

    def tangent(direction: tuple, da: jax.Array) -> tuple:
        dm, dy, ds = direction[0], direction[1:4], direction[4:]
        dr = tuple(_dot(row, r) for row in _symmetric(ds))
        shift = tuple(h * _dot(row, tuple(v - z for v, z in zip(dy, dr))) for row in k)
        dw = e * dm + w * (0.5 * (_dot(dr, r) - _dot(trace, ds)) - _dot(r, dy))
        last = (2 * (_dot(tuple(v + z for v, z in zip(c, s)), shift) - da) + h * h * _dot(square, ds)) / l2
        jac = (dw, *(v * dw + w * z / length for v, z in zip(first, shift)), (radial + offset / l2) * dw + w * last)
        return tuple(jnp.where(boundary, 0.0, v) for v in jac)

    jac = tuple(tangent(direction, da) for direction, da in zip(zip(*response), a))
    col = (w, *(w * v for v in first), w * radial + w * jnp.where(boundary, offset, -q) / l2)
    col = tuple(v - _dot(row, u) for v, row in zip(col, zip(*jac)))
    zero = jnp.zeros_like(w)
    return col, *jac, (zero, zero, zero, zero, weight / l2)


def _pair_plan(system: dict) -> dict | None:
    """Choose one program width per nonempty catalogue window on supported NVIDIA GPUs."""
    if jax.default_backend() != "gpu" or "NVIDIA" not in jax.devices()[0].device_kind:
        return None
    try:
        from jax.experimental.pallas import triton as plt
    except ImportError:
        return None
    if not hasattr(plt, "CompilerParams") or not hasattr(plt, "atomic_add"):
        return None
    nbr = system["nbr"]
    widths = np.diff(system["ptr"]) if "ptr" in system else np.full(len(nbr), nbr.shape[1])
    if widths.max(initial=0) > 512:
        # Larger windows can span several tiles in the general operator.
        return None
    buckets = {}
    lo = 0
    for width in (32, 64, 128, 256, 512):
        ids = np.flatnonzero((widths > lo) & (widths <= width)).astype(np.int32)
        if len(ids):
            buckets[width] = jnp.asarray(ids)
        lo = width
    return buckets or None


def _window_columns(
    i: jax.Array, entries: jax.Array, live: jax.Array, inputs: tuple, whiten: bool, inline: bool, adjoint: bool = False
) -> tuple:
    """Form the response once per window and return its action on any one column."""
    src, centre, wcov, mass, mean, cov, response, metric, data = inputs
    j = jnp.maximum(entries, 0)
    s = src[j]
    c = tuple(centre[i, k] for k in range(3))
    h = wcov[i, 0, 0]
    theta = (mass[j], *(mean[j, k] for k in range(3)), *(cov[j, k, l] for k, l in zip(*_PACK)))
    tangent = tuple(tuple(response[j, k, l] for l in range(3)) for k in range(10))
    if inline:
        # Paged lists have a tighter memory budget. Project here to avoid O(sources) scratch.
        g0, pop, vector, anchor, offset, boundary = data
        k = pop[s]
        g = tuple(g0[s, axis] for axis in range(3))
        dyad = _packed_dyad(*g)

        def project(z: jax.Array, start: int, prefix: tuple = ()) -> tuple:
            u = tuple(_dot(tuple(z[prefix + (k, start + row * 3 + col)] for col in range(3)), g) for row in range(3))
            return u, _dot(dyad, tuple(z[prefix + (k, start + col)] for col in range(9, 15)))

        u, q = project(anchor, 0)
        a = tuple(y + z for y, z in zip(g, u))
        b = _dot(dyad, tuple(offset[k, col] for col in range(6)))
    else:
        vector, deformed, anchor, offset, boundary = data
        k = s
        a = tuple(deformed[s, col] for col in range(3))
        u = tuple(anchor[s, col] for col in (1, 2, 3))
        q, b = anchor[s, 4], offset[s]
    columns = _projected_pair(c, h, a, u, q, b, theta, tangent, boundary[k] != 0)
    live = live & (entries >= 0) & (theta[0] != 0)
    m = tuple(tuple(metric[i, k, l] for l in range(5)) for k in range(5))

    def apply(prefix: tuple) -> tuple:
        if adjoint:
            z = tuple(vector[prefix + (i, col)] for col in range(5))
        else:
            if inline:
                v, t = project(vector, 1, prefix)
                x = (vector[prefix + (k, 0)], *v, t)
            else:
                x = tuple(vector[prefix + (s, col)] for col in range(5))
            y = tuple(jnp.sum(jnp.where(live, _dot(row, x), 0.0)) for row in zip(*columns))
            z = tuple(_dot(row, y) for row in m)
        if whiten:
            z = tuple(_dot(row, z) for row in zip(*m))
        values = tuple(_dot(column, z) for column in columns)
        if inline:
            values = (values[0], *(v * gj for v in values[1:4] for gj in g), *(values[4] * d for d in dyad))
        return values

    return k, live, apply


def _window_product(
    i: jax.Array, entries: jax.Array, live: jax.Array, inputs: tuple, whiten: bool, inline: bool, adjoint: bool = False
) -> tuple:
    k, valid, apply = _window_columns(i, entries, live, inputs, whiten, inline, adjoint)
    return k, valid, apply(())


def _project(z: jax.Array, g: jax.Array, pop: jax.Array, dyad: jax.Array) -> tuple:
    """Project population moments once per indexed source (rf-map-operator)."""
    x = z[pop]
    u = jnp.einsum("sij,sj->si", x[:, 1:10].reshape(-1, 3, 3), g)
    return x, u, jnp.sum(x[:, 10:] * dyad, axis=1)


def _product_inputs(
    system: dict, anchor: jax.Array, x: jax.Array, matrix: jax.Array, inline: bool, adjoint_only: bool = False
) -> tuple:
    """Supply raw or projected vectors and the matching transpose to the same window kernel."""
    args = tuple(system[k] for k in ("src", "centre", "wcov", "mass", "mean", "cov", "response"))
    g, pop = system["g0"], system["pop"]
    boundary = system["boundary"].astype(jnp.int32)
    if inline:
        data = (g, pop, x, anchor, system["metric_offset"], boundary)
        target = jnp.zeros((*x.shape[:-2], len(anchor), 16), x.dtype) if adjoint_only else x
        return (*args, matrix, data), target, lambda result: result

    dyad = _dyad(g)

    def project(z: jax.Array) -> jax.Array:
        rows, u, q = _project(z, g, pop, dyad)
        return jnp.column_stack((rows[:, 0], u, q))

    if adjoint_only:
        v = jnp.zeros((*x.shape[:-2], len(pop), 5), x.dtype)
    else:
        v = project(x) if x.ndim == 2 else jax.lax.map(project, x)
    u = project(jnp.pad(anchor, ((0, 0), (1, 0))))
    b = jnp.sum(system["metric_offset"][pop] * dyad, axis=1)
    data = (x if adjoint_only else v, g + u[:, 1:4], u, b, boundary[pop])
    transpose = jax.linear_transpose(project, jax.ShapeDtypeStruct((len(anchor), 16), x.dtype))

    def adjoint(result: jax.Array) -> jax.Array:
        if result.ndim == 2:
            return transpose(result)[0]
        return jax.lax.map(lambda col: transpose(col)[0], result)

    return (*args, matrix, data), v, adjoint


def _projected_normal(
    system: dict,
    anchor: jax.Array,
    buckets: dict,
    x: jax.Array,
    chunk: int,
    matrix: jax.Array,
    whiten: bool,
    adjoint: bool = False,
) -> jax.Array:
    """One fused JAX program per width. Paged lists reuse the ordinary CSR page boundaries."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    paged = "load" in system
    args, v, transpose = _product_inputs(system, anchor, x, matrix, paged, adjoint)
    ptr = system.get("ptr")
    if ptr is None:
        ptr = jnp.arange(len(system["centre"]) + 1, dtype=jnp.int64) * system["nbr"].shape[1]

    def kernel(
        _: jax.Array,
        windows: jax.Array,
        offsets: jax.Array,
        nbr: jax.Array,
        bounds: jax.Array,
        inputs: tuple,
        result: jax.Array,
        *,
        width: int,
    ) -> None:
        pos = pl.program_id(0)

        def one() -> None:
            i = windows[bounds[0] + pos]
            start, stop = offsets[i], offsets[i + 1]
            lane = jnp.arange(width, dtype=jnp.int32)
            live = lane < stop - start
            entries = nbr[start - bounds[2] + jnp.where(live, lane, 0)]
            if x.ndim == 2:
                s, valid, values = _window_product(i, entries, live, inputs, whiten, paged, adjoint)
                for k, value in enumerate(values):
                    plt.atomic_add(result, (s, k), value, mask=valid)
                return

            s, valid, apply = _window_columns(i, entries, live, inputs, whiten, paged, adjoint)

            def column(q: jax.Array, _: None) -> None:
                for k, value in enumerate(apply((q,))):
                    plt.atomic_add(result, (q, s, k), value, mask=valid)

            jax.lax.fori_loop(0, len(x), column, None)

        if paged:
            pl.when(pos < bounds[1])(one)
        else:
            one()

    def page(index: jax.Array, total: jax.Array) -> jax.Array:
        if paged:
            rows = system["spans"][index] * chunk
            data = system["load"](index)
            base = ptr[rows[0]]
        else:
            data = system["nbr"].ravel()
            base = 0

        def bucket(total: jax.Array, width: int, ids: jax.Array) -> jax.Array:
            size = min(len(ids), 65536) if paged else len(ids)
            call = pl.pallas_call(
                partial(kernel, width=width),
                out_shape=jax.ShapeDtypeStruct(v.shape, v.dtype),
                grid=(size,),
                input_output_aliases={0: 0},
                compiler_params=plt.CompilerParams(num_warps=width // 32),
            )
            if paged:
                lo, hi = jnp.searchsorted(ids, rows)

                def run(i: jax.Array, accum: jax.Array) -> jax.Array:
                    start = lo + i * size
                    bounds = jnp.array([start, hi - start, base], jnp.int64)
                    return call(accum, ids, ptr, data, bounds, args)

                return jax.lax.fori_loop(0, (hi - lo + size - 1) // size, run, total)
            return call(total, ids, ptr, data, jnp.zeros(3, jnp.int64), args)

        for width, ids in buckets.items():
            total = bucket(total, width, ids)
        return total

    zero = jnp.zeros_like(v)
    out = jax.lax.fori_loop(0, len(system["spans"]), page, zero) if paged else page(jnp.int32(0), zero)
    return transpose(out)


def _pages(system: dict, chunk: int) -> dict:
    """Page a large host CSR list at complete chunk boundaries.

    Only used while the owning catalogue or frozen linearisation is live.
    Keep the compiled callback from pinning an old catalogue in the JIT cache.
    """
    ptr, entries = system["ptr"], system["nbr"]
    starts = np.asarray(ptr)[0:-1:chunk]
    first = np.r_[0, np.flatnonzero(np.diff(starts // _PAGE)) + 1]
    spans = np.column_stack((first, np.r_[first[1:], len(starts)])).astype(np.int32)
    offsets = np.r_[starts[first], len(entries)]
    size = int(np.diff(offsets).max())
    owner = ref(entries)

    def read(index: np.ndarray) -> np.ndarray:
        a, b = offsets[int(index):int(index) + 2]
        data = owner()
        if data is None:
            raise RuntimeError("neighbour catalogue released during a solve")
        page = np.empty(size, np.int32)
        page[:b - a] = data[a:b]
        page[b - a:] = -1
        return page

    def load(index: jax.Array) -> jax.Array:
        return jax.pure_callback(read, jax.ShapeDtypeStruct((size,), jnp.int32), index)

    return {"spans": jnp.asarray(spans), "load": jax.tree_util.Partial(load)}


def _arrays(system: dict, chunk: int | None = None, pair_bytes: int = 0) -> dict:
    """Take only the operator inputs from the system, keeping indices integral."""
    data = {key: jnp.asarray(system[key], jnp.float64) for key in ("g0", "centre", "wcov", "mass", "mean", "cov")}
    data.update({key: jnp.asarray(system[key], jnp.int32) for key in ("pop", "src")})
    if "load" in system:
        data.update(load=system["load"], spans=system["spans"])
    elif chunk is not None and "ptr" in system and system["nbr"].nbytes > (pair_bytes or _RESIDENT):
        data.update(_pages(system, chunk))
    else:
        data["nbr"] = jnp.asarray(system["nbr"], jnp.int32)
    if "ptr" in system:
        data["ptr"] = jnp.asarray(system["ptr"], jnp.int64)
    for key in ("response", "mass_gradient", "metric_offset"):
        if key in system:
            data[key] = jnp.asarray(system[key], jnp.float64)
    if "boundary" in system:
        data["boundary"] = jnp.asarray(system["boundary"], bool)
    return data


def _chunks(length: int, chunk: int) -> jax.Array:
    if chunk < 1:
        raise ValueError("chunk must be positive")
    return jnp.arange((length + chunk - 1) // chunk, dtype=jnp.int32)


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
    if "response" in system or "mass_gradient" in system:
        if "mass_gradient" in system:
            # rf-linear-beam: translate the mean, hold the covariance. Expand
            # these constant rows only in this tile, never for the whole scan.
            response = jnp.zeros((len(j), 10, 3), g.dtype).at[:, 0].set(system["mass_gradient"][j])
            response = response.at[:, 1:4].set(jnp.eye(3, dtype=g.dtype))
        else:
            response = system["response"][j]
        response = jnp.where(active[:, None, None], response, 0)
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
    n_populations: int | None = None, gram: bool = False,
) -> jax.Array:
    """Apply A, A.T, A.T M A, or accumulate the separate local blocks, in bounded pair tiles.

    In a normal product the last forward tile is also the first adjoint tile. Most
    chunks fit in one tile. For a crowded chunk walk back over earlier tiles only
    after forming the complete window sums, including all cross terms.
    """
    length = len(system["centre"])
    batches = _chunks(length, chunk)
    nbr = system.get("nbr")
    normal = x is not None and (metric is not None or whitener is not None)
    if normal and "buckets" in system:
        matrix = metric if whitener is None else whitener
        assert x is not None and matrix is not None
        return _projected_normal(system, anchor, system["buckets"], x, chunk, matrix, whitener is not None)
    forward = x is not None and not normal
    blocks = x is None and r is None
    n = len(anchor) if n_populations is None else n_populations
    shape = (length, 5) if forward else (n, 16, 16) if blocks else (n, 16)
    if gram:
        shape = (16 * n, 16 * n)
    result = jnp.zeros(shape, anchor.dtype)
    if not length or (nbr is not None and not nbr.size):
        return result

    # For dense inputs the stride already includes padding. CSR needs room
    # for fluctuations about the mean, independent of the longest row.
    sparse = "ptr" in system
    width = 0 if nbr is None else (nbr.size + length - 1) // length
    size = 32768 if nbr is None else min(nbr.size, 32768, chunk * width * (2 if sparse else 1))

    def one(flat: jax.Array, base: jax.Array | int, total: jax.Array, batch: jax.Array) -> tuple:
        lanes = min(size, len(flat))
        lane = jnp.arange(lanes, dtype=jnp.int32)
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
        tiles = (count + lanes - 1) // lanes

        def tile(i: jax.Array, state: tuple) -> tuple:
            acc, y = state
            t = jnp.minimum(i, 2 * tiles - 2 - i) if normal else i
            pos = t * lanes + lane
            local = jnp.searchsorted(ends, pos, side="right") if sparse else pos // width
            local = jnp.minimum(local, chunk - 1).astype(jnp.int32)
            w = window[local]
            entries = jnp.where(pos < count, flat[jnp.minimum(start - base + pos, flat.size - 1)], -1)
            k, design = _pairs(system, anchor, w, entries)
            if gram:
                return acc, y.at[local, k].add(design)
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

        shape = (chunk, n, 5, 16) if gram else (chunk, 5)
        total, y = jax.lax.fori_loop(jnp.zeros_like(tiles), 2 * tiles - 1 if normal else tiles, tile,
                                     (total, jnp.zeros(shape, anchor.dtype)))
        if gram:
            assert metric is not None
            a = y.transpose(0, 2, 1, 3).reshape(chunk, 5, n * 16)
            matrix = a.reshape(-1, n * 16)
            total = total + matrix.T @ (metric[window] @ a).reshape(matrix.shape)
        if forward:
            total = total.at[rows].set(y, mode="drop")
        return total, None

    if nbr is not None:
        return jax.lax.scan(partial(one, nbr.ravel(), 0), result, batches)[0]

    def page(total: jax.Array, index: jax.Array) -> tuple:
        lo, hi = system["spans"][index]
        data = system["load"](index)
        base = system["ptr"][lo * chunk]
        return jax.lax.fori_loop(lo, hi, lambda i, acc: one(data, base, acc, i)[0], total), None

    return jax.lax.scan(page, result, jnp.arange(len(system["spans"])))[0]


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
    For :eq:`rf-linear-beam`, ``mass_gradient[j]`` replaces ``response[j]`` with just its mass row.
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


def _pair_indices(nbr: np.ndarray, cache_bytes: int, chunk: int, coefficients: int = 6,
                  ptr: np.ndarray | None = None) -> tuple | None:
    """Budget pair coefficients and two inverse-length powers per window."""
    n = len(nbr) if ptr is None else len(ptr) - 1
    left = cache_bytes - 16 * n
    if left <= 0 or not nbr.size:
        return None
    if ptr is None:
        stride = max(1, 2**18 // nbr.shape[1])
        counts = np.concatenate([np.count_nonzero(nbr[lo : lo + stride] >= 0, axis=1)
                                 for lo in range(0, n, stride)])
        live = int(counts.sum())
    else:
        live = nbr.size
        if live * 8 * coefficients > left:
            return None
        counts = np.diff(ptr)
    left -= 8 * coefficients * live
    if not live:
        return None
    batch = min(chunk, live)
    pad = -live % batch
    if 8 * coefficients * pad > left or live + pad > np.iinfo(np.int32).max:
        return None
    windows = np.pad(np.repeat(np.arange(n, dtype=np.int32), counts), (0, pad))
    entries = np.full(live + pad, -1, np.int32)
    entries[:live] = nbr[nbr >= 0] if ptr is None else nbr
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
    dyad = _dyad(g)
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
    z, u, q = _project(x, cache["g"], cache["pop"], cache["dyad"])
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
