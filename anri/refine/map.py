"""Matrix-free map of population moments into overlapping Gaussian windows (:eq:`rf-map-operator`)."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from anri.maths.utils import float64
from anri.refine.rays import _window_design


def _arrays(system: dict) -> dict:
    """Take only the operator inputs from the system, keeping indices integral."""
    data = {key: jnp.asarray(system[key], jnp.float64) for key in ("g0", "centre", "wcov", "mass", "mean", "cov")}
    data.update({key: jnp.asarray(system[key], jnp.int32) for key in ("pop", "src", "nbr")})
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


def _pairs(system: dict, anchor: jax.Array, window: jax.Array, entries: jax.Array) -> tuple:
    """Evaluate one neighbour slot across a chunk of windows using the reference Gaussian block."""
    j = jnp.maximum(entries, 0)
    s = system["src"][j]
    k = system["pop"][s]
    mass = system["mass"][j]
    active = (entries >= 0) & (mass != 0)
    c, W = system["centre"][window], system["wcov"][window]
    # Empty light has no moments. Give absent pairs a regular solve even for unspecified mean/covariance.
    mean = jnp.where(active[:, None], system["mean"][j], c)
    cov = jnp.where(active[:, None, None], system["cov"][j], 0)
    J = jax.vmap(_window_design)(system["g0"][s], c, W, jnp.where(active, mass, 0), mean, cov, anchor[k])
    return k, J


@partial(jax.jit, static_argnames="chunk")
def _forward(x: jax.Array, anchor: jax.Array, system: dict, chunk: int) -> jax.Array:
    length, width = system["nbr"].shape
    batches = _chunks(length, chunk)
    if not length or not width:
        return jnp.zeros((length, 5), x.dtype)

    def one(batch: jax.Array) -> jax.Array:
        window, neighbours = _window_chunk(system, batch, chunk)

        def contribute(total: jax.Array, entries: jax.Array) -> jax.Array:
            k, J = _pairs(system, anchor, window, entries)
            # Only the volume column, one repeated three-vector and one packed quadratic form are nonzero.
            z = x[k]
            first = jnp.einsum("bij,bj->bi", z[:, 1:10].reshape(-1, 3, 3), J[:, 1, 1:4])
            second = jnp.sum(z[:, 10:] * J[:, 4, 10:], axis=1)
            delta = jnp.concatenate((jnp.zeros_like(z[:, :1]), first, second[:, None]), axis=1)
            return total + (z[:, :1] * J[:, :, 0] + delta)

        def add(total: jax.Array, entries: jax.Array) -> tuple:
            return jax.lax.cond((entries >= 0).any(), contribute, lambda t, _: t, total, entries), None

        return jax.lax.scan(add, jnp.zeros((chunk, 5), x.dtype), neighbours)[0]

    return jax.lax.map(one, batches).reshape(-1, 5)[:length]


def forward(x: ArrayLike, anchor: ArrayLike, system: dict, chunk: int = 4096) -> jax.Array:
    """Return [windows, 5] predicted statistics in float64 (:eq:`rf-map-operator`).

    Supply [populations, 16] integrated moments in :func:`anri.refine.rays.fit`'s order and
    [populations, 15] intensive anchor moments. In ``system``, ``pop`` maps sources to populations,
    ``g0`` holds their indexed vectors and ``src`` maps lit entries to sources. Each entry supplies
    its light's corrected ``mass``, ``mean`` and ``cov`` per unit population volume. Each distinct
    window supplies a nonzero ``centre`` and positive definite ``wcov``. Its ``nbr`` row lists entries of its own
    translation row and branch inside the reach, padded with -1. Zero mass contributes no light.
    At most ``chunk`` windows evaluate one neighbour slot at a time.
    """
    with float64():
        return _forward(jnp.asarray(x, jnp.float64), jnp.asarray(anchor, jnp.float64), _arrays(system), chunk)


@partial(jax.jit, static_argnames=("n_populations", "chunk"))
def _accumulate(
    r: jax.Array | None, anchor: jax.Array, system: dict, n_populations: int, metric: jax.Array | None, chunk: int
) -> jax.Array:
    length, width = system["nbr"].shape
    batches = _chunks(length, chunk)
    shape = (n_populations, 16, 16) if r is None else (n_populations, 16)
    result = jnp.zeros(shape, anchor.dtype)
    if not length or not width:
        return result

    # Carry just the output through the chunks. Returning a population array per chunk would gather the whole map.
    def one(total: jax.Array, batch: jax.Array) -> tuple:
        window, neighbours = _window_chunk(system, batch, chunk)

        def contribute(acc: jax.Array, entries: jax.Array) -> jax.Array:
            k, J = _pairs(system, anchor, window, entries)
            jt = J.swapaxes(1, 2)
            if r is None:
                values = jt @ (J if metric is None else metric[window] @ J)
            else:
                values = (jt @ r[window, :, None])[..., 0]
            return acc.at[k].add(values)

        def add(acc: jax.Array, entries: jax.Array) -> tuple:
            return jax.lax.cond((entries >= 0).any(), contribute, lambda t, _: t, acc, entries), None

        return jax.lax.scan(add, total, neighbours)[0], None

    return jax.lax.scan(one, result, batches)[0]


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
