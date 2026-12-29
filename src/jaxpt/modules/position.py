import abc

import flax.nnx as nnx
import jax.numpy as jnp


def _rope_angles(n_embed, n_head, block_size, rope_base_freq):
    """Build one float32 phase per position and pair of head dimensions."""
    head_dim = n_embed // n_head
    exponents = jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim
    frequencies = jnp.asarray(rope_base_freq, dtype=jnp.float32) ** exponents
    positions = jnp.arange(block_size, dtype=jnp.float32)
    return positions[:, None] * frequencies[None, :]


def calc_rope_omega_classic(
    n_embed: int,
    n_head: int,
    block_size: int,
    rope_base_freq: float,
    dtype: jnp.dtype,
) -> nnx.Variable:
    """Interleave phases in float32 regardless of the model's dtype."""
    angles = _rope_angles(n_embed, n_head, block_size, rope_base_freq)
    return nnx.Variable(jnp.repeat(angles, 2, axis=-1))


def calc_rope_omega_llama(
    n_embed: int,
    n_head: int,
    block_size: int,
    rope_base_freq: float,
    dtype: jnp.dtype,
) -> nnx.Variable:
    """Duplicate phases across head halves in float32 for every model dtype."""
    angles = _rope_angles(n_embed, n_head, block_size, rope_base_freq)
    return nnx.Variable(jnp.concatenate((angles, angles), axis=-1))


def refresh_llama_rope(model):
    """Rebuild the shared table after loading potentially rounded phases."""
    if not model.h:
        return
    config = model.config
    # All layers reference the same variable. Casting old phases to float32
    # cannot recover positions that were already rounded in the checkpoint.
    model.h[0].attn.omega.value = calc_rope_omega_llama(
        config.n_embed,
        config.n_head,
        config.block_size,
        config.rope_theta,
        config.dtype,
    ).value


class RoPE(abc.ABC):
    def __init__(self, omega):
        self.omega = omega

    @abc.abstractmethod
    def rotate_half(self, x):
        pass

    def apply_rope(self, v, offset=0):
        # Broadcast [time, head_dim] across batch and heads. Round only once,
        # after the rotation, so attention and the KV cache keep their dtype.
        angles = self.omega[offset : offset + v.shape[1], :].astype(jnp.float32)
        angles = angles[:, None, :]
        x = v.astype(jnp.float32)
        y = x * jnp.cos(angles) + self.rotate_half(x) * jnp.sin(angles)
        return y.astype(v.dtype)


class RoPE_Classic(RoPE):
    def rotate_half(self, x):
        pairs = jnp.stack((x[..., 1::2], -x[..., ::2]), axis=-1)
        return pairs.reshape(x.shape)


class RoPE_Llama(RoPE):
    def rotate_half(self, x):
        n = x.shape[-1] // 2
        return jnp.concatenate((-x[..., n:], x[..., :n]), axis=-1)
