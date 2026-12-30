"""RoPE precision, cache offsets and legacy checkpoint compatibility."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jaxpt import models
from jaxpt.modules.attention import GQ_Attention_w_RoPE
from jaxpt.modules.position import (
    RoPE_Classic,
    RoPE_Llama,
    calc_rope_omega_classic,
    calc_rope_omega_llama,
)


layouts = pytest.mark.parametrize(
    "make_angles, rotation",
    [
        (calc_rope_omega_classic, RoPE_Classic),
        (calc_rope_omega_llama, RoPE_Llama),
    ],
    ids=["classic", "llama"],
)


@layouts
def test_bfloat16_preserves_each_position(make_angles, rotation):
    angles = make_angles(672, 12, 2048, 1e-4, dtype=jnp.bfloat16)
    np.testing.assert_array_equal(angles.value[:, 0], np.arange(2048))
    assert angles.value.dtype == jnp.float32
    # A constant input isolates the effect of changing the position.
    x = jnp.ones((1, 2048, 1, 56), dtype=jnp.bfloat16)
    y = rotation(angles).apply_rope(x)
    assert jnp.all(jnp.any(y[:, 1:] != y[:, :-1], axis=-1))


@layouts
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_rotation_matches_float64_reference(make_angles, rotation, dtype):
    angles = make_angles(32, 2, 2048, 1e-4, dtype=dtype)
    x = jnp.asarray(
        np.random.default_rng(7).normal(size=(1, 2048, 2, 16)), dtype
    )
    actual = jax.jit(rotation(angles).apply_rope)(x)
    assert actual.dtype == x.dtype

    # Evaluate the two pairing conventions independently in NumPy.
    v = np.asarray(x, dtype=np.float64)
    theta = np.arange(2048)[:, None] * 1e-4 ** (np.arange(8) / 8)
    if rotation is RoPE_Classic:
        theta = np.repeat(theta, 2, axis=-1)
        rotated = np.empty_like(v)
        rotated[..., ::2] = v[..., 1::2]
        rotated[..., 1::2] = -v[..., ::2]
    else:
        theta = np.tile(theta, 2)
        rotated = np.concatenate((-v[..., 8:], v[..., :8]), axis=-1)
    theta = theta[None, :, None, :]
    expected = v * np.cos(theta) + rotated * np.sin(theta)
    # Allow float32 angle error and one final rounding to the activation dtype.
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        expected,
        rtol=float(jnp.finfo(dtype).eps) / 2,
        atol=3e-4,
    )


@layouts
def test_cached_rotation_matches_full_sequence_past_256(make_angles, rotation):
    rope = rotation(make_angles(32, 2, 2048, 1e-4, jnp.bfloat16))
    x = jnp.asarray(
        np.random.default_rng(9).normal(size=(1, 2048, 2, 16)), jnp.bfloat16
    )
    full = rope.apply_rope(x)
    for start, end in [(255, 259), (1025, 1026), (2045, 2048)]:
        chunk = rope.apply_rope(x[:, start:end], offset=start)
        np.testing.assert_array_equal(chunk, full[:, start:end])


@pytest.mark.parametrize("prefill", [0, 3, 4])
def test_cached_rope_rejects_overflow_without_mutating_cache(prefill):
    config = models.SmolLM_Config(
        vocab_size=16,
        n_embed=16,
        n_head=4,
        n_kv_head=2,
        n_mlp_hidden=32,
        n_layer=2,
        block_size=4,
        use_cache=True,
    )
    model = models.SmolLM(config, nnx.Rngs(0))
    tokens = jnp.array([[1, 2, 3, 4, 5]])
    if prefill:
        model(tokens[:, :prefill])

    caches = [
        (block.attn.key_cache, block.attn.value_cache) for block in model.h
    ]
    # With one position left, two new tokens used to share the last phase.
    with pytest.raises(
        ValueError, match="Sequence length 5 exceeds model context limit 4"
    ):
        model(tokens[:, prefill:])

    for block, (key, value) in zip(model.h, caches, strict=True):
        assert block.attn.key_cache is key
        assert block.attn.value_cache is value

    if prefill < config.block_size:
        # A shorter retry that exactly fills the window must still be valid.
        actual = model(tokens[:, prefill : config.block_size])
        reference = models.SmolLM(config, nnx.Rngs(0))(
            tokens[:, : config.block_size]
        )
        np.testing.assert_allclose(actual, reference[:, prefill:], atol=1e-6)


def test_bfloat16_attention_cache_preserves_adjacent_keys():
    config = models.SmolLM_Config(
        n_embed=16,
        n_head=2,
        n_kv_head=1,
        n_layer=1,
        block_size=260,
        dtype=jnp.bfloat16,
        use_cache=True,
    )
    angles = calc_rope_omega_llama(16, 2, 260, config.rope_theta, config.dtype)
    attn = GQ_Attention_w_RoPE(config, angles, nnx.Rngs(0))
    x = jnp.ones((1, 260, 16), dtype=jnp.bfloat16)
    full = attn(x)
    full_keys = attn.key_cache
    attn.key_cache = attn.value_cache = None
    attn(x[:, :257])
    tail = attn(x[:, 257:])
    assert (
        tail.dtype == attn.key_cache.dtype == attn.value_cache.dtype == x.dtype
    )
    assert jnp.any(attn.key_cache[:, 256] != attn.key_cache[:, 257])
    np.testing.assert_array_equal(attn.key_cache, full_keys)
    np.testing.assert_allclose(
        tail.astype(jnp.float32), full[:, 257:].astype(jnp.float32), atol=1e-5
    )


@pytest.mark.parametrize(
    "model_type, config_type",
    [
        (models.RoPE_GPT, models.RoPE_GPTConfig),
        (models.GLU_RoPE_GPT, models.GLU_RoPE_GPTConfig),
        (models.GQA_GLU_RoPE_GPT, models.GQA_GLU_RoPE_GPTConfig),
        (models.SmolLM, models.SmolLM_Config),
        (models.Tiny_MoE, models.Tiny_MoE_Config),
        (models.Tiny_MoE_2, models.Tiny_MoE_2_Config),
        (models.Tiny_MoE_3, models.Tiny_MoE_3_Config),
    ],
)
def test_legacy_checkpoint_restores_weights_and_rebuilds_angles(
    tmp_path, model_type, config_type
):
    config = config_type(
        n_layer=2,
        n_head=2,
        n_embed=16,
        n_mlp_hidden=32,
        vocab_size=32,
        block_size=512,
        dtype=jnp.bfloat16,
        rope_theta=1e-5,
    )
    if hasattr(config, "n_kv_head"):
        config.n_kv_head = 1
    if hasattr(config, "n_experts"):
        config.expert_partition_spec = jax.sharding.PartitionSpec("devices")
    model = model_type(config, nnx.Rngs(1))
    # Reproduce the old table independently of the current constructor.
    powers = jnp.arange(0, 8, 2, dtype=jnp.bfloat16) / 8
    freqs = config.rope_theta**powers
    old = jnp.arange(512, dtype=jnp.bfloat16)[:, None] * jnp.tile(freqs, 2)
    model.h[0].attn.omega.value = old
    path = tmp_path / "legacy"
    model.save_checkpoint(path)
    restored = model_type.from_checkpoint(path, nnx.Rngs(2), config)
    np.testing.assert_array_equal(
        restored.wte.embedding.value, model.wte.embedding.value
    )
    omega = restored.h[0].attn.omega
    assert omega is restored.h[1].attn.omega
    assert omega.value.dtype == jnp.float32
    expected = calc_rope_omega_llama(16, 2, 512, config.rope_theta, jnp.float32)
    np.testing.assert_array_equal(omega.value, expected.value)
    assert omega.value[257, 0] == 257

    historical = model_type.from_checkpoint(
        path, nnx.Rngs(2), config, use_checkpoint_rope=True
    )
    np.testing.assert_array_equal(
        historical.h[0].attn.omega.value, old.astype(jnp.float32)
    )
