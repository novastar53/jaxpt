"""Learned absolute positions and KV cache continuity in GQA-GPT."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jaxpt.models.gqa_gpt import GQA_GPT, GQA_GPTConfig


def make_model(use_cache):
    config = GQA_GPTConfig(
        block_size=6,
        vocab_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embed=16,
        n_mlp_hidden=32,
        use_cache=use_cache,
        sdpa_implementation="xla",
    )
    model = GQA_GPT(config, nnx.Rngs(0))
    model.eval()
    return model


@pytest.mark.parametrize("chunks", [(3, 1, 1, 1), (3, 2, 1), (2, 1, 3), (6,)])
def test_cached_logits_match_full_sequence_through_context_limit(chunks):
    tokens = jnp.array([[28, 21, 27, 29, 3, 4], [5, 17, 12, 19, 1, 2]])
    expected = make_model(False)(tokens)
    model = make_model(True)
    start = 0
    for size in chunks:
        end = start + size
        actual = model(tokens[:, start:end])
        np.testing.assert_allclose(
            actual, expected[:, start:end], atol=1e-6, rtol=1e-5
        )
        for block in model.h:
            assert block.attn.key_cache.shape[1] == end
            assert block.attn.value_cache.shape[1] == end
        start = end


def test_multi_token_attention_without_position_signal():
    # Isolate attention slicing from learned position offsets.
    full, cached = make_model(False), make_model(True)
    for model in (full, cached):
        model.wpe.embedding.value = jnp.zeros_like(model.wpe.embedding.value)
    tokens = jnp.array([[1, 2, 3, 4, 5]])
    cached(tokens[:, :3])
    np.testing.assert_allclose(
        cached(tokens[:, 3:]), full(tokens)[:, 3:], atol=1e-6
    )


def test_greedy_generation_and_cache_reset():
    full, cached = make_model(False), make_model(True)
    prompt = jnp.array([[28, 21, 27, 29], [5, 17, 12, 19]])
    tokens = prompt
    chunk = prompt[:, :3]
    cached(chunk)
    chunk = prompt[:, 3:]
    for _ in range(3):
        expected = full(tokens)[:, -1].argmax(-1)
        actual = cached(chunk)[:, -1].argmax(-1)
        np.testing.assert_array_equal(actual, expected)
        chunk = actual[:, None]
        tokens = jnp.concatenate((tokens, chunk), axis=1)

    for block in cached.h:
        block.attn.key_cache = block.attn.value_cache = None
    np.testing.assert_allclose(cached(prompt), full(prompt), atol=1e-6)
    for block in full.h:
        assert block.attn.key_cache is None
        assert block.attn.value_cache is None


@pytest.mark.parametrize("prefix,extra", [(0, 7), (5, 2), (6, 1)])
def test_context_overflow_leaves_every_cache_unchanged(prefix, extra):
    model = make_model(True)
    if prefix:
        model(jnp.ones((1, prefix), dtype=jnp.int32))
    before = [(b.attn.key_cache, b.attn.value_cache) for b in model.h]
    with pytest.raises(ValueError, match="context"):
        model(jnp.ones((1, extra), dtype=jnp.int32))
    for block, (key, value) in zip(model.h, before, strict=True):
        assert block.attn.key_cache is key
        assert block.attn.value_cache is value
