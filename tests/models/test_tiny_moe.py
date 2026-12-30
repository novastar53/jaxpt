"""Offline integration tests for the original Tiny MoE model."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from jax.sharding import Mesh, NamedSharding

from jaxpt.infer import generate_completions
from jaxpt.models import Tiny_MoE, Tiny_MoE_Config
from jaxpt.train import moe_loss_fn, train_step
from jaxpt.utils import create_sharded_model


@pytest.fixture
def mesh():
    with Mesh(jax.devices()[:1], ("devices",)) as devices:
        yield devices


@pytest.fixture
def model(mesh):
    config = Tiny_MoE_Config(
        dtype=jnp.float32,
        vocab_size=64,  # The completion sampler draws from the top 50.
        block_size=8,
        n_layer=2,
        n_embed=8,
        n_head=2,
        n_kv_head=1,
        n_mlp_hidden=16,
        n_experts=4,
        top_k=2,
    )
    return create_sharded_model(Tiny_MoE, config, nnx.Rngs(0), mesh)


def test_sharded_expert_weights(model, mesh):
    config = model.config
    kernel = model.h[0].moe.experts.w_c_fc
    weights = kernel.value
    assert weights.shape == (
        config.n_experts,
        config.n_embed,
        config.n_mlp_hidden,
    )
    assert kernel.sharding == config.expert_partition_spec
    # On one device JAX can represent the same layout as replicated.
    expected = NamedSharding(mesh, config.expert_partition_spec)
    assert weights.sharding.is_equivalent_to(expected, weights.ndim)


def test_forward_logits(model):
    tokens = jnp.array([[1, 2, 3], [4, 5, 6]])
    logits = model(tokens)
    assert logits.shape == (*tokens.shape, model.config.vocab_size)
    assert jnp.isfinite(logits).all()


def test_eval_is_deterministic(model):
    model.eval(add_noise=False)
    tokens = jnp.array([[1, 2, 3]])
    np.testing.assert_array_equal(model(tokens), model(tokens))


def test_train_step_updates_experts(model):
    model.train(add_noise=False, load_balance_loss=True, z_loss=True)
    optimizer = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
    tokens = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    before = model.h[0].moe.experts.w_c_proj.value
    loss = train_step(
        model, optimizer, tokens[:, :-1], tokens[:, 1:], loss_fn=moe_loss_fn
    )
    after = model.h[0].moe.experts.w_c_proj.value
    assert jnp.isfinite(loss)
    assert jnp.isfinite(after).all()
    assert not jnp.array_equal(before, after)


def test_generate_completions(model):
    class CharacterTokenizer:
        def encode(self, text):
            return [ord(c) - 32 for c in text]

        def decode(self, ids):
            return "".join(chr(i + 32) for i in ids)

    model.eval(add_noise=False)
    completions = generate_completions(
        model,
        enc=CharacterTokenizer(),
        prefix="HI",
        num_completions=2,
        max_length=5,
    )
    assert len(completions) == 2
    for text in completions:
        assert text.startswith("HI")
        assert len(text) == 5
        assert all(32 <= ord(c) < 32 + model.config.vocab_size for c in text)
