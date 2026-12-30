"""Causal, capacity-limited routing for the sparse Tiny MoE models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import Mesh, PartitionSpec

from jaxpt.models import (
    Tiny_MoE,
    Tiny_MoE_Config,
    Tiny_MoE_2,
    Tiny_MoE_2_Config,
)
from jaxpt.modules.moe import MOE


def make_router(*, priority=False, top_k=2, dtype=jnp.float32):
    config = Tiny_MoE_2_Config(
        n_embed=4,
        n_mlp_hidden=8,
        n_experts=4,
        block_size=8,
        top_k=top_k,
        load_factor=1.0,
        expert_weight_priority=priority,
        dtype=dtype,
    )
    return MOE(config, nnx.Rngs(0))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("shift", [0, 100, -100])
def test_router_z_loss_and_gradients(dtype, shift):
    # An identity gate lets us shift every logit into overflow or underflow.
    x = jnp.array([[[1, 0, -1, 2], [0, 0, 1, 0]]], dtype=dtype) + shift
    with Mesh(jax.devices()[:1], ("devices",)):
        router = make_router(dtype=dtype)
        router.z_loss = True
        router.router_gate.kernel.value = jnp.eye(4)
        loss, grad = jax.value_and_grad(lambda inputs: router(inputs)["z_loss"])(x)

    logits = np.asarray(x, dtype=np.float64)
    log_z = np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    expected_grad = 2 * log_z * np.exp(logits - log_z) / log_z.size
    assert loss.dtype == jnp.float32
    assert jnp.isfinite(loss) and jnp.isfinite(grad).all()
    np.testing.assert_allclose(loss, np.mean(log_z**2), rtol=1e-6)
    np.testing.assert_allclose(
        grad.astype(jnp.float32), expected_grad,
        rtol=5e-3 if dtype == jnp.bfloat16 else 1e-5,
    )


def load_balance_loss(top_k, probabilities):
    with Mesh(jax.devices()[:1], ("devices",)):
        router = make_router(top_k=top_k)
        router.load_balance_loss = True
        router.router_gate.kernel.value = jnp.eye(4)
        # An identity gate takes log probabilities directly to softmax.
        x = jnp.log(jnp.asarray(probabilities, dtype=jnp.float32))
        return router(x[None, ...])["load_balance_loss"]


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_uniform_load_balance_loss_is_one(top_k):
    loss = load_balance_loss(top_k, [[0.25] * 4] * 2)
    np.testing.assert_allclose(loss, 1.0, rtol=1e-6)


@pytest.mark.parametrize("top_k, expected", [(1, 2.0), (2, 1.375), (4, 1.0)])
def test_nonuniform_load_balance_loss(top_k, expected):
    # Both tokens prefer A, with B and C as their respective second choices.
    # Mean probabilities are (0.5, 0.175, 0.2, 0.125). For k=2 the assignment
    # fractions are (0.5, 0.25, 0.25, 0), giving 4 * (0.25 + 0.04375 + 0.05).
    loss = load_balance_loss(top_k, [[0.6, 0.25, 0.1, 0.05], [0.4, 0.1, 0.3, 0.2]])
    np.testing.assert_allclose(loss, expected, rtol=1e-6)


def test_later_first_choice_cannot_displace_earlier_second_choice():
    router = make_router()
    x = jnp.arange(1, 5, dtype=jnp.float32)[:, None]
    probs = jnp.array([[0.6, 0.4, 0, 0]] * 3 + [[0, 0.9, 0.1, 0]])
    weights, slots, experts, inputs = router._get_expert_inputs(x, probs, 3)

    # Expert 1 must admit the first three tokens before token 4 arrives.
    np.testing.assert_array_equal(inputs[1, :, 0], [1, 2, 3])
    y = router._collect_outputs(inputs, experts, slots, weights)
    # Token 4 keeps only its route to expert 2, at its original weight.
    np.testing.assert_allclose(y[:, 0], [1, 2, 3, 0.4])


def test_overflow_has_zero_output_and_zero_gradient():
    router = make_router()
    probs = jnp.array([[0.6, 0.4, 0, 0]] * 4)

    def route(x):
        weights, slots, experts, inputs = router._get_expert_inputs(x, probs, 2)
        # Identity experts expose any read from another token's slot.
        return router._collect_outputs(inputs, experts, slots, weights)

    x = jnp.array([[10.0], [20.0], [30.0], [40.0]])
    np.testing.assert_allclose(jax.jit(route)(x)[:, 0], [10, 20, 0, 0])
    grad = jax.grad(lambda tokens: route(tokens)[2:].sum())(x)
    np.testing.assert_array_equal(grad, jnp.zeros_like(x))


@pytest.mark.parametrize("priority", [False, True])
def test_routing_preserves_token_identity_and_order(priority):
    router = make_router(priority=priority)
    x = jnp.array([[1.0], [2.0], [3.0]])
    probs = jnp.array([[0.6, 0.4, 0, 0], [0, 0.1, 0.9, 0], [0.2, 0, 0, 0.8]])
    weights, slots, experts, inputs = router._get_expert_inputs(x, probs, 2)
    np.testing.assert_array_equal(
        inputs[:, :, 0], [[1, 3], [1, 2], [2, 0], [3, 0]]
    )
    y = router._collect_outputs(inputs, experts, slots, weights)
    np.testing.assert_allclose(y, x)


def make_model(model_type, use_cache):
    config_type = (
        Tiny_MoE_Config if model_type is Tiny_MoE else Tiny_MoE_2_Config
    )
    config = config_type(
        dtype=jnp.float32,
        vocab_size=8,
        n_embed=8,
        n_head=2,
        n_kv_head=1,
        n_mlp_hidden=16,
        n_layer=2,
        n_experts=4,
        block_size=8,
        load_factor=1.0,
        top_k=2,
        expert_weight_priority=False,
        moe_bias=True,
        zero_proj_init=True,
        use_cache=use_cache,
    )
    config.expert_partition_spec = PartitionSpec("devices")
    model = model_type(config, nnx.Rngs(0))
    # Force token 0 to choose A then B, token 1 to choose B then C.
    model.wte.embedding.value = jnp.eye(8)
    block = model.h[0]
    block.attn.wproj.kernel.value = jnp.zeros((8, 8))
    gate = jnp.zeros((8, 4)).at[0].set(jnp.array([2, 1, 0, 0]))
    block.moe.router_gate.kernel.value = gate.at[1].set(jnp.array([0, 2, 1, 0]))
    # Make the fourth admission and the fifth rejection easy to distinguish.
    experts = block.moe.experts
    experts.b_c_proj.value = experts.b_c_proj.value.at[1, 0, 2].set(1.0)
    # Make expert B's output depend on whether it saw token 0 or token 1.
    for param in (experts.w_c_fc, experts.w_gate):
        param.value = param.value.at[1, :, 0].set(jnp.eye(8)[1])
    experts.w_c_proj.value = experts.w_c_proj.value.at[1, 0, 2].set(1.0)
    return model


def logits(model, tokens):
    result = model(tokens)
    return result[0] if isinstance(result, tuple) else result


@pytest.mark.parametrize("model_type", [Tiny_MoE, Tiny_MoE_2])
def test_suffix_and_sequence_length_cannot_change_prefix_logits(model_type):
    with Mesh(jax.devices()[:1], ("devices",)):
        model = make_model(model_type, use_cache=False)
        tokens = jnp.zeros((1, 8), dtype=jnp.int32)
        prefix = logits(model, tokens)[:, :4]
        changed = logits(model, tokens.at[:, 4:].set(1))
        np.testing.assert_allclose(changed[:, :4], prefix, atol=1e-6)
        np.testing.assert_allclose(
            logits(model, tokens[:, :4]), prefix, atol=1e-6
        )


@pytest.mark.parametrize("model_type", [Tiny_MoE, Tiny_MoE_2])
def test_cached_routing_shares_capacity_and_resets_with_kv_cache(model_type):
    with Mesh(jax.devices()[:1], ("devices",)):
        tokens = jnp.zeros((1, 8), dtype=jnp.int32)
        expected = logits(make_model(model_type, use_cache=False), tokens)
        # Token 0 gets a contribution from expert B only for the first four slots.
        assert expected[0, 3, 2] > expected[0, 4, 2] + 0.1
        cached = make_model(model_type, use_cache=True)
        parts = [tokens[:, :3], tokens[:, 3:5], tokens[:, 5:6], tokens[:, 6:]]
        actual = jnp.concatenate(
            [logits(cached, part) for part in parts], axis=1
        )
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        for block in cached.h:
            block.attn.key_cache = None
            block.attn.value_cache = None
        np.testing.assert_allclose(logits(cached, tokens), expected, atol=1e-6)
