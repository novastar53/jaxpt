"""Regression tests for the shared NNX training steps."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from jaxpt import train


class TokenModel(nnx.Module):
    def __init__(self):
        self.table = nnx.Param(
            jnp.arange(16, dtype=jnp.float32).reshape(4, 4) / 10
        )

    def __call__(self, tokens, mask=None):
        assert tokens.ndim == 2
        logits = self.table.value[tokens]
        if mask is not None:
            logits = jnp.where(mask[..., None], logits, 0.0)
        return logits


class Mixture(TokenModel):
    class config:
        load_balance_loss_coeff = 0.25
        z_loss_coeff = 0.1

    def __call__(self, tokens, mask=None):
        logits = super().__call__(tokens, mask)
        return logits, self.table.value[0, 1], self.table.value[2, 0]


def setup_step(model_type=TokenModel):
    model = model_type()
    return model, nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)


@pytest.mark.parametrize("shape", [(1, 3), (1, 1, 3), (1, 2, 1), (1, 1)])
def test_train_step_preserves_batch_and_time(shape):
    model, optimizer = setup_step()
    x = jnp.zeros(shape, dtype=jnp.int32)
    before = model.table.value
    loss = train.train_step(model, optimizer, x, x)
    assert jnp.isfinite(loss)
    assert optimizer.step.value == 1
    assert not jnp.array_equal(model.table.value, before)


def test_dense_loss_accepts_tokens_only():
    x = jnp.array([[1, 2]])
    assert jnp.isfinite(
        train.loss_fn(lambda tokens: jax.nn.one_hot(tokens, 4), x, x)
    )


def test_moe_loss_applies_both_masks_and_weighted_auxiliaries():
    model = Mixture()
    x = jnp.array([[0, 1, 2]])
    labels = jnp.array([[1, 2, -100]])
    attention = jnp.array([[True, False, True]])
    valid = jnp.array([[True, True, False]])
    expected = (-jax.nn.log_softmax(model.table.value[0])[1] + jnp.log(4)) / 2
    actual = train.moe_loss_fn(model, x, labels, attention, valid)
    np.testing.assert_allclose(
        actual, expected + 0.25 * 0.1 + 0.1 * 0.8, rtol=1e-6
    )


@pytest.mark.parametrize(
    "objective,model_type,expected",
    [
        (train.loss_fn, TokenModel, 0.0),
        (train.moe_loss_fn, TokenModel, 0.0),
        (train.moe_loss_fn, Mixture, 0.105),
    ],
)
def test_fully_masked_batch_has_zero_cross_entropy(
    objective, model_type, expected
):
    model = model_type()
    x = jnp.array([[0, 1]])
    labels = jnp.full_like(x, -100)
    loss, grads = nnx.value_and_grad(objective)(
        model, x, labels, None, jnp.zeros_like(x, dtype=bool)
    )
    np.testing.assert_allclose(loss, expected, atol=1e-6)
    assert jnp.isfinite(grads["table"].value).all()
    if model_type is TokenModel:
        np.testing.assert_array_equal(grads["table"].value, 0)


def check_equivalence(parallel, mixture):
    model_type = Mixture if mixture else TokenModel
    objective = train.moe_loss_fn if mixture else train.loss_fn
    ref = model_type()
    x = jnp.array([[0, 1], [2, 3], [0, 2], [1, 1]])
    y = (x + 1) % 4
    mask = jnp.array([[True, False], [True, True], [False, True], [True, True]])
    valid = jnp.array(
        [[True, True], [True, False], [True, False], [False, False]]
    )
    loss, grads = nnx.value_and_grad(objective)(ref, x, y, mask, valid)
    expected = ref.table.value - 0.1 * grads["table"].value
    if parallel:
        steps = [
            (train.parallel_train_step, (2, 2, 2)),
            (train.accum_parallel_train_step, (2, 2, 1, 2)),
        ]
    else:
        steps = [
            (train.train_step, (4, 2)),
            (train.accum_train_step, (2, 1, 2, 2)),
        ]
    for step, shape in steps:
        model, optimizer = setup_step(model_type)
        batch, labels, attn, weights = (
            v.reshape(shape) for v in (x, y, mask, valid)
        )
        result = step(
            model,
            optimizer,
            batch,
            labels,
            attn_mask=attn,
            label_mask=weights,
            loss_fn=objective,
        )
        if parallel:
            np.testing.assert_allclose(
                result[1]["table"].value[0], grads["table"].value, atol=1e-6
            )
            if len(result) == 3:
                np.testing.assert_allclose(
                    result[2], train.compute_global_norm(grads), atol=1e-6
                )
            result = result[0]
        np.testing.assert_allclose(result, loss, atol=1e-6)
        np.testing.assert_allclose(model.table.value, expected, atol=1e-6)
        assert optimizer.step.value == 1


@pytest.mark.parametrize("mixture", [False, True])
def test_accumulation_matches_one_full_batch(mixture):
    check_equivalence(False, mixture)


def test_parallel_steps_match_one_full_batch():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2")
    subprocess.run([sys.executable, __file__], env=env, check=True)


if __name__ == "__main__":
    assert jax.local_device_count() == 2
    check_equivalence(True, False)
    check_equivalence(True, True)
