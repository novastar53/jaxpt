"""Checkpoints use completed updates, including on interrupted and resumed runs."""

from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from jaxpt import checkpointers as cp
from jaxpt.models import Tiny_MoE_2, Tiny_MoE_2_Config


@pytest.mark.parametrize(
    "start, stop, interrupt, expected",
    [
        (0, 4, False, [2, 4]),
        (0, 5, False, [2, 4, 5]),
        (0, 3, True, [2, 3]),
        (0, 4, True, [2, 4]),
        (4, 8, False, [6, 8]),
        (4, 4, True, []),
        (0, 0, True, []),
    ],
)
def test_checkpoint_steps(monkeypatch, tmp_path, start, stop, interrupt, expected):
    models, states = [], []
    model = SimpleNamespace(config=None)
    optimizer = SimpleNamespace(step=SimpleNamespace(value=np.int32(start)))

    def record_model(m, directory, run, step):
        assert step == optimizer.step.value.item()
        models.append(step)

    def record_optimizer(directory, run, config, opt):
        states.append(opt.step.value.item())

    monkeypatch.setattr(cp, "save_checkpoint", record_model)
    monkeypatch.setattr(cp, "save_optimizer_state", record_optimizer)
    checkpoints = cp.TrainingCheckpoints(
        model, optimizer, tmp_path, "run", interval=2, checkpoint_optimizer=True
    )
    try:
        for step in range(start, stop):
            optimizer.step.value = np.int32(step + 1)
            checkpoints.save()
        if interrupt:
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    finally:
        checkpoints.save(final=True)

    assert models == states == expected


@pytest.mark.parametrize(
    "options, model_count, optimizer_count",
    [
        ({}, 2, 0),
        ({"optimizer_on_exit": True}, 2, 1),
        ({"checkpoint_model": False, "checkpoint_optimizer": True}, 0, 2),
        ({"checkpoint_model": False}, 0, 0),
    ],
)
def test_checkpoint_options(monkeypatch, tmp_path, options, model_count, optimizer_count):
    model_save, optimizer_save = Mock(), Mock()
    monkeypatch.setattr(cp, "save_checkpoint", model_save)
    monkeypatch.setattr(cp, "save_optimizer_state", optimizer_save)
    optimizer = SimpleNamespace(step=SimpleNamespace(value=np.int32(0)))
    checkpoints = cp.TrainingCheckpoints(
        SimpleNamespace(config=None), optimizer, tmp_path, "run", interval=2, **options
    )
    for step in (1, 2, 3, 4):
        optimizer.step.value = np.int32(step)
        checkpoints.save()
    checkpoints.save(final=True)
    assert model_save.call_count == model_count
    assert optimizer_save.call_count == optimizer_count


def test_interruption_between_saves_only_retries_optimizer(monkeypatch, tmp_path):
    model_save = Mock()
    optimizer_save = Mock(side_effect=[KeyboardInterrupt, None])
    monkeypatch.setattr(cp, "save_checkpoint", model_save)
    monkeypatch.setattr(cp, "save_optimizer_state", optimizer_save)
    optimizer = SimpleNamespace(step=SimpleNamespace(value=np.int32(0)))
    checkpoints = cp.TrainingCheckpoints(
        SimpleNamespace(config=None), optimizer, tmp_path, "run", interval=2,
        checkpoint_optimizer=True,
    )
    optimizer.step.value = np.int32(2)
    with pytest.raises(KeyboardInterrupt):
        checkpoints.save()
    checkpoints.save(final=True)
    model_save.assert_called_once()
    assert optimizer_save.call_count == 2


def test_model_and_optimizer_restore_same_update(tmp_path):
    config = Tiny_MoE_2_Config(
        n_layer=1, n_embed=8, n_head=2, n_kv_head=1, n_experts=2,
        n_mlp_hidden=16, vocab_size=16, block_size=8, dtype=jnp.float32,
    )
    model = Tiny_MoE_2(config, nnx.Rngs(0))
    tx = optax.adamw(0.01)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    checkpoints = cp.TrainingCheckpoints(
        model, optimizer, tmp_path, "run", interval=2, checkpoint_optimizer=True
    )
    grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
    for _ in range(2):
        optimizer.update(model, grads)
        checkpoints.save()
    checkpoints.save(final=True)

    restored = cp.load_checkpoint(Tiny_MoE_2, tmp_path, config, "run", 2, nnx.Rngs(1))
    restored_opt = cp.load_optimizer_state(
        config, nnx.Optimizer(restored, tx, wrt=nnx.Param), tmp_path, "run", 2
    )
    assert restored_opt.step.value.item() == 2
    for original, loaded in (
        (nnx.state(model, nnx.Param), nnx.state(restored, nnx.Param)),
        (nnx.state(optimizer), nnx.state(restored_opt)),
    ):
        jax.tree.map(np.testing.assert_array_equal, original, loaded)
