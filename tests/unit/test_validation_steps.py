"""Run the Tiny MoE 2 loop offline without the script's model and data setup."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jaxpt import checkpointers as cp


@pytest.mark.parametrize(
    "start, stop, enabled, expected",
    [
        (0, 4, True, [2, 4]),  # Include the final interval boundary.
        (2, 5, True, [4]),  # Resume without repeating the last validation.
        (0, 4, False, []),
    ],
)
def test_validation_uses_completed_updates(
    monkeypatch, tmp_path, start, stop, enabled, expected
):
    # Importing the standalone trainer would initialize the full training run.
    path = Path(__file__).resolve().parents[2] / "trainers/train_tiny_moe_2.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    (loop,) = (node for node in ast.walk(tree) if isinstance(node, ast.While))
    program = compile(
        ast.Module(body=[loop], type_ignores=[]), str(path), "exec"
    )

    model = SimpleNamespace(weight=start)
    optimizer = SimpleNamespace(step=SimpleNamespace(value=np.int32(start)))
    saved = {}

    def save(m, directory, run, step):
        saved[step] = m.weight

    monkeypatch.setattr(cp, "save_checkpoint", save)
    checkpoints = cp.TrainingCheckpoints(
        model, optimizer, tmp_path, "test", interval=2
    )

    def update(m, opt, batch, target):
        m.weight += 1
        opt.step.value += np.int32(1)
        return (np.float32(0),) * 4

    validate = Mock(side_effect=lambda m, *args, **kwargs: (m.weight, m.weight))
    rows = []
    logger = Mock()
    schedule = Mock(side_effect=float)
    clock = iter(range(100))
    batch = np.ones((1, 2, 2))
    env = dict(
        trconf=SimpleNamespace(
            max_steps=stop,
            print_interval=1,
            val=enabled,
            val_interval=2,
            val_batches=1,
            mB=2,
            T=2,
        ),
        m=model,
        optimizer=optimizer,
        checkpoints=checkpoints,
        step_fn=update,
        jax=SimpleNamespace(device_put=lambda x, sharding: x),
        data_sharding=None,
        train_dl=lambda: (batch, batch),
        val_dl=None,
        run_validation=validate,
        inverse_sqrt_schedule=schedule,
        start=False,
        time=SimpleNamespace(time=clock.__next__),
        train_losses=[],
        log_dir=tmp_path,
        run_name="test",
        logger=logger,
        append_to_csv=lambda path, row: rows.append((path.name, row)),
    )
    exec(program, env)

    validation = [row for name, row in rows if name == "test_val.csv"]
    assert validate.call_count == len(expected)
    assert validation == [[step, saved[step], saved[step]] for step in expected]
    messages = [c.args[0] for c in logger.info.call_args_list]
    for step in expected:
        assert f"Running validation at step {step}..." in messages
        assert any(
            s.startswith(f"Validation | step: {step} |") for s in messages
        )
    assert [c.args[0] for c in schedule.call_args_list] == list(
        range(start, stop)
    )
    assert [row[0] for name, row in rows if name == "test_train.csv"] == list(
        range(start, stop)
    )
