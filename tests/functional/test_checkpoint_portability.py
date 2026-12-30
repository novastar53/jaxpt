"""Restore real Tiny MoE checkpoints across independent CPU runtimes."""

import os
from pathlib import Path
import subprocess
import sys

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpt import models
from jaxpt.utils import create_sharded_model


def test_checkpoint_portability(tmp_path):
    # Separate runtimes ensure Orbax cannot access the original device IDs.
    for source, count in [(0, 2), (2, 1), (1, 4), (4, 2)]:
        env = dict(
            os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES=str(count)
        )
        env.pop("XLA_FLAGS", None)
        subprocess.run(
            [sys.executable, __file__, str(tmp_path), str(source), str(count)],
            check=True,
            env=env,
            timeout=180,
        )


def _check(root, source, count):
    assert jax.device_count() == count
    mesh = jax.sharding.Mesh(jax.devices(), ("devices",))
    for cls, config_cls in [
        (models.Tiny_MoE, models.Tiny_MoE_Config),
        (models.Tiny_MoE_2, models.Tiny_MoE_2_Config),
        (models.Tiny_MoE_3, models.Tiny_MoE_3_Config),
    ]:
        config = config_cls(
            n_layer=2,
            n_embed=8,
            n_head=2,
            n_kv_head=1,
            n_experts=4,
            n_mlp_hidden=16,
            vocab_size=16,
            block_size=8,
            dtype=jnp.float32,
            zero_proj_init=False,
            sdpa_implementation="xla",
        )
        name = cls.__name__
        rngs = nnx.Rngs(default=5, gate_noise=7)
        if source:
            path = root / f"{name}-{source}"
            kwargs = {} if count == 1 else {"mesh": mesh}
            model = cls.from_checkpoint(path, rngs, config, **kwargs)
        else:
            model = create_sharded_model(cls, config, rngs, mesh)

        params = nnx.state(model, nnx.Param)
        layouts = nnx.get_named_sharding(params, mesh)
        for value, layout in zip(
            jax.tree.leaves(params), jax.tree.leaves(layouts), strict=True
        ):
            assert value.sharding.is_equivalent_to(layout, value.ndim)
        expert = model.h[0].moe.experts.w_c_fc.value
        assert expert.addressable_shards[0].data.shape[0] == 4 // count

        if source == 4:
            # The original positional sharding argument also selects a mesh.
            legacy = cls.from_checkpoint(
                root / f"{name}-1",
                rngs,
                config,
                jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
            )
            kernel = legacy.h[0].moe.experts.w_c_fc.value
            assert kernel.sharding.is_equivalent_to(
                expert.sharding, expert.ndim
            )
            np.testing.assert_array_equal(kernel, expert)
        else:
            model.save_checkpoint(root / f"{name}-{count}")
        with mesh:
            model.eval(add_noise=False)
            output = model(jnp.arange(16, dtype=jnp.int32).reshape(4, 4))
            logits = output[0] if isinstance(output, tuple) else output
        reference = root / f"{name}.npz"
        if not source:
            np.savez(reference, *jax.tree.leaves(params), logits=logits)
        else:
            with np.load(reference) as data:
                for i, value in enumerate(jax.tree.leaves(params)):
                    np.testing.assert_array_equal(value, data[f"arr_{i}"])
                np.testing.assert_allclose(logits, data["logits"], atol=1e-5)


def test_invalid_destination_mesh(tmp_path):
    mesh = jax.sharding.Mesh(jax.devices()[:1], ("wrong_axis",))
    config = models.Tiny_MoE_2_Config(
        n_layer=1,
        n_embed=8,
        n_head=2,
        n_kv_head=1,
        n_experts=2,
        n_mlp_hidden=16,
        vocab_size=16,
        block_size=8,
    )
    with pytest.raises(ValueError, match="either mesh or sharding"):
        models.Tiny_MoE_2.from_checkpoint(
            tmp_path / "missing",
            nnx.Rngs(0),
            config,
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
            mesh=mesh,
        )
    with pytest.raises(ValueError, match="devices"):
        models.Tiny_MoE_2.from_checkpoint(
            tmp_path / "missing", nnx.Rngs(0), config, mesh=mesh
        )


if __name__ == "__main__":
    _check(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
