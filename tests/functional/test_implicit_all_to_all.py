import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec


@pytest.mark.parametrize(
    "inherited_count", [None, "8"], ids=["unset", "eight-devices"]
)
def test_implicit_all_to_all(monkeypatch, inherited_count):
    if inherited_count is None:
        monkeypatch.delenv("JAX_NUM_CPU_DEVICES", raising=False)
    else:
        monkeypatch.setenv("JAX_NUM_CPU_DEVICES", inherited_count)

    # XLA reads the device count at startup. Isolate it from other JAX tests.
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=4",
    )
    env.pop("JAX_NUM_CPU_DEVICES", None)
    subprocess.run([sys.executable, __file__], env=env, check=True)


def _check_expert_sharding():
    devices = jax.devices()
    num_devices = len(devices)
    assert num_devices == 4
    mesh = Mesh(devices, ("devices",))
    sharding = NamedSharding(mesh, PartitionSpec("devices"))

    num_experts = num_devices
    embed_length = 5
    batch_size = num_devices * 2
    inputs = np.arange(
        batch_size * num_experts * embed_length, dtype=np.float32
    ).reshape(batch_size, num_experts, embed_length)

    @jax.jit
    def route_to_experts(x):
        x = x.reshape(num_devices, -1, num_experts, embed_length)
        x = jax.lax.with_sharding_constraint(x, sharding)
        x = jnp.swapaxes(x, 0, 2).reshape(-1, embed_length)
        x = jax.lax.with_sharding_constraint(x, sharding)
        return x.reshape(num_experts, batch_size, embed_length)

    result = route_to_experts(jax.device_put(inputs, sharding))
    assert result.shape == (num_experts, batch_size, embed_length)
    assert result.sharding.is_equivalent_to(sharding, result.ndim)

    # Each expert receives the first row from every device, then the second.
    batch_order = np.arange(batch_size).reshape(num_devices, -1).T.ravel()
    expected = inputs[batch_order].transpose(1, 0, 2)
    np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    _check_expert_sharding()
