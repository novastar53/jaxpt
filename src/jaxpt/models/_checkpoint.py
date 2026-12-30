"""Restore model-only checkpoints on the destination JAX mesh."""

import flax.nnx as nnx
import jax
import orbax.checkpoint as ocp

from jaxpt.modules.position import refresh_llama_rope


def restore_state(path, state, mesh: jax.sharding.Mesh):
    """Restore NNX arrays directly into their destination partitions."""

    def target(array, layout):
        # Fail before reading weights if a dimension cannot be split evenly.
        layout.shard_shape(array.shape)
        return jax.ShapeDtypeStruct(array.shape, array.dtype, sharding=layout)

    layouts = nnx.get_named_sharding(state, mesh)
    targets = jax.tree.map(target, state, layouts)
    with ocp.StandardCheckpointer() as reader:
        return reader.restore(path, target=targets)


def restore_tiny_moe(
    model_type, path, config, *, mesh, sharding, use_checkpoint_rope
):
    """Rebuild Tiny MoE state without allocating initialized model weights."""
    if sharding is not None:
        if mesh is not None:
            raise ValueError("Pass either mesh or sharding, not both")
        # The legacy argument supplies the mesh. Layouts vary by parameter.
        mesh = sharding.mesh
    if mesh is None:
        mesh = jax.sharding.Mesh(
            [jax.default_device.value or jax.local_devices()[0]], ("devices",)
        )

    with mesh:
        # Model-only checkpoints omit RNGs. Preserve the historical gate seed.
        template = nnx.eval_shape(
            lambda: model_type(
                config=config, rngs=nnx.Rngs(default=1337, gate_noise=42)
            )
        )
        graph, rng_state, state = nnx.split(template, nnx.RngState, ...)
        weights = restore_state(path, state, mesh)
        model = nnx.merge(graph, rng_state, weights)
        replicated = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec()
        )
        rngs = nnx.Rngs(gate_noise=42)
        nnx.update(rngs, jax.device_put(nnx.state(rngs), replicated))
        for block in model.h:
            if hasattr(getattr(block, "moe", None), "gate_noise_rngstream"):
                block.moe.gate_noise_rngstream = rngs.gate_noise
        if not use_checkpoint_rope and model.h:
            omega = model.h[0].attn.omega
            layout = omega.value.sharding
            refresh_llama_rope(model)
            omega.value = jax.device_put(omega.value, layout)
        return model
