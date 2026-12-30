import jax
import jax.numpy as jnp
import flax.nnx as nnx
from flax.nnx.nn import dtypes

from jaxpt.modules.config import Config


class Experts(nnx.Module):
    def __init__(self, config, rngs):
        self.config = config
        self.use_squared_relu = getattr(config, "use_squared_relu", False)
        spec = config.expert_partition_spec

        w_c_fc_init = nnx.with_partitioning(
            nnx.initializers.normal(stddev=0.02),
            sharding=spec)

        if getattr(config, "zero_proj_init", False):
            w_c_proj_init = nnx.with_partitioning(
                nnx.initializers.zeros,
                sharding=spec
            )
        else:
            w_c_proj_init = nnx.with_partitioning(
                nnx.initializers.normal(stddev=0.02 * (2 * config.n_layer) ** -0.5),
                sharding=spec
            )

        self.w_c_fc = nnx.Param(w_c_fc_init(rngs.default(),
            (
                config.n_experts,
                config.n_embed,
                config.n_mlp_hidden
            ),
            config.param_dtype
        ))

        self.w_gate = nnx.Param(w_c_fc_init(rngs.default(),
        (
            config.n_experts,
            config.n_embed,
            config.n_mlp_hidden
        ), config.param_dtype))

        self.w_c_proj = nnx.Param(
            w_c_proj_init(
                rngs.default(),
                (
                    config.n_experts,
                    config.n_mlp_hidden,
                    config.n_embed
                ), config.param_dtype)
        )

        if config.moe_bias:

            b_init = nnx.with_partitioning(
                nnx.initializers.zeros,
                sharding=spec)

            self.b_c_proj = nnx.Param(
                b_init(
                    rngs.default(),
                    (
                        config.n_experts,
                        1,
                        config.n_embed
                    ),
                    config.param_dtype
                )
            )

            self.b_gate = nnx.Param(b_init(rngs.default(),
            (
                config.n_experts,
                1,
                config.n_mlp_hidden
            ), config.param_dtype))

            self.b_c_fc = nnx.Param(b_init(rngs.default(),
            (
                config.n_experts,
                1,
                config.n_mlp_hidden
            ), config.param_dtype))


    def __call__(self, x):
        spec = self.config.expert_partition_spec
        if self.config.moe_bias:
            (x, w_c_fc, w_gate, w_c_proj, b_c_fc, b_gate, b_c_proj) = dtypes.promote_dtype(
                (x, self.w_c_fc.value, self.w_gate.value, self.w_c_proj.value,
                 self.b_c_fc.value, self.b_gate.value, self.b_c_proj.value),
                dtype=self.config.dtype
            )
        else:
            (x, w_c_fc, w_gate, w_c_proj) = dtypes.promote_dtype(
                (x, self.w_c_fc.value, self.w_gate.value, self.w_c_proj.value),
                dtype=self.config.dtype
            )
        x = jax.lax.with_sharding_constraint(x, spec)
        g = jnp.einsum('eti,eih->eth', x, w_gate)
        h = jnp.einsum('eti,eih->eth', x, w_c_fc)
        if self.config.moe_bias:
            g += b_gate
            h += b_c_fc
        # Apply activation: squared ReLU or SiLU (default)
        if self.use_squared_relu:
            h = (nnx.relu(g) ** 2) * h
        else:
            h = nnx.silu(g) * h
        o = jnp.einsum('eth,eho->eto', h, w_c_proj)
        if self.config.moe_bias:
            o += b_c_proj
        o = jax.lax.with_sharding_constraint(o, spec)
        return o


class MOE(nnx.Module):
    def __init__(self, config: Config, rngs: nnx.Rngs):
        self.config = config
        self.router_gate = nnx.Linear(
            config.n_embed,
            config.n_experts,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=0.02),
                sharding=(None,)),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros,
            sharding=(None,)),
            use_bias=config.mlp_bias,
            dtype=config.dtype,
            param_dtype=config.param_dtype,
            rngs=rngs,
        )
        self.experts = Experts(config, rngs)
        self.top_k = config.top_k
        self.n_experts = config.n_experts
        # Admission uses a fixed per-sequence budget, even for short prefixes.
        length = getattr(config, "routing_length", None) or config.block_size
        self.expert_capacity = max(
            1, int(config.load_factor * self.top_k * max(1, length / self.n_experts))
        )
        self.cached_expert_counts = None
        self.add_noise = False
        self.load_balance_loss = False
        self.z_loss = False
        #self.gate_noise_rngstream = rngs['gate_noise'].fork()
        self.gate_noise_rngstream = rngs.gate_noise # TODO: Temporary fix for backward compatibility with Jax version 0.5.2


    def _get_expert_inputs(self, x, gate_probs, expert_capacity, prior_counts=None):
        """Assign each token's routes before considering any later token."""
        weights, indices = jax.lax.top_k(gate_probs, self.top_k)
        # Top-k selects distinct experts, so each token uses at most one
        # slot per expert. Count requests independently in sequence order.
        requests = jax.nn.one_hot(indices, self.n_experts, dtype=jnp.int32)
        counts = jnp.cumsum(requests.sum(axis=1), axis=0)
        positions = jnp.take_along_axis(counts, indices, axis=1) - 1

        # Slots are local to this chunk, but earlier chunks consume capacity.
        if prior_counts is not None:
            remaining = self.expert_capacity - prior_counts[indices]
            positions = jnp.where(positions < remaining, positions, expert_capacity)

        # Use the same out-of-bounds positions to drop writes and zero reads.
        inputs = jnp.zeros((self.n_experts, expert_capacity, x.shape[-1]), x.dtype)
        inputs = inputs.at[indices, positions].set(x[:, None, :], mode="drop")
        return weights, positions, indices, inputs

    def _collect_outputs(self, expert_outputs, expert_indices, expert_positions,
                         top_k_probs):
        outputs = expert_outputs.at[expert_indices, expert_positions].get(
            mode="fill", fill_value=0
        )
        return jnp.sum(top_k_probs[..., None] * outputs, axis=1)

    def __call__(self, x):
        '''
        Expert routing based on the vmoe implementation:
        https://github.com/google-research/vmoe/blob/main/vmoe/nn/routing.py
        '''
        output = {}
        B, T, C = x.shape
        spec = self.config.expert_partition_spec
        gate_logits = self.router_gate(x) # B, T, n_experts
        if self.z_loss:
            log_z = jax.nn.logsumexp(gate_logits.astype(jnp.float32), axis=-1)
            output["z_loss"] = jnp.mean(jnp.square(log_z))
        if self.add_noise:
            noise = jax.random.uniform(self.gate_noise_rngstream(), gate_logits.shape,
                                       self.config.dtype, 1-1e-2, 1+1e-2)
            gate_logits *= noise
        gate_probs = jax.nn.softmax(gate_logits)

        # No expert can receive more than T distinct tokens in this call.
        expert_capacity_per_batch = min(T, self.expert_capacity)
        prior_counts = self.cached_expert_counts if self.config.use_cache else None
        top_k_probs, expert_positions, expert_indices, expert_inputs = jax.vmap(
            self._get_expert_inputs, in_axes=(0, 0, None, 0)
        )(x, gate_probs, expert_capacity_per_batch, prior_counts)

        if self.config.use_cache:
            counts = jax.vmap(
                lambda ids: jnp.bincount(ids.ravel(), length=self.n_experts)
            )(expert_indices)
            if prior_counts is not None:
                counts += prior_counts
            self.cached_expert_counts = jnp.minimum(counts, self.expert_capacity)

        top_k_probs = jax.lax.with_sharding_constraint(top_k_probs, spec)
        expert_positions = jax.lax.with_sharding_constraint(expert_positions, spec)
        expert_indices = jax.lax.with_sharding_constraint(expert_indices, spec)
        expert_inputs = jax.lax.with_sharding_constraint(expert_inputs, spec) # B, n_experts, expert_cap, C

        if B % self.n_experts == 0:
            expert_inputs = expert_inputs.reshape(self.n_experts, -1, self.n_experts, expert_capacity_per_batch, C) # n_experts, batch_per_expert, n_experts, expert_cap, C
            expert_inputs = jnp.swapaxes(expert_inputs, 0, 2) # n_experts, batch_per_expert, n_experts, expert_cap, C
        else:
            expert_inputs = jnp.swapaxes(expert_inputs, 0, 1) # n_experts, B, expert_cap, C

        expert_inputs = expert_inputs.reshape(-1, C) # n_experts * B * expert_cap, C
        expert_inputs = jax.lax.with_sharding_constraint(expert_inputs, spec)
        expert_inputs = expert_inputs.reshape(self.n_experts, B * expert_capacity_per_batch, C) # n_experts, B * expert_cap, C

        expert_outputs = self.experts(expert_inputs) # n_experts, B * expert_cap, C
        if B % self.n_experts == 0:
            expert_outputs = expert_outputs.reshape(self.n_experts, -1, self.n_experts, expert_capacity_per_batch, C) # n_experts, batch_per_expert, n_experts, expert_cap, C
            expert_outputs = jnp.swapaxes(expert_outputs, 0, 2) # n_experts, batch_per_expert, n_experts, expert_cap, C
            expert_outputs = expert_outputs.reshape(B, self.n_experts, expert_capacity_per_batch, C) # B, n_experts, expert_cap, C
        else:
            expert_outputs = expert_outputs.reshape(self.n_experts, B, expert_capacity_per_batch, C) # n_experts, B, expert_cap, C
            expert_outputs = jnp.swapaxes(expert_outputs, 0, 1) # B, n_experts, expert_cap, C

        expert_outputs = jax.lax.with_sharding_constraint(expert_outputs, spec)

        y = jax.vmap(
            lambda x, i, p, prob: self._collect_outputs(x, i, p, prob)
            )(expert_outputs, expert_indices, expert_positions, top_k_probs)

        y = jax.lax.with_sharding_constraint(y, spec)

        if self.load_balance_loss is True:
            assignment_counts = jnp.bincount(expert_indices.ravel(), length=self.n_experts)
            frac_tokens = assignment_counts / expert_indices.size
            frac_router_probs = jnp.sum(gate_probs, axis=(0, 1)) / (B * T) # distribution of gate probabilities across experts
            load_balance_loss = jnp.sum(frac_tokens * frac_router_probs) * self.n_experts
            output["load_balance_loss"] = load_balance_loss

        output["y"] = y
        return output


class SoftMOE(nnx.Module):
    def __init__(self, config: Config, rngs: nnx.Rngs):
        self.config = config
        self.capacity =  config.block_size // config.n_experts
        w_router_gate_init = nnx.with_partitioning(
            nnx.initializers.normal(stddev=0.02), sharding=(None,))
        self.w_router_gate = nnx.Param(
            w_router_gate_init(
                rngs.default(),
                (config.n_experts, self.capacity, config.n_embed),
                config.param_dtype
            )
        )
        if config.mlp_bias:
            b_router_gate_init = nnx.with_partitioning(nnx.initializers.zeros, sharding=(None,))
            self.b_router_gate = nnx.Param(
                b_router_gate_init(
                    rngs.default(),
                    (config.n_experts, capacity),
                    config.param_dtype
                )
            )
        self.experts = Experts(config, rngs)
        self.n_experts = config.n_experts


    def _dispatch(self, x, w):
        x = jnp.einsum('td,tec->ecd', x, w)
        return x


    def _combine(self, x, w):
        x = jnp.einsum('ecd,tec->td', x, w)
        return x


    def __call__(self, x):
        B, T, C = x.shape
        spec = self.config.expert_partition_spec
        (x, w_gate) = dtypes.promote_dtype(
            (x, self.w_router_gate,), dtype=self.config.dtype
        )
        if self.config.mlp_bias:
            (b_gate,) = dtypes.promote_dtype(
            (self.b_router_gate,), dtype=self.config.dtype
        )

        g = jnp.einsum('ecd,btd->btec', w_gate, x) # B, T, E, capacity
        if self.config.mlp_bias:
            g += b_gate
        g = nnx.with_sharding_constraint(g, spec)
        dispatch_weights = jax.nn.softmax(g, axis=1)
        dispatch_weights = nnx.with_sharding_constraint(dispatch_weights, spec)
        combine_weights = jax.nn.softmax(g, axis=(2,3))
        combine_weights = nnx.with_sharding_constraint(combine_weights, spec)

        expert_inputs = jax.vmap(lambda x, w: self._dispatch(x, w))(x, dispatch_weights) # B, E, capacity, C
        expert_inputs = nnx.with_sharding_constraint(expert_inputs, spec)

        if B % self.n_experts == 0:
            expert_inputs = expert_inputs.reshape(self.n_experts, -1, self.n_experts, self.capacity, C) # n_experts, batch_per_expert, n_experts, expert_cap, C
            expert_inputs = jnp.swapaxes(expert_inputs, 0, 2) # n_experts, batch_per_expert, n_experts, expert_cap, C
        else:
            expert_inputs = jnp.swapaxes(expert_inputs, 0, 1) # n_experts, B, expert_cap, C

        expert_inputs = expert_inputs.reshape(-1, C) # n_experts * B * expert_cap, C

        expert_inputs = jax.lax.with_sharding_constraint(expert_inputs, spec)
        expert_inputs = expert_inputs.reshape(self.n_experts, B * self.capacity, C) # n_experts, B * expert_cap, C
        expert_outputs = self.experts(expert_inputs)

        if B % self.n_experts == 0:
            expert_outputs = expert_outputs.reshape(self.n_experts, -1, self.n_experts, self.capacity, C) # n_experts, batch_per_expert, n_experts, expert_cap, C
            expert_outputs = jnp.swapaxes(expert_outputs, 0, 2) # n_experts, batch_per_expert, n_experts, expert_cap, C
            expert_outputs = expert_outputs.reshape(B, self.n_experts, self.capacity, C) # B, n_experts, expert_cap, C
        else:
            expert_outputs = expert_outputs.reshape(self.n_experts, B, self.capacity, C) # n_experts, B, expert_cap, C
            expert_outputs = jnp.swapaxes(expert_outputs, 0, 1) # B, n_experts, expert_cap, C

        expert_outputs = nnx.with_sharding_constraint(expert_outputs, spec)
        y = jax.vmap(lambda o, w: self._combine(o, w))(expert_outputs, combine_weights) # B, T, C
        y = nnx.with_sharding_constraint(y, spec)
        return y

