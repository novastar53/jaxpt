import math
from typing import Literal, Optional
from dataclasses import dataclass

import jax
import numpy as np
import flax.nnx as nnx
import jax.numpy as jnp
import orbax.checkpoint as ocp

from jaxpt.modules.config import Config
from jaxpt.modules.attention import GQ_Attention_w_RoPE
from jaxpt.modules.mlp import GLU
from jaxpt.modules.position import calc_rope_omega_llama, refresh_llama_rope
from jaxpt.utils import create_sharded_model


@dataclass(eq=True, unsafe_hash=True)
class SmolLM_Config(Config):
    name: str = "SmolLM"
    dtype: jnp.dtype = jnp.float32
    block_size: int = 2048  # sequence length
    vocab_size: int = 50257  # 50257 padded to the nearest multiple of 64
    n_layer: int = 30  # number of attention blocks
    n_head: int = 9  # number of attention heads
    n_kv_head: int = 3  # number of key-value heads
    n_embed: int = 576  # number token embedding dimensionsa
    n_mlp_hidden: int = 1536  # number of hidden dimensions
    mlp_bias: bool = False  # use bias in mlp layers
    attention_bias: bool = False  # use bias in attention layers
    glu_activation: Literal["gelu", "silu", "sigmoid"] = (
        "silu"  # glu activation or gating function
    )
    ln_epsilon: float = 1e-5  # constant to prevent division by zero
    sdpa_implementation: Literal["xla", "cudnn"] = (
        "xla"  # self-attention kernel implementation
    )
    rope_theta: float = 1e-4  # base frequency for rope
    init_stddev: float = 0.02  # stddev for layer init
    use_cache: bool = False  # use kv caching
    pad_token: str = "<pad>"

    mesh: jax.sharding.Mesh | None = None  # device mesh

    glu_fc_kernel_sharding: tuple = (None,)
    glu_fc_bias_sharding: tuple = (None,)
    glu_gate_kernel_sharding: tuple = (None,)
    glu_gate_bias_sharding: tuple = (None,)
    glu_proj_kernel_sharding: tuple = (None,)
    glu_proj_bias_sharding: tuple = (None,)

    attn_wq_kernel_sharding: tuple = (None,)
    attn_wq_bias_sharding: tuple = (None,)
    attn_wkv_kernel_sharding: tuple = (None,)
    attn_wkv_bias_sharding: tuple = (None,)
    attn_wproj_kernel_sharding: tuple = (None,)
    attn_wproj_bias_sharding: tuple = (None,)

    wte_embedding_sharding: tuple = (None,)
    rms_n_1_sharding: tuple = (None,)
    rms_n_2_sharding: tuple = (None,)
    rms_n_f_sharding: tuple = (None,)


class Block(nnx.Module):
    def __init__(
        self, config: SmolLM_Config, rope_omega: nnx.Variable, rngs: nnx.Rngs
    ) -> None:
        self.rms_n_1 = nnx.RMSNorm(
            config.n_embed,
            epsilon=config.ln_epsilon,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones,
                getattr(config, "rms_n_1_sharding", ("model",)),
            ),
            dtype=config.dtype,
            rngs=rngs,
        )
        self.attn = GQ_Attention_w_RoPE(
            config, rope_omega=rope_omega, rngs=rngs
        )
        self.rms_n_2 = nnx.RMSNorm(
            config.n_embed,
            epsilon=config.ln_epsilon,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones,
                getattr(config, "rms_n_2_sharding", ("model",)),
            ),
            dtype=config.dtype,
            rngs=rngs,
        )
        self.mlp = GLU(config, rngs)

    def __call__(self, x, mask=None):
        x = self.attn(self.rms_n_1(x), mask=mask) + x
        x = self.mlp(self.rms_n_2(x)) + x
        return x


class SmolLM(nnx.Module):
    def __init__(self, config: SmolLM_Config, rngs: nnx.Rngs):
        self.config = config
        self.wte = nnx.Embed(
            config.vocab_size,
            config.n_embed,
            embedding_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=config.init_stddev),
                getattr(config, "wte_embedding_sharding", (None, "model")),
            ),
            rngs=rngs,
        )

        # pre-calculate the RoPE thetas
        omega = calc_rope_omega_llama(
            config.n_embed,
            config.n_head,
            config.block_size,
            config.rope_theta,
            config.dtype,
        )
        self.h = [
            Block(config, rope_omega=omega, rngs=rngs)
            for _ in range(config.n_layer)
        ]

        self.rms_n_f = nnx.RMSNorm(
            config.n_embed,
            epsilon=config.ln_epsilon,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones,
                getattr(config, "rms_n_f_sharding", ("model",)),
            ),
            dtype=config.dtype,
            rngs=rngs,
        )

    def __call__(self, idx, mask=None):
        x = self.wte(idx)
        for block in self.h:
            x = block(x, mask)
        x = self.rms_n_f(x)
        logits = self.wte.attend(x)
        return logits

    def save_checkpoint(self, fpath: str):
        _, _, other_state = nnx.split(self, nnx.RngState, ...)
        ckptr = ocp.StandardCheckpointer()
        ckptr.save(fpath, other_state)
        ckptr.wait_until_finished()

    @staticmethod
    def from_checkpoint(
        fpath: str,
        rngs: nnx.Rngs,
        config: Optional[SmolLM_Config] = None,
        *,
        use_checkpoint_rope: bool = False,
    ):
        """Rebuild float32 phases unless the saved RoPE table is requested."""
        config = config if config else SmolLM_Config()
        model = SmolLM(config=config, rngs=rngs)
        _, _, other_state = nnx.split(model, nnx.RngState, ...)
        checkpointer = ocp.StandardCheckpointer()
        other_state = checkpointer.restore(fpath, target=other_state)
        nnx.update(model, other_state)
        if not use_checkpoint_rope:
            refresh_llama_rope(model)
        return model


def _validate_hf_config(config, hf):
    expected = {
        "hidden_size": config.n_embed,
        "num_hidden_layers": config.n_layer,
        "num_attention_heads": config.n_head,
        "num_key_value_heads": config.n_kv_head,
        "intermediate_size": config.n_mlp_hidden,
        "vocab_size": config.vocab_size,
        "hidden_act": config.glu_activation,
        "rms_norm_eps": config.ln_epsilon,
        "tie_word_embeddings": True,
    }
    for field, value in expected.items():
        actual = getattr(hf, field)
        if actual != value:
            raise ValueError(
                f"Incompatible {field}: expected {value}, got {actual}"
            )
    if (
        config.attention_bias
        or config.mlp_bias
        or hf.attention_bias
        or hf.mlp_bias
    ):
        raise ValueError("SmolLM conversion requires bias-free projections")
    if hf.head_dim != config.n_embed // config.n_head:
        raise ValueError("Incompatible head_dim")
    # JaxPT stores the reciprocal of the Hugging Face RoPE base.
    if hf.rope_scaling or not math.isclose(
        config.rope_theta * hf.rope_theta, 1.0
    ):
        raise ValueError("Incompatible RoPE settings")


def from_hf_pretrained(
    config: SmolLM_Config, rngs: nnx.Rngs, sharded=False
) -> SmolLM:
    if sharded and config.mesh is None:
        raise ValueError("A mesh is required for sharded SmolLM import")
    import torch

    source = (
        load_hf_pretrained()
        if config.name == "SmolLM"
        else load_hf_pretrained(model_name=config.name)
    )
    _validate_hf_config(config, source.config)
    state = source.state_dict()
    if sharded:
        m = create_sharded_model(SmolLM, config, rngs, config.mesh)
    else:
        m = SmolLM(config, rngs)

    def assign(param, weight):
        values = weight.detach().cpu().float().numpy()
        if values.shape != param.value.shape:
            raise ValueError(
                f"Expected shape {param.value.shape}, got {values.shape}"
            )
        array = np.asarray(values, dtype=param.value.dtype)
        placement = param.value.sharding if sharded else None
        param.value = jax.device_put(array, placement, may_alias=False)

    assign(m.wte.embedding, state["model.embed_tokens.weight"])
    assign(m.rms_n_f.scale, state["model.norm.weight"])
    for i, block in enumerate(m.h):
        prefix = f"model.layers.{i}."
        assign(block.rms_n_1.scale, state[prefix + "input_layernorm.weight"])
        assign(
            block.rms_n_2.scale,
            state[prefix + "post_attention_layernorm.weight"],
        )
        assign(block.mlp.gate.kernel, state[prefix + "mlp.gate_proj.weight"].T)
        assign(block.mlp.c_fc.kernel, state[prefix + "mlp.up_proj.weight"].T)
        assign(
            block.mlp.c_proj.kernel, state[prefix + "mlp.down_proj.weight"].T
        )
        attn = prefix + "self_attn."
        assign(block.attn.wq.kernel, state[attn + "q_proj.weight"].T)
        assign(block.attn.wproj.kernel, state[attn + "o_proj.weight"].T)
        kv = torch.cat(
            (state[attn + "k_proj.weight"], state[attn + "v_proj.weight"]),
            dim=0,
        )
        assign(block.attn.wkv.kernel, kv.T)
    return m


def load_hf_pretrained(model_name="HuggingFaceTB/SmolLM-135M"):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def convert_to_hf(m: SmolLM):
    import torch

    # Training runs can use local checkpoint labels as config.name.
    model = load_hf_pretrained()
    _validate_hf_config(m.config, model.config)

    def tensor(array):
        # NumPy's bfloat16 extension is not accepted by torch.from_numpy.
        return torch.from_numpy(np.array(array, dtype=np.float32))

    embedding = tensor(m.wte.embedding.value)
    state = {
        "model.embed_tokens.weight": embedding,
        "lm_head.weight": embedding,
        "model.norm.weight": tensor(m.rms_n_f.scale.value),
    }
    for i, block in enumerate(m.h):
        prefix = f"model.layers.{i}."
        state[prefix + "input_layernorm.weight"] = tensor(
            block.rms_n_1.scale.value
        )
        state[prefix + "post_attention_layernorm.weight"] = tensor(
            block.rms_n_2.scale.value
        )
        state[prefix + "mlp.gate_proj.weight"] = tensor(
            block.mlp.gate.kernel.value.T
        )
        state[prefix + "mlp.up_proj.weight"] = tensor(
            block.mlp.c_fc.kernel.value.T
        )
        state[prefix + "mlp.down_proj.weight"] = tensor(
            block.mlp.c_proj.kernel.value.T
        )
        attn = prefix + "self_attn."
        state[attn + "q_proj.weight"] = tensor(block.attn.wq.kernel.value.T)
        state[attn + "o_proj.weight"] = tensor(block.attn.wproj.kernel.value.T)
        key, value = jnp.split(block.attn.wkv.kernel.value, 2, axis=1)
        state[attn + "k_proj.weight"] = tensor(key.T)
        state[attn + "v_proj.weight"] = tensor(value.T)

    model.load_state_dict(state, strict=True)
    model.tie_weights()
    return model
