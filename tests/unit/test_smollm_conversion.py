"""Offline SmolLM conversion against a tiny Hugging Face Llama model."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from jaxpt.models import smol_lm as sm


def test_default_config_matches_smollm_135m():
    from transformers import LlamaConfig

    # HuggingFaceTB/SmolLM-135M config.json, without downloading model weights.
    pretrained = LlamaConfig(
        vocab_size=49152,
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
    )
    sm._validate_hf_config(sm.SmolLM_Config(), pretrained)


@pytest.fixture
def config():
    return sm.SmolLM_Config(
        name="local-fixture",
        vocab_size=32,
        block_size=16,
        n_embed=16,
        n_head=4,
        n_kv_head=2,
        n_mlp_hidden=24,
        n_layer=2,
    )


@pytest.fixture
def hf(config, monkeypatch):
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.n_embed,
        intermediate_size=config.n_mlp_hidden,
        num_hidden_layers=config.n_layer,
        num_attention_heads=config.n_head,
        num_key_value_heads=config.n_kv_head,
        max_position_embeddings=config.block_size,
        rms_norm_eps=config.ln_epsilon,
        tie_word_embeddings=True,
        rope_theta=1 / config.rope_theta,
        attn_implementation="eager",
        use_cache=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        source = LlamaForCausalLM(cfg).eval()
        target = LlamaForCausalLM(cfg).eval()
    models = iter([source, target])
    monkeypatch.setattr(
        sm, "load_hf_pretrained", lambda model_name=None: next(models)
    )
    return source


def test_sharded_import_requires_mesh(config, monkeypatch):
    monkeypatch.setattr(
        sm,
        "load_hf_pretrained",
        lambda **kwargs: pytest.fail("Unexpected download"),
    )
    with pytest.raises(ValueError, match="mesh"):
        sm.from_hf_pretrained(config, nnx.Rngs(0), sharded=True)


def test_import_preserves_sharding(config, hf):
    mesh = Mesh(jax.devices()[:2], ("model",))
    config = replace(
        config,
        mesh=mesh,
        wte_embedding_sharding=("model", None),
        attn_wq_kernel_sharding=(None, "model"),
    )
    model = sm.from_hf_pretrained(config, nnx.Rngs(0), sharded=True)
    for array, spec in [
        (model.wte.embedding.value, ("model", None)),
        (model.h[0].attn.wq.kernel.value, (None, "model")),
    ]:
        assert isinstance(array.sharding, NamedSharding)
        assert array.sharding.mesh == mesh
        expected = NamedSharding(mesh, PartitionSpec(*spec))
        assert array.sharding.is_equivalent_to(expected, array.ndim)
    np.testing.assert_array_equal(
        model.wte.embedding.value, hf.model.embed_tokens.weight.detach().numpy()
    )


def test_export_transposes_square_projections_and_ties_embeddings(config, hf):
    model = sm.SmolLM(config, nnx.Rngs(1))
    exported = sm.convert_to_hf(model)
    for block, layer in zip(model.h, exported.model.layers, strict=True):
        for kernel, projection in [
            (block.attn.wq.kernel, layer.self_attn.q_proj),
            (block.attn.wproj.kernel, layer.self_attn.o_proj),
        ]:
            assert not np.array_equal(kernel.value, kernel.value.T)
            np.testing.assert_array_equal(
                projection.weight.detach().numpy(), kernel.value.T
            )
    assert exported.lm_head.weight is exported.model.embed_tokens.weight
    np.testing.assert_array_equal(
        exported.lm_head.weight.detach().numpy(), model.wte.embedding.value
    )


def test_hf_round_trip_preserves_weights_logits_and_predictions(config, hf):
    import torch

    ids = torch.tensor([[1, 9, 4, 7, 3], [6, 2, 5, 8, 1]])
    model = sm.from_hf_pretrained(config, nnx.Rngs(0))
    model.eval()
    exported = sm.convert_to_hf(model)
    with torch.no_grad():
        reference = hf(ids).logits.numpy()
        actual = exported(ids).logits.numpy()
    for name, weight in hf.state_dict().items():
        torch.testing.assert_close(
            exported.state_dict()[name], weight, rtol=0, atol=0
        )
    assert exported.lm_head.weight is exported.model.embed_tokens.weight
    for logits in (np.asarray(model(jnp.asarray(ids.numpy()))), actual):
        np.testing.assert_allclose(logits, reference, rtol=1e-4, atol=1e-6)
        np.testing.assert_array_equal(logits.argmax(-1), reference.argmax(-1))


@pytest.mark.parametrize("direction", ["import", "export"])
def test_incompatible_heads_rejected(config, hf, direction):
    wrong = replace(config, n_head=2, n_kv_head=1)
    with pytest.raises(ValueError, match="num_attention_heads"):
        if direction == "import":
            sm.from_hf_pretrained(wrong, nnx.Rngs(0))
        else:
            sm.convert_to_hf(sm.SmolLM(wrong, nnx.Rngs(0)))


def test_untied_source_rejected(config, hf):
    hf.config.tie_word_embeddings = False
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        sm.from_hf_pretrained(config, nnx.Rngs(0))
