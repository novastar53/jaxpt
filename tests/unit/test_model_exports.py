"""Public model package exports."""

from jaxpt import models


def test_wildcard_import_resolves_every_export():
    namespace = {}
    exec("from jaxpt.models import *", namespace)
    for name in models.__all__:
        assert namespace[name] is getattr(models, name)


def test_public_models_and_configs_are_exported():
    expected = {"Bigram", "Charformer", "from_huggingface_pretrained"}
    for name in (
        "GPT",
        "GLU_GPT",
        "GQA_GPT",
        "RoPE_GPT",
        "GLU_RoPE_GPT",
        "GQA_GLU_RoPE_GPT",
        "NoPE_GPT",
    ):
        expected.update((name, f"{name}Config"))
    for name in ("SmolLM", "Tiny_MoE", "Tiny_MoE_2", "Tiny_MoE_3"):
        expected.update((name, f"{name}_Config"))
    assert expected <= set(models.__all__)


def test_model_exports_are_unique():
    assert len(models.__all__) == len(set(models.__all__))
