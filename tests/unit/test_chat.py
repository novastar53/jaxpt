"""Offline checks for the interactive SmolLM client."""

from types import SimpleNamespace
from unittest.mock import Mock

import jax.numpy as jnp
import pytest

from jaxpt import models


def test_model_exports():
    assert "MobileLLM_Config" not in models.__all__
    assert {"SmolLM", "SmolLM_Config"} <= set(models.__all__)


def test_import_and_help_do_not_start_chat(monkeypatch, capsys):
    restore = Mock(side_effect=AssertionError("unexpected checkpoint load"))
    monkeypatch.setattr(models.SmolLM, "from_checkpoint", restore)
    monkeypatch.setattr(
        "builtins.input", lambda _: pytest.fail("unexpected prompt")
    )
    from jaxpt import chat

    with pytest.raises(SystemExit) as exc:
        chat.main(["--help"])
    assert exc.value.code == 0
    assert "--checkpoint" in capsys.readouterr().out


def test_missing_checkpoint(tmp_path, capsys):
    from jaxpt import chat

    path = tmp_path / "missing.pt"
    with pytest.raises(SystemExit) as exc:
        chat.main(["--checkpoint", str(path)])
    assert exc.value.code == 2
    assert str(path) in capsys.readouterr().err


@pytest.mark.parametrize(
    "option,value",
    [
        ("--temperature", "nan"),
        ("--temperature", "0"),
        ("--top-k", "0"),
        ("--max-new-tokens", "-1"),
    ],
)
def test_invalid_sampling_options(tmp_path, capsys, option, value):
    from jaxpt import chat

    with pytest.raises(SystemExit) as exc:
        chat.main(["--checkpoint", str(tmp_path), option, value])
    assert exc.value.code == 2
    assert option in capsys.readouterr().err


def test_local_checkpoint_and_chat_history(tmp_path, monkeypatch):
    from jaxpt import chat

    model = Mock()
    model.config.block_size = 2048
    restore = Mock(return_value=model)
    tokenizer = Mock()
    monkeypatch.setattr(models.SmolLM, "from_checkpoint", restore)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", tokenizer)
    histories = [jnp.array([[1]]), jnp.array([[1, 2]]), jnp.array([[3]])]
    generate = Mock(side_effect=histories)
    monkeypatch.setattr(chat, "generate_chat", generate)
    prompts = Mock(
        side_effect=[" ", "first", "second", "/reset", "third", "/exit"]
    )
    monkeypatch.setattr("builtins.input", prompts)
    monkeypatch.chdir(tmp_path)
    chat.main(
        [
            "--checkpoint",
            ".",
            "--tokenizer",
            "local-tokenizer",
            "--temperature",
            "0.5",
            "--top-k",
            "3",
            "--max-new-tokens",
            "7",
        ]
    )

    path, _, config = restore.call_args.args
    assert path == tmp_path.resolve()
    assert isinstance(config, models.SmolLM_Config)
    assert config.vocab_size == 49152 and not config.use_cache
    tokenizer.assert_called_once_with("local-tokenizer")
    turns = generate.call_args_list
    assert [c.kwargs["question"] for c in turns] == ["first", "second", "third"]
    for turn, previous in zip(turns, [None, histories[0], None], strict=True):
        assert turn.args == (model,)
        assert turn.kwargs["enc"] is tokenizer.return_value
        assert turn.kwargs["format"] == "chatml"
        assert turn.kwargs["x_prev"] is previous
        assert turn.kwargs["temperature"] == 0.5
        assert turn.kwargs["top_k"] == 3
        assert turn.kwargs["max_new_tokens"] == 7


@pytest.mark.parametrize("end", [EOFError, KeyboardInterrupt])
def test_prompt_exit(monkeypatch, end):
    from jaxpt import chat

    monkeypatch.setattr("builtins.input", Mock(side_effect=end))
    chat.run_chat(None, None)


def test_context_overflow_preserves_previous_turn(monkeypatch, capsys):
    from jaxpt import chat

    class Characters:
        def encode(self, text):
            return list(map(ord, text))

        def decode(self, ids):
            return "".join(map(chr, ids))

    tokenizer = Characters()
    model = Mock(return_value=jnp.zeros((1, 1, 128)).at[0, 0, 65].set(1))
    model.config = SimpleNamespace(block_size=256)
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=["first", "x" * 300, "shorter", "/exit"]),
    )
    chat.run_chat(model, tokenizer, max_new_tokens=1, top_k=1)
    assert model.call_count == 2
    last_prompt = tokenizer.decode(model.call_args.args[0][0].tolist())
    assert "first" in last_prompt and "shorter" in last_prompt
    assert "x" * 300 not in last_prompt
    assert "Shorten it or use /reset" in capsys.readouterr().out


def test_unrelated_errors_propagate(monkeypatch):
    from jaxpt import chat

    monkeypatch.setattr("builtins.input", Mock(side_effect=["hello", "/exit"]))
    monkeypatch.setattr(
        chat, "generate_chat", Mock(side_effect=ValueError("bad logits"))
    )
    with pytest.raises(ValueError, match="bad logits"):
        chat.run_chat(None, None)
