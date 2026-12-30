from types import SimpleNamespace

import jax.numpy as jnp
import pytest
import tiktoken

from jaxpt.infer import generate_chat


class Characters:
    eos_token_id = 0

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        assert isinstance(ids, list) and all(type(i) is int for i in ids)
        return "".join(map(chr, ids))


class ScriptedModel:
    def __init__(self, ids, block_size=512):
        self.ids = iter(ids)
        self.config = SimpleNamespace(block_size=block_size)
        self.inputs = []

    def __call__(self, x):
        assert x.ndim == 2 and x.shape[0] == 1
        self.inputs.append(x[0].tolist())
        token = next(self.ids, "overrun")
        assert token != "overrun", "generation did not stop"
        if token is None:
            raise KeyboardInterrupt
        return jnp.full((1, 1, 256), -100.0).at[0, 0, token].set(100.0)


def test_default_tokenizer_and_eot(monkeypatch, capsys):
    enc = Characters()
    enc.eot_token = 1
    monkeypatch.setattr(tiktoken, "get_encoding", {"gpt2": enc}.__getitem__)
    model = ScriptedModel([65, 66, 1])
    history = generate_chat(model, question="Q", top_k=1)
    assert history.tolist() == [enc.encode("QAB")] == [model.inputs[-1]]
    assert capsys.readouterr().out.rstrip() == "Model: AB"


def test_only_full_stop_sequences_end_generation(capsys):
    enc = Characters()
    model = ScriptedModel(enc.encode("a<b<<end>"))
    history = generate_chat(
        model, enc=enc, question="Q", stop_tokens=("<exit>", "<end>"), top_k=1
    )
    assert history.tolist() == [enc.encode("Qa<b<")]
    assert capsys.readouterr().out.rstrip() == "Model: a<b<"


@pytest.mark.parametrize("ending", ["<|im_end|>", "\0"])
def test_chatml_history_closes_each_turn_once(ending, capsys):
    enc = Characters()
    history = None
    expected = "<|im_start|>system\nS<|im_end|>\n"
    for question, answer in [("One", "A"), ("Two", "B")]:
        model = ScriptedModel(enc.encode(answer + ending))
        history = generate_chat(
            model,
            x_prev=history,
            enc=enc,
            format="chatml",
            system_prompt="S",
            question=question,
            top_k=1,
        )
        expected += (
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        )
        assert model.inputs[0] == enc.encode(expected)
        expected += answer + "<|im_end|>\n"
        assert history.tolist() == [enc.encode(expected)]
        assert capsys.readouterr().out.rstrip() == "Model: " + answer


@pytest.mark.parametrize("limit,capacity", [(2, 50), (50, 3), (0, 50), (50, 1)])
def test_generation_limits_preserve_partial_stop(limit, capacity, capsys):
    enc = Characters()
    answer = "A<"[: min(limit, capacity - 1)]
    model = ScriptedModel(enc.encode(answer), block_size=capacity)
    history = generate_chat(
        model, enc=enc, question="Q", max_new_tokens=limit, top_k=1
    )
    assert history.tolist() == [enc.encode("Q" + answer)]
    assert capsys.readouterr().out.rstrip() == ("Model: " + answer).rstrip()


def test_oversized_prompt_rejected_before_sampling():
    with pytest.raises(ValueError, match="block_size"):
        generate_chat(ScriptedModel([], 1), enc=Characters(), question="QQ")


def test_interrupt_preserves_partial_answer(capsys):
    history = generate_chat(
        ScriptedModel([65, 60, None]), enc=Characters(), question="Q", top_k=1
    )
    assert history.tolist() == [[81, 65, 60]]
    assert capsys.readouterr().out.rstrip() == "Model: A<"


def test_stop_matches_even_inside_a_longer_prefix(capsys):
    enc = Characters()
    history = generate_chat(
        ScriptedModel(enc.encode("abc")),
        enc=enc,
        question="Q",
        stop_tokens=("abcd", "bc"),
        top_k=1,
    )
    assert history.tolist() == [enc.encode("Qa")]
    assert capsys.readouterr().out.rstrip() == "Model: a"


def test_stream_decodes_split_utf8_tokens(capsys):
    class ByteTokenizer(Characters):
        def encode(self, text):
            return list(text.encode())

        def decode(self, ids):
            return bytes(ids).decode(errors="replace")

    enc = ByteTokenizer()
    model = ScriptedModel(enc.encode("🙂") + [0])
    history = generate_chat(model, enc=enc, question="Q", top_k=1)
    assert history.tolist() == [enc.encode("Q🙂")]
    assert capsys.readouterr().out.rstrip() == "Model: 🙂"
