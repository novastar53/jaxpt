"""Batched HellaSwag scoring with synthetic token IDs and no downloads."""

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from jaxpt.evals import hellaswag as hs
from jaxpt.models import GPT, GPTConfig


class Bigram(nnx.Module):
    def __call__(self, ids):
        assert ids.ndim == 2
        # Tokens 1 and 3 favor 3, while 2 favors 6.
        preferred = jnp.where(ids == 2, 6, 3)
        return 2 * jax.nn.one_hot(preferred, 8) + 1.8 * jax.nn.one_hot(4, 8)


@pytest.fixture
def questions(tmp_path, monkeypatch):
    rows = [
        {"ctx": "7 1", "endings": ["4", "3 3 3", "5", "6"], "label": 1},
        {"ctx": "2", "endings": ["3", "4", "5 5", "6"], "label": 3},
        {"ctx": "1", "endings": ["3", "4", "5", "6"], "label": 2},
    ]
    (tmp_path / "hellaswag_val.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    monkeypatch.setattr(hs, "DATA_CACHE_DIR", tmp_path)
    tokenizer = SimpleNamespace(
        encode=lambda text: list(map(int, text.split()))
    )
    monkeypatch.setattr(hs.tiktoken, "get_encoding", lambda name: tokenizer)
    return rows


def test_predictions_are_per_question_and_length_normalized(questions):
    # The three-token ending wins by mean loss but loses by summed loss.
    batches = [batch for batch in hs.HellaSwag(Bigram(), batch_size=2)]
    assert [examples for examples, _, _ in batches] == [
        questions[:2],
        questions[2:],
    ]
    np.testing.assert_array_equal(batches[0][1], [1, 3])
    np.testing.assert_array_equal(batches[1][1], [0])
    assert batches[0][2] == [1, 3]


def test_accuracy_counts_examples_including_short_batch(questions):
    evaluator = hs.HellaSwag(Bigram(), batch_size=2)
    assert len(evaluator) == 2
    assert hs.evaluate(evaluator) == (2, 3)


def test_ending_losses_ignore_prompt_and_padding():
    tokens = jnp.array(
        [[[7, 1, 3, 0, 0], [7, 1, 3, 3, 3], [7, 1, 4, 0, 0], [0, 0, 0, 0, 0]]]
    )
    mask = jnp.array(
        [[[0, 0, 1, 0, 0], [0, 0, 1, 1, 1], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]]
    )
    scores = hs._ending_losses(Bigram(), tokens, mask)
    log_z = np.log(np.exp(2) + np.exp(1.8) + 6)
    np.testing.assert_allclose(
        scores, [[log_z - 2, log_z - 2, log_z - 1.8, np.inf]], rtol=1e-6
    )


def test_batched_gpt_matches_independent_unpadded_scores(questions):
    model = GPT(
        GPTConfig(
            vocab_size=8,
            block_size=8,
            n_embed=8,
            n_head=2,
            n_layer=1,
            n_mlp_hidden=16,
            sdpa_implementation="xla",
        ),
        rngs=nnx.Rngs(0),
    )
    model.eval()
    expected = []
    for question in questions:
        prompt = list(map(int, question["ctx"].split()))
        scores = []
        for ending in question["endings"]:
            ids = prompt + list(map(int, ending.split()))
            logits = model(jnp.array([ids]))[0]
            log_probs = jax.nn.log_softmax(logits)
            scores.append(
                np.mean(
                    [
                        -float(log_probs[i - 1, ids[i]])
                        for i in range(len(prompt), len(ids))
                    ]
                )
            )
        expected.append(scores)
    for size in (1, 2):
        predictions = []
        for _, preds, _ in hs.HellaSwag(model, batch_size=size):
            predictions.extend(np.asarray(preds))
        np.testing.assert_array_equal(predictions, np.argmin(expected, axis=1))
    tokens = jnp.array(
        [
            [
                [7, 1, 4, 0, 0],
                [7, 1, 3, 3, 3],
                [7, 1, 5, 0, 0],
                [7, 1, 6, 0, 0],
            ],
            [
                [2, 3, 0, 0, 0],
                [2, 4, 0, 0, 0],
                [2, 5, 5, 0, 0],
                [2, 6, 0, 0, 0],
            ],
        ]
    )
    mask = (tokens != 0).at[0, :, :2].set(False).at[1, :, :1].set(False)
    np.testing.assert_allclose(
        hs._ending_losses(model, tokens, mask), expected[:2], rtol=1e-5
    )


@pytest.mark.parametrize(
    "length, expected",
    [
        (1, 64),
        (64, 64),
        (65, 80),
        (128, 128),
        (129, 136),
        (137, 144),
        (145, 176),
        (177, 192),
    ],
)
def test_default_bucket_boundaries(length, expected):
    assert hs._bucket_length(length, hs.DEFAULT_BUCKETS, 192) == expected


def test_buckets_respect_model_context():
    assert hs._bucket_length(7, (4, 16), 8) == 8
    assert hs._bucket_length(17, (4, 16), 20) == 20
    with pytest.raises(ValueError, match="context"):
        hs._bucket_length(21, (4, 16), 20)


def test_numpy_batches_pad_short_batch_without_counting_dummy_rows(
    questions, monkeypatch
):
    batches = []

    def capture(model, tokens, mask):
        assert isinstance(tokens, np.ndarray) and isinstance(mask, np.ndarray)
        assert tokens.dtype == np.int32 and mask.dtype == np.bool_
        batches.append((tokens, mask))
        return jnp.array([0, 1])

    monkeypatch.setattr(hs, "_predict", capture)
    result = list(hs.HellaSwag(Bigram(), batch_size=2, buckets=(4, 8)))
    assert [x.shape for x, _ in batches] == [(2, 4, 8), (2, 4, 4)]
    assert not batches[1][1][1].any()
    assert not batches[1][0][1].any()
    np.testing.assert_array_equal(batches[0][1][0, 1], [0, 0, 1, 1, 1, 0, 0, 0])
    assert [q for rows, _, _ in result for q in rows] == questions
    assert [p.tolist() for _, p, _ in result] == [[0, 1], [0]]
    assert [labels for _, _, labels in result] == [[1, 3], [2]]


def test_bucketing_preserves_scores_and_bounds_shapes(questions, monkeypatch):
    predict = hs._predict
    shapes = set()

    def check(model, tokens, mask):
        shapes.add(tokens.shape)
        valid_length = np.flatnonzero(mask.any(axis=(0, 1)))[-1] + 1
        scores = hs._ending_losses(
            model, jnp.asarray(tokens), jnp.asarray(mask)
        )
        unpadded = hs._ending_losses(
            model,
            jnp.asarray(tokens[:, :, :valid_length]),
            jnp.asarray(mask[:, :, :valid_length]),
        )
        np.testing.assert_allclose(scores, unpadded, rtol=1e-6)
        return predict(model, tokens, mask)

    monkeypatch.setattr(hs, "_predict", check)
    preds = [
        int(p[0])
        for _, p, _ in hs.HellaSwag(Bigram(), batch_size=1, buckets=(4, 8))
    ]
    assert preds == [1, 3, 0]
    assert shapes == {(1, 4, 4), (1, 4, 8)}
