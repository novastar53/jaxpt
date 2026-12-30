import time
import os
import requests
from pathlib import Path

import json
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import tiktoken
import optax

from jaxpt.models import GPT, GPTConfig

dataset_url = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"
DATA_CACHE_DIR = Path() / "hellaswag"


def _download_hellaswag():
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    data_filename = os.path.join(DATA_CACHE_DIR, "hellaswag_val.jsonl")
    if not os.path.exists(data_filename):
        print(f"Downloading {dataset_url} to {data_filename}...")
        resp = requests.get(dataset_url, stream=True)
        with open(data_filename, "wb") as file:
            for data in resp.iter_content(chunk_size=1024):
                file.write(data)


def _ending_losses(model: GPT, tokens, mask):
    """Return mean next-token loss per ending, excluding prompt and padding."""
    batch, choices, length = tokens.shape
    rows = tokens.reshape(batch * choices, length)
    logits = model(rows)
    losses = optax.softmax_cross_entropy_with_integer_labels(
        logits[:, :-1, :], rows[:, 1:]
    ).reshape(batch, choices, length - 1)
    valid = mask[..., 1:].astype(jnp.bool_)
    counts = valid.sum(axis=-1)
    sums = jnp.where(valid, losses, 0).sum(axis=-1, dtype=jnp.float32)
    # A padded candidate has no targets and must never beat a real ending.
    return jnp.where(counts > 0, sums / jnp.maximum(counts, 1), jnp.inf)


@nnx.jit
def _predict(model: GPT, tokens, mask):
    return _ending_losses(model, tokens, mask).argmin(axis=-1)


# Lengths chosen from GPT-2 tokenized validation batches of eight questions.
DEFAULT_BUCKETS = (64, 80, 96, 128, 136, 144, 176)


def _bucket_length(length, buckets, context_limit):
    if context_limit is not None and length > context_limit:
        raise ValueError(
            f"Sequence length {length} exceeds model context {context_limit}"
        )
    # Extend beyond the observed validation lengths without truncating an ending.
    padded = next(
        (size for size in buckets if size >= length), ((length + 15) // 16) * 16
    )
    return min(padded, context_limit) if context_limit is not None else padded


class HellaSwag:
    def __init__(self, model, batch_size=8, *, buckets=DEFAULT_BUCKETS):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.buckets = tuple(buckets)
        if (
            not self.buckets
            or any(not isinstance(n, int) or n <= 0 for n in self.buckets)
            or self.buckets != tuple(sorted(set(self.buckets)))
        ):
            raise ValueError(
                "buckets must be strictly increasing positive integers"
            )
        self.context_limit = getattr(
            getattr(model, "config", None), "block_size", None
        )
        _download_hellaswag()
        self.file = open(
            os.path.join(DATA_CACHE_DIR, "hellaswag_val.jsonl"), "r"
        )
        self.tokenizer = tiktoken.get_encoding("gpt2")
        self.batch_size = batch_size
        self.num_examples = sum(1 for _ in self.file)
        self.file.seek(0)
        self.model = model

    def __iter__(self):
        return self

    def __next__(self):
        if self.file.closed:
            raise StopIteration
        examples = []
        for _ in range(self.batch_size):
            line = self.file.readline()
            if not line:
                break
            examples.append(json.loads(line))
        if not examples:
            self.file.close()
            raise StopIteration

        encoded = []
        longest = 0
        for example in examples:
            prompt = self.tokenizer.encode(example["ctx"])
            endings = [
                self.tokenizer.encode(" " + text) for text in example["endings"]
            ]
            longest = max(longest, len(prompt) + max(map(len, endings)))
            encoded.append((prompt, endings))

        length = _bucket_length(longest, self.buckets, self.context_limit)
        choices = max(len(endings) for _, endings in encoded)
        shape = (self.batch_size, choices, length)
        tokens = np.zeros(shape, dtype=np.int32)
        mask = np.zeros(shape, dtype=np.bool_)
        for i, (prompt, endings) in enumerate(encoded):
            start = len(prompt)
            tokens[i, : len(endings), :start] = prompt
            for j, ending in enumerate(endings):
                stop = start + len(ending)
                tokens[i, j, start:stop] = ending
                mask[i, j, start:stop] = True

        # JAX transfers the completed host arrays at the JIT boundary.
        predictions = _predict(self.model, tokens, mask)
        return (
            examples,
            predictions[: len(examples)],
            [e["label"] for e in examples],
        )

    def __len__(self):
        return (self.num_examples + self.batch_size - 1) // self.batch_size


def evaluate(batches):
    """Return (correct, total) across all questions, including partial batches."""
    correct = total = 0
    start = time.perf_counter()
    for _, predictions, labels in batches:
        total += len(labels)
        correct += int(np.count_nonzero(np.asarray(predictions) == labels))
        rate = total / (time.perf_counter() - start)
        print(
            f"correct {correct} | total {total} | acc {100 * correct / total:0.2f}% | rate {rate:0.1f}/sec"
        )
    return correct, total


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--run", default="run_20250312_kpsqxx")
    parser.add_argument("--chkpt", default="checkpoint-18882.pt")
    parser.add_argument("--datadir", default="")
    args = parser.parse_args()

    jax.config.update("jax_default_matmul_precision", "BF16_BF16_F32")
    key = jax.random.PRNGKey(42)
    rngs = nnx.Rngs(key)
    checkpoint = Path().absolute() / "checkpoints" / args.run / args.chkpt
    config = GPTConfig(
        dtype=jnp.bfloat16, vocab_size=50304, sdpa_implementation="xla"
    )
    model = GPT.from_checkpoint(checkpoint, rngs=rngs, config=config)
    model.eval()
    correct, total = evaluate(HellaSwag(model))
    if not total:
        raise ValueError("HellaSwag validation set is empty")
    print(f"Accuracy: {100 * correct / total}%")
