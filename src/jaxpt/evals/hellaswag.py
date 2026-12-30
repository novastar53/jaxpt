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


class HellaSwag:
    def __init__(self, model, batch_size=8):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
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

        # Process all examples in the batch
        batch_tokens, batch_masks, batch_labels = [], [], []
        for example in examples:
            tokens, mask, label = self.__process_example(example)
            batch_tokens.append(tokens)
            batch_masks.append(mask)
            batch_labels.append(label)

        # Pad tokens and masks to the same shape for batching
        # Each tokens/mask is (num_endings, seq_len), batch_tokens is list of (num_endings, seq_len)
        # Find max num_endings and max seq_len in the batch
        max_num_endings = max(t.shape[0] for t in batch_tokens)
        max_seq_len = max(t.shape[1] for t in batch_tokens)
        batch_size = len(batch_tokens)

        tokens_batch = jnp.zeros(
            (batch_size, max_num_endings, max_seq_len), dtype=jnp.int32
        )
        masks_batch = jnp.zeros((batch_size, max_num_endings, max_seq_len))
        for i, (t, m) in enumerate(zip(batch_tokens, batch_masks, strict=True)):
            n_end, seq_len = t.shape
            tokens_batch = tokens_batch.at[i, :n_end, :seq_len].set(t)
            masks_batch = masks_batch.at[i, :n_end, :seq_len].set(m)

        # batch_labels is a list of ints
        preds = _predict(self.model, tokens_batch, masks_batch)

        return examples, preds, batch_labels

    def __process_example(self, example):
        prompt = example["ctx"]
        endings = example["endings"]
        label = example["label"]
        prompt_tokens = self.tokenizer.encode(prompt)
        ending_tokens = [
            self.tokenizer.encode(" " + ending) for ending in endings
        ]

        len_prompt = len(prompt_tokens)
        max_ending_len = max(len(ending) for ending in ending_tokens)
        mask = jnp.zeros((len(endings), len_prompt + max_ending_len))
        tokens = jnp.zeros(
            (len(endings), len_prompt + max_ending_len), dtype=jnp.int32
        )
        for i in range(len(endings)):
            len_tokens = len(prompt_tokens) + len(ending_tokens[i])
            tokens = tokens.at[i, :len_tokens].set(
                prompt_tokens + ending_tokens[i]
            )
            mask = mask.at[i, :len_tokens].set(jnp.ones(len_tokens))
            mask = mask.at[i, : len(prompt_tokens)].set(
                jnp.zeros(len(prompt_tokens))
            )

        return tokens, mask, label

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
