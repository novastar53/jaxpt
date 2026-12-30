#!/usr/bin/env python3
"""
FineWeb-Edu Tokenization Script

Converts FineWeb-Edu dataset to tokenized shards for language model training.
Uses streaming mode by default for memory efficiency. Supports resumable processing
and flexible tokenizers.

Usage:
    python tokenize_fineweb.py --help
    python tokenize_fineweb.py --subset sample-10BT --output-dir ./shards
    python tokenize_fineweb.py --parallel  # Use parallel mode for faster processing
"""

import argparse
import filecmp
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from transformers import AutoTokenizer

# Approximate token counts for known subsets (for ETA estimation in streaming mode)
SUBSET_TOKEN_ESTIMATES = {
    "sample-10BT": 10_000_000_000,
    "sample-100BT": 100_000_000_000,
}


def format_eta(seconds: float) -> str:
    """Format seconds into human-readable time string."""
    if seconds < 0 or not np.isfinite(seconds):
        return "unknown"
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


@lru_cache(maxsize=1)
def get_tokenizer(tokenizer_name: str) -> tuple:
    """
    Load tokenizer by name.

    Args:
        tokenizer_name: Either 'gpt2' for tiktoken or a HuggingFace model name

    Returns:
        Tuple of (encode_fn, eot_token, vocab_size)
    """
    if tokenizer_name == "gpt2":
        enc = tiktoken.get_encoding("gpt2")
        eot = enc._special_tokens["<|endoftext|>"]
        return enc.encode_ordinary, eot, 50257
    else:
        enc = AutoTokenizer.from_pretrained(tokenizer_name)
        eot = enc.eos_token_id
        return lambda text: enc.encode(text, add_special_tokens=False), eot, len(enc)


def tokenize_doc(text: str, encode_fn, eot: int) -> list[int]:
    """Tokenize a single document with EOT prefix."""
    return [eot] + encode_fn(text)


def _shard_path(output_dir, shard_idx, val_every):
    split = "valid" if shard_idx % val_every == 0 else "train"
    return output_dir / f"fineweb_edu_{split}_{shard_idx:05d}.npz"


@contextmanager
def _atomic_write(path, *, replace=False):
    """Flush a sibling temporary file before making it visible at its final name."""
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(staged, path)
        else:
            try:
                os.link(staged, path)
            except FileExistsError as exc:
                # A crash can leave this shard one step ahead of checkpoint.json.
                if path.is_symlink() or not filecmp.cmp(
                    staged, path, shallow=False
                ):
                    raise FileExistsError(
                        f"Existing shard differs from regenerated output: {path}"
                    ) from exc
    finally:
        staged.unlink(missing_ok=True)


def write_shard(
    shard: np.ndarray, shard_idx: int, output_dir: Path, val_every: int
):
    path = _shard_path(output_dir, shard_idx, val_every)
    with _atomic_write(path) as stream:
        np.savez(stream, tokens=shard)
    return path


def load_checkpoint(checkpoint_path: Path) -> dict | None:
    if checkpoint_path.exists():
        with checkpoint_path.open() as stream:
            return json.load(stream)
    return None


def save_checkpoint(checkpoint_path: Path, data: dict):
    with _atomic_write(checkpoint_path, replace=True) as stream:
        stream.write(json.dumps(data).encode())


def _resume_state(args, path):
    if args.shard_size <= 0 or args.val_every <= 0:
        raise ValueError("shard_size and val_every must be positive")
    settings = {
        "dataset": args.dataset,
        "subset": args.subset,
        "tokenizer": args.tokenizer,
        "shard_size": args.shard_size,
        "val_every": args.val_every,
    }
    state = None if args.restart else load_checkpoint(path)
    if state is None:
        return dict(
            settings,
            version=2,
            doc_offset=0,
            token_offset=0,
            shard_idx=0,
            tokens_written=0,
        )
    if state.get("version") != 2:
        raise ValueError(
            "Legacy or unsupported checkpoint lacks a reliable token cursor. "
            "Restart preprocessing in a fresh directory."
        )
    for key, value in settings.items():
        if state.get(key) != value:
            raise ValueError(
                f"Checkpoint {key} does not match current settings"
            )
    for key in ("doc_offset", "token_offset", "shard_idx", "tokens_written"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError(f"Invalid checkpoint {key}")
    if state["tokens_written"] != state["shard_idx"] * args.shard_size:
        raise ValueError(
            "Checkpoint token count does not match completed shards"
        )
    for index in range(state["shard_idx"]):
        shard = _shard_path(path.parent, index, args.val_every)
        if not shard.is_file() or shard.is_symlink():
            raise FileNotFoundError(f"Missing completed shard: {shard}")
    return state


def _write_documents(args, documents, state, checkpoint_path, total_docs=None):
    """Consume ordered, EOT-prefixed documents from the checkpoint document onward."""
    output_dir = checkpoint_path.parent
    start_doc = state["doc_offset"]
    offset = state["token_offset"]
    shard_idx = state["shard_idx"]
    shard = np.empty(args.shard_size, dtype=np.uint16)
    filled = 0
    docs_processed = start_doc
    start_time = time.time()
    initial_tokens = state["tokens_written"]
    estimated = SUBSET_TOKEN_ESTIMATES.get(args.subset)

    for index, tokens in enumerate(documents, start_doc):
        if offset >= len(tokens):
            raise ValueError(
                f"Invalid checkpoint token_offset for document {index}"
            )
        # Check the whole document before publishing even its first shard.
        tokens = np.asarray(tokens)
        if not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError(
                f"Document {index}: expected integer token IDs for uint16, got {tokens.dtype}"
            )
        low, high = tokens.min(), tokens.max()
        if low < 0 or high > 65535:
            raise ValueError(
                f"Document {index}: token IDs {low}..{high} outside uint16 range 0..65535"
            )
        while offset < len(tokens):
            count = min(args.shard_size - filled, len(tokens) - offset)
            shard[filled : filled + count] = tokens[offset : offset + count]
            filled += count
            offset += count
            if filled == args.shard_size:
                write_shard(shard, shard_idx, output_dir, args.val_every)
                shard_idx += 1
                filled = 0
                # Save the next unwritten token, including EOT in the offset.
                complete = offset == len(tokens)
                state.update(
                    doc_offset=index + 1 if complete else index,
                    token_offset=0 if complete else offset,
                    shard_idx=shard_idx,
                    tokens_written=shard_idx * args.shard_size,
                )
                save_checkpoint(checkpoint_path, state)

        offset = 0
        docs_processed = index + 1
        if docs_processed % 10000 == 0:
            elapsed = max(time.time() - start_time, 1e-9)
            rate = (docs_processed - start_doc) / elapsed
            generated = shard_idx * args.shard_size + filled
            progress = ""
            if total_docs:
                progress = f" | ETA: {format_eta((total_docs - docs_processed) / rate)}"
            elif estimated:
                token_rate = (generated - initial_tokens) / elapsed
                progress = f" | ETA: {format_eta((estimated - generated) / token_rate)}"
            print(
                f"Docs: {docs_processed:,} | Tokens: {generated:,} | "
                f"Shards: {shard_idx} | Speed: {rate:.0f} docs/s{progress}",
                end="\r",
            )

    if offset:
        raise ValueError("Checkpoint document missing from dataset")
    total_tokens = shard_idx * args.shard_size + filled
    if filled:
        write_shard(shard[:filled], shard_idx, output_dir, args.val_every)
        shard_idx += 1
    checkpoint_path.unlink(missing_ok=True)
    print(f"\nCompleted in {time.time() - start_time:.2f} seconds")
    print(f"Total documents: {docs_processed:,}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Total shards: {shard_idx:,}")


def _prepare(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.json"
    state = _resume_state(args, checkpoint_path)
    print(
        f"Starting at document {state['doc_offset']:,}, token {state['token_offset']:,}, "
        f"shard {state['shard_idx']:,}"
    )
    return state, checkpoint_path


def process_streaming(args):
    state, path = _prepare(args)
    encode_fn, eot, _ = get_tokenizer(args.tokenizer)
    dataset = load_dataset(
        args.dataset, args.subset, split="train", streaming=True
    )
    if state["doc_offset"]:
        dataset = dataset.skip(state["doc_offset"])
    documents = (tokenize_doc(doc["text"], encode_fn, eot) for doc in dataset)
    _write_documents(args, documents, state, path)


def _tokenize_text(text, tokenizer_name):
    encode_fn, eot, _ = get_tokenizer(tokenizer_name)
    return tokenize_doc(text, encode_fn, eot)


def process_parallel(args):
    state, path = _prepare(args)
    dataset = load_dataset(
        args.dataset, args.subset, split="train", cache_dir=args.cache_dir
    )
    start = state["doc_offset"]
    workers = args.num_workers or os.cpu_count() or 1
    print(f"Total documents: {len(dataset):,} | Workers: {workers}")
    tokenize = partial(_tokenize_text, tokenizer_name=args.tokenizer)

    def ordered_documents(executor):
        # Bound the text queued in the parent while preserving document order.
        window = 64 * workers
        for first in range(start, len(dataset), window):
            end = min(first + window, len(dataset))
            texts = (dataset[i]["text"] for i in range(first, end))
            yield from executor.map(tokenize, texts, chunksize=8)

    with ProcessPoolExecutor(max_workers=workers) as executor:
        _write_documents(
            args, ordered_documents(executor), state, path, len(dataset)
        )


def main():
    parser = argparse.ArgumentParser(
        description="Tokenize FineWeb-Edu dataset for language model training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset options
    parser.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="sample-100BT",
        choices=["sample-10BT", "sample-100BT", "default"],
        help="Dataset subset to use",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="./cache",
        help="Directory to cache downloaded dataset (parallel mode only)",
    )

    # Tokenizer options
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="gpt2",
        help="Tokenizer to use: 'gpt2' for tiktoken or HuggingFace model name",
    )

    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./processed",
        help="Directory to write tokenized shards",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=100_000_000,
        help="Number of tokens per shard",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=100,
        help="Every Nth shard goes to validation split",
    )

    # Processing options
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Use parallel mode (faster but loads full dataset into memory)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: CPU count, parallel mode only)",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore checkpoint and restart from beginning",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("FineWeb-Edu Tokenization")
    print("=" * 60)
    print(f"Dataset: {args.dataset} ({args.subset})")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Output: {args.output_dir}")
    print(f"Shard size: {args.shard_size:,} tokens")
    print(f"Mode: {'parallel' if args.parallel else 'streaming'}")
    print("=" * 60)

    if args.parallel:
        process_parallel(args)
    else:
        process_streaming(args)


if __name__ == "__main__":
    main()
