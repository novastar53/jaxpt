"""Run the actual FineWeb process pool with synthetic documents and GPT-2."""

import json
import multiprocessing as mp
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tiktoken


def test_parallel_fineweb_tokenization(tmp_path):
    # Keep the synthetic dataset and import stubs local to this process tree.
    subprocess.run(
        [sys.executable, __file__, str(tmp_path)], check=True, timeout=90
    )


def _record_worker(directory):
    assert mp.get_start_method() == "spawn"
    (directory / str(os.getpid())).touch()


def _snapshot(directory):
    return {p.name: p.read_bytes() for p in directory.glob("*.npz")}


def _check_parallel(fineweb, root):
    # Cross the first 128-document worker window and split a long document.
    texts = ["first", " hello" * 120, ""] + [
        f"document {i}" for i in range(150)
    ]
    docs = [{"text": text} for text in texts]
    fineweb.load_dataset = lambda *args, **kwargs: docs
    workers = root / "workers"
    workers.mkdir()
    fineweb.ProcessPoolExecutor = partial(
        ProcessPoolExecutor,
        mp_context=mp.get_context("spawn"),
        initializer=_record_worker,
        initargs=(workers,),
    )
    args = SimpleNamespace(
        dataset="synthetic",
        subset="fixture",
        tokenizer="gpt2",
        num_workers=2,
        shard_size=37,
        val_every=3,
        output_dir=root / "streaming",
        restart=False,
        cache_dir=None,
    )
    fineweb.process_streaming(args)
    reference = _snapshot(args.output_dir)

    # Verify token order independently so a shared writer bug cannot pass by parity.
    enc = tiktoken.get_encoding("gpt2")
    expected = []
    for text in texts:
        expected.append(enc.eot_token)
        expected.extend(enc.encode_ordinary(text))
    for i, offset in enumerate(range(0, len(expected), args.shard_size)):
        split = "valid" if i % args.val_every == 0 else "train"
        path = args.output_dir / f"fineweb_edu_{split}_{i:05d}.npz"
        with np.load(path) as shard:
            np.testing.assert_array_equal(
                shard["tokens"], expected[offset : offset + args.shard_size]
            )

    args.output_dir = root / "parallel"
    fineweb.process_parallel(args)
    assert len(list(workers.iterdir())) == 2
    assert _snapshot(args.output_dir) == reference

    args.output_dir = root / "resumed"
    save = fineweb.save_checkpoint

    def interrupt(path, state):
        save(path, state)
        if state["shard_idx"] == 2:
            raise KeyboardInterrupt

    with (
        patch.object(fineweb, "save_checkpoint", interrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        fineweb.process_parallel(args)
    checkpoint = args.output_dir / "checkpoint.json"
    state = json.loads(checkpoint.read_text())
    assert state["doc_offset"] == 1 and state["token_offset"] > 0

    fineweb.process_parallel(args)
    assert not checkpoint.exists()
    assert _snapshot(args.output_dir) == reference


if __name__ in ("__main__", "__mp_main__"):
    # Spawn imports this script again. Only the optional Hugging Face imports
    # are stubbed. The pool must pickle the production worker by module name.
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "datasets/fineweb-edu")
    )
    sys.modules["datasets"] = SimpleNamespace(load_dataset=None)
    sys.modules["transformers"] = SimpleNamespace(AutoTokenizer=None)
    import tokenize_fineweb

    if __name__ == "__main__":
        _check_parallel(tokenize_fineweb, Path(sys.argv[1]))
