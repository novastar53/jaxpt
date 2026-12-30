"""FineWeb shard commits and exact restart, without network or corpus access."""

import itertools
import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest


class Documents(list):
    def skip(self, count):
        return self[count:]


@pytest.fixture(params=["streaming", "parallel"])
def job(request, tmp_path):
    script = (
        Path(__file__).resolve().parents[2]
        / "datasets/fineweb-edu/tokenize_fineweb.py"
    )
    with patch.dict(sys.modules, {"datasets": Mock(), "transformers": Mock()}):
        process = runpy.run_path(str(script))["process_" + request.param]
    env = process.__globals__
    docs = Documents()
    # Exercise both input paths independently of worker serialization.
    env.update(
        load_dataset=lambda *a, **kw: docs,
        get_tokenizer=lambda name: (list, 99, 100),
        ProcessPoolExecutor=ThreadPoolExecutor,
        time=SimpleNamespace(time=itertools.count(0, 301).__next__),
    )
    args = SimpleNamespace(
        dataset="fixture",
        subset="test",
        tokenizer="test",
        output_dir=tmp_path,
        shard_size=8,
        val_every=2,
        restart=False,
        cache_dir=None,
        num_workers=2,
    )
    return SimpleNamespace(
        args=args,
        docs=docs,
        env=env,
        run=lambda: process(args),
        checkpoint=tmp_path / "checkpoint.json",
    )


def interrupt_after(job, operation):
    original = job.env[operation]

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt

    with (
        patch.dict(job.env, {operation: interrupt}),
        pytest.raises(KeyboardInterrupt),
    ):
        job.run()


def shards(directory):
    return {path.name: path.read_bytes() for path in directory.glob("*.npz")}


@pytest.mark.parametrize(
    "lengths, interruptions",
    [
        ([5, 6, 4], 1),  # shard splits a document
        ([8, 6, 4], 1),  # exact document boundary
        ([20, 4], 2),  # repeated interruptions in one long document
        ([7, 1, 1, 15, 3], 3),  # empty documents and a partial final shard
    ],
)
def test_resumed_shards_match_uninterrupted_bytes(
    job, tmp_path, lengths, interruptions
):
    expected = []
    for length in lengths:
        text = list(range(len(expected) + 1, len(expected) + length))
        job.docs.append({"text": text})
        expected.extend([99, *text])

    job.args.output_dir = tmp_path / "reference"
    job.run()
    reference = shards(job.args.output_dir)
    job.args.output_dir = tmp_path
    for _ in range(interruptions):
        interrupt_after(job, "save_checkpoint")
    job.run()
    assert shards(tmp_path) == reference
    assert not job.checkpoint.exists()
    for index, start in enumerate(range(0, len(expected), 8)):
        split = "valid" if index % 2 == 0 else "train"
        with np.load(tmp_path / f"fineweb_edu_{split}_{index:05d}.npz") as data:
            np.testing.assert_array_equal(
                data["tokens"], expected[start : start + 8]
            )


def test_checkpoint_counts_only_published_tokens(job):
    job.docs.extend([{"text": [1, 2, 3, 4]}, {"text": [5, 6, 7, 8]}])
    interrupt_after(job, "save_checkpoint")
    state = json.loads(job.checkpoint.read_text())
    assert state["version"] == 2
    assert (state["doc_offset"], state["token_offset"]) == (1, 3)
    assert (state["tokens_written"], state["shard_idx"]) == (8, 1)


@pytest.mark.parametrize(
    "field", ["dataset", "subset", "tokenizer", "val_every", "shard_size"]
)
def test_changed_settings_rejected_before_writing(job, tmp_path, field):
    job.docs.append({"text": list(range(13))})
    interrupt_after(job, "save_checkpoint")
    before = shards(tmp_path), job.checkpoint.read_bytes()
    setattr(
        job.args,
        field,
        12 if field in {"val_every", "shard_size"} else "changed",
    )
    with pytest.raises(ValueError, match=field):
        job.run()
    assert (shards(tmp_path), job.checkpoint.read_bytes()) == before


def test_legacy_checkpoint_is_preserved(job):
    previous = '{"doc_offset": 3, "shard_idx": 1, "tokens_generated": 10}'
    job.checkpoint.write_text(previous)
    with pytest.raises(ValueError, match="(?i)legacy"):
        job.run()
    assert job.checkpoint.read_text() == previous


def test_interrupted_json_write_preserves_previous_checkpoint(job):
    save = job.env["save_checkpoint"]
    save(job.checkpoint, {"previous": True})
    with pytest.raises(TypeError):
        save(job.checkpoint, {"invalid": object()})
    assert json.loads(job.checkpoint.read_text()) == {"previous": True}


@pytest.mark.parametrize("conflict", [False, True])
def test_interruption_between_shard_and_checkpoint(job, tmp_path, conflict):
    job.docs.append({"text": list(range(18))})
    interrupt_after(job, "save_checkpoint")
    interrupt_after(job, "write_shard")
    path = tmp_path / "fineweb_edu_train_00001.npz"
    if conflict:
        np.savez(path, tokens=np.zeros(8, dtype=np.uint16))
        before = path.read_bytes()
        with pytest.raises(FileExistsError):
            job.run()
        assert path.read_bytes() == before
        assert job.checkpoint.exists()
    else:
        inode = path.stat().st_ino
        job.run()
        assert path.stat().st_ino == inode
        assert len(shards(tmp_path)) == 3
        with np.load(tmp_path / "fineweb_edu_valid_00002.npz") as data:
            np.testing.assert_array_equal(data["tokens"], [15, 16, 17])


def test_interrupted_shard_write_leaves_no_partial_file(
    job, tmp_path, monkeypatch
):
    def fail(stream, **kwargs):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    job.docs.append({"text": list(range(10))})
    with pytest.raises(OSError, match="disk full"):
        job.run()
    assert not list(tmp_path.iterdir())


def test_exact_final_boundary_saves_next_document(job, tmp_path):
    job.docs.append({"text": list(range(7))})
    interrupt_after(job, "save_checkpoint")
    state = json.loads(job.checkpoint.read_text())
    assert (state["doc_offset"], state["token_offset"]) == (1, 0)
    before = shards(tmp_path)
    job.run()
    assert before == shards(tmp_path)
    assert not job.checkpoint.exists()


@pytest.mark.parametrize("bad_id", [-1, 65536, 128000, 1.5])
def test_invalid_document_rejected_before_publishing(job, tmp_path, bad_id):
    job.docs.append({"text": [1] * job.args.shard_size + [bad_id]})
    with pytest.raises(ValueError, match="uint16"):
        job.run()
    assert not shards(tmp_path)
    assert not job.checkpoint.exists()


def test_uint16_boundaries_preserved(job, tmp_path):
    job.docs.append({"text": [0, 65535]})
    job.run()
    with np.load(next(tmp_path.glob("*.npz"))) as archive:
        assert archive["tokens"].dtype == np.uint16
        np.testing.assert_array_equal(archive["tokens"], [99, 0, 65535])
