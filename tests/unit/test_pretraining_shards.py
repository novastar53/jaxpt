"""FineWeb writer compatibility for local and GCS pretraining shards."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from jaxpt.dataloaders import (
    BIN_HEADER_SIZE,
    BIN_MAGIC_NUMBER,
    CloudDataLoader,
    DataLoader,
)


@pytest.fixture(params=["local", "cloud"])
def load(request, tmp_path, monkeypatch):
    def make_loader(label=None):
        options = dict(batch_size=1, block_size=4, device_rank=1, label=label)
        if request.param == "local":
            return DataLoader(tmp_path, **options)

        client = Mock()
        monkeypatch.setattr("google.cloud.storage.Client", client)
        bucket = client.return_value.bucket.return_value
        files = {f"data/{p.name}": p for p in tmp_path.iterdir() if p.is_file()}
        bucket.list_blobs.return_value = [
            SimpleNamespace(name=name) for name in sorted(files, reverse=True)
        ]
        bucket.blob.side_effect = lambda name: SimpleNamespace(
            download_as_bytes=files[name].read_bytes
        )
        return CloudDataLoader("bucket", "data/", **options)

    return make_loader


def assert_batch(loader, expected):
    x, y = loader()
    np.testing.assert_array_equal(x, expected[:-1].reshape(1, 1, 4))
    np.testing.assert_array_equal(y, expected[1:].reshape(1, 1, 4))
    assert x.dtype == y.dtype == np.uint16


def test_fineweb_writer_round_trip(tmp_path, load):
    script = Path(__file__).resolve().parents[2] / "datasets/fineweb-edu/tokenize_fineweb.py"
    # The writer needs neither the dataset client nor a tokenizer.
    with patch.dict(sys.modules, {"datasets": Mock(), "transformers": Mock()}):
        write_shard = runpy.run_path(str(script))["write_shard"]

    tokens = np.array([50256, 42, 11, 0, 1234], dtype=np.uint16)
    write_shard(tokens, 1, tmp_path, val_every=10)
    assert_batch(load(), tokens)


@pytest.mark.parametrize("fmt", ["npy", "arr_0", "bin", "both_keys"])
def test_pretraining_shard_formats(tmp_path, load, fmt):
    tokens = np.arange(10, 15, dtype=np.uint16)
    if fmt == "npy":
        np.save(tmp_path / "train.npy", tokens)
    elif fmt == "arr_0":
        np.savez(tmp_path / "train.npz", tokens)
    elif fmt == "both_keys":
        np.savez(tmp_path / "train.npz", tokens + 1, tokens=tokens)
    else:
        header = np.zeros(BIN_HEADER_SIZE, dtype=np.int32)
        header[0], header[2] = BIN_MAGIC_NUMBER, len(tokens)
        (tmp_path / "train.bin").write_bytes(header.tobytes() + tokens.tobytes())
    assert_batch(load(), tokens)


def test_discovery_ignores_metadata_and_orders_shards(tmp_path, load):
    tokens = np.arange(5, dtype=np.uint16)
    np.save(tmp_path / "train_02.npy", tokens[2:])
    np.savez(tmp_path / "train_01.npz", tokens[:2])
    np.save(tmp_path / "valid.npy", tokens + 10)
    (tmp_path / "checkpoint.json").write_text("{}")
    (tmp_path / "train.json").write_text("{}")
    (tmp_path / "train_03.npy").mkdir()
    loader = load()
    assert [Path(name).name for name in loader.shards] == [
        "train_01.npz", "train_02.npy", "valid.npy"
    ]
    assert_batch(loader, tokens)
    train = load(label="train")
    assert len(train.shards) == 2
    assert_batch(train, tokens)


def test_unknown_archive_key_is_rejected(tmp_path, load):
    np.savez(tmp_path / "train.npz", unknown=np.arange(5))
    with pytest.raises(ValueError, match="tokens.*arr_0"):
        load()


def test_metadata_only_directory_has_no_shards(tmp_path, load):
    (tmp_path / "checkpoint.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="shards"):
        load()


def test_uint16_boundaries_across_shards(tmp_path, load):
    np.save(tmp_path / "train_1.npy", np.array([0, 65535], dtype=np.uint16))
    np.savez(
        tmp_path / "train_2.npz", tokens=np.array([65535, 0, 1], dtype=np.int32)
    )
    assert_batch(load(), np.array([0, 65535, 65535, 0, 1]))


@pytest.mark.parametrize("bad_id", [-1, 65536, 128000, 1.5])
def test_invalid_lookahead_token_rejected(tmp_path, load, bad_id):
    np.save(tmp_path / "train_1.npy", np.arange(4, dtype=np.uint16))
    np.savez(tmp_path / "train_2.npz", tokens=np.array([bad_id]))
    with pytest.raises(ValueError, match="uint16"):
        load()()
