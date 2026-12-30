"""SFT batches consume whole examples in shard order, including at wraparound."""

from io import BytesIO
from unittest.mock import Mock

import jax
import numpy as np
import pytest

from jaxpt.dataloaders import SFT_CloudDataLoader


BLOCK = 4


def make_loader(monkeypatch, lengths, devices=1, batch=1):
    bucket = Mock()
    client = Mock()
    client.return_value.bucket.return_value = bucket
    monkeypatch.setattr("google.cloud.storage.Client", client)

    blobs = {}
    offset = 0
    for i, length in enumerate(lengths):
        ids = np.arange(offset, offset + length)[:, None]
        positions = np.arange(BLOCK + 1)
        tokens = ids * 10 + positions
        attention = positions <= (ids % BLOCK) + 1
        loss = positions > (ids % BLOCK)
        rows = np.stack([tokens, attention, loss], axis=1).astype(np.uint16)
        data = BytesIO()
        np.save(data, rows)
        blob = Mock()
        blob.name = f"train/shard-{i}.npy"
        blob.download_as_bytes.return_value = data.getvalue()
        blobs[blob.name] = blob
        offset += length

    bucket.list_blobs.return_value = list(blobs.values())

    def get_blob(name):
        if bucket.blob.call_count > 50:
            pytest.fail("SFT loader kept cycling through empty shards")
        return blobs[name]

    bucket.blob.side_effect = get_blob
    return SFT_CloudDataLoader("bucket", "train/", batch, BLOCK, devices)


@pytest.mark.parametrize(
    "lengths, devices, batch",
    [
        ([8], 1, 2),  # consecutive batches within a shard
        ([1, 1], 1, 1),  # exact boundary
        ([3, 2, 4], 1, 2),  # unequal lengths and partial batches
        ([1, 1, 1], 1, 3),  # never broadcast a short shard
        ([2, 1, 4], 2, 2),  # multiple devices
        ([0, 2, 0, 1], 1, 2),  # skip empty shards
        ([1, 2], 2, 3),  # wrap within a batch
    ],
)
def test_sft_example_order_and_masks(monkeypatch, lengths, devices, batch):
    loader = make_loader(monkeypatch, lengths, devices, batch)
    count = devices * batch
    for start in range(0, 5 * count, count):
        x, y, attention, loss = loader()
        ids = (np.arange(start, start + count) % sum(lengths)).reshape(devices, batch, 1)
        positions = np.arange(BLOCK)
        np.testing.assert_array_equal(x, ids * 10 + positions)
        np.testing.assert_array_equal(y, ids * 10 + positions + 1)
        np.testing.assert_array_equal(attention, positions <= (ids % BLOCK) + 1)
        np.testing.assert_array_equal(loss, positions + 1 > (ids % BLOCK))
        assert all(isinstance(a, jax.Array) for a in (x, y, attention, loss))
        assert x.dtype == y.dtype == np.uint16
        assert attention.dtype == loss.dtype == np.bool_


@pytest.mark.parametrize("lengths", [[], [0], [0, 0]])
def test_sft_empty_dataset_fails_clearly(monkeypatch, lengths):
    with pytest.raises(ValueError, match="no (shards|examples)"):
        make_loader(monkeypatch, lengths)()


@pytest.mark.parametrize("bad_id", [-1, 65536])
def test_invalid_sft_token_rejected(monkeypatch, bad_id):
    loader = make_loader(monkeypatch, [1, 1])
    rows = np.zeros((1, 3, BLOCK + 1), dtype=np.int32)
    rows[0, 0, -1] = bad_id
    data = BytesIO()
    np.save(data, rows)
    loader.bucket.blob(
        loader.shards[1]
    ).download_as_bytes.return_value = data.getvalue()
    loader()
    with pytest.raises(ValueError, match="uint16"):
        loader()
