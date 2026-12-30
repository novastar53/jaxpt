"""Sequential pretraining batches share one lookahead token."""

from types import SimpleNamespace

import numpy as np
import pytest

from jaxpt.dataloaders import BaseDataLoader, StreamingHuggingfaceDataLoader


class SequentialLoader(BaseDataLoader):
    def __init__(self, lengths, **kwargs):
        self.lengths = lengths
        self.loads = 0
        super().__init__(**kwargs)

    def _list_shards(self, label):
        return list(range(len(self.lengths)))

    def _load_shard(self):
        self.loads += 1
        if self.loads > 100:
            pytest.fail("Loader is cycling through empty shards")
        self.cur_shard %= len(self.shards)
        start = sum(self.lengths[:self.cur_shard])
        self.shard_size = self.lengths[self.cur_shard]
        return np.arange(start, start + self.shard_size, dtype=np.uint16)


@pytest.mark.parametrize(
    "lengths, shape, start",
    [
        ([32], (1, 1, 4), (0, 0)),  # consecutive batches in one shard
        ([4, 7], (1, 1, 4), (0, 0)),  # lookahead starts the next shard
        ([5, 7], (1, 1, 4), (0, 0)),  # lookahead ends the current shard
        ([2, 1, 3, 1], (2, 2, 3), (0, 0)),  # multiple shards and wraparound
        ([3, 9, 2], (1, 2, 3), (1, 5)),  # resume inside a shard
        ([0, 3, 0, 2], (1, 1, 4), (0, 0)),  # skip empty shards
    ],
)
def test_pretraining_continuity(lengths, shape, start):
    devices, batch, block = shape
    loader = SequentialLoader(
        lengths, device_rank=devices, batch_size=batch, block_size=block,
        start_shard=start[0], start_shard_pos=start[1],
    )
    offset = sum(lengths[:start[0]]) + start[1]
    count = devices * batch * block
    for _ in range(4):
        x, y = loader()
        expected = (offset + np.arange(count + 1)) % sum(lengths)
        np.testing.assert_array_equal(x, expected[:-1].reshape(shape))
        np.testing.assert_array_equal(y, expected[1:].reshape(shape))
        assert x.dtype == y.dtype == np.uint16
        offset += count
        # The saved cursor must identify the next input, even at a boundary.
        assert 0 <= loader.shard_pos < loader.shard_size
        assert loader.shard[loader.shard_pos] == expected[-1]


def test_all_empty_shards_fail_without_looping():
    loader = SequentialLoader([0, 0], device_rank=1, batch_size=1, block_size=4)
    with pytest.raises(ValueError, match="no tokens"):
        loader()


class OfflineStream(StreamingHuggingfaceDataLoader):
    def __init__(self, texts):
        self.streaming = True
        self.ds = [{"text": text} for text in texts]
        self.iter_ds = iter(self.ds)
        self.tokenizer = SimpleNamespace(encode=lambda text: list(map(int, text)))
        BaseDataLoader.__init__(self, batch_size=1, block_size=3, device_rank=1)


def test_streaming_continuity_across_examples_and_restart():
    loader = OfflineStream(["01", None, "", "234"])
    for offset in (0, 3, 6):
        x, y = loader()
        expected = (offset + np.arange(4)) % 5
        np.testing.assert_array_equal(x.ravel(), expected[:-1])
        np.testing.assert_array_equal(y.ravel(), expected[1:])


def test_empty_stream_fails_without_looping():
    with pytest.raises(ValueError, match="no tokens"):
        OfflineStream([])


@pytest.mark.parametrize("bad_id", [-1, 65536])
def test_streaming_rejects_invalid_token_ids(bad_id):
    with pytest.raises(ValueError, match="uint16"):
        OfflineStream([[1, 2, 3], [bad_id]])()
