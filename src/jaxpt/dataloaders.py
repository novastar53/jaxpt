from typing import Callable, List
import os
from pathlib import Path
from abc import ABC, abstractmethod

import jax
import numpy as np
import jax.numpy as jnp

import tiktoken

import logging

logger = logging.getLogger(__name__)

# Magic number for modded-nanogpt .bin format
BIN_MAGIC_NUMBER = 20240520
BIN_HEADER_SIZE = 256  # 256 int32 values = 1024 bytes


def _validate_token_ids(tokens: np.ndarray) -> None:
    """Reject lossy conversions before copying into a uint16 batch."""
    if tokens.dtype == np.uint16 or not tokens.size:
        return
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f"Expected integer token IDs for uint16, got {tokens.dtype}")
    low, high = tokens.min(), tokens.max()
    if low < 0 or high > 65535:
        raise ValueError(f"Token IDs {low}..{high} outside uint16 range 0..65535")


def load_bin_shard(filepath: str | Path) -> np.ndarray:
    """
    Load a modded-nanogpt .bin shard file.

    Format: 256 int32 header (1024 bytes) followed by uint16 tokens.
    Header[0] = magic number (20240520), Header[2] = num_tokens.
    """
    filepath = Path(filepath)
    with open(filepath, "rb") as f:
        header = np.frombuffer(f.read(BIN_HEADER_SIZE * 4), dtype=np.int32)
        assert header[0] == BIN_MAGIC_NUMBER, f"Invalid magic number: {header[0]}"
        num_tokens = int(header[2])
        tokens = np.frombuffer(f.read(num_tokens * 2), dtype=np.uint16)
    return tokens


class CharLoader:
    def __init__(self, text: str):
        self.text = text
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.encode = lambda s: [self.stoi[c] for c in s]
        self.decode = lambda l: "".join(self.itos[i] for i in l)

    def get_encoder_decoder(self, text) -> tuple[Callable, Callable]:
        return self.encode, self.decode, self.vocab_size

    def encode_text(self, text) -> jax.Array:
        data = jnp.array(self.encode(text), dtype=jnp.int32)
        return data

    def get_batch(self, key, data: jax.Array, batch_size, block_size):
        ix = jax.random.randint(key, (batch_size,), 0, len(data) - block_size)
        x = jnp.stack([data[i : i + block_size] for i in ix])
        y = jnp.stack([data[i + 1 : i + block_size + 1] for i in ix])
        return x, y


class BaseDataLoader(ABC):
    """
    Abstract base class for data loaders that yield token batches.
    Subclasses must implement _list_shards and _load_shard.
    """

    def __init__(
        self,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
    ):
        # Common initialization
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc._special_tokens["<|endoftext|>"]
        self.B = batch_size
        self.T = block_size
        self.D = device_rank
        self.label = label

        # List and filter shards
        self.shards = self._list_shards(label)
        self.cur_shard = start_shard
        self.shard_pos = start_shard_pos
        self.shard = self._load_shard()
        self.shard_size = len(self.shard)
        if not 0 <= self.shard_pos <= self.shard_size:
            raise ValueError("Starting position is outside the pretraining shard")

        if not quiet:
            logger.info(f"""{self.__class__.__name__} initialized:
------------------------
label:          {label}
shards:         {len(self.shards):,}
shard size:     {self.shard_size:,}
batch size:     {self.B}
block size:     {self.T}
device rank:    {self.D}
start shard:    {start_shard}
start pos:      {start_shard_pos}
------------------------""")

    def __len__(self):
        return len(self.shards) * self.shard_size

    def __call__(self):
        shape = (self.D, self.B, self.T)
        buf = np.empty(int(self.D * self.B * self.T) + 1, dtype=np.uint16)
        filled = 0
        empty_shards = 0
        while filled < len(buf):
            if self.shard_pos == self.shard_size:
                self.cur_shard += 1
                self.shard = self._load_shard()
                self.shard_size = len(self.shard)
                self.shard_pos = 0
                if self.shard_size == 0:
                    empty_shards += 1
                    if empty_shards >= len(self.shards):
                        raise ValueError("Pretraining shards contain no tokens")
                    continue
                empty_shards = 0

            count = min(len(buf) - filled, self.shard_size - self.shard_pos)
            tokens = self.shard[self.shard_pos : self.shard_pos + count]
            _validate_token_ids(tokens)
            buf[filled : filled + count] = tokens
            filled += count
            self.shard_pos += count

        # The final target is the next batch's first input, even across shards.
        self.shard_pos -= 1
        return buf[:-1].reshape(shape), buf[1:].reshape(shape)

    @abstractmethod
    def _list_shards(self, label: str | None) -> list[str]:
        """Return list of shard identifiers, filtered by label."""
        pass

    @abstractmethod
    def _load_shard(self) -> np.ndarray:
        """Load and return current shard as a 1D numpy array."""
        pass


def _load_numpy_shard(source) -> np.ndarray:
    """Read plain NPY or an NPZ from FineWeb or older preprocessing scripts."""
    data = np.load(source, allow_pickle=False)
    if isinstance(data, np.ndarray):
        return data
    with data as archive:
        for key in ("tokens", "arr_0"):
            if key in archive.files:
                return archive[key]
        raise ValueError("Expected a pretraining NPZ array named 'tokens' or 'arr_0'")


def _pretraining_shards(names, label):
    shards = sorted(
        name for name in names
        if name.endswith((".npy", ".npz", ".bin"))
        and (label is None or label in name)
    )
    if not shards:
        raise FileNotFoundError(f"No pretraining shards found for label {label!r}")
    return shards


class DataLoader(BaseDataLoader):
    def __init__(
        self,
        dirpath: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
    ):
        self.dirpath = os.path.abspath(dirpath)
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=start_shard,
            start_shard_pos=start_shard_pos,
        )

    def _list_shards(self, label):
        if not os.path.exists(self.dirpath):
            raise FileNotFoundError(f"Directory not found: {self.dirpath}")
        with os.scandir(self.dirpath) as entries:
            return _pretraining_shards(
                (entry.name for entry in entries if entry.is_file()), label
            )

    def _load_shard(self):
        if self.cur_shard >= len(self.shards):
            self.cur_shard = 0
        shard = self.shards[self.cur_shard]
        shard_path = os.path.join(self.dirpath, shard)

        if shard.endswith(".bin"):
            tokens = load_bin_shard(shard_path)
        else:
            tokens = _load_numpy_shard(shard_path)

        self.shard_size = len(tokens)
        return tokens


class CloudDataLoader(BaseDataLoader):
    """
    DataLoader that reads token shards from a Google Cloud Storage bucket.
    """

    def __init__(
        self,
        bucket_name: str,
        bucket_prefix: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
    ):
        from google.cloud import storage

        self.bucket_name = bucket_name
        self.bucket_prefix = bucket_prefix
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=start_shard,
            start_shard_pos=start_shard_pos,
        )

    def _list_shards(self, label):
        blobs = self.bucket.list_blobs(prefix=self.bucket_prefix)
        return _pretraining_shards((blob.name for blob in blobs), label)

    def _load_shard(self):
        from io import BytesIO

        if self.cur_shard >= len(self.shards):
            self.cur_shard = 0
        shard_name = self.shards[self.cur_shard]
        blob = self.bucket.blob(shard_name)
        data = blob.download_as_bytes()

        if shard_name.endswith(".bin"):
            # Parse modded-nanogpt .bin format from bytes
            header = np.frombuffer(data[: BIN_HEADER_SIZE * 4], dtype=np.int32)
            assert header[0] == BIN_MAGIC_NUMBER, f"Invalid magic number: {header[0]}"
            num_tokens = int(header[2])
            tokens = np.frombuffer(
                data[BIN_HEADER_SIZE * 4 : BIN_HEADER_SIZE * 4 + num_tokens * 2],
                dtype=np.uint16,
            )
        else:
            tokens = _load_numpy_shard(BytesIO(data))

        self.shard_size = len(tokens)
        return tokens


class BlendedCloudDataLoader():
    def __init__(
        self,
        batch_size: int,
        block_size: int,
        bucket_names: List[str],
        bucket_prefixes: List[str],
        proportions: List[float],
        device_rank: int, 
        label: str | None = None,
        quiet: bool = False,
        start_shards: List[int] = None,
        start_shard_positions: List[int] = None,
    ):
        self.B = batch_size
        self.T = block_size
        self.D = device_rank
        batch_sizes = self._calc_batch_sizes(batch_size, proportions)
        logger.info(f"Initializing blended dataset with batch sizes: {batch_sizes}")
        self.dataloaders = []
        n = len(bucket_names)
        # Default to zeros if not provided
        if start_shards is None:
            start_shards = [0] * n
        if start_shard_positions is None:
            start_shard_positions = [0] * n
        for i, (bucket_name, bucket_prefix, batch_size) in enumerate(zip(bucket_names, bucket_prefixes, batch_sizes)):
            self.dataloaders.append(
                CloudDataLoader(
                    bucket_name,
                    bucket_prefix,
                    batch_size,
                    block_size,
                    device_rank,
                    label,
                    quiet,
                    start_shard=start_shards[i],
                    start_shard_pos=start_shard_positions[i],
                )
            )

    def __call__(self):
        X, Y = [], []
        for dataloader in self.dataloaders:
            _X, _Y = dataloader()
            X.append(_X)
            Y.append(_Y)
        
        X = np.concatenate(X, axis=1)
        Y = np.concatenate(Y, axis=1)

        assert(X.shape == (self.D, self.B, self.T))

        return X, Y

    def _calc_batch_sizes(self, B, ratios):
        ratios = np.array(ratios)
        assert(B >= len(ratios))
        batch_proportions = jnp.astype(B * ratios / sum(ratios), jnp.int32)
        if sum(batch_proportions) < B:
            diff = B - sum(batch_proportions)
            while diff > 0:
                min_idx = jnp.argmin(batch_proportions)
                batch_proportions = batch_proportions.at[min_idx].add(1)
                diff -= 1
        assert(sum(batch_proportions) == B)
        return batch_proportions


class HuggingfaceDataLoader(BaseDataLoader):
    """
    DataLoader for Huggingface hosted datasets with modded-nanogpt .bin format.
    Downloads shards on-demand from HuggingFace Hub.
    """

    def __init__(
        self,
        dirpath: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
        hf_repo: str = "kjj0/fineweb100B-gpt2",
        num_train_shards: int | None = None,
        download: bool = True,
    ):
        """
        Args:
            dirpath: Local directory for .bin files
            batch_size: Batch size
            block_size: Sequence length
            device_rank: Number of devices for data parallelism
            label: Filter shards by label ('train' or 'val')
            quiet: Suppress logging
            start_shard: Starting shard index
            start_shard_pos: Starting position within shard
            hf_repo: HuggingFace repo ID for downloading
            num_train_shards: Limit number of train shards (None = all 1030)
            download: If True, download missing shards from HuggingFace
        """
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        self.hf_repo = hf_repo
        self.num_train_shards = num_train_shards
        self.download = download
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=start_shard,
            start_shard_pos=start_shard_pos,
        )

    def _list_shards(self, label: str | None) -> list[str]:
        """Generate list of shard filenames based on label."""
        shards = []

        if label is None or label == "val":
            shards.append("fineweb_val_000000.bin")

        if label is None or label == "train":
            max_train = self.num_train_shards if self.num_train_shards else 1030
            for i in range(1, max_train + 1):
                shards.append(f"fineweb_train_{i:06d}.bin")

        logger.info(f"HuggingfaceDataLoader: {len(shards)} shards ({label or 'all'})")
        return shards

    def _get_shard_path(self, shard_name: str) -> Path:
        """Get local path for shard, downloading from HuggingFace if needed."""
        local_path = self.dirpath / shard_name

        if not local_path.exists() and self.download:
            logger.info(f"Downloading {shard_name} from {self.hf_repo}...")
            try:
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=self.hf_repo,
                    filename=shard_name,
                    repo_type="dataset",
                    local_dir=self.dirpath,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to download {shard_name}: {e}")

        return local_path

    def _load_shard(self) -> np.ndarray:
        """Load current shard, wrapping around if needed."""
        if self.cur_shard >= len(self.shards):
            self.cur_shard = 0

        shard_name = self.shards[self.cur_shard]
        shard_path = self._get_shard_path(shard_name)
        tokens = load_bin_shard(shard_path)
        self.shard_size = len(tokens)
        return tokens


class StreamingHuggingfaceDataLoader(BaseDataLoader):
    """
    Streaming DataLoader for Huggingface datasets.
    Uses the streaming API to load data without downloading entire dataset.
    """

    def __init__(
        self,
        batch_size: int,
        block_size: int,
        device_rank: int,
        tokenizer: str,
        dataset_paths: List[str],
        dataset_names: List[str],
        probabilities: List[float],
        label: str,
        random_seed: int = 42,
        buffer_size: int = 10_000,
        streaming: bool = True,
        quiet: bool = False,
    ):
        self.streaming = True

        from datasets import load_dataset, interleave_datasets
        from transformers import AutoTokenizer

        logger.info(f"Initializing tokenizer {tokenizer}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)

        self.dataset_objs = []
        for ds_path, ds_name in zip(dataset_paths, dataset_names, strict=False):
            self.dataset_objs.append(
                load_dataset(ds_path, ds_name, split=label, streaming=streaming)
            )
        ds = interleave_datasets(
            self.dataset_objs, probabilities=probabilities, seed=random_seed
        )
        self.ds = ds.shuffle(buffer_size=buffer_size, seed=random_seed)
        self.iter_ds = iter(self.ds)

        # Always set start_shard and start_shard_pos to 0 for streaming loader
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=0,
            start_shard_pos=0,
        )

    def _list_shards(self, label):
        if self.streaming is True:
            return []
        return NotImplementedError

    def _load_shard(self):
        # Try the remaining examples, then at most one full pass after wraparound.
        for _ in range(2):
            for example in self.iter_ds:
                if example["text"] is None:
                    continue
                tokens = self.tokenizer.encode(example["text"])
                if len(tokens):
                    return np.asarray(tokens)
            self.iter_ds = iter(self.ds)
        raise ValueError("Pretraining stream contains no tokens")


class SFT_CloudDataLoader:
    def __init__(
        self,
        bucket_name: str,
        bucket_prefix: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
    ):
        from google.cloud import storage

        self.bucket_name = bucket_name
        self.bucket_prefix = bucket_prefix
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)
        self.batch_size = batch_size
        self.block_size = block_size
        self.device_rank = device_rank
        self.label = label
        self.quiet = quiet

        self.cur_shard = 0
        self.shard_pos = 0
        self.shards = self._list_shards(label)
        if not self.shards:
            raise ValueError("SFT dataset contains no shards")
        self.shard = self._load_shard()

    def __call__(self):
        buffer = np.empty(
            (self.device_rank * self.batch_size, 3, 1 + self.block_size),
            dtype=np.uint16,
        )
        filled = 0
        empty_shards = 0
        while filled < len(buffer):
            if self.shard_pos == self.shard_size:
                if self.shard_size == 0:
                    empty_shards += 1
                    if empty_shards >= len(self.shards):
                        raise ValueError("SFT dataset contains no examples")
                else:
                    empty_shards = 0
                self.cur_shard = (self.cur_shard + 1) % len(self.shards)
                self.shard = self._load_shard()
                self.shard_pos = 0
                continue

            count = min(len(buffer) - filled, self.shard_size - self.shard_pos)
            rows = self.shard[self.shard_pos : self.shard_pos + count]
            _validate_token_ids(rows[:, 0, :])
            buffer[filled : filled + count] = rows
            self.shard_pos += count
            filled += count

        x = buffer[:, 0, :-1].reshape(
            (self.device_rank, self.batch_size, self.block_size)
        )
        y = buffer[:, 0, 1:].reshape(
            (self.device_rank, self.batch_size, self.block_size)
        )
        attn_mask = (
            buffer[:, 1, :-1]
            .reshape((self.device_rank, self.batch_size, self.block_size))
            .astype(np.bool_)
        )
        loss_mask = (
            buffer[:, 2, 1:]
            .reshape((self.device_rank, self.batch_size, self.block_size))
            .astype(np.bool_)
        )
        return (
            jnp.array(x),
            jnp.array(y),
            jnp.array(attn_mask),
            jnp.array(loss_mask),
        )

    def _list_shards(self, label):
        blobs = self.bucket.list_blobs(prefix=self.bucket_prefix)
        return [
            blob.name for blob in blobs if (label is None or label in blob.name)
        ]

    def _load_shard(self):
        from io import BytesIO

        shard_name = self.shards[self.cur_shard]
        blob = self.bucket.blob(shard_name)
        data = blob.download_as_bytes()
        tokens = np.load(BytesIO(data))
        if not isinstance(tokens, np.ndarray):
            tokens = tokens["arr_0"]
        self.shard_size = len(tokens)
        return tokens
