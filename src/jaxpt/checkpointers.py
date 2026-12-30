import base64
import ctypes
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import flax.nnx as nnx
import google_crc32c
import orbax.checkpoint as ocp
from google.cloud import storage


class TrainingCheckpoints:
    """Save each enabled checkpoint once per completed optimizer step."""

    def __init__(
        self, model, optimizer, output_dir, run_name, interval, *,
        checkpoint_model=True, checkpoint_optimizer=False, optimizer_on_exit=False,
    ):
        if interval <= 0:
            raise ValueError("Checkpoint interval must be positive")
        self.model = model
        self.optimizer = optimizer
        self.output_dir = output_dir
        self.run_name = run_name
        self.interval = interval
        self.checkpoint_model = checkpoint_model
        self.checkpoint_optimizer = checkpoint_optimizer
        self.optimizer_on_exit = optimizer_on_exit
        # A fresh or resumed run has nothing new to save until the first update.
        self.last_model_step = self.last_optimizer_step = optimizer.step.value.item()

    def save(self, *, final=False):
        step = self.optimizer.step.value.item()
        if not final and step % self.interval:
            return

        if self.checkpoint_model and step > self.last_model_step:
            save_checkpoint(self.model, self.output_dir, self.run_name, step)
            self.last_model_step = step

        save_optimizer = self.checkpoint_optimizer or (final and self.optimizer_on_exit)
        if save_optimizer and step > self.last_optimizer_step:
            save_optimizer_state(
                self.output_dir, self.run_name, self.model.config, self.optimizer
            )
            self.last_optimizer_step = step


def save_checkpoint(m, output_dir, run_dirname, step):
    checkpoint_dirpath = (
        output_dir / m.config.name / "checkpoints" / run_dirname
    )
    checkpoint_dirpath.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dirpath / f"checkpoint-{step}.pt"
    print(f"Saving model checkpoint to {checkpoint_path}")
    m.save_checkpoint(checkpoint_path)


def load_checkpoint(model, output_dir, config, run_dirname, step, rngs, *, mesh=None):
    checkpoint_path = (
        output_dir
        / config.name
        / "checkpoints"
        / run_dirname
        / f"checkpoint-{step}.pt"
    )
    kwargs = {} if mesh is None else {"mesh": mesh}
    return model.from_checkpoint(checkpoint_path, rngs, config, **kwargs)


def _checkpoint_manifest(blobs, prefix):
    """Validate the Orbax OCDBT layout before writing any checkpoint data."""
    files = {}
    for blob in blobs:
        if not blob.name.startswith(prefix):
            raise ValueError(f"Object outside checkpoint prefix: {blob.name!r}")
        name = blob.name[len(prefix) :]
        if blob.size == 0 and re.fullmatch(
            r"(?:array_metadatas/|d/|ocdbt\.process_\d+/(?:d/)?)?", name
        ):
            continue  # GCS directory markers
        if (
            not re.fullmatch(
                r"_METADATA|_CHECKPOINT_METADATA|_sharding|commit_success\.txt"
                r"|array_metadatas/process_\d+"
                r"|(?:ocdbt\.process_\d+/)?(?:manifest\.ocdbt|d/[0-9a-f]{32})",
                name,
            )
            or name in files
        ):
            raise ValueError(
                f"Unexpected or duplicate checkpoint object: {name!r}"
            )
        if (
            blob.size is None
            or blob.size < 0
            or not blob.crc32c
            or not blob.generation
        ):
            raise ValueError(f"Missing checkpoint object metadata: {name}")
        files[name] = blob

    if not files:
        raise FileNotFoundError(f"No checkpoint objects under {prefix}")
    if not {"_METADATA", "manifest.ocdbt"} <= files.keys():
        raise ValueError(f"Incomplete Orbax checkpoint under {prefix}")
    return files


def _download_verified(blob, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    checksum = google_crc32c.Checksum()
    with path.open("x+b") as stream:
        blob.download_to_file(
            stream, raw_download=True, if_generation_match=blob.generation
        )
        stream.seek(0, os.SEEK_END)
        if stream.tell() != blob.size:
            raise ValueError(f"Checkpoint size mismatch: {blob.name}")
        stream.seek(0)
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    if base64.b64encode(checksum.digest()).decode("ascii") != blob.crc32c:
        raise ValueError(f"Checkpoint checksum mismatch: {blob.name}")


def _publish_checkpoint(source, target):
    """Atomically rename without replacing even an empty concurrent directory."""
    # POSIX os.rename can replace an empty directory after an existence check.
    if os.name == "nt":
        os.rename(source, target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform == "darwin":
        result = libc.renamex_np(src, dst, 0x04)  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        at_fdcwd = -100
        result = libc.renameat2(
            at_fdcwd, src, at_fdcwd, dst, 1
        )  # RENAME_NOREPLACE
    else:
        raise NotImplementedError(
            "Exclusive checkpoint publication is unavailable"
        )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def load_checkpoint_from_gcloud(
    model, config, output_dir, bucket_name, run_dirname, step, rngs, *, mesh=None
):
    """Restore locally, fetching from GCS only when the checkpoint is absent."""
    if not output_dir or not re.fullmatch(r"[0-9]+", str(step)):
        raise ValueError("Invalid checkpoint output directory or step")
    for part in (config.name, run_dirname):
        if (
            not isinstance(part, str)
            or part in ("", ".", "..")
            or "/" in part
            or "\\" in part
        ):
            raise ValueError(f"Invalid checkpoint path component: {part!r}")

    root = Path(output_dir).resolve()
    if root == root.parent:
        raise ValueError(
            "Refusing a filesystem root as checkpoint output directory"
        )
    relative = Path(
        config.name, "checkpoints", run_dirname, f"checkpoint-{step}.pt"
    )
    kwargs = {} if mesh is None else {"mesh": mesh}
    target = root / relative
    if target.resolve() != target:
        raise ValueError(f"Symlink in checkpoint path: {target}")
    try:
        target.lstat()
    except FileNotFoundError:
        pass
    else:
        return model.from_checkpoint(target, rngs, config, **kwargs)

    prefix = relative.as_posix() + "/"
    if not bucket_name:
        raise ValueError("Missing GCS bucket name")
    blobs = storage.Client().list_blobs(bucket_name, prefix=prefix)
    files = _checkpoint_manifest(blobs, prefix)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.resolve(strict=True) != target.parent:
        raise ValueError("Checkpoint parent changed during cloud lookup")
    total = sum(blob.size for blob in files.values())
    if total > shutil.disk_usage(target.parent).free:
        raise OSError(
            f"Insufficient space for {len(files)} checkpoint files ({total} bytes)"
        )

    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".restore-"
    ) as tmp:
        staged = Path(tmp) / target.name
        for name, blob in files.items():
            _download_verified(blob, staged / name)
        restored = model.from_checkpoint(staged, rngs, config, **kwargs)
        _publish_checkpoint(staged, target)
        return restored


def save_optimizer_state(output_dir, run_dirname, config, optimizer):
  state_dirpath = (
    output_dir / config.name / "optimizer_checkpoints" / run_dirname
  )
  state_dirpath.mkdir(parents=True, exist_ok=True)
  _, state = nnx.split(optimizer)
  cp = ocp.StandardCheckpointer()
  print(f"Saving optimizer state to {state_dirpath}/step-{optimizer.step.value.item()}")
  cp.save(state_dirpath / f"step-{optimizer.step.value.item()}", state)
  cp.wait_until_finished()


def load_optimizer_state(config, optimizer, output_dir, run_dirname, step):
  cp = ocp.StandardCheckpointer()
  graphdef, state = nnx.split(optimizer)
  path = output_dir / config.name / "optimizer_checkpoints" / run_dirname / f"step-{step}"
  state = cp.restore(path, target=state)
  print(f"loading_optimizer_state from {path}")
  optimizer = nnx.merge(graphdef, state)
  return optimizer

