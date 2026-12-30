import os

import flax.nnx as nnx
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


def load_checkpoint(model, output_dir, config, run_dirname, step, rngs):
    checkpoint_path = (
        output_dir
        / config.name
        / "checkpoints"
        / run_dirname
        / f"checkpoint-{step}.pt"
    )
    m = model.from_checkpoint(checkpoint_path, rngs, config)
    return m


def load_checkpoint_from_gcloud(
    model, config, output_dir, bucket_name, run_dirname, step, rngs
):
    try:
        return load_checkpoint(model, output_dir, config, run_dirname, step, rngs)
    except:
        client = storage.Client()
        prefix = f"{config.name}/checkpoints/{run_dirname}/checkpoint-{step}.pt/"
        checkpoint_path = (
            output_dir
            / config.name
            / "checkpoints"
            / run_dirname
            / f"checkpoint-{step}.pt/"
        )
        for blob in client.list_blobs(bucket_name, prefix=prefix):
            if blob.name.endswith("/"):
                continue
            rel_path = blob.name[len(prefix) :]
            dst_path = os.path.join(checkpoint_path, rel_path)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            blob.download_to_filename(dst_path)
        m = model.from_checkpoint(checkpoint_path, rngs, config)
        return m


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

