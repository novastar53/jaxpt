#!/usr/bin/env python
"""Train Tiny MoE on the local Panchatantra shard using eight CPU devices."""

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from jaxpt.checkpointers import save_checkpoint
from jaxpt.dataloaders import DataLoader
from jaxpt.models import Tiny_MoE, Tiny_MoE_Config
from jaxpt.utils import (
    append_to_csv,
    count_params,
    create_sharded_model,
    generate_readable_code,
)

logger = logging.getLogger(__name__)
root = Path(__file__).resolve().parents[1]
output_dir = root.parent / "alpha_training_runs"
data_dir = root / "datasets/panchatantra-ryder/processed"
num_devices = 8


@dataclass
class TrainerConfig:
    num_tokens: int = 10_000 * 111_777
    num_tokens_per_batch: int = 2**11
    mB: int = 2 * num_devices
    T: int = 128
    max_steps: int = num_tokens // num_tokens_per_batch
    max_lr: float = 6e-4
    warmup_steps: int = max_steps // 100
    print_interval: int = 100
    eval_interval: int = 5000
    checkpoint_interval: int = 10000


trconf = TrainerConfig()
config = Tiny_MoE_Config(
    name="Tiny_MoE",
    dtype=jnp.bfloat16,
    vocab_size=50304,
    n_experts=16,
    n_layer=2,
    block_size=2048,
    routing_length=trconf.T,
    n_head=9,
    n_kv_head=3,
    n_embed=576,
    n_mlp_hidden=1536,
    moe_bias=False,
    mlp_bias=False,
    attention_bias=False,
    z_loss_coeff=5e-4,
    expert_weight_priority=False,
    load_factor=1.25,
    ln_epsilon=1e-5,
    sdpa_implementation="xla",
)
config.expert_partition_spec = PartitionSpec("devices")


def trapezoidal_schedule(step):
    warmup_lr = trconf.max_lr * (step + 1) / trconf.warmup_steps
    cooldown_lr = (
        trconf.max_lr * (trconf.max_steps - step - 1) / (0.2 * trconf.max_steps)
    )

    return jnp.where(
        step < trconf.warmup_steps,
        warmup_lr,
        jnp.where(step < 0.8 * trconf.max_steps, trconf.max_lr, cooldown_lr),
    )


def inverse_sqrt_schedule(step):
    warmup_lr = trconf.max_lr * (step + 1) / trconf.warmup_steps
    regular_lr = (
        trconf.max_lr * jnp.sqrt(trconf.warmup_steps) / jnp.sqrt(step + 1)
    )
    return jnp.where(step < trconf.warmup_steps, warmup_lr, regular_lr)


def moe_loss_fn(model, batch, targets):
    logits, load_balance_loss, z_loss = model(batch)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
    loss = loss.mean()
    loss += model.config.load_balance_loss_coeff * load_balance_loss
    loss += model.config.z_loss_coeff * z_loss
    return loss, (load_balance_loss, z_loss)


@nnx.jit
def train_step(model, optimizer, batch, target):
    (loss, (load_balance_loss, z_loss)), grads = nnx.value_and_grad(
        moe_loss_fn, has_aux=True
    )(model, batch, target)
    optimizer.update(model, grads)
    return loss, load_balance_loss, z_loss


def main():
    logging.basicConfig(level=logging.INFO)
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", num_devices)
    jax.config.update("jax_default_matmul_precision", "BF16_BF16_F32")
    mesh = Mesh(jax.devices("cpu"), ("devices",))
    assert trconf.mB * trconf.T == trconf.num_tokens_per_batch

    train_dl = DataLoader(
        dirpath=str(data_dir),
        batch_size=trconf.mB,
        block_size=trconf.T,
        device_rank=1,
        label="train",
    )
    rngs = nnx.Rngs(default=jax.random.key(1337), gate_noise=jax.random.key(42))
    m = create_sharded_model(Tiny_MoE, config, rngs, mesh)
    logger.info("Parameter count: %s", count_params(m))
    logger.info("MoE parameter count: %s", count_params(m, "moe"))

    schedule = trapezoidal_schedule
    params = nnx.state(m, nnx.Param)
    weight_decay_mask = jax.tree.map(
        lambda p: p.value.ndim > 1,
        params,
        is_leaf=lambda p: isinstance(p, nnx.Param),
    )
    tx = optax.adamw(
        schedule, b1=0.9, b2=0.95, weight_decay=0.1, mask=weight_decay_mask
    )
    optimizer = nnx.Optimizer(m, tx, wrt=nnx.Param)

    run_dirname = f"run_{datetime.now():%Y%m%d}_{generate_readable_code()}"
    log_dir = output_dir / m.config.name / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run: %s", run_dirname)
    logger.info("Log directory: %s", log_dir)

    steps = np.arange(0, trconf.max_steps, 1000)
    plt.figure(figsize=(3, 2))
    plt.plot(steps, schedule(steps))
    plt.title("LR Schedule")
    plt.savefig(log_dir / f"{run_dirname}_lr.png", bbox_inches="tight")
    plt.close()

    train_losses = []
    append_to_csv(
        log_dir / f"{run_dirname}_train.csv",
        [
            "step",
            "lr",
            "loss",
            "load_balance_loss",
            "z_loss",
            "time",
            "tokens_processed",
            "tokens_per_sec",
        ],
    )
    logger.info(f"Starting from step: {optimizer.step.value.item()}")
    start = False

    with mesh:
        data_sharding = NamedSharding(mesh, PartitionSpec("devices"))
        m.train(add_noise=False, load_balance_loss=True, z_loss=True)
        try:
            while optimizer.step.value.item() < trconf.max_steps:
                step = optimizer.step.value.item()
                batch, target = train_dl()
                batch = jax.device_put(batch.squeeze(), data_sharding)
                target = jax.device_put(target.squeeze(), data_sharding)
                avg_loss, load_balance_loss, z_loss = train_step(
                    m, optimizer, batch, target
                )
                if step % trconf.print_interval == 0:
                    if not start:
                        start = time.time()
                        iter_time = 0
                        tokens_per_sec = 0
                    else:
                        total_time = time.time() - start
                        iter_time = total_time / trconf.print_interval
                        tokens_per_sec = (
                            trconf.print_interval
                            * trconf.num_tokens_per_batch
                            / total_time
                        )

                    tokens_processed = (step + 1) * trconf.num_tokens_per_batch
                    lr = schedule(step)
                    avg_loss = avg_loss.item()

                    train_losses.append((step, avg_loss))
                    append_to_csv(
                        log_dir / f"{run_dirname}_train.csv",
                        [
                            step,
                            lr.item(),
                            avg_loss,
                            load_balance_loss.item(),
                            z_loss.item(),
                            iter_time * 1000,
                            tokens_processed,
                            tokens_per_sec,
                        ],
                    )
                    logger.info(
                        f"{step} | lr: {lr:0.4f} | "
                        f"loss: {avg_loss:0.4f} | "
                        f"load_balance_loss: {load_balance_loss.item():0.4f} | "
                        f"z_loss: {z_loss.item():0.4f} | "
                        f"time: {iter_time*1000:0.2f}ms | "
                        f"tokens processed: {tokens_processed:,} | "
                        f"tok/sec: {tokens_per_sec:,.2f}"
                    )
                    start = time.time()
                if step > 0 and step % trconf.eval_interval == 0:
                    logger.info("Evaluation TBD")
                if step > 0 and step % trconf.checkpoint_interval == 0:
                    logger.info(f"Saving checkpoint at step {step}")
                    save_checkpoint(m, output_dir, run_dirname, step)
        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt. Exiting...")
        finally:
            plt.figure(figsize=(7, 5))
            plt.plot(
                [x[0] for x in train_losses],
                [x[1] for x in train_losses],
                label="train loss",
            )
            plt.yticks(ticks=np.arange(0, 12, 0.5))
            plt.grid()
            plt.legend()
            plt.savefig(
                log_dir / f"{run_dirname}.png",
                dpi=300,
                bbox_inches="tight",
                transparent=True,
            )

            save_checkpoint(
                m, output_dir, run_dirname, optimizer.step.value.item()
            )
            logger.info("Done.")


if __name__ == "__main__":
    main()
