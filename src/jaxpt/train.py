import jax
import jax.numpy as jnp
from flax import nnx
import optax


def compute_global_norm(grads):
    return jnp.sqrt(
        sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads))
    )


def _cross_entropy(logits, targets, label_mask, normalizer):
    if label_mask is None:
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, targets
        ).mean()

    # A masked label may be a sentinel outside the vocabulary.
    valid = label_mask != 0
    labels = jnp.where(valid, targets, 0)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    if normalizer is None:
        normalizer = label_mask.sum()
    return jnp.sum(jnp.where(valid, losses * label_mask, 0)) / jnp.where(
        normalizer > 0, normalizer, 1
    )


def loss_fn(
    model, batch, targets, attn_mask=None, label_mask=None, _normalizer=None
):
    """Mean token loss for models returning logits."""
    logits = model(batch) if attn_mask is None else model(batch, attn_mask)
    return _cross_entropy(logits, targets, label_mask, _normalizer)


def moe_loss_fn(
    model, batch, targets, attn_mask=None, label_mask=None, _normalizer=None
):
    """Mask the token loss and keep any model-provided router penalties."""
    output = model(batch) if attn_mask is None else model(batch, attn_mask)
    if not isinstance(output, tuple):
        return _cross_entropy(output, targets, label_mask, _normalizer)
    logits, balance, z_loss = output
    return (
        _cross_entropy(logits, targets, label_mask, _normalizer)
        + model.config.load_balance_loss_coeff * balance
        + model.config.z_loss_coeff * z_loss
    )


def _tokens(x):
    # Local loaders may supply [1, batch, time]. Keep singleton batch/time axes.
    if x is not None and x.ndim == 3:
        return x.squeeze(axis=0)
    return x


def _update(
    model,
    optimizer,
    batches,
    targets,
    attn_mask,
    label_mask,
    objective,
    *,
    parallel,
):
    steps = len(batches)
    if not steps:
        raise ValueError("Expected at least one microbatch")
    if len(targets) != steps or any(
        mask is not None and len(mask) != steps
        for mask in (attn_mask, label_mask)
    ):
        raise ValueError(
            "Inputs, targets and masks must have equal microbatch counts"
        )

    # Gradients are averaged over microbatches and replicas. Use their mean
    # valid-token count as the denominator so padding cannot skew the loss.
    kwargs = {}
    if label_mask is not None and objective in (loss_fn, moe_loss_fn):
        normalizer = jnp.asarray(label_mask).sum() / steps
        if parallel:
            normalizer = jax.lax.pmean(normalizer, "devices")
        kwargs["_normalizer"] = normalizer

    value_and_grad = nnx.value_and_grad(objective)
    total_grads = None
    total_loss = 0
    for i, (batch, target) in enumerate(zip(batches, targets, strict=True)):
        args = ()
        if attn_mask is not None or label_mask is not None:
            args = tuple(
                _tokens(mask[i]) if mask is not None else None
                for mask in (attn_mask, label_mask)
            )
        loss, grads = value_and_grad(
            model, _tokens(batch), _tokens(target), *args, **kwargs
        )
        total_loss += loss
        total_grads = (
            grads
            if total_grads is None
            else jax.tree.map(jnp.add, total_grads, grads)
        )
    loss = total_loss / steps
    grads = jax.tree.map(lambda g: g / steps, total_grads)
    if parallel:
        loss, grads = jax.lax.pmean((loss, grads), "devices")
    optimizer.update(model, grads)
    return loss, grads


def _single(x):
    return None if x is None else (x,)


@nnx.jit(static_argnames=("loss_fn",))
def train_step(
    model,
    optimizer,
    batch,
    target,
    attn_mask=None,
    label_mask=None,
    *,
    loss_fn=loss_fn,
):
    loss, _ = _update(
        model,
        optimizer,
        (batch,),
        (target,),
        _single(attn_mask),
        _single(label_mask),
        loss_fn,
        parallel=False,
    )
    return loss


@nnx.jit(static_argnames=("loss_fn",))
def accum_train_step(
    model,
    optimizer,
    batches,
    targets,
    attn_mask=None,
    label_mask=None,
    *,
    loss_fn=loss_fn,
):
    loss, _ = _update(
        model,
        optimizer,
        batches,
        targets,
        attn_mask,
        label_mask,
        loss_fn,
        parallel=False,
    )
    return loss


@nnx.pmap(
    axis_name="devices",
    in_axes=(None, None, 0, 0, 0, 0, None),
    static_broadcasted_argnums=(6,),
)
def _parallel_update(
    model, optimizer, batches, targets, attn_mask, label_mask, objective
):
    return _update(
        model,
        optimizer,
        batches,
        targets,
        attn_mask,
        label_mask,
        objective,
        parallel=True,
    )


def parallel_train_step(
    model,
    optimizer,
    batch,
    targets,
    attn_mask=None,
    label_mask=None,
    *,
    loss_fn=loss_fn,
):
    return _parallel_update(
        model,
        optimizer,
        (batch,),
        (targets,),
        _single(attn_mask),
        _single(label_mask),
        loss_fn,
    )


def accum_parallel_train_step(
    model,
    optimizer,
    batches,
    targets,
    attn_mask=None,
    label_mask=None,
    *,
    loss_fn=loss_fn,
):
    loss, grads = _parallel_update(
        model, optimizer, batches, targets, attn_mask, label_mask, loss_fn
    )
    return loss, grads, jax.vmap(compute_global_norm)(grads)
