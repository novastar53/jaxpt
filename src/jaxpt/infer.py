import sys
from functools import partial
from typing import Literal
import logging

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import tiktoken

from jaxpt.chatml import format_as_gpt4_chatml_and_tokenize


logger = logging.getLogger(__name__)


def top_k_sampling(logits, key, k=50):
    """
    Sample from top-k logits.
    """
    top_k_vals, top_k_indices = jax.lax.top_k(logits, k)
    key, subkey = jax.random.split(key)
    top_k_logit_idxs = jax.random.categorical(subkey, top_k_vals)
    top_k_logit_idxs = top_k_logit_idxs[..., None]
    sample_idxs = jnp.take_along_axis(top_k_indices, top_k_logit_idxs, axis=-1)
    return sample_idxs, key


@nnx.jit
def _generate_step(m, x, attn_mask, temperature, key):
    logits = m(x, mask=attn_mask) / temperature
    x_new = logits[:, -1, :]
    top_k_vals, top_k_indices = jax.lax.top_k(x_new, 50)
    key, subkey = jax.random.split(key)
    top_k_logit_idxs = jax.random.categorical(subkey, top_k_vals)
    top_k_logit_idxs = top_k_logit_idxs[..., None]
    sample_idxs = jnp.take_along_axis(top_k_indices, top_k_logit_idxs, axis=-1)
    return sample_idxs, key


def generate_completion_slow(
    model,
    enc=None,
    prefix="Hello, I'm a language model,",
    attn_mask: jax.Array | None = None,
    num_completions=8,
    max_length=20,
    temperature=0.2,
    key=None,
):
    if enc is None:
        enc = tiktoken.get_encoding("gpt2")
    if key is None:
        key = jax.random.PRNGKey(1337)

    tokens = enc.encode(prefix)
    tokens = jnp.array(tokens, dtype=jnp.int32)
    tokens = jnp.expand_dims(tokens, axis=0)
    x = jnp.tile(tokens, (num_completions, 1))
    while x.shape[1] < max_length:
        x_next, key = _generate_step(model, x, attn_mask, temperature, key)
        x = jnp.concatenate((x, x_next), axis=1)
        if attn_mask:
            attn_mask = jnp.concatenate(
                (attn_mask, jnp.ones((attn_mask.shape[0], 1), dtype=jnp.bool)),
                axis=1,
            )
    output = []
    for i in range(num_completions):
        tokens = x[i, :max_length].tolist()
        decoded = enc.decode(tokens)
        output.append(decoded)
    return output


def generate_completion_fast(
    model,
    enc=None,
    prefix="Hello, I'm a language model,",
    attn_mask: jax.Array | None = None,
    num_completions=8,
    max_length=20,
    temperature=0.2,
    key=None,
):
    if enc is None:
        enc = tiktoken.get_encoding("gpt2")
    if key is None:
        key = jax.random.PRNGKey(1337)

    tokens = enc.encode(prefix)
    tokens = jnp.array(tokens, dtype=jnp.int32)
    tokens = jnp.expand_dims(tokens, axis=0)
    x = jnp.tile(tokens, (num_completions, 1))
    while x.shape[1] < max_length:
        x_next, key = _generate_step(model, x, attn_mask, temperature, key)
        x = jnp.concatenate((x, x_next), axis=1)
    output = []
    for i in range(num_completions):
        tokens = x[i, :max_length].tolist()
        decoded = enc.decode(tokens)
        output.append(decoded)
    return output


def generate_completions(
    model,
    enc=None,
    prefix="Hello, I'm a language model,",
    num_completions=8,
    max_length=20,
    temperature=0.2,
    key=None,
):
    """
    Generate multiple completions using slow but robust generation method.
    This is the recommended function for most use cases.

    Args:
        model: The model to use for generation
        enc: Tokenizer/encoder (defaults to gpt2 tiktoken)
        prefix: Starting text to complete
        num_completions: Number of completions to generate
        max_length: Maximum length of generated sequence
        temperature: Sampling temperature (lower = more deterministic)
        key: JAX random key

    Returns:
        List of generated completions
    """
    return generate_completion_slow(
        model=model,
        enc=enc,
        prefix=prefix,
        attn_mask=None,
        num_completions=num_completions,
        max_length=max_length,
        temperature=temperature,
        key=key,
    )


def generate(
    model,
    enc=None,
    prefix="Hello, I'm a language model,",
    num_completions=8,
    max_length=20,
    temperature=0.2,
    key=None,
):
    """
    Alias for generate_completions for backward compatibility.
    """
    return generate_completions(
        model=model,
        enc=enc,
        prefix=prefix,
        num_completions=num_completions,
        max_length=max_length,
        temperature=temperature,
        key=key,
    )


class ContextLengthError(ValueError):
    """The current conversation cannot fit in the model's context window."""


def generate_chat(
    model,
    x_prev=None,
    enc=None,
    system_prompt="You are a helpful assistant.",
    question="What is photosynthesis?",
    format: Literal["chatml", "completion"] = "completion",
    stop_tokens=("<|im_end|>",),
    temperature=0.2,
    top_k=50,
    key=None,
    logger=logger,
    max_new_tokens=256,
):
    """Stream one answer and return (1, T) history for the next turn.

    The sampling budget includes stop tokens. ChatML reserves context space
    for the assistant's closing delimiter, which is never printed.
    """
    if enc is None:
        enc = tiktoken.get_encoding("gpt2")
    if key is None:
        key = jax.random.PRNGKey(1337)
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")

    def encode_marker(text):
        if isinstance(enc, tiktoken.Encoding):
            return enc.encode(text, allowed_special="all")
        if hasattr(enc, "all_special_ids"):
            return enc.encode(text, add_special_tokens=False)
        return enc.encode(text)

    stops = {tuple(encode_marker(s)) for s in stop_tokens}
    stops.discard(())
    for attr in ("eos_token_id", "eot_token"):
        token = getattr(enc, attr, None)
        if token is not None:
            stops.add((token,))
    prefixes = {s[:i] for s in stops for i in range(1, len(s))}

    closing = []
    if format == "chatml":
        prompt = format_as_gpt4_chatml_and_tokenize(
            tokenizer=enc,
            system_prompt=system_prompt,
            question=question,
            start=x_prev is None,
            logger=logger,
        )
        closing = encode_marker("<|im_end|>\n")
    else:
        prompt = enc.encode(question)

    x = jnp.asarray(prompt, dtype=jnp.int32)[None, :]
    if x_prev is not None:
        x = jnp.concatenate((x_prev, x), axis=1)
    logger.debug("Context length: %d", x.shape[1])
    block_size = getattr(getattr(model, "config", None), "block_size", None)
    if block_size is not None:
        remaining = block_size - x.shape[1] - len(closing)
        if remaining < 0:
            raise ContextLengthError(
                "Chat history and prompt exceed model block_size"
            )
        max_new_tokens = min(max_new_tokens, remaining)

    # Delay printing only the suffix that could still become a stop sequence.
    pending = ()
    undecoded = []
    stops = sorted(stops, key=len, reverse=True)
    print("Model: ", end="", flush=True)
    try:
        for _ in range(max_new_tokens):
            logits = model(x)[:, -1, :] / temperature
            x_next, key = top_k_sampling(
                logits, key, k=min(top_k, logits.shape[-1])
            )
            x = jnp.concatenate((x, x_next), axis=1)
            pending += (int(x_next[0, 0]),)
            match = next((s for s in stops if pending[-len(s) :] == s), None)
            if match:
                x = x[:, : -len(match)]
                pending = pending[: -len(match)]
                break
            while pending and pending not in prefixes:
                undecoded.append(pending[0])
                pending = pending[1:]
            if undecoded:
                # Byte-level tokenizers can split one UTF-8 character across tokens.
                text = enc.decode(undecoded)
                if not text.endswith("\ufffd"):
                    print(text, end="", flush=True)
                    undecoded.clear()
    except KeyboardInterrupt:
        pass
    undecoded.extend(pending)
    if undecoded:
        print(enc.decode(undecoded), end="")
    print("\n")
    if closing:
        x = jnp.concatenate(
            (x, jnp.asarray(closing, dtype=x.dtype)[None, :]), axis=1
        )
    return x
