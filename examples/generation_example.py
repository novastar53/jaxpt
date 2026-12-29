"""Generate text offline with a tiny, randomly initialized JaxPT SmolLM."""

import argparse
import math

import jax
import jax.numpy as jnp
from flax import nnx

from jaxpt.infer import generate_completions, top_k_sampling
from jaxpt.models import SmolLM, SmolLM_Config


class PrintableASCII:
    """Map space through tilde to 95 token IDs without a tokenizer download."""

    vocab_size = 95

    @staticmethod
    def encode(text):
        if not text or any(not " " <= char <= "~" for char in text):
            raise ValueError(
                "Use a nonempty prompt with printable ASCII characters."
            )
        return [ord(char) - 32 for char in text]

    @staticmethod
    def decode(ids):
        return "".join(chr(i + 32) for i in ids)


def build_model(use_cache=False):
    config = SmolLM_Config(
        vocab_size=PrintableASCII.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=4,
        n_kv_head=2,
        n_embed=32,
        n_mlp_hidden=64,
        use_cache=use_cache,
    )
    model = SmolLM(config, rngs=nnx.Rngs(0))
    model.eval()
    return model


def clear_cache(model):
    for block in model.h:
        block.attn.key_cache = None
        block.attn.value_cache = None


def generate_cached(
    model, *, enc, prefix, num_completions, max_length, temperature, key
):
    """Generate one independent batch on a cache-enabled SmolLM."""
    if not model.config.use_cache:
        raise ValueError("Build the model with use_cache=True.")
    prompt = jnp.array(enc.encode(prefix), dtype=jnp.int32)
    if not 0 < prompt.size <= max_length <= model.config.block_size:
        raise ValueError("Check the prompt length and model context limit.")

    tokens = jnp.tile(prompt, (num_completions, 1))
    clear_cache(model)
    try:
        # The first call fills the cache. Only new tokens enter it after that.
        inputs = tokens
        while tokens.shape[1] < max_length:
            logits = model(inputs, mask=None)[:, -1, :] / temperature
            next_token, key = top_k_sampling(logits, key, k=50)
            tokens = jnp.concatenate((tokens, next_token), axis=1)
            inputs = next_token
        return [enc.decode(row) for row in tokens.tolist()]
    finally:
        clear_cache(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--num-completions", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42, help="sampling seed")
    parser.add_argument(
        "--cached", action="store_true", help="decode with the KV cache"
    )
    args = parser.parse_args()

    enc = PrintableASCII()
    try:
        prompt_ids = enc.encode(args.prompt)
    except ValueError as error:
        parser.error(str(error))
    if args.new_tokens < 0 or args.num_completions < 1:
        parser.error("Use --new-tokens >= 0 and --num-completions >= 1.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Use a positive, finite temperature.")

    model = build_model(use_cache=args.cached)
    max_length = len(prompt_ids) + args.new_tokens
    if max_length > model.config.block_size:
        parser.error(
            f"Prompt and continuation must fit in {model.config.block_size} tokens."
        )

    generate = generate_cached if args.cached else generate_completions
    texts = generate(
        model,
        enc=enc,
        prefix=args.prompt,
        num_completions=args.num_completions,
        max_length=max_length,
        temperature=args.temperature,
        key=jax.random.key(args.seed),
    )
    print("Random weights. Each quoted result includes the prompt.")
    for i, text in enumerate(texts, start=1):
        print(f"{i}. {text!r}")


if __name__ == "__main__":
    main()
