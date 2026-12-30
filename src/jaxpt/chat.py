"""Chat with a local SmolLM-135M ChatML checkpoint.

Run python -m jaxpt.chat --help for options.
"""

import argparse
import math
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from jaxpt.infer import ContextLengthError, generate_chat
from jaxpt.models import SmolLM, SmolLM_Config


def run_chat(
    model, tokenizer, *, temperature=0.2, top_k=50, max_new_tokens=256
):
    """Stream responses until the user exits or closes the input stream."""
    history = None
    key = jax.random.PRNGKey(1337)
    print("Type /reset to clear history or /exit to quit.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question == "/exit":
            return
        if question == "/reset":
            history = None
            print("History cleared.")
            continue
        if not question:
            continue

        key, turn_key = jax.random.split(key)
        try:
            history = generate_chat(
                model,
                enc=tokenizer,
                question=question,
                x_prev=history,
                format="chatml",
                temperature=temperature,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                key=turn_key,
            )
        except ContextLengthError:
            print(
                "Message too long for this conversation. Shorten it or use /reset."
            )
            continue
        if history.shape[1] >= model.config.block_size:
            print("Context full. Use /reset to start a new conversation.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Chat with a local SmolLM-135M ChatML checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to an Orbax model checkpoint directory (checkpoint-STEP.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        default="HuggingFaceTB/SmolLM-135M",
        help="Matching local tokenizer directory or Hugging Face ID (default: %(default)s)",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args(argv)
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive and finite")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_dir():
        parser.error(f"Checkpoint directory not found: {checkpoint}")

    from transformers import AutoTokenizer

    config = SmolLM_Config(
        dtype=jnp.bfloat16, vocab_size=49152, use_cache=False
    )
    try:
        model = SmolLM.from_checkpoint(checkpoint, nnx.Rngs(1337), config)
    except FileNotFoundError as exc:
        parser.error(f"Incomplete checkpoint at {checkpoint}: {exc}")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    run_chat(
        model,
        tokenizer,
        temperature=args.temperature,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
