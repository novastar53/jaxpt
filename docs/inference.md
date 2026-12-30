# Text generation

Start with `jaxpt.infer.generate_completions` and **disable the KV cache**.
It sends the entire growing sequence to the model on every step. For incremental
decoding, use the [cached loop](#decode-with-a-kv-cache) in the example.

## Run the example

From the repository root, use a Python 3.12.8 environment with the project's
development and platform dependencies (`make dev`). Run both commands to
compare the same prompt, weights and sampling seed.

```bash
python examples/generation_example.py --prompt Hello --new-tokens 4
python examples/generation_example.py --prompt Hello --new-tokens 4 --cached
```

The [example](../examples/generation_example.py) builds a one-layer
[SmolLM](../src/jaxpt/models/smol_lm.py) with random weights. Once dependencies
are installed, it needs no network access, checkpoint or GPU. Expect two
strings that start with `Hello` and contain four more characters. The random
suffixes demonstrate the mechanics of sampling. Use a trained checkpoint for
meaningful text.

The demo maps each printable ASCII character to one token and has a 64-token
context. Use `--num-completions`, `--temperature` and `--seed` to vary the
batch size, sampling distribution and random draws.

## Generate a batch in Python

Run this from the repository root. The prompt is part of each returned string.

```python
import jax

from examples.generation_example import PrintableASCII, build_model
from jaxpt.infer import generate_completions

model = build_model(use_cache=False)
enc = PrintableASCII()
prefix = "Hello"
key = jax.random.key(42)
texts = generate_completions(
    model,
    enc=enc,
    prefix=prefix,
    num_completions=2,
    max_length=len(enc.encode(prefix)) + 4,
    temperature=0.7,
    key=key,
)
print(texts)
```

- **Set the total length** with `max_length`, including the prompt.
  The helper truncates a longer prompt and stops at the length limit without
  checking for end-of-sequence tokens. Start with a nonempty prompt and keep
  the total within the model's context window.
- **Control sampling** with `temperature` and `key`. Each step samples from
  the 50 highest logits.
  Use a finite, positive temperature and a vocabulary of at least 50 tokens.
  For independent requests, split a master key with
  `key, request_key = jax.random.split(key)` and pass `request_key`.
  Omitting the key starts each call at seed 1337.
- **Pair the model with its tokenizer** when replacing the demo objects
  with a trained checkpoint. The tokenizer must provide
  `encode(text)` and `decode(ids)`. Omitting `enc` selects GPT-2 via tiktoken,
  which may download vocabulary files on first use. If the model vocabulary
  includes padding IDs, ensure only decodable IDs can be sampled.
- **Put the model in evaluation mode** with `model.eval()`. The helper calls
  `model(tokens, mask=None)` with integer tokens shaped `[batch, time]` and
  expects logits shaped `[batch, time, vocabulary]`. SmolLM supports this
  directly. For models such as `GPT` that only accept tokens, use an NNX
  adapter that accepts `mask=None`. If a model returns auxiliary losses,
  return just the logits from the adapter.

## Decode with a KV cache

[Grouped-query attention](../src/jaxpt/modules/attention.py) appends keys
and values for every input token. Sending the full prefix again duplicates
positions. Build a cache-enabled model and use the example's `generate_cached`
helper for an unpadded batch. This snippet continues the Python example above
and reuses its seed for comparison.

```python
from examples.generation_example import generate_cached

cached_model = build_model(use_cache=True)
texts = generate_cached(
    cached_model,
    enc=enc,
    prefix=prefix,
    num_completions=2,
    max_length=len(enc.encode(prefix)) + 4,
    temperature=0.7,
    key=jax.random.key(42),
)
print(texts)
```

The helper clears each layer's key and value caches, processes the prompt
once, then feeds back only the newest token. It keeps the full output in a
separate array for decoding and clears the caches again in `finally`. Keep
one batch per model instance at a time. The reset code assumes SmolLM's
`model.h[i].attn` layout.

## Restore Tiny MoE on a different device count

For Tiny MoE, Tiny MoE 2 and Tiny MoE 3, use the model configuration from
training and the absolute path to the model checkpoint directory. On CPU,
set `sdpa_implementation="xla"` if training used cuDNN. By default,
`from_checkpoint(path, rngs, config)` loads all weights on the default
device. To distribute them, pass the **destination** mesh explicitly.

```python
import jax
from flax import nnx
from jaxpt.models import Tiny_MoE_2

mesh = jax.sharding.Mesh(jax.devices(), ("devices",))
model = Tiny_MoE_2.from_checkpoint(path, nnx.Rngs(0), config, mesh=mesh)
model.eval(add_noise=False)
with mesh:
    logits, _, _ = model(token_ids)
```

For the default expert partition, the number of experts must be divisible
by the number of devices. Keep the mesh active during the forward pass.
The local and GCS checkpoint loaders also accept `mesh=` for these models.
The older `sharding=` argument supplies its mesh only. Each parameter uses
its own partition specification. Pass only one of these arguments.

## Troubleshoot older notebooks

The [Tiny MoE](../notebooks/eval_tiny_moe_kv_caching.ipynb) and
[SmolLM](../notebooks/eval_smol_lm_kv_caching.ipynb) notebooks use
`generate_completion_fast`. In [the current implementation](../src/jaxpt/infer.py),
both `generate_completion_fast` and `generate_completion_slow` pass the full
sequence each step. `generate_completions` calls the slow helper with no
explicit mask, and `generate` is a compatibility alias. For these helpers,
start with caching off even if an older cell enables it.

| Symptom | What to check |
| --- | --- |
| A JIT error mentions `functools.partial` | Use the public helper. The private `_generate_step(m, x, attn_mask, temperature, key)` returns a token column and an updated key. The outer loop owns the length limit. |
| The loop never reaches its target length | Append the token column to the output along axis 1. Measure that growing array, even when the next model input has length one. |
| Mask broadcasting or ambiguous truth-value error | Use `None` for unpadded prompts. The slow helper truth-tests explicit masks and the fast helper leaves their length unchanged. For padded inputs, manage the mask in a separate loop that matches the attention backend. |
| Results change after an unrelated prompt | Clear both caches in every layer before starting a new request, especially after changing the batch size. |
| A sharded run stalls at a rendezvous | Reproduce on one device with caching off. Check that all participants enter the same decoding steps with compatible batch shapes and shardings before enabling caching. |
