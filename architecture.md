# MiniGPT Architecture

MiniGPT is a decoder-only next-token language model implemented with PyTorch.
The implementation is intentionally small and config-driven so each component can
be inspected and tested independently.

## Data flow

```text
UTF-8 text -> train/validation split -> tokenizer -> uint16 token IDs
token IDs [B, T] -> token embeddings (+ learned positions unless RoPE is enabled)
-> N x [pre-norm causal self-attention + residual, pre-norm MLP + residual]
-> final normalization -> vocabulary logits [B, T, V]
```

The character tokenizer is dependency-free. The optional byte-level BPE tokenizer
uses Hugging Face `tokenizers` and is fit only on the training split. Both save
vocabulary state as JSON and encode data to memory-mapped `uint16` binaries.

## Model components

- `CausalSelfAttention` projects Q, K, and V together, applies a causal mask in the
  manual path, and offers PyTorch SDPA. SDPA is the default; `use_sdpa: false`
  selects manual attention.
- `FeedForward` expands channels by four, applies GELU, projects back, and drops out.
- `TransformerBlock` uses pre-normalization and residual connections.
- `GPT` combines token and optional learned positional embeddings, blocks, final
  normalization, and a tied or separate language-model head.
- Optional `use_rope` and `use_rmsnorm` config flags select rotary position
  embeddings and RMSNorm. KV caching is used by generation by default and can be
  disabled with `use_cache=False`.
- `BigramLanguageModel` is a next-token baseline with the same training interface.

## Configuration and training

`GPTConfig`, `TrainConfig`, `DataConfig`, and `SampleConfig` are loaded from YAML.
The trainer uses AdamW with decay on matrix parameters, warmup followed by cosine
decay, gradient accumulation and clipping, optional autocast, periodic loss
evaluation, CSV metrics, and resumable checkpoints. CUDA training defaults to
SDPA; the `small` YAML config selects bfloat16 autocast.

## Repository layout

```text
configs/                  tiny, small, medium, and tiny BPE YAML configs
data/raw/                 input UTF-8 text (ignored by git)
data/processed/           uint16 data, tokenizer, metadata (ignored by git)
minigpt/config.py         validated dataclasses and YAML loading
minigpt/tokenizer.py      character and optional byte-level BPE tokenizers
minigpt/dataset.py        memory-mapped data and seeded batch sampling
minigpt/model/            attention, MLP, block, GPT, and bigram baseline
minigpt/generation.py     shared sampling and cache-aware generation
minigpt/norms.py          optional RMSNorm
minigpt/rotary.py         optional RoPE helper
minigpt/train.py          training, evaluation loop, checkpoints, resume
minigpt/evaluate.py       loss, perplexity, and bits-per-character CLI
minigpt/generate.py       command-line generation
scripts/                  data preparation, plots, ablations, benchmarks, export
app.py                    optional Gradio generation demo
tests/                    tokenizer, data, model, training, and integration tests
results/                  measured training and ablation report
```

## Generation and cache behavior

Generation crops inputs to the configured context length. Greedy decoding uses
`temperature=0`. Sampling supports top-k and top-p. KV caching stores per-layer
keys and values and recomputes the last context window when it reaches the configured
block size, preserving parity with learned positions and RoPE.
