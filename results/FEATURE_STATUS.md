# PRT Feature Status

| ID | Status | Evidence |
|---|---|---|
| F-1 | DONE | [`scripts/prepare_data.py`](../scripts/prepare_data.py), [`minigpt/dataset.py`](../minigpt/dataset.py) |
| F-2 | DONE | [`minigpt/tokenizer.py`](../minigpt/tokenizer.py), [`tests/test_tokenizer.py`](../tests/test_tokenizer.py) |
| F-3 | DONE | [`minigpt/model/`](../minigpt/model/) and model shape/causality/attention tests |
| F-4 | DONE | [`minigpt/train.py`](../minigpt/train.py), [`minigpt/evaluate.py`](../minigpt/evaluate.py) |
| F-5 | DONE | Resume restores optimizer, RNG, and batch-sampler state; exact CPU continuation is tested in [`tests/test_train_evaluate.py`](../tests/test_train_evaluate.py) |
| F-6 | DONE | [`minigpt/generate.py`](../minigpt/generate.py), including prompt files and interactive mode |
| F-7 | DONE | [`configs/`](../configs/) contains tiny, small, medium, and tiny BPE presets |
| F-8 | DONE | [`tests/`](../tests/) covers tokenizer, data, model, generation, resume, variants, app, and export |
| F-9 | DONE | [`README.md`](../README.md), [`architecture.md`](../architecture.md), [`TRD.md`](../TRD.md), [`PRT.md`](../PRT.md) |
| F-10 | DONE | [`RESULTS.md`](RESULTS.md), [`loss_curve.png`](../docs/loss_curve.png), [`ablations.csv`](ablations.csv), measured sample outputs |
| F-11 | DONE | BPE uses `tokenizers`, splits before fitting, targets 4,096 tokens; [`tiny_bpe.yaml`](../configs/tiny_bpe.yaml) and tokenizer tests |
| F-12 | PARTIAL | SDPA defaults on and CUDA bfloat16/fp16 autocast paths are implemented. No GPU was available to verify GPU execution or benchmark GPU throughput; see [`RESULTS.md`](RESULTS.md). |
| F-13 | DONE | Equal-budget one-factor ablations in [`scripts/run_ablations.py`](../scripts/run_ablations.py) and [`ablations.csv`](ablations.csv) |
| F-14 | DONE | [`app.py`](../app.py) provides the Gradio demo and [`tests/test_app.py`](../tests/test_app.py) builds it |
| F-15 | DONE | KV cache is enabled in generation by default; parity test and [`scripts/benchmark_generation.py`](../scripts/benchmark_generation.py) |
| F-16 | DONE | `use_rope` and `use_rmsnorm` config flags with variant shape/causality/cache tests |
| F-17 | SKIPPED | LoRA fine-tuning was outside the requested Stage 5 build list and is not implemented. |
| F-18 | PARTIAL | [`scripts/export_hf.py`](../scripts/export_hf.py) exports local GPT-2 weights and a card template; no model was published to the Hub. |

## Known limitations

- No CUDA or MPS device was available. The full small preset and GPU mixed-precision
  throughput were not measured. Tiny and tiny BPE runs are documented in
  [`RESULTS.md`](RESULTS.md).
- Ablations ran for 30 steps each, so their loss differences describe early training
  only.
- HF export currently supports learned positional embeddings and LayerNorm. RoPE or
  RMSNorm checkpoints are rejected with a clear error.
- LoRA fine-tuning is not included.
