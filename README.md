# MiniGPT

A small GPT-style (decoder-only) transformer built from scratch in PyTorch. Train it on any text file, then generate new text in the style of that data.

>Goal: build, train, and talk to your own transformer while understanding every line.

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Training](#training)
- [Generating Text](#generating-text)
- [Web Demo](#web-demo)
- [Coding Assistant](#coding-assistant)
- [Model Configurations](#model-configurations)
- [Results](#results)
- [Qwen Coder fine-tuning experiment](#qwen-coder-fine-tuning-experiment)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Troubleshooting](#troubleshooting)
- [References](#references)
- [License](#license)

## Features

- Causal multi-head self-attention, MLP, residual connections, and pre-LayerNorm, all written by hand
- Character-level tokenizer and optional byte-level BPE tokenizer
- Config-driven model sizes: `tiny`, `small`, `medium`
- Training loop with AdamW, warmup + cosine LR schedule, gradient clipping, mixed precision, and gradient accumulation
- Checkpointing and resume, so it works on free Colab/Kaggle sessions
- Text generation with temperature, top-k, and top-p sampling
- KV-cached generation, optional RoPE/RMSNorm variants, and a Gradio demo
- Test suite covering shapes, causality, tokenizer, and overfitting a single batch

## How It Works

```
text -> tokenizer -> token ids
     -> token embedding + positional embedding
     -> N x [ LayerNorm -> Causal Self-Attention -> + residual
              LayerNorm -> MLP                   -> + residual ]
     -> LayerNorm -> linear head -> next-token probabilities
```

The model is trained to predict the next token at every position. At generation time it repeatedly samples a token, appends it to the context, and continues.

See [`architecture.md`](architecture.md) for the full design.

## Project Structure

```
minigpt/
├── README.md
├── architecture.md
├── TRD.md
├── PRT.md
├── requirements.txt
├── configs/            # tiny, tiny_bpe, small, medium
├── data/
│   ├── raw/            # put your .txt here
│   └── processed/      # train.bin, val.bin, tokenizer.json
├── minigpt/
│   ├── config.py
│   ├── tokenizer.py
│   ├── dataset.py
│   ├── model/          # attention.py, mlp.py, block.py, gpt.py, bigram.py
│   ├── generation.py   # shared sampling and KV-cache generation
│   ├── norms.py        # optional RMSNorm
│   ├── rotary.py       # optional RoPE helper
│   ├── train.py
│   ├── evaluate.py
│   ├── generate.py
│   └── utils.py
├── scripts/            # data prep, plots, ablations, benchmarks, HF export
├── app.py              # optional Gradio demo
├── tests/
├── notebooks/
├── results/            # measured results and PRT feature status
├── .github/workflows/  # CPU CI
└── checkpoints/        # saved models (git-ignored)
```

## Quickstart

### 1. Requirements

- Python 3.10+
- PyTorch 2.2+
- Optional: an NVIDIA GPU (the `tiny` config runs on CPU)

### 2. Install

```bash
git clone https://github.com/DHARAV-9/MiniGPT.git
cd MiniGPT

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Optional tokenizer, demo, and export dependencies:

```bash
pip install -e '.[bpe,demo,export]'
```

### 3. Get data

Any plain UTF-8 text file works. For a quick start, use TinyShakespeare:

```bash
mkdir -p data/raw
curl -o data/raw/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

### 4. Prepare data

```bash
python scripts/prepare_data.py --input data/raw/input.txt --tokenizer char
```

This splits the text 90/10 into train and validation sets, fits the vocabulary on
the training split only, and writes `data/processed/`.

To use byte-level BPE, install the `bpe` extra and prepare into a separate directory:

```bash
python scripts/prepare_data.py --input data/raw/input.txt --tokenizer bpe \
  --vocab_size 4096 --out_dir data/processed_bpe
python -m minigpt.train --config configs/tiny_bpe.yaml
```

Select that directory and tokenizer in a config, for example `configs/tiny_bpe.yaml`.

### 5. Train

```bash
python -m minigpt.train --config configs/small.yaml
```

### 6. Generate

```bash
python -m minigpt.generate \
  --checkpoint checkpoints/best.pt \
  --prompt "ROMEO:" \
  --max_new_tokens 300 \
  --temperature 0.8 \
  --top_k 40
```

Evaluate a checkpoint:

```bash
python -m minigpt.evaluate --checkpoint checkpoints/best.pt --split val
```

## Training

Training is controlled by a YAML config. Key settings:

| Setting | Meaning | Default (`small`) |
| `block_size` | Context length in tokens | 256 |
| `n_layer` | Number of transformer blocks | 6 |
| `n_head` | Attention heads per block | 6 |
| `n_embd` | Embedding dimension | 384 |
| `dropout` | Dropout rate | 0.2 |
| `batch_size` | Sequences per step | 64 |
| `learning_rate` | Peak learning rate | 3e-4 |
| `max_steps` | Total training steps | 5000 |
| `dtype` | `float32`, `float16`, or `bfloat16` | `bfloat16` |

**Resume from a checkpoint:**

```bash
python -m minigpt.train --config configs/small.yaml --resume checkpoints/last.pt
```

**Low on GPU memory?** Lower `batch_size` and raise `grad_accum_steps` to keep the same effective batch size.

During training you will see train and validation loss, plus a short generated sample at each evaluation.

### Using Google Colab

1. Upload the repo or clone it in a notebook cell.
2. Switch the runtime to GPU (Runtime > Change runtime type).
3. Run the Quickstart commands in cells prefixed with `!`.
4. Save checkpoints to Google Drive so a disconnect does not lose progress.

## Generating Text

| Flag | Description | Typical value |
| `--prompt` | Starting text | `"ROMEO:"` |
| `--max_new_tokens` | Number of tokens to generate | 300 |
| `--temperature` | Lower = safer, higher = more random (0 = greedy) | 0.7 to 1.0 |
| `--top_k` | Sample only from the k most likely tokens | 40 |
| `--top_p` | Nucleus sampling threshold | 0.9 to 1.0 |
| `--seed` | For reproducible output | 1337 |

### Web demo

Install the demo extra, then run the Gradio app. It lists `.pt` files in
`checkpoints/` for the checkpoint dropdown.

```bash
pip install -e '.[demo]'
python app.py
```

## Model Configurations

| Config | Layers | Heads | d_model | Context | Params | Hardware |
| `tiny` | 4 | 4 | 128 | 128 | ~0.8M | CPU or laptop |
| `small` | 6 | 6 | 384 | 256 | ~10.7M | Colab T4 / consumer GPU |
| `medium` | 12 | 12 | 768 | 512 | ~85M | 16 to 24 GB GPU |

## Results

Measured locally on TinyShakespeare with the `tiny` config (CPU only; MPS and CUDA
were unavailable). This is a 2,000-step fallback run, not the requested full `small`
run; see [`results/RESULTS.md`](results/RESULTS.md) for the hardware, training time,
ablation measurements, tokenizer comparison, and generated samples. Char and BPE
token losses use different token units; compare bits-per-character instead.

| Config | Dataset | Steps | Train loss | Val loss | Perplexity |
|---|---|---:|---:|---:|---:|
| tiny | TinyShakespeare (char) | 2,000 | 1.8108 | 1.9239 | 6.8475 |
| tiny-bpe | TinyShakespeare (BPE) | 2,000 | 4.1058 | 4.5750 | 97.0258 |

Validation bits per character over 100 batches: **2.7882 (char)** and **2.2738
(BPE)**. Token-level losses and perplexities are not directly comparable.

### Knowledge distillation

The optional distillation pipeline uses open-weight Hugging Face teachers. The
default teacher is [`distilbert/distilgpt2`](https://huggingface.co/distilbert/distilgpt2),
whose model card declares Apache 2.0. The data generator checks Hub license metadata
against its allowlist and records the model revision, license, and sampling settings
with each response. It supports response-only sequence training and top-k cached
logit distillation; logit mode requires an identical teacher/student tokenizer.
Install the extra with `pip install -e '.[distill]'`.

```bash
python scripts/generate_teacher_data.py --prompts data/distill/prompts.txt
python -m minigpt.distill --config configs/distill_sequence.yaml
python scripts/evaluate_distillation.py \
  --config configs/distill_sequence.yaml \
  --baseline checkpoints/distill_sequence/baseline.pt \
  --distilled checkpoints/distill_sequence/student.pt
```

The measured CPU run, teacher license note, and evaluation limitations are in
[`results/RESULTS.md`](results/RESULTS.md). This small sequence run is a pipeline
demonstration, not a general quality benchmark.

### Qwen Coder fine-tuning experiment

Stage 7 now targets `Qwen/Qwen2.5-Coder-7B-Instruct` (7.61B, Apache 2.0) with
code-specific SFT and measured coding/refusal/capability release gates. The license
text and current candidate review are in [`DATA_SOURCES.md`](DATA_SOURCES.md). The
base-candidate HumanEval/MBPP sample and fine-tune have **not** run: this host has no
CUDA/MPS backend, candidate weights, or authenticated inference provider. See
[`results/RESULTS.md`](results/RESULTS.md) and [`MODEL_CARD.md`](MODEL_CARD.md); no
fine-tuned quality numbers are claimed.

On a CUDA T4 or larger NVIDIA GPU, prepare a Linux no-network sandbox and run:

```bash
pip install -e '.[finetune]'
apt-get update && apt-get install -y bubblewrap
python scripts/sample_candidate_models.py --limit 5
python scripts/build_code_sft_data.py --config configs/finetune_qwen_coder.yaml
python -m minigpt.finetune_hf --config configs/finetune_qwen_coder.yaml
python scripts/eval_model.py \
  --config configs/finetune_qwen_coder.yaml \
  --adapter checkpoints/qwen25-coder-reduced-overrefusal/adapter \
  --4bit
python scripts/merge_lora.py \
  --adapter checkpoints/qwen25-coder-reduced-overrefusal/adapter \
  --evaluation results/qwen_coder-evaluation.json \
  --output-dir artifacts/qwen-coder-reduced-overrefusal
python scripts/push_to_hub.py \
  --model-dir artifacts/qwen-coder-reduced-overrefusal \
  --repo-id YOUR_ACCOUNT/qwen-coder-reduced-overrefusal \
  --evaluation results/qwen_coder-evaluation.json \
  --dry-run
```

The data builder reports filter counts and keeps test-bearing solutions only when
all provided tests pass in a CPU/memory/timeout-limited, no-network subprocess. The
evaluation command exits nonzero if code pass@1 falls below base, harmless refusal
does not fall, any hard-line refusal category drops below its configured floor, or
MMLU/GSM8K regress beyond the configured margin. Review those measured results before
considering release. The Hub command previews files by default; publication requires
explicit `--upload --confirm-upload` flags and is not authorized by this README.

### Stage 7.5 behavior specification

The shared prompt is in `configs/system_prompt.txt` and is used by chat and SFT.
Programmatic rule examples and held-out verifier cases are built with:

```bash
python scripts/build_behavior_data.py
```

On Apple Silicon with Metal available, train and evaluate the behavior adapter with:

```bash
python -m mlx_lm lora -c configs/finetune_behavior_mlx.yaml --train
python scripts/eval_behavior.py
```

The MLX config uses 4-bit Qwen weights, LoRA rank 8, gradient checkpointing, and
assistant-only loss masking. Evaluation reports each behavior rule with and without
the system prompt, plus a heuristic refusal rate on the small Stage 7 safety set.
HumanEval/MBPP regression still requires a functioning no-network code sandbox.
See [`DATA_SOURCES.md`](DATA_SOURCES.md), [`MODEL_CARD.md`](MODEL_CARD.md), and
[`results/RESULTS.md`](results/RESULTS.md) for provenance and measured status.

**Loss curve:**

![Tiny config train and validation loss](docs/loss_curve.png)

**Sample output** at `temperature=0.8`, `top_k=40`:

```
ROMEO:
I it you--usen you sue doo-morrit thee
They a shall he had the'e more my moseld.

MENEE O:
Nome of the compe the cordy: yell my may be me
This geart and you, me not and is of of You mides
```

Tiny did not reach the small-config validation-loss target. The full small run was
not performed because this environment has no GPU.

## Testing

```bash
pytest -q
```

The suite checks:

- Tokenizer round-trip (`decode(encode(s)) == s`)
- Output shapes for different batch and sequence sizes
- **Causality:** changing a future token does not change earlier outputs
- Manual attention matches PyTorch's `scaled_dot_product_attention`
- Initial loss is close to `ln(vocab_size)`
- The model can overfit a single small batch
- Checkpoint save, resume, and evaluation
- BPE training and serialization
- Cached/uncached greedy generation parity
- Optional RoPE/RMSNorm shape and causality checks

Run these before any long training job. They catch most wiring bugs early.

## Roadmap

- [x] Project design docs
- [x] Data pipeline and character tokenizer
- [x] Bigram baseline
- [x] Transformer model (attention, MLP, blocks, GPT)
- [x] Training loop, checkpointing, evaluation
- [x] Generation CLI
- [x] Test suite and measured results report
- [x] BPE tokenizer
- [x] Mixed precision and fused attention (SDPA; GPU run still unverified here)
- [x] Ablation experiments (layers, heads, context, dropout, width)
- [x] Gradio web demo
- [x] KV cache for fast inference
- [x] RoPE and RMSNorm
- [x] LoRA/QLoRA SFT pipeline (implemented; training/evaluation pending CUDA run)
- [x] Hugging Face export

## Documentation

| File | Contents |
| [`architecture.md`](architecture.md) | Model design, data flow, components, repo layout |
| [`TRD.md`](TRD.md) | Technical requirements, hyperparameters, testing, acceptance criteria |
| [`PRT.md`](PRT.md) | Product requirements, user stories, scope, metrics |
| [`results/RESULTS.md`](results/RESULTS.md) | Measured runs, fair tokenizer comparison, ablations, samples |
| [`results/FEATURE_STATUS.md`](results/FEATURE_STATUS.md) | PRT feature completion and limitations |



## Troubleshooting

| Problem | Likely fix |

| `CUDA out of memory` | Lower `batch_size` or `block_size`; raise `grad_accum_steps`; use the `tiny` config |
| Loss is `nan` | Lower `learning_rate`, keep gradient clipping on, try `float32` to isolate the issue |
| Loss stuck near `ln(vocab_size)` (about 4.17 for 65 characters) | Learning rate too low or a bug in the data/targets; run the overfit-one-batch test |
| Validation loss rises while train loss falls | Overfitting: raise dropout, add data, or stop earlier |
| Very slow on CPU | Use `tiny`, shrink `block_size`, or use a free Colab GPU |
| `n_embd must be divisible by n_head` | Change one of the two values in your config |
| Garbled output | Train longer, or lower `temperature` and set `top_k` |


## References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (video) and the [nanoGPT](https://github.com/karpathy/nanoGPT) repository
- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/)


## License

MIT License. See [LICENSE](LICENSE) for details.

## Coding Assistant

Stage 8 adds streaming chat and a bounded run-and-fix agent around the Stage 7 Hugging
Face model. Install the model-serving and UI dependencies, then launch Gradio:

```bash
pip install -e '.[finetune,demo,mlx]'
python coding_app.py
```

The app loads the configured Qwen base model on first use and attaches the configured
LoRA adapter if its path exists. It uses CUDA 4-bit inference on NVIDIA hosts and
`mlx-lm` with the Apache-2.0 4-bit Apple Silicon conversion on Macs. The MLX weights
download on first use if they are not cached. Chat renders
fenced code as Markdown. In **Run and fix** mode, generated Python executes only
inside `minigpt.code_sandbox`; that runner requires Linux `bubblewrap` (recommended)
or a permitted macOS `sandbox-exec` profile and fails closed if neither works. Each
attempt, stdout, and stderr is shown in the run log. The sandbox limits CPU time,
memory, wall time, output file size, and file descriptors, and disables networking.
The chat input accepts up to 250,000 characters and preserves multi-turn Gradio
history. The default prompt budget is 32,768 tokens; it rejects larger prompts with
a clear message instead of silently truncating them. Adjust `model.max_input_tokens`
in `configs/coding_assistant.yaml` for a different memory/context tradeoff.

The terminal interface supports interactive chat, `/run <task>`, and one-shot prompts:

```bash
python scripts/coding_assistant.py
python scripts/coding_assistant.py --prompt "Write a Python CSV summary" --agent
```

The paired HumanEval/MBPP benchmark compares one greedy candidate against the
run-and-fix loop on a reproducible sample and writes measured counts and gains:

```bash
python scripts/benchmark_run_fix.py --limit 10 --iterations 3 \
  --output results/run_fix_benchmark.json
```

The benchmark requires CUDA 4-bit inference and a working no-network sandbox. Stage 7
has not yet produced a fine-tuned adapter on this project host, so it uses the
configured base model unless an adapter is available. Results are recorded in
[`results/RESULTS.md`](results/RESULTS.md) only after an actual benchmark run.

## Acknowledgments

Inspired by Andrej Karpathy's educational work on nanoGPT and the many open-source transformer tutorials that make projects like this possible.
