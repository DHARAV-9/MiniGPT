# MiniGPT Stage 4–5 Results

## Stage 8: coding assistant run-and-fix

The Stage 8 CLI and Gradio app are implemented in `scripts/coding_assistant.py` and
`coding_app.py`. They stream chat responses, show fenced code as Markdown, and expose
a bounded Python run-and-fix loop with per-attempt output. The runner fails closed
without a working no-network OS sandbox.

The interactive chat path was verified end-to-end through the local Gradio API on an
Apple Silicon Mac using `mlx-lm` 0.32.2 and the 4-bit MLX conversion of the Qwen coder
base. A prompt asking the model's name returned: “I am Qwen, a large language model
created by Alibaba Cloud.” The 4.28 GB quantized model is cached locally. The Stage 7
fine-tuned adapter is still absent, so this response came from the base model.
The UI's Gradio list-of-text-block history format was normalized after a follow-up
turn exposed a string/list concatenation error. Multi-turn recall then succeeded
(`What is my project called?` → `Your project is called MiniGPT.`). A 53,037-character
prompt was also summarized successfully; the configured input budget is 32,768 tokens
with rejection (not silent truncation) above that limit.

**HumanEval/MBPP comparison: not measured.** The local macOS sandbox remains blocked
by the outer environment's permission boundary, and the benchmark script requires a
working no-network sandbox plus CUDA inference on Linux. No pass@1 values or gains are
reported. Run `scripts/benchmark_run_fix.py` on a CUDA Linux host with bubblewrap and
model weights; it writes paired baseline/run-and-fix counts to
`results/run_fix_benchmark.json`.

## Stage 7: Qwen Coder reduced-over-refusal fine-tune

### Candidate and license review

The chosen base is `Qwen/Qwen2.5-Coder-7B-Instruct` (7.61B, Apache 2.0), subject
to a real candidate coding sample and final evaluation before release. The model card
reports its size/context/license but links coding results separately without plain
HumanEval/MBPP pass@1 figures. Other verified candidates and derivative-release terms
are compared in [`../DATA_SOURCES.md`](../DATA_SOURCES.md). The complete Apache 2.0
license is [`../model_assets/QWEN_APACHE-2.0-LICENSE.txt`](../model_assets/QWEN_APACHE-2.0-LICENSE.txt).

### Run status and measurements

No candidate HumanEval/MBPP sample, code-dataset build, fine-tuning, base-versus-
fine-tuned evaluation, merge, or upload was run. This host is an arm64 Apple M4 Pro
with PyTorch 2.15.0; CUDA and MPS are unavailable, no candidate weights are cached,
and no authenticated inference provider is configured. The OS sandbox call also fails
under the outer environment's permission boundary, so code examples with tests cannot
be verified here. Accordingly there are **no measured Stage 7 model-quality numbers**.
The model card labels each requested metric as not measured; nothing is inferred from
published benchmark claims.

The repo includes the TACO stream/filter pipeline, deterministic train/eval split,
OS-sandboxed Python syntax/test checks, QLoRA trainer, candidate sample script,
HumanEval/MBPP + refusal + MMLU/GSM8K evaluation and release gates, safetensors merge,
and dry-run-only Hub uploader. Generated data and model metrics are not claimed.

The target is a 16 GB CUDA T4 with 4-bit NF4 loading, sequence length 2,048,
microbatch 1, gradient accumulation 16, and gradient checkpointing. Install
`bubblewrap` in the Linux runtime so tested code runs in a no-network namespace.
The exact setup, training, evaluation and merge commands are in the README's
"Qwen Coder fine-tuning experiment" section. Candidate sample output must be reviewed
before relying on the base selection. The optional DPO round was not implemented.

## Stage 6: knowledge distillation

The teacher was `distilbert/distilgpt2`, revision
`2290a62682d06624634c1f46a6ad5be0f47f38aa`. Its Hugging Face model card declares
Apache 2.0 ([model card](https://huggingface.co/distilbert/distilgpt2)). The data
generator verified that license against Hub metadata and wrote the teacher ID,
license, revision, and generation settings into each JSONL record. No closed API was
used. Sampling used temperature 0.8, top-k 40, top-p 0.95, and 32 maximum new tokens.
Of 60 Tiny Shakespeare continuation prompts, 52 responses passed empty, length,
looping, and duplicate filters.

Sequence-mode MiniGPT training used a 4,096-token BPE tokenizer, 100 optimizer steps,
45 training responses, 7 held-out responses, and CPU. Training took 1.52 seconds on
an arm64 Apple M4 Pro with PyTorch 2.15.0; CUDA and MPS were unavailable.

| Model | Held-out response loss | Perplexity | Exact match |
|---|---:|---:|---|
| Baseline MiniGPT (initial weights) | 8.3532 | 4,243.82 | Not applicable |
| Sequence-distilled MiniGPT | 6.4540 | 635.24 | Not applicable |
| DistilGPT2 teacher | 2.8216 | 16.80 | Not applicable |

The student loss and perplexity use the student's 4,096-token BPE vocabulary. The
teacher metrics use its GPT-2 tokenizer and are therefore not directly comparable;
the table records each model's measured response-token cross entropy in its own token
space. There are no reference answers, so task accuracy/exact match does not apply.
The validation set has only 7 synthetic continuation prompts and the student was
trained for 100 steps; these measurements verify the pipeline and loss masking, not
generalization or quality. The distilled student's held-out loss improved versus its
initial weights, while the teacher remained substantially lower in its own token
space. Detailed measurements are in [`distillation.csv`](distillation.csv), and the
run metadata is stored with the ignored checkpoint artifacts under
`checkpoints/distill_sequence_cpu/`.

The logit mode implements temperature-scaled KL over cached teacher top-k logits plus
response-only CE and checks exact tokenizer vocabulary/ID equality before training.
The included logit configuration expects the generated teacher tokenizer file. The
one-step logit smoke run used top-k 32, alpha 0.7, and temperature 2.0. Its recorded
validation loss decreased from 10.8204 at initialization to 10.7210 after the step;
the run metadata recorded `mps` as its device. This is only a code-path check. The HF
LoRA student option is implemented but was not run. This experiment does not measure
bits per character or human preference.

## Training run

CUDA and MPS were unavailable, so I ran the complete `tiny` preset on CPU. The
TinyShakespeare text was prepared with the existing character tokenizer and 90/10
split. Training used seed 1337, 2,000 optimizer steps, the tiny YAML batch size,
context length, AdamW settings, linear warmup, cosine decay, gradient clipping, and
the configured evaluation interval. The fallback run was executed with a temporary
inline driver because the reusable Stage 3 `minigpt.train` module has not been added.

| Model | Dataset | Steps | Final train loss | Final validation loss | Perplexity | Elapsed | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| tiny | TinyShakespeare, char | 2,000 | 1.810759 | 1.923876 | 6.847450 | 153.277 s | 53,445.60 tokens/s |

Hardware was an Apple M4 Pro MacBook Pro, arm64, running PyTorch 2.15.0 on CPU.
CUDA and MPS were both unavailable. Throughput is total training tokens
(`2000 × 32 × 128`) divided by elapsed wall-clock time, including periodic
validation.

At the time of the char run, no reusable training CLI was present, so it used a
temporary inline driver with the documented tiny config and schedule. The repository
now has `minigpt.train`; its CLI, evaluation, and checkpoint-resume behavior are
covered by tests. The validation loss improved throughout the measured run and was
still falling at step 2,000. The run did not reach the small-config target of 1.65;
the result is from the smaller tiny model and is not a substitute for a full small
run.

![Measured tiny training and validation loss](../docs/loss_curve.png)

The raw measurements are in [`../logs/metrics.csv`](../logs/metrics.csv). The best
validation step in this run was 2,000.

## Character versus BPE

Both tiny runs used the same TinyShakespeare 90/10 split, seed, architecture size,
and 2,000 optimizer steps. BPE was fit on the training split only with a 4,096-token
vocabulary. The table reports validation loss in each tokenizer's native token
units and bits per character (BPC) for a fair comparison. Validation metrics below
were measured over 100 batches; token-level losses and perplexities are not
comparable between tokenizers.

| Tokenizer | Vocabulary | Final train loss | Val loss (100 batches) | Val BPC | Perplexity (token units) |
|---|---:|---:|---:|---:|---:|
| Character | 65 | 1.810759 | 1.932602 | 2.788156 | 6.907463 |
| Byte-level BPE | 4,096 | 4.1058 | 4.574976 | 2.273771 | 97.025755 |

BPE required fewer token positions to encode the validation text and achieved lower
measured BPC in this run. Generated BPE text had recognizable names and line
structure, though it still contained grammatical errors. The BPE run's metrics are
in [`../logs/metrics_bpe.csv`](../logs/metrics_bpe.csv); its generated sample is
[`sample_bpe.txt`](sample_bpe.txt).

![BPE tiny training and validation loss](../docs/bpe_loss_curve.png)

## Attention and cache benchmarks

The benchmark scripts were run on the same Apple M4 Pro CPU, not a GPU. Results are
forward attention tokens/sec for batch 4, sequence length 128, and 50 iterations;
generation tokens/sec uses a tiny model, 32 prompt tokens, and 128 new greedy tokens.
These are local measurements and should not be read as GPU throughput claims.

| Benchmark | Manual/uncached | SDPA/cached | Relative speed |
|---|---:|---:|---:|
| Attention forward | 628,524.85 tokens/s | 843,471.74 tokens/s | 1.342x SDPA |
| Greedy generation | 1,393.38 tokens/s | 2,234.53 tokens/s | 1.604x KV cache |

The default configs enable SDPA. The small preset selects bfloat16, and the trainer
uses CUDA autocast for bfloat16 or scaled float16. GPU execution could not be
benchmarked or confirmed on this host.

## Generated samples

All samples use the saved tiny checkpoint, prompt `ROMEO:`, 300 new tokens, top-k
40, top-p 1.0, and seed 1337.

### Temperature 0.5

```text
ROMEO:
I so be thuse ploress give the are sond
For most for her he with my they hour breace.

PELINTES:
Is come by hing sir, the seee.

AUFIS:
And the may the a the make to mut ward of the mides
And their compert and I lave the and may the sond
The thou the son the so should their and so the are
To most t
```

### Temperature 0.8

```text
ROMEO:
I it you--usen you sue doo-morrit thee
They a shall he had the'e more my moseld.

MENEE O:
Nome of the compe the cordy: yell my may be me
This geart and you, me not and is of of You mides
shall him compe, and him and the and may the honge the kit-theseon of whe shoult,
Which very virsty coummion's
```

### Temperature 1.0

```text
ROMEO:
I it you-
Nor plordsst Rome of a lorke,
For mose for deard, wher my, any I sall.

MENEE ELINTUS:
Iseceamesy windly, ly deeet my mardim's with not a nown:
Ak, me not an the or of par mides
shall him compe, ang him prowe inted
The this ongrer'd kit-theseon of whose ove,
Butighaves of fatercoum, hip r
```

## Ablation experiments

Each setting received the same 30 optimizer steps, batch size 8, seed 1337, and
five validation batches, using the tiny config as the baseline. One model setting
changed per comparison. These runs are intentionally short and show early loss
behavior, not converged model quality.

| Factor | Baseline | Baseline val loss | Variant | Variant val loss | Difference |
|---|---:|---:|---:|---:|---:|
| Layers | 4 | 2.905149 | 2 | 2.916229 | +0.011080 |
| Heads | 4 | 2.905149 | 2 | 2.904476 | -0.000673 |
| Embedding width | 128 | 2.905149 | 64 | 3.341615 | +0.436466 |
| Context length | 128 | 2.905149 | 64 | 2.939587 | +0.034438 |
| Dropout | 0.1 | 2.905149 | 0.0 | 2.897494 | -0.007655 |

The 64-dimension model had the largest early loss increase. The layer, head,
context, and dropout changes produced much smaller differences at this budget. The
dropout result is not evidence that removing dropout improves the converged model;
all comparisons stopped after only 30 steps. Full measurements are in
[`ablations.csv`](ablations.csv).

![Measured ablation validation losses](../docs/ablations.png)

## Small run status

The requested full `small` training was not run because this machine has no GPU.
The training CLI is now available; the Colab commands are:

```bash
python scripts/prepare_data.py --input data/raw/input.txt --tokenizer char
python -m minigpt.train --config configs/small.yaml
python scripts/plot_metrics.py --input logs/metrics.csv --output docs/loss_curve.png
python -m minigpt.generate --checkpoint checkpoints/best.pt --prompt 'ROMEO:' \
  --max_new_tokens 300 --temperature 0.8 --top_k 40 --top_p 1.0 --seed 1337
```

For resume from mounted Drive, pass its checkpoint path:

```bash
python -m minigpt.train --config configs/small.yaml \
  --resume /content/drive/MyDrive/minigpt/small_last.pt
```
