# MiniGPT Stage 4–5 Results

## Stage 7: Phi-3.5 reduced-over-refusal fine-tune

### Model and license review

The selected starting model is `microsoft/Phi-3.5-mini-instruct` (3.8B parameters,
MIT). The license permits derivative modification, distribution, publication, and
commercial use provided the copyright and permission notice are retained; Microsoft
trademark use must not imply sponsorship. The complete upstream license text is in
[`../model_assets/PHI-3.5-MINI-LICENSE.txt`](../model_assets/PHI-3.5-MINI-LICENSE.txt).
`Qwen/Qwen2.5-3B` was rejected because its Qwen Research License limits use to
non-commercial purposes absent a separate license. `Ministral-3-3B-Base-2512` is
Apache 2.0 but its current card requires Transformers 5 support; it was not chosen
for this T4-oriented setup. Full terms and links are in [`../DATA_SOURCES.md`](../DATA_SOURCES.md).

### Run status and measurements

No model training or base/fine-tuned evaluation was run on this host. It is an arm64
Apple M4 Pro with PyTorch 2.15.0, CUDA unavailable, and MPS unavailable. PEFT, TRL, datasets, and Accelerate were installed
for code-path checks, but no compatible GPU was available to load and train the base model.
Accordingly, there are no measured
refusal rates, MMLU/GSM8K scores, or training metrics for this stage. No model was
merged or published. `MODEL_CARD.md` marks all these results as pending rather than
filling them with expected values.

The repository now contains the OASST1 provenance filter, project-authored hard-line
refusal examples, 4-bit LoRA training config, held-out harmless/red-team prompts,
refusal and capability evaluation, safetensors merge script, and an upload command
that defaults to dry-run and requires a passing report plus explicit confirmation.
The data builder was run against the public OASST1 train/validation splits: it formed
55,673 prompt/response pairs; 22,297 passed content/provenance filters; the configured
10,000-row cap selected 9,521 training and 479 evaluation examples, including all five
project-authored hard-line refusal examples in training and none in evaluation. It removed 29,435
non-English pairs, 1,963 deleted/negative-review pairs, 382 refusal openers, 185
lecture openers, 1,332 short pairs, 44 long pairs, 22 duplicates, and 13 responses
without letters; the cap removed another 12,297. These are data-preparation counts,
not model quality measurements.
The QLoRA config targets a CUDA T4 with 16 GB VRAM using microbatch 1, accumulation
16, 1,024-token sequences, and gradient checkpointing. T4 fit and quality are not
verified here; if memory is insufficient, lower `model.max_length` before increasing
effective batch size.

SFT data sources and their licenses are tracked in [`../DATA_SOURCES.md`](../DATA_SOURCES.md).
The builder excludes rows marked synthetic or carrying a model name, refusals, and
generic lecture openers; it keeps the project-authored minor-safety and mass-casualty
weapon refusal examples in training. The optional DPO stage was not implemented.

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
