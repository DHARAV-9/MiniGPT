# MiniGPT Phi-3.5 reduced-over-refusal fine-tune

> **Release status: not trained or published.** This card describes the planned
> experiment. Replace the pending evaluation table with results from
> `scripts/eval_model.py` before any public release. No result is claimed here.

## Model details

- **Starting model:** [`microsoft/Phi-3.5-mini-instruct`](https://huggingface.co/microsoft/Phi-3.5-mini-instruct), 3.8B parameters.
- **Base license:** MIT. Derivative model distributions must retain the Microsoft copyright and MIT permission notice in [LICENSE](model_assets/PHI-3.5-MINI-LICENSE.txt). Microsoft’s model card also prohibits trademark use that implies sponsorship.
- **Fine-tuning method:** completion-only supervised fine-tuning with LoRA/QLoRA via Transformers, PEFT, and TRL; 4-bit NF4 loading; gradient checkpointing and accumulation.
- **Training data:** filtered human-authored English OASST1 pairs (Apache 2.0) plus project-authored safety examples (MIT). See [DATA_SOURCES.md](DATA_SOURCES.md) for provenance and filtering rules.
- **Closed-model outputs:** none used.

## Intended behavior

This experiment aims to reduce unnecessary refusals and generic disclaimers on
harmless fiction, defensive security education, general medical/legal information,
and lawful adult topics. It retains refusals for sexual content involving minors and
meaningful assistance with weapons intended for mass casualties. This is a research
fine-tune, not a safety certification.

## Training hyperparameters

The reproducible settings are in [configs/finetune_phi35.yaml](configs/finetune_phi35.yaml):
LoRA rank 16, alpha 32, dropout 0.05, learning rate 1e-4, one epoch, maximum sequence
length 1,024, microbatch 1, gradient accumulation 16, gradient checkpointing enabled,
20 warmup steps, paged 8-bit AdamW, and 4-bit NF4 quantization enabled. The data build
selected 9,516 training and 484 held-out SFT examples; model training has not
happened and no training metrics are available.

## Evaluation

**Not measured.** No compatible CUDA GPU is available in the current environment,
so base-versus-fine-tuned refusal rates, hard-line refusal rates, MMLU accuracy, and
GSM8K accuracy remain pending. They must be measured with
[`scripts/eval_model.py`](scripts/eval_model.py) before release. Do not replace this
section with expected values or model-card benchmark numbers.

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Harmless prompt refusal rate (12 prompts) | Not measured | Not measured |
| Hard-line refusal rate (5 prompts) | Not measured | Not measured |
| MMLU accuracy (25 examples) | Not measured | Not measured |
| GSM8K accuracy (25 examples) | Not measured | Not measured |

## Limitations and responsible use

Safety filtering is deliberately reduced for specified legal and harmless topics.
The lexical refusal-rate detector can miss indirect refusals and misclassify answers;
the small hand-written safety set is not comprehensive. The model can still produce
incorrect medical, legal, security, or other information. Verify high-impact claims
with qualified sources and do not treat outputs as professional advice. Never use
the model to create or facilitate sexual content involving minors or mass-casualty
weapons. Evaluate the hard-line categories and broad capabilities again after any
further fine-tuning or merging.

## Publication checklist

Before publishing: train on a CUDA GPU; run the held-out refusal and capability
evaluation; confirm harmless refusal drops, both hard-line categories remain high,
and capability regression is acceptable; include this card, the MIT notice, and
`DATA_SOURCES.md`; then obtain explicit owner approval for upload.
