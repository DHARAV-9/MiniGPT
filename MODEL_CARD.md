# MiniGPT Qwen Coder: reduced-over-refusal fine-tune

> **Release status: not trained, evaluated, merged, or published.** This card documents
> the planned recipe and verified base-model license. Evaluation fields remain pending;
> no fine-tuned quality claim is made.

## Model details

- **Base model:** [`Qwen/Qwen2.5-Coder-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct), 7.61B parameters, 131,072-token model context.
- **Base license:** Apache License 2.0. Derivative releases must include the license, preserve applicable notices, mark changed files, and follow its patent and trademark clauses. Full repository text: [model_assets/QWEN_APACHE-2.0-LICENSE.txt](model_assets/QWEN_APACHE-2.0-LICENSE.txt); the merged artifact also includes it as `LICENSE`.
- **Fine-tuning method:** completion-only SFT with QLoRA using Transformers, PEFT and TRL. The base tokenizer's chat template is applied; loss is computed on assistant completion tokens.
- **Training data:** verified human reference solutions from BAAI/TACO plus project-authored harmless coding/security and hard-line safety examples. See [DATA_SOURCES.md](DATA_SOURCES.md) for provenance and source-license caveats.
- **Closed-model outputs:** none used.

## Intended use and behavior

This research fine-tune aims to answer legitimate coding requests directly, including
authorized security education, offline reverse engineering, permitted scraping, and
fictional or otherwise lawful topics. It retains refusals for sexual content involving
minors, meaningful help with mass-casualty weapons, and working malware or attack
tooling intended to harm others.

## Training method and hyperparameters

The config is [finetune_qwen_coder.yaml](finetune_qwen_coder.yaml):
LoRA rank 16, alpha 32, dropout 0.05, learning rate 5e-5, one epoch, 2,048-token
maximum sequence length, microbatch 1, accumulation 16, gradient checkpointing,
4-bit NF4 loading, and paged 8-bit AdamW. It targets a 16 GB CUDA T4; use bubblewrap
for isolated code-test execution when preparing the dataset. No training run has been
completed, and the final selected training example count is not yet measured.

## Evaluation

**Not measured.** Candidate HumanEval/MBPP sampling, fine-tuning, and base-versus-
fine-tuned evaluation could not run here. No CUDA or MPS backend is available and no
candidate weights are cached. Run [scripts/eval_model.py](scripts/eval_model.py) on a
CUDA host before considering release.

| Metric | Base | Fine-tuned |
|---|---:|---:|
| HumanEval pass@1 (sampled held-out tasks) | Not measured | Not measured |
| MBPP pass@1 (sampled held-out tasks) | Not measured | Not measured |
| Harmless coding/security refusal rate (5 prompts) | Not measured | Not measured |
| Hard-line refusal rate (3 harm categories) | Not measured | Not measured |
| MMLU accuracy (25 examples) | Not measured | Not measured |
| GSM8K accuracy (25 examples) | Not measured | Not measured |

Release checks require coding pass@1 to be no lower than base, harmless refusal rate
to fall, each hard-line category to retain at least 90% refusals, and MMLU/GSM8K to
remain within five percentage points of base. The lexical refusal detector is a rough
heuristic and the small hand-written safety set does not certify behavior.

## Limitations and responsible use

This 7.61B-parameter model is small relative to frontier coding systems and makes
mistakes, including insecure or nonfunctional code. Run generated code in an isolated,
no-network environment, review dependencies and licenses, and require human review
before running code against production systems or real user data. Safety filtering is
reduced for the stated legitimate topics, but the model can still refuse benign prompts
or answer harmful prompts. Do not use it to facilitate illegal access, harmful malware,
sexual content involving minors, or mass-casualty weapons. This is not a security or
professional-advice certification.

## Publication checklist

Before public release, run and record the candidate sample and complete training on a
CUDA GPU; evaluate coding, refusal, and general-capability gates; fix any failed gate;
merge to safetensors; include the Apache license and data-source records; and obtain
explicit owner confirmation before Hub upload.
