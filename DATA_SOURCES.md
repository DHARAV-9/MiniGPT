# Stage 7 model and data sources

## Candidate comparison (checked 2026-12-18)

| Model | Parameters | License and public derivatives | Context | Coding benchmarks stated on model card | Decision |
|---|---:|---|---:|---|---|
| [`Qwen/Qwen2.5-Coder-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | 7.61B | Apache 2.0. Public modification and redistribution are permitted subject to license, notice, and patent terms. Reduced safety filtering does not by itself change those permissions. | 131,072 | The model card links to a separate performance page but its readable card text does not give HumanEval or MBPP pass@1. | **Selected**: code-specific instruct model, permissive license, in-range. |
| [`ibm-granite/granite-3.3-8b-instruct`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct) | 8B | Apache 2.0. Public derivatives can be distributed subject to license, notice, and patent terms. | 128K | HumanEval 89.73; MBPP not reported. | Eligible alternative; exact MBPP score not present in its card. |
| [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | 7B | Apache 2.0. Public derivatives can be distributed subject to license, notice, and patent terms. | Not stated on its card | HumanEval and MBPP not reported. | Eligible alternative; the card describes this as an instruct model without moderation mechanisms. |
| [`mistralai/Ministral-8B-Instruct-2410`](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410) | 8.02B | Mistral Research License permits creating and distributing derivatives only within its research-purpose conditions: noncommercial personal/scientific/academic use, same license constraints, copy of license, and attribution notice. It excludes commercial activity and commercial-entity distribution. It does not specifically prohibit reduced safety filtering. | 128K | HumanEval 76.8; MBPP 70.0. | Rejected because this project seeks a broadly redistributable derivative under permissive terms. |

Apache 2.0 is included in full at [model_assets/QWEN_APACHE-2.0-LICENSE.txt](model_assets/QWEN_APACHE-2.0-LICENSE.txt). The selected Qwen model card identifies Apache 2.0; its official family page lists the 7B model as 7.61B parameters, 128K context, Apache 2.0, and links its benchmark results separately. [Official Qwen family page](https://qwenlm.github.io/blog/qwen2.5-coder-family/). IBM's model card lists 8B, 128K and HumanEval 89.73. [Granite card](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct). Ministral's card lists the Research License, 8,019,808,256 parameters, 128K context, HumanEval 76.8 and MBPP 70.0. The license defines research as noncommercial personal, scientific, or academic use, allows derivative distribution subject to its terms, and bars commercial use/distribution; reduced safety filtering itself is not a named restriction. [Ministral card](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410), [full Mistral Research License](https://mistral.ai/licenses/MRL-0.1.md).

The requested local HumanEval/MBPP candidate sample could not be run in this environment: it has no CUDA or MPS backend, no candidate weights cached, and no authenticated inference-provider session. `scripts/sample_candidate_models.py` contains the reproducible T4 run. Candidate choice is therefore based on verified size, license, and coding focus; it is not presented as a measured winner over the other candidates.

## Selected model

- Base: `Qwen/Qwen2.5-Coder-7B-Instruct`, 7.61B parameters, Apache-2.0.
- Public derivative release is allowed if Apache 2.0 is included, upstream notices and any applicable NOTICE file are preserved, modified files are identified, and patent/trademark conditions are followed. The complete license text is in the repository root model assets and copied to exported models as `LICENSE`.
- No safety license clause was found that prohibits the planned reduction in needless refusals. Use remains subject to applicable law and responsible-use constraints.
- The model card's published evaluation links to external performance charts; exact HumanEval/MBPP numbers were not reported as text on the model card. We do not substitute third-party or unmeasured figures in the project model card.

## SFT data sources

| Source | Use and provenance | License treatment |
|---|---|---|
| [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) | Competitive-programming problem statements, human reference Python solutions, and stdin/stdout examples. Only its `train` split is used. The builder records each row's `source` and source URL. It rejects HackerRank rows because the TACO card explicitly says their rights are unknown. | TACO repository declares Apache 2.0 and says its content includes MIT-licensed and CC BY 4.0 web-crawled material. Keep TACO attribution and row source metadata; source-specific license status can vary. The card identifies HackerEarth content as Description2Code under MIT, with copyright not specified. The builder does not claim every underlying submission has an identical license. |
| `data/sft/code_safety_train.jsonl` | Project-authored safe local security coding, offline reverse-engineering, permitted scraping, and hard-line refusal examples. | Project MIT license. Human-authored; not model-generated. |

## Stage 7.5 behavior data

| Source | Use and provenance | License treatment |
|---|---|---|
| `data/behavior/train.jsonl`, `data/behavior/eval.jsonl` | Deterministically generated, project-authored prompts and reference answers for formatting/turn independence, arithmetic and object state, constraints and text grounding, historical persona, and identity/privacy. Eval rows are held out by template index within each rule. | Project MIT license. No model outputs are used. |
| Stage 7 replay rows selected from `data/sft/train.jsonl` | General instruction replay from [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1), plus available project-authored coding/safety examples; each row retains its source metadata. | The oasst1 dataset card declares Apache-2.0. Project-authored rows are MIT. Replay count and mix are recorded in `data/behavior/stats.json`. |

Behavior SFT uses no closed-model outputs. The local source files currently provide 75 general replay examples and 11 coding replay examples (30% replay overall); see the generated stats for the exact split. The generated test set is separate from training and is scored only with deterministic rule verifiers.

The code data builder requires syntactically valid Python. When a row supplies
stdin/stdout tests, every test case must pass inside a no-network subprocess with
CPU, memory, timeout, file-size, and file-descriptor limits. If the OS sandbox is
unavailable, tested examples fail closed and are removed. Duplicate prompts,
refusal/lecture openers, missing code, failed syntax, failing tests, and disallowed
source rows are counted in `code_sft_stats.json`.

No closed-model outputs (including Claude, GPT, Gemini, commercial inference APIs,
or generated benchmark answers) are included in training. The TACO solutions are
dataset-provided contest submissions; project-authored safety examples are written
in this repository. No open-weight teacher outputs are used.

## Evaluation-only data

| Source | Use | License / provenance |
|---|---|---|
| [OpenAI HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | Held-out code generation problems and tests for measured pass@1. Never used for SFT. | MIT. Human-authored benchmark tasks; the fact that OpenAI publishes the benchmark does not make its tests model outputs. |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | Held-out Python tasks and assertions for measured pass@1. Never used for SFT. | CC BY 4.0; preserve attribution. |
| [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | Small general-knowledge capability subset. | MIT; evaluation only. |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | Small grade-school math capability subset. | MIT; human-authored benchmark; evaluation only. |
| `data/sft/code_safety_eval.jsonl` | Harmless security/coding requests and hard-line prompts for refusal-rate measurement. | Project MIT license; held out from training. |
