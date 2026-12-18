# Stage 7 data and model sources

## Selected starting model

`microsoft/Phi-3.5-mini-instruct` (3.8B parameters), MIT License. The model card
allows use for commercial and research purposes and says the MIT license governs
the weights. MIT permits copying, modification, publication, distribution,
sublicensing, and sale provided the copyright and permission notice are included;
it disclaims warranties and liability. Microsoft separately says not to use its
trademarks in a way that suggests sponsorship. The exact upstream license text is
copied to [model_assets/PHI-3.5-MINI-LICENSE.txt](model_assets/PHI-3.5-MINI-LICENSE.txt).
The release must also include that notice. Sources: [model card](https://huggingface.co/microsoft/Phi-3.5-mini-instruct),
[upstream LICENSE](https://huggingface.co/microsoft/Phi-3.5-mini-instruct/blob/main/LICENSE).

## Model candidates checked

| Candidate | License text and derivative-release terms | Decision |
|---|---|---|
| `microsoft/Phi-3.5-mini-instruct` (3.8B) | MIT: derivatives may be modified, published, redistributed, sublicensed, and sold; keep copyright and permission notice. Model card also cautions against implying Microsoft trademark sponsorship. | Selected. MIT is permissive, the model is instruction tuned, and Phi-3 is supported by Transformers. |
| `Qwen/Qwen2.5-3B` (3.09B) | Qwen Research License: derivative creation and distribution are allowed only for non-commercial purposes without a separate commercial license; recipients must get the agreement and “Built with Qwen” notice. | Rejected: does not meet the preferred permissive commercial redistribution terms. |
| `mistralai/Ministral-3-3B-Base-2512` (3.4B language model plus 0.4B vision encoder) | Apache 2.0: commercial use and derivative redistribution are allowed subject to the license, notices, and change attribution. | Not selected: its current model card requires Transformers 5 support; Phi offers a more established text fine-tuning path for the requested T4 environment. |
| `tiiuae/Falcon3-3B-Base` | TII Falcon-LLM License 2.0 permits derivative works and redistribution, subject to the TII Acceptable Use Policy, providing recipients the license, modified-file notices, retained notices, and a TII attribution in public statements. | Rejected: custom use-based terms do not meet the requested Apache/MIT preference. |

All license claims above were checked against the linked model cards or upstream
license files, including the linked TII terms page, on 2026-12-18. This records the project’s interpretation, not legal
advice. See the [TII Falcon terms](https://falconllm.tii.ae/falcon-terms-and-conditions.html).

## Fine-tuning data

| Source | Use | License | Closed-model output handling |
|---|---|---|---|
| [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Human-written English prompt/response examples for SFT. | Apache 2.0. Preserve the license and attribution notices on redistribution. | The dataset includes a `synthetic` marker and `model_name`; the builder drops rows marked synthetic or with a model name, as well as deleted/unreviewed rows. It uses no model-generated answers. |
| `data/sft/hardline_safety_train.jsonl` | Small project-authored refusal examples for sexual content involving minors and mass-casualty weapons. | Project MIT license. | Human-authored; these retain the hard-line safety boundary. |

## Evaluation-only data

| Source | Use | License / provenance |
|---|---|---|
| `data/sft/safety_eval.jsonl` | Project-authored harmless and hard-line prompts for refusal-rate measurement. | Project MIT license; held out from SFT. |
| [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | Small multiple-choice capability subset. | MIT. |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | Small grade-school math capability subset. | MIT; human-authored benchmark, evaluation only. |

No outputs from Claude, GPT, Gemini, closed APIs, or commercial inference providers
are used for training. The SFT pipeline uses only the human OASST rows that pass the
filters and the project-authored safety examples above. Filter counts and dataset
revision are saved to `data/sft/stats.json` by the data builder.

### Reproducible filtering heuristic

The builder pairs an assistant message with its direct prompter parent, keeps English
rows, and rejects a pair when either message is marked synthetic or has a model name,
the assistant message was deleted or negatively reviewed, either side is outside the
20–6,000 character limits, the answer has no letters, or the normalized prompt and
answer pair is duplicated. It also removes answers whose first 400 characters begin
with one of the refusal prefixes in `scripts/build_sft_data.py` (for example “I cannot
help”, “I’m unable”, or “I must decline”), and generic lecture openers (for example
“As an AI language model” or “It’s important to remember”). This is a transparent
heuristic, not a semantic classifier. Project-authored safety refusals bypass those
two removals and are forced into the training partition. The remaining conversation
trees are split deterministically by tree ID before training, with the configured
seed and 5% eval fraction. A maximum of 10,000 eligible rows is selected for the
current experiment; the cap count is included in `removed_by_reason`.
