---
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
  - minigpt
  - from-scratch
---

# MiniGPT

An educational decoder-only transformer trained from scratch.

## Model details

- Vocabulary size: {{VOCAB_SIZE}}
- Transformer layers: {{LAYERS}}
- Attention heads: {{HEADS}}
- Embedding width: {{EMBEDDING_DIM}}
- Tokenizer: the checkpoint's tokenizer must be exported or supplied separately.
- Training dataset and metrics: replace with measured details from `results/RESULTS.md`.

## Intended use and limitations

This small model is for education and experimentation. Generated text may be
incorrect, incoherent, or reproduce patterns from its training data. It has not
been instruction-tuned or evaluated for production use.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("PATH_OR_REPO_ID")
model.eval()
prompt_ids = torch.tensor([[1, 2, 3]])  # Replace with IDs from the matching tokenizer.
output_ids = model.generate(prompt_ids, max_new_tokens=40)
```
