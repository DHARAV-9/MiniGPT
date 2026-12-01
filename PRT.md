# PRT: Product Requirements Document, MiniGPT

> Note: "PRT" is treated here as the Product Requirements document (commonly called PRD). It defines **what** is being built and **why**. Technical details live in `TRD.md` and `architecture.md`.

**Version:** 1.0
**Status:** Draft
**Owner:** Project author

---

## 1. Product Summary

**MiniGPT** is a from-scratch implementation of a transformer language model (GPT-style) that can be trained on a small text dataset and then generate new text in the style of that data. It comes with clean, readable code, tests, documentation, and a simple demo so that it works both as a learning project and a portfolio piece.

**One-line pitch:** *Build, train, and talk to your own transformer, understanding every line.*

---

## 2. Problem Statement

Most people learn about transformers through diagrams and library calls (`AutoModel.from_pretrained`) without ever building one. This leaves a gap: they can use the technology but cannot explain or debug attention, positional encoding, training dynamics, or sampling.

Existing resources are either too abstract (papers), too large (production LLM codebases), or not structured as a complete, testable project.

**This project closes the gap** by delivering a compact, fully understood, end-to-end transformer implementation with a clear spec, test suite, and measurable results.

---

## 3. Goals and Non-Goals

### 3.1 Goals

1. Implement a working decoder-only transformer from scratch in PyTorch.
2. Train it on a small dataset and achieve measurable, documented quality (validation loss and sample text).
3. Produce code, docs, and experiments clear enough that someone else can follow and reproduce them.
4. Demonstrate understanding through ablations (e.g., heads, layers, context length, dropout).
5. Ship a simple demo (CLI and optionally a web UI).

### 3.2 Non-Goals

- Competing with commercial LLMs on quality.
- Large-scale pretraining or distributed infrastructure.
- Instruction-following, chat alignment, or safety tuning.
- Production deployment, user accounts, or monetization.

---

## 4. Target Users and Personas

| Persona | Description | Needs |
|---|---|---|
| **Student / Learner (primary)** | CS or AI student building a course or personal project | Clear steps, runs on free hardware, something demonstrable |
| **Reviewer / Evaluator** | Professor, interviewer, or recruiter reading the repo | Clean code, tests, documented results, evidence of understanding |
| **Hobbyist / Experimenter** | Developer who wants to tinker with architecture | Configurable model, easy training and sampling, fast iteration |

---

## 5. User Stories

### Learning and building
- As a learner, I want to run a single command to prepare data so that I can start training quickly.
- As a learner, I want each model component in its own small, commented file so that I can understand it.
- As a learner, I want tests that catch common mistakes (e.g., attention seeing future tokens) so that I trust my implementation.

### Training
- As a user, I want to choose a model size from a config file so that I can match my hardware.
- As a user, I want to see training and validation loss during training so that I know whether it is learning.
- As a user, I want to pause and resume training from a checkpoint so that I can use limited-time free GPUs.
- As a user, I want sample text printed during training so that I can see qualitative progress.

### Generation
- As a user, I want to give a prompt and get generated text so that I can see what the model learned.
- As a user, I want to control temperature, top-k, and top-p so that I can trade off creativity and coherence.
- As a user, I want a simple web UI so that I can demo the model to others.

### Evaluation and reporting
- As a reviewer, I want loss curves, perplexity, and sample outputs in the README so that I can judge results quickly.
- As an experimenter, I want to compare configurations so that I can see how model size and context affect quality.

---

## 6. Scope and Feature Requirements

Priority: **P0** = must have, **P1** = should have, **P2** = nice to have.

| ID | Feature | Priority | Description |
|---|---|---|---|
| F-1 | Data preparation | P0 | Load text, split train/val, tokenize, save binary files |
| F-2 | Character tokenizer | P0 | Encode/decode with saved vocabulary |
| F-3 | Transformer model | P0 | Embeddings, causal multi-head attention, MLP, residuals, LayerNorm, LM head |
| F-4 | Training loop | P0 | AdamW, LR schedule, gradient clipping, eval, logging |
| F-5 | Checkpoint and resume | P0 | Save/restore full training state |
| F-6 | Text generation CLI | P0 | Prompt in, text out, with sampling controls |
| F-7 | Model size configs | P0 | tiny / small / medium via YAML |
| F-8 | Test suite | P0 | Shapes, causality, tokenizer, overfit-one-batch |
| F-9 | Documentation | P0 | README, architecture, TRD, PRT |
| F-10 | Results report | P0 | Loss curves, perplexity, sample generations |
| F-11 | BPE tokenizer | P1 | Subword tokenization for better quality |
| F-12 | Mixed precision + SDPA | P1 | Faster, lower-memory training |
| F-13 | Ablation experiments | P1 | Vary layers, heads, dimension, dropout, context |
| F-14 | Web demo | P1 | Gradio/Streamlit UI for generation |
| F-15 | KV cache | P2 | Faster inference |
| F-16 | RoPE + RMSNorm | P2 | Modernized architecture variant |
| F-17 | LoRA fine-tune of a pretrained model | P2 | Apply to a downstream task (e.g., classification or Q&A) |
| F-18 | Hugging Face export | P2 | Publish model and card |

---

## 7. User Experience and Flow

### 7.1 Primary workflow

```
 Clone repo  ->  Install deps  ->  Prepare data  ->  Train  ->  Evaluate  ->  Generate  ->  (Demo)
```

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --input data/raw/input.txt --tokenizer char
python -m minigpt.train --config configs/small.yaml
python -m minigpt.generate --checkpoint checkpoints/best.pt --prompt "ROMEO:"
```

### 7.2 Demo UI (P1)

A single page with:
- Prompt text box
- Sliders: temperature, top-k, top-p, max tokens
- "Generate" button
- Output panel
- Dropdown to select checkpoint (tiny / small)

### 7.3 Error handling expectations
- Clear message if data file is missing or empty.
- Clear message if `n_embd` is not divisible by `n_head`.
- Helpful warning if the GPU is unavailable (falls back to CPU).
- Graceful handling of out-of-vocabulary characters in prompts.

---

## 8. Success Metrics

### 8.1 Model metrics (TinyShakespeare, small config)

| Metric | Minimum | Target |
|---|---|---|
| Validation loss | < 1.65 | < 1.50 |
| Perplexity | < 5.2 | < 4.5 |
| Qualitative | Plausible words and line structure | Coherent phrases with consistent style |

### 8.2 Project metrics

| Metric | Target |
|---|---|
| P0 features complete | 100% |
| Tests passing | 100% |
| Fresh-clone quickstart | Works in under 15 minutes (excluding training) |
| Ablation experiments | At least 3 documented comparisons |
| Demonstrated understanding | Can explain every component and tradeoff in a viva/interview |

---

## 9. Assumptions and Constraints

### Assumptions
- User has basic Python and some exposure to neural networks.
- Free GPU access (Colab/Kaggle) or a modest local GPU is available; CPU-only works for `tiny`.
- A small text corpus (about 1 to 10 MB) is sufficient for the learning goals.

### Constraints
- Compute budget is small (single GPU, hours not days).
- Timeline: about 2 to 3 weeks part-time.
- Solo developer.
- Only open-source tools and public datasets.

---

## 10. Dependencies

| Dependency | Type | Risk |
|---|---|---|
| PyTorch | Library | Low |
| Free GPU quotas (Colab/Kaggle) | Infrastructure | Medium (limits and disconnects; mitigated by checkpoint/resume) |
| Public dataset (TinyShakespeare, WikiText, etc.) | Data | Low |
| Hugging Face libraries | Library (optional features) | Low |

---

## 11. Release Plan

| Milestone | Contents | Exit criteria |
|---|---|---|
| **M1: Foundation** | Repo, data pipeline, tokenizer, bigram baseline | Baseline trains; tests pass |
| **M2: Transformer MVP** | Full GPT model, training loop, generation CLI | Loss decreases; coherent-ish samples |
| **M3: Polished v1.0** | Checkpoint/resume, configs, full test suite, results report, docs | All P0 complete; metrics at minimum or better |
| **M4: Enhancements** | BPE, AMP/SDPA, ablations, web demo | P1 items complete |
| **M5: Stretch** | KV cache, RoPE/RMSNorm, LoRA fine-tune, HF export | Optional |

---

## 12. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Output quality disappoints because the model is small | Medium | Set expectations in docs; focus on understanding and metrics, not fluency |
| Scope creep into stretch features | Medium | Strict P0 then P1 then P2 order |
| Hidden bugs make results look better or worse than reality | High | Causality and overfit tests; sanity checks before long runs |
| Limited compute interrupts training | Medium | Frequent checkpoints; `tiny` fallback config |
| Time overrun | Medium | Phase gates; cut P2 first |

---

## 13. Open Questions

1. Which dataset best fits the project goal (Shakespeare, a domain-specific corpus, or a regional-language corpus)?
2. Is there a required downstream application (chatbot, summarizer, classifier), or is a language model sufficient?
3. What are the submission requirements (report, slides, live demo, viva)?
4. What hardware is available?

---

## 14. Appendix: Glossary

| Term | Meaning |
|---|---|
| Transformer | Neural network architecture based on attention |
| Decoder-only | Transformer variant that predicts the next token using only past context |
| Token | A unit of text (character, subword, or word) |
| Attention | Mechanism letting each token weigh information from other tokens |
| Causal mask | Prevents attention to future tokens |
| Perplexity | `exp(loss)`; lower means the model is less "surprised" by the data |
| Checkpoint | Saved model and training state |
| Ablation | Experiment changing one component to measure its effect |
| LoRA | Parameter-efficient fine-tuning method |
