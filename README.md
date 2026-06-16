# LLM Alignment via SFT + Direct Preference Optimization (DPO)

Reproduction and hands-on study of **Direct Preference Optimization** for aligning a language model to human preferences — supervised fine-tuning (SFT) followed by DPO on the Anthropic HH-RLHF dataset.

> **Attribution / what is not mine.** This repository is built on the reference DPO codebase by **Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (NeurIPS 2023)** — original code: https://github.com/eric-mitchell/direct-preference-optimization. The training framework and loss are theirs. **My contribution** is the experiments, configuration, tuning, and the analysis/results described below. I am sharing this to document a paper reproduction I ran end-to-end, not to claim the method or the base code.

---

## Problem
RLHF aligns LLMs to human preferences but needs a separate reward model and an unstable on-policy RL loop. DPO removes both: it optimizes a simple classification-style loss directly on preference pairs `(chosen, rejected)`. I reproduced the full **SFT → DPO** pipeline to understand the method end-to-end and to measure the alignment gains myself.

## What I did
- Ran the two-stage pipeline: **SFT** on chosen responses, then **DPO** on preference pairs from **Anthropic HH-RLHF**.
- Tuned and stabilized training on a single **A100**: AdamW, cosine LR schedule, gradient accumulation, and checkpoint recovery.
- Structured the run to be ready to scale with **LoRA / FSDP / model parallelism**.
- Evaluated SFT-only vs. SFT+DPO on held-out preferences.

## Tech stack
PyTorch · Hugging Face Transformers · Anthropic HH-RLHF · A100 GPU · mixed precision · (LoRA/FSDP-ready)

## Results
- **+25.8%** preference-agreement (alignment) accuracy from SFT+DPO over the SFT-only baseline.
- **~22%** faster training vs. the naive setup (AdamW + cosine schedule + gradient accumulation + checkpoint recovery).

## Status
Reproduction complete; reported numbers are from my runs. A short slide deck of the project is available on request.

## Limitations / next steps
Single dataset (HH-RLHF); accuracy is preference agreement, not a full human eval; LoRA/FSDP scaffolding prepared but trained at single-GPU scale. Next: scale to larger models with LoRA+FSDP, add length-bias controls, compare against IPO/KTO.

## How to run
See the original project documentation for the SFT/DPO entry points and config flags (the upstream README and example commands apply). Set dataset/model paths via config, run SFT first, then DPO from the SFT checkpoint.

## License
The underlying DPO code retains its original license from the upstream repository. See that repository for license terms.
