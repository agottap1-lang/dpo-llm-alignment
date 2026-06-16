# LLM Alignment via SFT + Direct Preference Optimization (DPO)

Reproduction and hands-on study of Direct Preference Optimization for aligning a language model to human preferences: supervised fine-tuning (SFT) followed by DPO on the Anthropic HH-RLHF dataset.

**Attribution.** This repository is built on the reference DPO codebase by Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (NeurIPS 2023), original code at https://github.com/eric-mitchell/direct-preference-optimization. The training framework and loss are theirs. My contribution is the experiments, configuration, tuning, and the analysis and results described below. I am sharing this to document a paper reproduction I ran end to end, not to claim the method or the base code.

## Problem

RLHF aligns language models to human preferences, but it needs a separate reward model and an unstable on-policy RL loop. DPO removes both: it optimizes a simple classification-style loss directly on preference pairs `(chosen, rejected)`. I reproduced the full SFT then DPO pipeline to understand the method end to end and to measure the alignment gains myself.

## What I did

- Ran the two-stage pipeline: SFT on chosen responses, then DPO on preference pairs from Anthropic HH-RLHF.
- Tuned and stabilized training on a single A100 with AdamW, a cosine LR schedule, gradient accumulation, and checkpoint recovery.
- Structured the run to be ready to scale with LoRA, FSDP, and model parallelism.
- Evaluated SFT-only against SFT+DPO on held-out preferences.

## Tech stack

PyTorch, Hugging Face Transformers, the Anthropic HH-RLHF dataset, an A100 GPU, mixed precision, and LoRA/FSDP-ready code.

## Results

- A 25.8% increase in preference-agreement (alignment) accuracy from SFT+DPO over the SFT-only baseline.
- About 22% faster training than the naive setup, from AdamW with a cosine schedule, gradient accumulation, and checkpoint recovery.

## Status

Reproduction complete; the reported numbers are from my runs. A short slide deck of the project is available on request.

## Limitations and next steps

This uses a single dataset (HH-RLHF), and accuracy here is preference agreement rather than a full human evaluation. The LoRA/FSDP scaffolding is prepared but was trained at single-GPU scale. Next steps: scale to larger models with LoRA and FSDP, add length-bias controls, and compare against IPO and KTO.

## How to run

See the upstream project documentation for the SFT and DPO entry points and config flags; the original README and example commands apply. Set the dataset and model paths in the config, run SFT first, then run DPO from the SFT checkpoint.

## License

The underlying DPO code keeps its original license from the upstream repository. See that repository for the license terms.
