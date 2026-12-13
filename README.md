# Praxis

**Praxis** is a modular framework for training raw small language models (SLMs) into reliable multi-step tool-using agents through execution-grounded **Supervised Fine-Tuning (SFT)** and **Group Relative Policy Optimization (GRPO)**.

## Overview

Rather than relying on static text-only evaluation, Praxis couples training with a deterministic, sandboxed tool-execution environment:

1. **Data Normalization (`praxis/data`)** — Ingests heterogeneous tool-calling datasets into a unified Pydantic trajectory schema with deduplication and chat-template alignment.
2. **Sandboxed Environment (`praxis/env`)** — Provides a deterministic tool registry (`execute_python`, `read_file`, `write_file`, `list_files`) with strict schema validation and workspace isolation.
3. **Two-Stage Training (`praxis/training`)**
   - **Stage 1 (SFT):** Sequence-packed, assistant-only loss fine-tuning with 4-bit QLoRA / LoRA and multi-GPU DDP via `accelerate`.
   - **Stage 2 (GRPO):** Online policy optimization using deterministic execution rewards from the environment verifier.
4. **Unified Serving & Evaluation (`praxis/serving`, `praxis/eval`)** — Supports Hugging Face and vLLM OpenAI-compatible endpoints for closed-loop multi-turn evaluation (`Pass@1`, tool-call validity, error recovery rate, and turn efficiency).

## Installation

```bash
git clone https://github.com/CODING-DARSH/praxis.git
cd praxis
pip install -r requirements.txt
```

## Usage

### 1. Prepare Dataset
Normalize and deduplicate training trajectories (optionally push to Hugging Face Hub):
```bash
python -m praxis.cli prepare --xlam-limit 8000 --push-repo <hf-username>/praxis-sft-v1
```

### 2. Stage 1 — Supervised Fine-Tuning (SFT)
Single GPU:
```bash
python -m praxis.cli train --config configs/sft_kaggle_1.5b_base.yaml
```
Multi-GPU (DDP):
```bash
accelerate launch --num_processes=2 --mixed_precision=fp16 -m praxis.cli train --config configs/sft_kaggle_1.5b_base.yaml
```

### 3. Stage 2 — Reinforcement Learning (GRPO)
```bash
accelerate launch --num_processes=2 --mixed_precision=fp16 -m praxis.cli rl --config configs/grpo_kaggle_1.5b.yaml
```

### 4. Evaluation
Run closed-loop multi-turn evaluation against the deterministic benchmark suite:
```bash
python -m praxis.cli eval --config configs/eval.yaml
```

### 5. Tests
```bash
python -m pytest -q
```

## Project Structure

```text
praxis/
├── configs/                    # Training (SFT, GRPO) and evaluation YAML configs
├── notebooks/                  # Interactive runner notebooks
├── praxis/
│   ├── cli.py                  # Unified CLI (prepare, train, rl, eval)
│   ├── utils.py                # Chat template & distributed device utilities
│   ├── data/                   # Canonical Pydantic schemas & dataset adapters
│   ├── env/                    # Tool registry, parser, and sandboxed tools
│   ├── training/               # TRL SFTTrainer & GRPOTrainer pipelines
│   ├── serving/                # Unified Hugging Face / vLLM client
│   └── eval/                   # Closed-loop multi-turn evaluation harness
└── tests/                      # Unit tests
```
