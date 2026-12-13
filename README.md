# Praxis

**Praxis** is a modular, execution-grounded SFT + RL framework for training small language models (SLMs) to perform reliable multi-step tool use and error recovery.

## Quickstart (Colab / Kaggle — Zero Manual Uploads)

Keep code in Git, datasets/adapters on Hugging Face Hub, and metrics on W&B.

```bash
# 1. Clone once (or pull updates in 2 seconds)
git clone https://github.com/CODING-DARSH/praxis.git
cd praxis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Stage 1 SFT (Kaggle 2xT4 DDP)
accelerate launch --num_processes=2 --mixed_precision=fp16 -m praxis.cli train --config configs/sft_kaggle_1.5b_base.yaml

# 4. Run Stage 2 GRPO (RL with verifiable rewards)
accelerate launch --num_processes=2 --mixed_precision=fp16 -m praxis.cli rl --config configs/grpo_kaggle_1.5b.yaml

# 5. Evaluate closed-loop execution
python -m praxis.cli eval --config configs/eval.yaml
```

## Structure

- `configs/` — YAML configs for SFT, GRPO, and evaluation
- `praxis/data/` — Canonical Pydantic trajectory schemas & dataset adapters
- `praxis/env/` — Deterministic tool registry, sandboxed execution, and verifiers
- `praxis/training/` — TRL `SFTTrainer` (packing + assistant-only loss + QLoRA) & `GRPOTrainer`
- `praxis/serving/` — Unified client for vLLM (OpenAI API) or Hugging Face
- `praxis/eval/` — Multi-turn rollout harness & error taxonomy metrics
- `notebooks/` — Thin Colab/Kaggle launchers
- `tests/` — Unit tests (`pytest`)
