# Praxis

**Navigation:** [Overview](README.md) · [Benchmarks & Runtime Report](docs/BENCHMARKS.md)

**Praxis** is a modular framework for post-training raw small language models (SLMs) into reliable, multi-step tool-using agents through **Supervised Fine-Tuning (SFT)**, **Group Relative Policy Optimization (GRPO)**, and **Entropy-Guided Counterfactual GRPO (`Praxis-EC`)** with learned context folding.

---

## Architecture

1. **Multi-Source Trajectory Pipeline (`praxis/data`)**
   Normalizes heterogeneous tool-calling datasets (`ToolACE`, `Glaive-v2`, `Hermes`, and Praxis-native sandbox/recovery traces) into a unified Pydantic schema with deduplication and chat-template alignment.
2. **Sandboxed Execution Environment (`praxis/env`)**
   Provides deterministic tools (`execute_python`, `read_file`, `write_file`, `list_files`, `fold_context`) with path-escape isolation, subprocess timeouts, and `pytest` / FastAPI `TestClient` verifiers.
3. **Three-Stage Training (`praxis/training`)**
   * **SFT (`sft.py`):** Sequence-packed, assistant-only loss fine-tuning with 4-bit QLoRA and multi-GPU DDP via `accelerate`.
   * **GRPO (`rl.py`):** Critic-free outcome reinforcement learning against live sandbox verifiers.
   * **`Praxis-EC` (`entropy_grpo.py`):** Computes per-turn predictive token entropy $H_t$, snapshots and forks the sandbox state at the highest-entropy decision turn, and assigns counterfactual group advantages across branched rollouts while optimizing `fold_context` under strict token budgets.
4. **Evaluation Suite (`praxis/eval`, `praxis/serving`)**
   * **Closed-Loop Agent Eval (`harness.py`, `suite_100.py`):** Multi-turn deterministic evaluation including the 100-task stratified **`Praxis-100`** benchmark (`25 Easy / 50 Medium / 25 Hard` across coding, `pytest` debugging, data, long-horizon logs, and FastAPI + React full-stack tasks).
   * **External Benchmarks (`bfcl.py`, `humaneval.py`):** Batched evaluation (`batch_size=8/16`, Hugging Face & vLLM backends) for **BFCL v3** (`Simple` & `Multiple`) and **HumanEval** `Pass@1`.

---

## Results (`Qwen/Qwen2.5-1.5B` Raw Base)

| Model | BFCL Simple (`n=400`) | BFCL Multiple (`n=200`) | HumanEval (`n=164`) | Closed-Loop (`n=8`) | Avg Tool Calls |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw Base (`Qwen2.5-1.5B`)** | `32.0%` *(n=50)* | — | `37.8%` | `0.0%` | `0.0` |
| **`Praxis-SFT`** | `84.8%` | — | — | `0.0%` | `1.0` |
| **`Praxis-GRPO`** | `85.0%` | `83.0%` | `39.0%` | `37.5%` | `7.5` |
| **`Praxis-EC`** | **`85.2%`** | **`85.0%`** | **`39.0%`** | **`37.5%`** | **`4.0`** |

* **`Praxis-EC`** achieved the highest accuracy across `BFCL_v3_simple` (`85.2%`) and `BFCL_v3_multiple` (`85.0%`, `96.0%` function match, `98.0%` parsed), improved `HumanEval` (`37.8% → 39.0%`), and cut closed-loop tool calls by **`46.7%`** (`7.5 → 4.0`) at equal `Pass@1`.

---

## Installation

```bash
git clone https://github.com/CODING-DARSH/praxis.git
cd praxis
pip install -r requirements.txt
```

---

## Usage

### 1. Prepare Multi-Source SFT Dataset
```bash
python -m praxis.cli prepare --multi-source --push-repo <hf-username>/praxis-sft-v2
```

### 2. Stage 1 — Supervised Fine-Tuning (SFT)
```bash
accelerate launch --num_processes=2 --mixed_precision=fp16 -m praxis.cli train --config configs/sft_kaggle_7b_base.yaml
```

### 3. Stage 2 — Standard GRPO
```bash
accelerate launch --num_processes=2 --mixed_precision=fp16 -m praxis.cli rl --config configs/grpo_kaggle_7b.yaml
```

### 4. Stage 3 — `Praxis-EC` (Entropy-Guided Counterfactual GRPO)
```bash
python -m praxis.cli praxis-ec --config configs/praxis_ec_7b.yaml
```

### 5. Evaluation & Benchmarks
```bash
# Closed-loop Praxis-100 benchmark
python -m praxis.cli eval --config configs/eval_praxis100_7b.yaml

# Official BFCL v3 (Simple & Multiple)
python -m praxis.cli bfcl --config configs/eval.yaml --split BFCL_v3_simple.json --limit 400 --batch-size 16
python -m praxis.cli bfcl --config configs/eval.yaml --split BFCL_v3_multiple.json --limit 200 --batch-size 16

# Official HumanEval Pass@1
python -m praxis.cli humaneval --config configs/eval.yaml --limit 164 --batch-size 16
```

### 6. Unit Tests
```bash
python -m pytest -q
```

---

## Project Structure

```text
praxis/
├── configs/                    # SFT, GRPO, Praxis-EC, and evaluation YAML configs
├── notebooks/                  # Runner notebooks
├── praxis/
│   ├── cli.py                  # Unified CLI (prepare, train, rl, praxis-ec, eval, bfcl, humaneval)
│   ├── utils.py                # Chat template & distributed device utilities
│   ├── data/                   # Canonical Pydantic schemas & multi-source dataset adapters
│   ├── env/                    # Tool registry, context folding, RL task pool, Praxis-100 suite
│   ├── training/               # SFT, GRPO, and Praxis-EC trainers
│   ├── serving/                # Unified Hugging Face (batched) & vLLM client
│   └── eval/                   # Closed-loop harness, BFCL v3, and HumanEval evaluators
└── tests/                      # Unit & data-leakage verification tests
```
