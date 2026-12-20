# Praxis Benchmark & Runtime Report

All results below are directly observed from evaluation runs and local benchmarks in this repository.

---

## 1. Model Evaluation Results (`Qwen/Qwen2.5-1.5B` Raw Base)

| Model | BFCL Simple (`n=400`) | BFCL Multiple (`n=200`) | HumanEval (`n=164`) | Closed-Loop (`n=8`) | Avg Tool Calls |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw Base (`Qwen2.5-1.5B`)** | `32.0%` *(n=50)* | — | `37.8%` | `0.0%` | `0.0` |
| **`Praxis-SFT` (`darshvit20/praxis-sft-1.5b-base`)** | `84.8%` *(Fn Match: `98.2%`, Parsed: `98.5%`)* | — | — | `0.0%` | `1.0` |
| **`Praxis-GRPO` (`darshvit20/praxis-grpo-1.5b`)** | `85.0%` *(Fn Match: `98.2%`, Parsed: `98.5%`)* | `83.0%` *(Fn Match: `92.5%`, Parsed: `93.5%`)* | `39.0%` | `37.5%` | `7.5` |
| **`Praxis-EC` (`darshvit20/praxis-ec-1.5b`)** | **`85.2%`** *(Fn Match: `99.0%`, Parsed: `99.2%`)* | **`85.0%`** *(Fn Match: `96.0%`, Parsed: `98.0%`)* | **`39.0%`** | **`37.5%`** | **`4.0`** |

**Key Takeaways:**
- **`Praxis-EC`** achieved the highest accuracy across `BFCL_v3_simple` (`85.2%`) and `BFCL_v3_multiple` (`85.0%`), improved `HumanEval` (`37.8% -> 39.0%`), and reduced closed-loop tool calls by **`46.7%`** (`7.5 -> 4.0`) at equal pass rate.

---

## 2. 7B Checkpoints (`Qwen/Qwen2.5-7B` Raw Base)

| Checkpoint | BFCL Simple (`n=50`) | Status |
| :--- | :--- | :--- |
| **`Praxis-SFT-7B` (`darshvit20/praxis-sft-7b-base`)** | `56.0%` *(Fn Match: `58.0%`, Parsed: `58.0%`)* | Trained on `darshvit20/praxis-sft-v2` |
| **`Praxis-GRPO-7B` (`darshvit20/praxis-grpo-7b` / `-merged`)** | Pending full eval | Trained on `RL-50` (`coding`, `debugging`, `data`, `long_horizon`, `fullstack`); merged to FP16 for vLLM |

---

## 3. C++17 Runtime Engine Microbenchmark (`scripts/bench_cpp.py`)

Evaluates `<tool_call>...</tool_call>` extraction + JSON validation (`praxis_cpp/praxis_engine.dll` via `ctypes` vs. Python `re` + `json`).

- **Iterations:** `30,000`
- **Python (`regex + json`):** `0.4079s` (`73,545 calls/sec`)
- **C++17 + `ctypes`:** `0.3468s` (`86,514 calls/sec`)
- **Speedup:** **`1.18x`**

---

## 4. Test Suite (`python -m pytest -q`)

- **26 passed** (covering environment/tools, context compaction, data adapters/leakage checks, C++17 `ctypes` runtime, FastAPI sandbox endpoints, SSE streaming, and SQLite FTS5 BM25 memory recall).
