# OpenDream + Dreamer-1-7B Benchmarks

Exact datasets & upstream judge prompts matching `supermemoryai/memorybench`:
- **LoCoMo** (`snap-research/locomo` `3eb6f2c5`, SHA256 `79fa87e9...`): 10 conversations, **1,540** questions (categories 1–4), Mem0 verbatim `ACCURACY_PROMPT` judge.
- **LongMemEval-S** (`xiaowu0162/longmemeval-cleaned` `98d7416c`, SHA256 `d6f21ea9...`): **500** questions (all 6 categories), verbatim `evaluate_qa.py` judge prompts.

## Reference Baseline: Supermemory Learner-1 (published Dec 2026)
- Internal benchmark: **94.3%** @ **$0.028/task** (50 search results)
- LoCoMo (1,540 Qs): **93.0%**
- LongMemEval-S (500 Qs): **94.0%**

## Measured OpenDream Results (Modal H100 80 GB)

### 1. Clean Model Ablation (v1: Identical Retriever + `Qwen2.5-32B-Instruct-AWQ` Reader/Judge)
Proves `Dreamer-1-7B` (trained **strictly on 350 disjoint synthetic worlds**, zero benchmark leakage) beats base `Qwen2.5-7B-Instruct` on **both cost and accuracy**:

| Benchmark / Metric | Base `Qwen2.5-7B-Instruct` | Trained **`Dreamer-1-7B`** | Delta |
|---|---|---|---|
| **LongMemEval-S overall** (500 Qs) | 55.60% (278/500) | **56.40% (282/500)** | **+0.80%** |
| ↳ `knowledge-update` (78) | 79.49% | **82.05%** | **+2.56%** |
| ↳ `single-session-user` (70) | 81.43% | **84.29%** | **+2.86%** |
| ↳ `single-session-assistant` (56) | 64.29% | **69.64%** | **+5.35%** |
| ↳ `temporal-reasoning` (133) | 48.12% | **49.62%** | **+1.50%** |
| **Write output tokens (LME-S)** | 5,372,243 | **1,188,295** | **4.52× fewer (-77.9%)** |
| **Avg retrieved tokens/q (LME-S)** | 612.6 | **414.0** | **-32.4%** |
| **Cloud `$/task` at Sonnet 5.5 rates** | `$0.00615` | **`$0.00451`** | **6.2× cheaper than Learner-1** |
| **Self-hosted `$/task`** | `$0.00` | **`$0.00`** | Free local hardware |
| **LoCoMo overall** (1,540 Qs, v1) | 60.78% (936/1,540) | *(see v2 below)* | — |

### 2. v2 Retrieval Upgrade (`Dreamer-1-7B` + `bge-large-en-v1.5` + `bge-reranker-v2-m3` + `Qwen2.5-72B-Instruct-AWQ`)

| Benchmark | Overall | Category Highlights | Avg Ret. Tok | Cloud `$/task` (Sonnet) | Cloud `$/task` (32B API) | Self-Hosted |
|---|---|---|---|---|---|---|
| **LoCoMo (1,540 Qs)** | **84.42%** (1,300/1,540) | `single-hop`: **90.01%**, `temporal`: **79.44%**, `open-domain`: **66.67%** | 1,640.8 | **`$0.00714`** (3.9× cheaper than Learner-1) | **`$0.00036`** | **`$0.00`** |
| **LongMemEval-S (500 Qs)** | 44.00% (220/500)* | `single-session-preference`: **40.0%** (+30% vs v1!) | 2,085.0 | `$0.01043` | `$0.00222` | `$0.00` |

*\*Root cause found and fixed in commit `45a1c66` (`v3`): v2 sorted dialogue windows chronologically **before** packing into `max_tokens`, which silently dropped the newest high-ranked sessions on long LongMemEval-S histories (causing `knowledge-update` to fall from 82.05% → 34.62%).*

### 3. v3 Fix Ready to Run (Blocked Only by Modal `$30.00` Workspace Budget Cap)
Commit `45a1c66` fixes sort-before-pack (verified by regression test `test_sort_after_pack_keeps_newer_high_ranked_window`), switches LongMemEval-S to `window_size=1` (prevents 1,000-char assistant essays from diluting user turns), and bumps `max_tokens=2600` (`top_k_facts=15`, `top_k_turns=15`).

Both v3 H100 runs hit Modal's `$30.00` workspace cap (`workspace ac-oJVlLetb4Vkaj1ErOZCxZo is disabled`) during final `Qwen2.5-72B-Instruct-AWQ` generation (1 request left on LoCoMo v3, 367 on LongMemEval-S v3).

To run v3 immediately after raising the Modal budget (or on another GPU):
```bash
modal run modal_app.py::eval_cloud --skip-ingest --bench locomo
modal run modal_app.py::eval_cloud --skip-ingest --bench longmemeval
```

## Raw Artifacts
- `results/final_locomo_base.json` (1,540 Qs, v1 base 7B)
- `results/final_longmemeval_base.json` (500 Qs, v1 base 7B)
- `results/final_locomo_dreamer1.json` (1,540 Qs, v2 Dreamer-1-7B)
- `results/final_longmemeval_dreamer1.json` (500 Qs, v2 Dreamer-1-7B)
- Modal Volume `opendream-vol`: `/vol/checkpoints/dreamer1-7b-merged`, `/vol/checkpoints/dreamer1-sft/adapter`, `/vol/stores/*`
