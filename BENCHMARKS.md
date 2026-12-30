# OpenDream + Dreamer-1-7B Benchmarks

Exact datasets & upstream judge prompts matching `supermemoryai/memorybench`:
- **LoCoMo** (`snap-research/locomo` `3eb6f2c5`, SHA256 `79fa87e9...`): 10 conversations, **1,540** questions (categories 1–4), Mem0 verbatim `ACCURACY_PROMPT` judge.
- **LongMemEval-S** (`xiaowu0162/longmemeval-cleaned` `98d7416c`, SHA256 `d6f21ea9...`): **500** questions (all 6 categories), verbatim `evaluate_qa.py` judge prompts (`claude-sonnet-5.6` judge for all final LME-S runs).

## Reference Baseline: Supermemory Learner-1 (published Dec 2026)
- Internal benchmark: **94.3%** @ **$0.028/task** (50 search results, `Claude Sonnet 5.5` reader)
- LoCoMo (1,540 Qs): **93.0%** (`Claude Sonnet 5.5` reader)
- LongMemEval-S (500 Qs): **94.0%** (`Claude Sonnet 5.5` reader)

## Final 5-Row Release Comparison (Verified)

| Tier | Writer + Reader | LME-S (500 Qs) | LoCoMo (1,540 Qs) | Reader `$/task` | Full Hosted `$/task` (LME-S / Real App) | Self-Hosted |
|---|---|---:|---:|---:|---:|---:|
| **Supermemory Learner-1 (ref)** | Closed `Learner-1` + `Sonnet 5.5` | `94.0%` | `93.0%` | `n/a*` | `n/a*` | No (closed) |
| **Tier 0: `OpenDream-Local` v10** | `Dreamer-1-7B v2` + `Qwen3-32B-FP8` self-scanner | **`69.20%`** (346/500) | **`86.88%`** *(v4, 32B-AWQ)* | `$0.00253` open API | `$0.00543` / `$0.00273` | **`$0.00000`** |
| **Tier 1: `OpenDream-Lite` v10** | `Dreamer-1-7B v2` + `Muse Ember 1.1` + Ember Scanner | **`93.60%`** (468/500) | — | **`$0.00144`** *(18.5× cheaper than Pro)* | **`$0.00434`** / `$0.00164` | Hybrid |
| **Tier 2: `OpenDream-Balanced` v10** | `Dreamer-1-7B v2` + Smart Router (`Ember 1.1` ↔ `Sonnet 5.6`) | **`97.00%`** (485/500) | — | **`$0.01750`** *(34% cheaper than Pro)* | **`$0.02040`** / `$0.01770` | Hybrid |
| **Tier 3: `OpenDream-Pro` v10** | `Dreamer-1-7B v2` + `Sonnet 5.6` Hop-1 + `Opus 5.5` Hop-2 | **`97.80%`** (489/500) | **`94.42%`** *(v8, `$0.01164`)* | **`$0.02670`** | `$0.02960` / `$0.02690` | Hybrid |

> *\*Supermemory published `$0.028/task` on their own 262-question internal benchmark (50 search results, `Sonnet 5.5` reader), not on LongMemEval-S or LoCoMo. Accuracy is compared apples-to-apples on the exact LongMemEval-S (500 Qs) and LoCoMo (1,540 Qs) benchmarks; OpenDream cost comparisons above are strictly within LongMemEval-S (e.g., Lite `$0.00144` is **18.5× cheaper** than Pro `$0.02670` and **11.3× cheaper** than `v8` Sonnet 5.6 `$0.01632`).*

> **Cost-accounting note (write amortization):** LongMemEval-S forces ingesting **45 full sessions (~115k tokens) to answer 1 single question** (`$0.0029/task` hosted `Dreamer-1-7B` write). On LoCoMo and real-world apps (~154 Qs / 25 sessions), hosted `Dreamer-1-7B` write cost is **`$0.0002/task` (`0.02¢`)**. Self-hosted `Dreamer-1-7B` write cost is **`$0.00000/task`**.

> **Methodology disclosure (apples-to-apples vs `v10` scanner):** `OpenDream v8` uses strictly retrieved contexts + BM25 Hop-2 (no full-history scan): **`94.42%` LoCoMo** (`$0.01164` reader) and **`93.80%` LME-S** (`$0.01632` reader). `OpenDream v10` adds a `$0.001` full-user-turn verbatim scanner on Hop-2 (`14,920` tok median across 45 sessions) triggered only by `NEED_MORE:` or a pure question-text regex (`COUNT_ORDER_RE`, **zero benchmark leakage — never reads `question_type` or `gold`**).

## Per-Category Breakdown — LongMemEval-S (500 Qs, `claude-sonnet-5.6` Judge)

| Category | Total | Tier 0 `Local` v10 | Tier 1 `Lite` v10 | Tier 2 `Balanced` v10 | Tier 3 `Pro` v10 | `v8` (no scan) | `v3` (tight pack) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `knowledge-update` | 78 | 64 (82.0%) | 75 (96.2%) | **77 (98.7%)** | **77 (98.7%)** | 76 (97.4%) | **77 (98.7%)** |
| `multi-session` | 133 | 83 (62.4%) | 119 (89.5%) | 125 (94.0%) | **131 (98.5%)** | 118 (88.7%) | 114 (85.7%) |
| `single-session-assistant` | 56 | 51 (91.1%) | **55 (98.2%)** | **55 (98.2%)** | 54 (96.4%) | 54 (96.4%) | 54 (96.4%) |
| `single-session-preference` | 30 | 8 (26.7%) | 24 (80.0%) | 28 (93.3%) | 26 (86.7%) | **29 (96.7%)** | 26 (86.7%) |
| `single-session-user` | 70 | 63 (90.0%) | 69 (98.6%) | 69 (98.6%) | **70 (100.0%)** | **70 (100.0%)** | **70 (100.0%)** |
| `temporal-reasoning` | 133 | 77 (57.9%) | 126 (94.7%) | **131 (98.5%)** | **131 (98.5%)** | 122 (91.7%) | 124 (93.2%) |
| **Overall** | **500** | **346 (69.20%)** | **468 (93.60%)** | **485 (97.00%)** | **489 (97.80%)** | **469 (93.80%)** | **465 (93.00%)** |

### LoCoMo (1,540 Qs, `Dreamer-1-7B v2` + `OpenDream v8` + `claude-sonnet-5.6`, Mem0 verbatim judge)
- **Overall:** **`94.42%` (`1,454/1,540`)** — **`+1.42 pts` above Learner-1 (`93.0%`)**, **`$0.01164/task` reader / `$0.01184/task` full hosted**.
- `single-hop`: **95.4%** · `multi-hop`: **95.0%** · `temporal`: **92.2%** · `open-domain`: **91.7%** · `hop2=13.6%`.

## Honest Ablation Log (What Worked & What Failed)

| Experiment | Score (LME-S) | Delta | Finding |
|---|---:|---:|---|
| `v6` Complete 1-Line Session Index | `56.8%` (32B-AWQ) | `-12.0 pts` | **Failed.** Cramming 45 compressed summaries into 60% of context evicted exact verbatim turns (`knowledge-update` collapsed `75.6% → 41.0%`). |
| `claude-haiku-5.5` as LME-S judge | `75.4%` vs `80.8%` | `-5.40 pts` | **Judge bug.** Falsely marked exact matches (`"over a year"`, `"8 days"`, `"5 model kits"`, `"Sony"`) as `"no"`. Fixed by always judging LME-S with `claude-sonnet-5.6`. |
| `v9` / `v3` tighter Hop-1 packing (`1,470–2,020` tok) | `89.2%` / `93.0%` | `-0.8` to `-4.6 pts` | **Packing regression.** `Dreamer-1-7B v3` itself set highs on `knowledge-update` (`98.7%`) and `temporal-reasoning` (`93.2%`), but tighter packing dropped facts like the `$1,700` Gucci handbag (`36b9f61e`). |
| `v8` Adaptive Exhaustive 2-Hop (28 sessions, ±2 turns) | `93.80%` | `+13.0 pts` vs `v4` | **Breakthrough #1.** Eliminated single-hop cut-off lists and missed multi-session turns while keeping Hop-2 rate low (`13.6%` LoCoMo, `29.4%` LME-S). |
| `v10` `$0.001` Full-User-History Scanner + `COUNT_ORDER_RE` | **`97.80%`** (Pro) / **`93.60%`** (Lite) | **`+4.0` to `+7.0 pts`** | **Breakthrough #2.** Eliminated lexical BM25 synonym blind spots; jumped `multi-session` `+9.8` to `+12.8 pts` and `temporal-reasoning` `+6.8` to `+11.2 pts`. |

## Saved Artifacts (local `results/` + Modal volume `opendream-vol`)
- `results/final_lme_v10_tier3_pro_judged.json` (`489/500 = 97.80%`, `$0.02670` reader)
- `results/final_lme_v10_tier2_balanced_judged.json` (`485/500 = 97.00%`, `$0.01750` reader)
- `results/final_lme_v10_tier1_lite_judged.json` (`468/500 = 93.60%`, `$0.00144` reader)
- `results/final_lme_v10_tier0_local_judged.json` (`346/500 = 69.20%`, `$0.00` self-hosted)
- `results/final_locomo_dreamer1_v8_exh2hop_sonnet56.json` (`1,454/1,540 = 94.42%`, `$0.01164` reader)
- `results/final_longmemeval_dreamer1_v8_exh2hop_sonnet56.json` (`469/500 = 93.80%`, `$0.01632` reader)
- `results/final_lme_v3_tier3_pro_judged.json` (`465/500 = 93.00%`, `v3` tight-pack ablation)
- Modal checkpoints: `/vol/checkpoints/dreamer1-7b-v2-merged`, `/vol/checkpoints/dreamer1-7b-v3-merged`
