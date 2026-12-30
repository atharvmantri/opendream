# OpenDream + Dreamer-1-7B

Open-source **dual-tier bitemporal memory engine**, fine-tuned **`Dreamer-1-7B`** memory writer, and **full-user-history Hop-2 scanner** — built as a transparent, reproducible, multi-tier alternative to closed-source dreaming APIs like Supermemory Learner-1.

## Final Verified Leaderboard (see [BENCHMARKS.md](BENCHMARKS.md) for full ablations & methodology)

Exact datasets & upstream judge prompts matching `supermemoryai/memorybench`:
- **LongMemEval-S** (`xiaowu0162/longmemeval-cleaned`): **500 Qs**, all 6 categories, verbatim `evaluate_qa.py` prompt judged by `claude-sonnet-5.6`.
- **LoCoMo** (`snap-research/locomo`): **1,540 Qs** (categories 1–4), verbatim Mem0 `ACCURACY_PROMPT` judge.

| Tier | Stack (1 Dreamer + Reader) | LongMemEval-S (500 Qs) | LoCoMo (1,540 Qs) | Reader `$/task` | Full Hosted `$/task` (LME-S / Real App) | Self-Hosted |
|---|---|---:|---:|---:|---:|---:|
| **Supermemory Learner-1 (ref)** | Closed `Learner-1` + `Sonnet 5.5` | `94.0%` | `93.0%` | `n/a*` | `n/a*` | No (closed) |
| **Tier 0: `OpenDream-Local` v10** | `Dreamer-1-7B` + `Qwen3-32B-FP8` self-scanner | **`69.20%`** (346/500) | **`86.88%`** *(v4)* | `$0.00253` open API | `$0.00543` / `$0.00273` | **`$0.00000`** |
| **Tier 1: `OpenDream-Lite` v10** | `Dreamer-1-7B` + `Muse Ember 1.1` + Ember Scanner | **`93.60%`** (468/500) | — | **`$0.00144`** *(18.5× cheaper than Pro)* | **`$0.00434`** / `$0.00164` | Hybrid |
| **Tier 2: `OpenDream-Balanced` v10** | `Dreamer-1-7B` + Smart Router (`Ember 1.1` ↔ `Sonnet 5.6`) | **`97.00%`** (485/500) | — | **`$0.01750`** *(34% cheaper than Pro)* | **`$0.02040`** / `$0.01770` | Hybrid |
| **Tier 3: `OpenDream-Pro` v10** | `Dreamer-1-7B` + `Sonnet 5.6` Hop-1 + `Opus 5.5` Hop-2 | **`97.80%`** (489/500) | **`94.42%`** *(v8, `$0.01164`)* | **`$0.02670`** | `$0.02960` / `$0.02690` | Hybrid |

> *\*Supermemory published `$0.028/task` on their own 262-question internal benchmark (50 search results, `Sonnet 5.5` reader), not on LongMemEval-S or LoCoMo. Accuracy is compared apples-to-apples on the exact LongMemEval-S (500 Qs) and LoCoMo (1,540 Qs) benchmarks; OpenDream cost comparisons above are strictly within LongMemEval-S (e.g., Lite `$0.00144` is **18.5× cheaper** than Pro `$0.02670` and **11.3× cheaper** than `v8` Sonnet 5.6 `$0.01632`).*

### Apples-to-Apples Retrieval Baseline (`OpenDream v8`, NO full-history scanner)
- **LoCoMo (1,540 Qs, `Dreamer-1-7B v2` + `Sonnet 5.6`):** **`94.42%`** (`1,454/1,540`) @ **`$0.01164/task` reader** / `$0.01184` full hosted (**`+1.42 pts`** above Learner-1 `93.0%`).
- **LongMemEval-S (500 Qs, `Dreamer-1-7B v2` + `Sonnet 5.6`):** **`93.80%`** (`469/500`) @ **`$0.01632/task` reader** / `$0.01922` full hosted (**within 1 question** of Learner-1 `94.0%`).

## Why `OpenDream v10` Jumped `+4.0` to `+7.0` Points
1. **88% of a 122k-token haystack is verbose assistant prose.** All user turns across all 45 LongMemEval-S sessions combined are only **`14,920` tokens median**.
2. **The `$0.001` Full-User-History Scanner:** On Hop-2 (`NEED_MORE:` OR zero-leakage `COUNT_ORDER_RE` question-text regex), scanning all user turns with `Muse Ember 1.1` (`$0.07/1M` in) eliminates lexical BM25 blind spots (`musical instruments` → *guitar/ukulele/piano*, `jewelry` → *ring/necklace/earrings*) and returns only `~250–600` surgical verbatim tokens.
   - `OpenDream-Lite` (`Muse Ember 1.1`): `86.60%` → **`93.60%`** (**`+7.00 pts`**, `multi-session` `+12.8 pts`, `temporal-reasoning` `+11.2 pts`).
   - `OpenDream-Pro` (`Sonnet 5.6` + `Opus 5.5` Hop-2): `93.80%` → **`97.80%`** (**`+4.00 pts`**, `multi-session` **`98.5%`**, `temporal-reasoning` **`98.5%`**, `knowledge-update` **`98.7%`**, `single-session-user` **`100.0%`**).

## Architecture

1. **Tier-0 Salience & Novelty Gate (`opendream/gate.py`)** — Zero-LLM filter drops pure greetings/filler turns before waking the extractor.
2. **Deterministic Temporal Anchoring (`opendream/temporal.py`)** — Resolves relative dates into ISO-8601 + explicit `(X days / Y weeks / Z months before CURRENT_DATE)` offsets before extraction and retrieval.
3. **Tier-1 Compact Extractor: `Dreamer-1-7B` (`training/`)** — Fine-tuned `Qwen2.5-7B-Instruct` emitting ultra-compact JSON delta ops (`ADD`, `UPDATE`, `EXTEND`, `DERIVE`, `FORGET`) with zero filler prose (**4.52× fewer write output tokens** than base `Qwen2.5-7B-Instruct`). Trained strictly on disjoint synthetic OpenDojo worlds (**zero benchmark data leakage**).
4. **Dual-Tier Bitemporal Store (`opendream/store.py`)** — Atomic facts with `SUPERSEDES`/`EXTENDS`/`DERIVES` edges + offline contradiction-resolved `EntityDossier` summaries.
5. **Hybrid Graph + Cross-Encoder Retriever + Full-History Scanner (`opendream/retriever.py`, `scripts/eval_2hop_kiro.py`)** — BM25 + dense (`BAAI/bge-large-en-v1.5`) + `BAAI/bge-reranker-v2-m3`, overlapping stride-2 windows, sort-after-pack ordering, zero-leakage smart routing, and Hop-2 full-user-turn verbatim scanning.

## Quickstart & Verification

```bash
pip install -e ".[dev,retrieval]"
PYTHONPATH=. python3 -m pytest -q tests/test_core.py   # 16 passed
```

### Reproduce Multi-Tier `OpenDream v10` Evaluations

```bash
# Tier 1: OpenDream-Lite (Muse Ember 1.1 + Ember Scanner)
python3 scripts/eval_2hop_kiro.py --contexts results/contexts_v4.json \
  --raw-data external/data/longmemeval_s_cleaned.json --out results/final_lme_v10_tier1_lite.json \
  --bench longmemeval --answer-backend opencode --answer-model opencode-go/muse-ember-1.1 \
  --ember-scanner --force-hop2-counting --exhaustive-hop2 --workers 16 --hop2-max-tokens 1200 --skip-judge --resume

# Tier 2: OpenDream-Balanced (Zero-Leakage Smart Router: Ember 1.1 <-> Sonnet 5.6)
python3 scripts/eval_2hop_kiro.py --contexts results/contexts_v4.json \
  --raw-data external/data/longmemeval_s_cleaned.json --out results/final_lme_v10_tier2_balanced.json \
  --bench longmemeval --answer-backend opencode --answer-model opencode-go/muse-ember-1.1 \
  --hop2-backend kiro --hop2-model claude-sonnet-5.6 --smart-router \
  --ember-scanner --force-hop2-counting --exhaustive-hop2 --workers 16 --hop2-max-tokens 1200 --skip-judge --resume

# Tier 3: OpenDream-Pro (Sonnet 5.6 Hop-1 + Opus 5.5 Hop-2 + Ember Scanner)
python3 scripts/eval_2hop_kiro.py --contexts results/contexts_v4.json \
  --raw-data external/data/longmemeval_s_cleaned.json --out results/final_lme_v10_tier3_pro.json \
  --bench longmemeval --answer-backend kiro --answer-model claude-sonnet-5.6 \
  --hop2-backend kiro --hop2-model claude-opus-5.5 \
  --ember-scanner --force-hop2-counting --exhaustive-hop2 --workers 16 --hop2-max-tokens 1200 --skip-judge --resume

# Tier 0: 100% Open-Source Self-Hosted (4x L40S, $0.00 self-hosted)
modal run modal_app.py::run_v10_local_lme_parallel --n-shards 4
```

### Trained Checkpoints on Modal Volume `opendream-vol`
- `/vol/checkpoints/dreamer1-7b-v2-merged` (101 OpenDojo worlds + 1,000 structured SFT + 60-step GRPO)
- `/vol/checkpoints/dreamer1-7b-v3-merged` (450 rich OpenDojo worlds + numeric/currency/preference/update GRPO — 80 steps)

## Repo Structure

```
opendream/      # Core engine (schema, temporal, gate, store, retriever, dreamer, cost, llm_client)
training/       # Disjoint synthetic OpenDojo world generator, LoRA SFT, and verifiable GRPO trainer
scripts/        # Multi-tier 2-hop + Ember scanner harness, rejudge script, live dashboard server
tests/          # Unit & regression tests (16/16 passing)
modal_app.py    # End-to-end Modal L40S training, ingest, and open-source vLLM evaluation suite
BENCHMARKS.md   # Full verified leaderboard, per-category tables, and failed ablations
Modelfile       # Ollama self-hosted config for Dreamer-1-7B
```
