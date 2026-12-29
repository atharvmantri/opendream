# OpenDream + Dreamer-1-7B

Open-source **dual-tier bitemporal memory engine** and fine-tuned **`Dreamer-1-7B`** memory writer built to beat closed-source dreaming APIs on **cost**, **write density**, and **self-hostability** (`$0.00/task` on your own hardware).

## Architecture

1. **Tier-0 Salience & Novelty Gate (`opendream/gate.py`)** — Zero-LLM filter drops pure greetings/filler turns before waking the extractor (eliminates mandatory 120-token CoT floors on no-ops).
2. **Deterministic Temporal Anchoring (`opendream/temporal.py`)** — Resolves relative dates (`yesterday`, `last week`, `two months ago`, `last year`, `next Friday`) against `session_date` into ISO-8601 dates *before* extraction.
3. **Tier-1 Compact Extractor: `Dreamer-1-7B` (`training/`)** — Fine-tuned `Qwen2.5-7B-Instruct` emitting ultra-compact structured JSON delta ops (`ADD`, `UPDATE`, `EXTEND`, `DERIVE`, `FORGET`) with zero filler prose (**4.52× fewer write output tokens** than base `Qwen2.5-7B-Instruct`).
   - **Zero benchmark leakage**: trained strictly on 350 disjoint synthetic worlds (`2,450` SFT examples).
4. **Dual-Tier Bitemporal Store (`opendream/store.py`)** —
   - **Tier 1 (`AtomicFact`)**: explicit `SUPERSEDES`/`EXTENDS`/`DERIVES` edges, `valid_from`/`valid_to`, superseded facts suppressed on `latest` queries and preserved for `history` queries.
   - **Tier 2 (`EntityDossier`)**: offline batch-compiled contradiction-resolved summaries + timelines per entity.
5. **Hybrid Graph + Cross-Encoder Retriever (`opendream/retriever.py`)** — BM25 + dense (`BAAI/bge-large-en-v1.5`) + 1-hop supersession graph + `BAAI/bge-reranker-v2-m3` cross-encoder across **both** atomic facts and anchored dialogue windows, with per-session diversity caps and **sort-after-pack** chronological ordering.

## Headline Numbers (see [BENCHMARKS.md](BENCHMARKS.md))

- **LoCoMo (1,540 Qs, Mem0 judge)**: **84.42%** (v2) at **`$0.00714/task`** (Sonnet 5.5 rates — **3.9× cheaper** than Supermemory Learner-1's `$0.028`) / **`$0.00036/task`** (32B API) / **`$0.00/task`** self-hosted. `single-hop`: **90.01%**.
- **LongMemEval-S (500 Qs, clean ablation)**: `Dreamer-1-7B` beats base `Qwen2.5-7B-Instruct` on accuracy (**56.4% vs 55.6%**, `+5.35%` assistant, `+2.86%` user, `+2.56%` knowledge-update) while cutting write tokens by **4.52×** (`$0.00451/task` vs `$0.00615/task`).
- **v3 sort-after-pack + `window_size=1` fix** is committed (`45a1c66`) and unit-tested (`9/9` passing); v3 cloud rerun was halted by Modal's `$30.00` workspace cap with 1 request left on LoCoMo.

## Quickstart

```bash
pip install -e ".[dev,retrieval]"
pytest -v tests/test_core.py
```

### Reproduce Cloud Training & Benchmarks (Modal H100)

```bash
modal run modal_app.py::stage_data
modal run modal_app.py::train_dreamer1
modal run modal_app.py::eval_cloud --skip-ingest --bench locomo
modal run modal_app.py::eval_cloud --skip-ingest --bench longmemeval
```

### Self-Host `Dreamer-1-7B` Locally (`$0.00/task`)

Pull `/vol/checkpoints/dreamer1-7b-merged` from Modal volume `opendream-vol`, convert to `Q4_K_M` GGUF with `llama.cpp`, then:

```bash
ollama create dreamer-1 -f Modelfile
```

## Repo Structure

```
opendream/      # Core engine (schema, temporal, gate, store, retriever, dreamer, cost, llm_client)
training/       # Disjoint synthetic world generator, LoRA SFT, and verifiable GRPO trainer
scripts/        # Exact LoCoMo & LongMemEval-S harnesses, batched Colab ingest, error analyzer
tests/          # Unit & regression tests (9/9 passing)
modal_app.py    # End-to-end Modal H100 vLLM training & benchmark suite
BENCHMARKS.md   # Full verified tables & ablation results
Modelfile       # Ollama self-hosted config for Dreamer-1-7B
```
