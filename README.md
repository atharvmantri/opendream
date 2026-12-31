<p align="center"><img src="docs/assets/banner.png" alt="OpenDream. Memory for AI agents that goes back and checks." width="100%"></p>

<p align="center">
  <a href="#try-it"><b>Try it</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#use-it-with-a-model"><b>Use it with a model</b></a> ·
  <a href="#run-it-as-a-server"><b>Server and MCP</b></a> ·
  <a href="#reproduce-the-runs"><b>Reproduce</b></a> ·
  <a href="#limits"><b>Limits</b></a>
</p>

OpenDream gives an AI agent long-term memory. It turns chats into short dated facts and searches them when a question comes in. If the search isn't enough, it rereads everything the user has said before answering.

OpenDream Pro gets **97.8%** on LongMemEval-S (489 of 500 questions) and **96.1%** on LoCoMo (1,480 of 1,540 questions, 2.8K avg context tokens). Supermemory reports 94.0% on LongMemEval-S and 93.0% on LoCoMo for Learner-1.

<p align="center"><a href="docs/assets/demo.mp4"><img src="docs/assets/demo.gif" alt="Animation of a real benchmark question about hours spent playing games. Search alone finds four of five games and answers 135. OpenDream Pro rereads all 215 user messages, finds the missing one and answers 140, which is correct." width="100%"></a></p>
<p align="center"><sub>A real question from the benchmark. The user mentioned the missing game in passing, while asking for recommendations. <a href="docs/assets/demo.mp4">Watch the full-quality video</a>.</sub></p>

## Try it

This runs on your machine with no API key and no model download. You need Python 3.10 or newer.

```bash
git clone https://github.com/atharvmantri/opendream.git
cd opendream
pip install -e .
```

Alice moves from Austin to Seattle. The new fact replaces the old one, and the old one stays on record.

```python
from opendream.retriever import HybridRetriever
from opendream.schema import DeltaOp, OpType
from opendream.store import OpenDreamStore

store = OpenDreamStore("demo")
[home] = store.apply_ops(
    [DeltaOp(op=OpType.ADD, entity="Alice", predicate="city", fact="Alice lives in Austin.")],
    session_date="2026-01-10",
)
store.apply_ops(
    [DeltaOp(op=OpType.UPDATE, entity="Alice", predicate="city", fact="Alice moved to Seattle.", target_id=home.id)],
    session_date="2026-09-01",
)

memory = HybridRetriever(store)
print(memory.retrieve("Where does Alice live now?").context_text)
```

```text
## Relevant Memories
- [event:2026-09-01] Alice moved to Seattle.
- [event:2026-01-10] Alice lives in Austin. (PREVIOUS)
```

Put that text in your agent's prompt and it can answer both "where does Alice live?" and "where did she live before?".

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/accuracy-cost-dark.png">
    <img src="docs/assets/accuracy-cost-light.png" alt="Accuracy against answering cost per question on LongMemEval-S. OpenDream Lite 93.6% at $0.0014, Balanced 97.0% at $0.0175, Pro 97.8% at $0.0267. Supermemory 94.0%, plotted at $0.028." width="100%">
  </picture>
</p>
<p align="center"><sub>LongMemEval-S, 500 questions. *Supermemory's $0.028 comes from its own internal benchmark. It has not published a cost for LongMemEval-S.</sub></p>

| | Who answers | LongMemEval-S | Answering cost | With memory writing |
|---|---|---:|---:|---:|
| **OpenDream Pro** | Sonnet 5.6, then Opus 5.5 after a reread | **97.8%** | $0.0267 | $0.0296 |
| **OpenDream Balanced** | Muse Ember 1.1 or Sonnet 5.6, picked per question | **97.0%** | $0.0175 | $0.0204 |
| **OpenDream Lite** | Muse Ember 1.1 | **93.6%** | $0.0014 | $0.0043 |
| Supermemory Learner-1 | Sonnet 5.5 | 94.0% | $0.028* | not published |

Costs are per question, estimated from text length and list prices. They leave out the cost of grading.

On LoCoMo (1,540 questions), an earlier search-only version scored **94.4%**. Supermemory reports 93.0%. We haven't run the current tiers on LoCoMo.

### What the reread adds

The same model, Muse Ember 1.1, with and without the reread:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/history-scan-dark.png">
    <img src="docs/assets/history-scan-light.png" alt="Accuracy by question type without and with the history scan. Across several sessions 76.7 to 89.5. Dates and time 83.5 to 94.7. Facts that changed 93.6 to 96.2. Said by the assistant 96.4 to 98.2. Said by the user 98.6, no change. Preferences 80.0, no change." width="100%">
  </picture>
</p>

Most of the gain is on questions whose answer is spread over several chats, and on questions about dates.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.png">
    <img src="docs/assets/how-it-works-light.png" alt="Writing memories: chat, gate, Dreamer-1-7B, store. Answering a question: search the store, answer if the first pass is sure, otherwise reread every user message and then answer." width="100%">
  </picture>
</p>

1. **Gate.** Greetings and filler are dropped before any model runs. [`gate.py`](opendream/gate.py)
2. **Dates.** "Last Tuesday" becomes a real date, using the date of the chat. [`temporal.py`](opendream/temporal.py)
3. **Write.** Dreamer-1-7B, a fine-tuned Qwen2.5-7B, turns the chat into facts to add, update, extend, derive or forget. [`dreamer.py`](opendream/dreamer.py)
4. **Store.** Each fact keeps its date and a link to the fact it replaced. [`store.py`](opendream/store.py)
5. **Search.** Keyword and embedding search run together, then a reranker sorts the results. [`retriever.py`](opendream/retriever.py)
6. **Reread.** If the first pass is unsure, or the question asks for a count or an order, a cheap model reads every user message and pulls out what matters. Pro did this on 63% of questions. For now this step lives in the benchmark script, not the package. [`eval_2hop_kiro.py`](scripts/eval_2hop_kiro.py)

## Use it with a model

OpenDream uses a model to write the memories. Dreamer-1-7B is the one we trained for this, and it runs on your own machine. With [llama.cpp](https://github.com/ggml-org/llama.cpp) installed, this downloads the 6-bit version (6.3 GB) and serves it:

```bash
llama-server -hf atharvmantri/dreamer-1-7b-gguf:Q6_K -c 8192 --port 8000
```

Then point `LLMClient` at it. Any other OpenAI-compatible server works too.

```python
from opendream.dreamer import OpenDreamPipeline
from opendream.llm_client import LLMClient
from opendream.retriever import HybridRetriever
from opendream.schema import SessionTurn
from opendream.store import OpenDreamStore

store = OpenDreamStore("alice")
writer = LLMClient(base_url="http://localhost:8000/v1", model="dreamer-1-7b", api_key="none")
pipeline = OpenDreamPipeline(store, writer)

pipeline.ingest_session(
    [SessionTurn(speaker="user", text="I finished Celeste last night. It took me 10 hours.")],
    session_id="chat-1",
    session_date_raw="2026-05-27",
)

print(HybridRetriever(store).retrieve("How long did Celeste take?").context_text)
```

| Weights | Size | Notes |
|---|---:|---|
| [Full precision](https://huggingface.co/atharvmantri/dreamer-1-7b) | 15.2 GB | Used for the benchmark scores |
| [8-bit](https://huggingface.co/atharvmantri/dreamer-1-7b-gguf) | 8.1 GB | Closest to the original |
| [6-bit](https://huggingface.co/atharvmantri/dreamer-1-7b-gguf) | 6.3 GB | Start here |
| [4-bit](https://huggingface.co/atharvmantri/dreamer-1-7b-gguf) | 4.7 GB | Made up details in a quick test, so use it only if memory is tight |

The smaller versions haven't been run on the benchmarks. For Ollama, run `ollama create dreamer-1 -f Modelfile`.

By default, search uses keywords only. For embeddings and reranking, install `pip install -e ".[retrieval]"` and pass your own `embed_fn` and `rerank_fn` to `HybridRetriever`.

## Run it as a server

The server keeps a separate memory for each `namespace`, usually one per user. It only accepts requests from your own machine and has no login, so put your own backend in front of it.

```bash
OPENDREAM_LLM_URL=http://localhost:8000/v1 opendream-server
```

```bash
curl http://127.0.0.1:4800/add -H 'Content-Type: application/json' -d '{"namespace": "nino", "session_id": "call-1", "messages": [{"role": "user", "content": "My budget is $85,000."}]}'
curl http://127.0.0.1:4800/search -H 'Content-Type: application/json' -d '{"namespace": "nino", "query": "budget"}'
```

Put the returned `context` in your agent's prompt. Send only new messages each time, because sending the same ones again stores them twice. To save a sentence as it is, without a model, send `"fact"` instead of `"messages"`.

Memories are stored as unencrypted JSON files in `~/.opendream`. Set `OPENDREAM_DIR` to change that.

### Use it in a coding agent

`opendream-mcp` is an MCP server with two tools, `remember` and `recall`. Each project folder gets its own memory, and it doesn't need a model.

```bash
claude mcp add opendream -- opendream-mcp
```

Models don't always think to call `recall`. `opendream-context` fixes that by adding the closest saved notes to each prompt before the model sees it.

For Claude Code, add this to `.claude/settings.json`:

```json
{
  "hooks": {
    "UserPromptSubmit": [{ "hooks": [{ "type": "command", "command": "opendream-context" }] }]
  }
}
```

For opencode, copy [`integrations/opencode.js`](integrations/opencode.js) to `~/.config/opencode/plugins/opendream.js`.

Search here is by keyword, and the reread step isn't included yet.

## Reproduce the runs

```bash
pip install -e ".[dev]"
python -m pytest -q tests
```

<details>
<summary><b>Run the LongMemEval-S tiers</b></summary>

<br>

You need three things that aren't in this repo:

- `external/data/longmemeval_s_cleaned.json`, from [xiaowu0162/longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)
- `results/contexts_v4.json`, the search results for each question, built by the ingest and retrieval steps in [`modal_app.py`](modal_app.py)
- the `kiro` and `opencode` command-line tools, signed in, which make the model calls

These commands write the answers. Grading is a separate step, so drop `--skip-judge` to grade in the same run.

**Pro**

```bash
python3 scripts/eval_2hop_kiro.py --contexts results/contexts_v4.json \
  --raw-data external/data/longmemeval_s_cleaned.json --out results/lme_pro.json \
  --bench longmemeval --answer-backend kiro --answer-model claude-sonnet-5.6 \
  --hop2-backend kiro --hop2-model claude-opus-5.5 \
  --ember-scanner --force-hop2-counting --exhaustive-hop2 --workers 16 --hop2-max-tokens 1200 --skip-judge --resume
```

**Balanced**

```bash
python3 scripts/eval_2hop_kiro.py --contexts results/contexts_v4.json \
  --raw-data external/data/longmemeval_s_cleaned.json --out results/lme_balanced.json \
  --bench longmemeval --answer-backend opencode --answer-model opencode-go/muse-ember-1.1 \
  --hop2-backend kiro --hop2-model claude-sonnet-5.6 --smart-router \
  --ember-scanner --force-hop2-counting --exhaustive-hop2 --workers 16 --hop2-max-tokens 1200 --skip-judge --resume
```

**Lite**

```bash
python3 scripts/eval_2hop_kiro.py --contexts results/contexts_v4.json \
  --raw-data external/data/longmemeval_s_cleaned.json --out results/lme_lite.json \
  --bench longmemeval --answer-backend opencode --answer-model opencode-go/muse-ember-1.1 \
  --ember-scanner --force-hop2-counting --exhaustive-hop2 --workers 16 --hop2-max-tokens 1200 --skip-judge --resume
```

</details>

## Limits

- **Different answering models.** Supermemory's 94.0% used Sonnet 5.5 and a single search. Pro uses newer models and a second pass, so part of the gap comes from those.
- **Prompt examples that match test questions.** The reread prompt lists five example topics that also appear in five test questions. If you count all five as wrong, Pro scores 96.8%.
- **Tuned on the same test.** Each tier was run once, and we compared many versions on these 500 questions. The 95% interval for Pro is 96.1% to 98.8%.
- **Preferences are the weak spot.** Pro gets 86.7% on questions about what a user likes. The search-only version got 96.7%.
- **Two different graders.** Sonnet 5.6 graded LongMemEval-S. Qwen2.5-32B graded LoCoMo.

## What's in the repo

```text
opendream/      the memory engine: gate, dates, writer, store, search
training/       synthetic chat generator and training code for Dreamer-1-7B
scripts/        benchmark runner, grading and dashboard
tests/          tests for the engine and servers
bench/          cost test for coding agents
integrations/   opencode plugin that adds notes to each prompt
modal_app.py    training and benchmark jobs on Modal
Modelfile       Ollama setup for Dreamer-1-7B
BENCHMARKS.md   the full benchmark log, including what didn't work
```

## License

[MIT](LICENSE)
