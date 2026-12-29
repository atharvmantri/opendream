"""Fast batched GPU ingestion script for Colab T4 (LoCoMo & LongMemEval-S).

Runs OpenDream's 3-tier pipeline directly on GPU with:
- Batched HF transformers generation (no HTTP overhead!)
- Optional LoRA adapter (for trained Dreamer-1-3B vs base Qwen2.5-3B-Instruct)
- Content-hash caching (sha256(date + transcript)) so duplicate sessions across
  LongMemEval-S questions are extracted ONCE.
- Exports compact JSON OpenDreamStore files ready to download for apples-to-apples
  Sonnet 5.5 answering & Mem0/LongMemEval judging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from opendream.dreamer import (
    DOSSIER_SYSTEM_PROMPT,
    EXTRACTOR_SYSTEM_PROMPT,
    _extract_json_obj,
    parse_delta_ops,
)
from opendream.gate import filter_turns
from opendream.schema import EntityDossier, SessionTurn
from opendream.store import OpenDreamStore
from opendream.temporal import anchor_relative_dates, parse_session_date


class BatchedHFGenerator:
    def __init__(self, base_model: str, adapter_dir: Optional[str] = None, load_in_4bit: bool = False) -> None:
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_cfg = None
        if load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        print(f"Loading {base_model} (adapter={adapter_dir}, 4bit={load_in_4bit}, dtype={dtype})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_cfg,
            torch_dtype=dtype if not load_in_4bit else None,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_dir:
            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        self.model = model
        self.total_in_tok = 0
        self.total_out_tok = 0
        self.total_calls = 0

    @torch.inference_mode()
    def generate_batch(self, prompts: list[list[dict[str, str]]], max_new_tokens: int = 512, batch_size: int = 8) -> list[str]:
        if not prompts:
            return []
        outputs: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            texts = [
                self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in chunk
            ]
            enc = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2560,
            ).to(self.model.device)
            in_len = enc["input_ids"].shape[1]
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            for j in range(len(chunk)):
                new_ids = gen[j, in_len:]
                # Trim trailing pad
                n_out = int((new_ids != self.tokenizer.pad_token_id).sum().item())
                self.total_in_tok += int(enc["attention_mask"][j].sum().item())
                self.total_out_tok += n_out
                self.total_calls += 1
                outputs.append(self.tokenizer.decode(new_ids, skip_special_tokens=True).strip())
        return outputs


def load_locomo_sessions(conv: dict) -> list[tuple[str, str, list[SessionTurn], list[str]]]:
    c = conv["conversation"]
    speakers = [c.get("speaker_a", "Speaker A"), c.get("speaker_b", "Speaker B")]
    indices = sorted(int(k.split("_")[1]) for k in c.keys() if re.fullmatch(r"session_\d+", k))
    out = []
    for idx in indices:
        dt = c.get(f"session_{idx}_date_time", "")
        turns = [
            SessionTurn(
                speaker=t.get("speaker", ""),
                text=t.get("text", ""),
                dia_id=t.get("dia_id"),
                caption=t.get("blip_caption"),
            )
            for t in c.get(f"session_{idx}", [])
        ]
        out.append((f"session_{idx}", dt, turns, speakers))
    return out


def chunk_turns(turns: list[SessionTurn], iso_date: Optional[str], max_chars: int = 3200) -> tuple[list[str], list[str]]:
    lines = []
    for t in turns:
        text, _ = anchor_relative_dates(t.text, iso_date)
        line = f"{t.speaker}: {text}"
        if t.caption:
            line += f" [shared photo: {t.caption}]"
        lines.append(line)
    chunks, cur, cur_len = [], [], 0
    for line in lines:
        if cur and cur_len + len(line) > max_chars:
            chunks.append("\n".join(cur))
            cur, cur_len = [line], len(line)
        else:
            cur.append(line)
            cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return lines, chunks


def ingest_locomo(
    gen: BatchedHFGenerator,
    data_path: str,
    out_dir: Path,
    batch_size: int = 8,
    compile_dossiers: bool = True,
    convs: Optional[list[int]] = None,
) -> dict:
    data = json.load(open(data_path, encoding="utf-8"))
    indices = convs if convs is not None else list(range(len(data)))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = []

    for i in indices:
        conv = data[i]
        sid = conv.get("sample_id", f"conv-{i}")
        store = OpenDreamStore(namespace=sid)
        sessions = load_locomo_sessions(conv)

        # Process sequentially per conversation so UPDATE/EXTEND sees prior memories!
        for sess_id, dt, turns, speakers in sessions:
            iso_obj = parse_session_date(dt)
            iso_date = iso_obj.isoformat() if iso_obj else dt
            kept, _, _ = filter_turns(turns)
            if not kept:
                store.sessions_ingested += 1
                continue
            lines, chunks = chunk_turns(kept, iso_date)
            for line in lines:
                store.turns.append({
                    "session_id": sess_id,
                    "date": iso_date or "",
                    "speaker": line.split(":", 1)[0],
                    "text": line,
                })
            # Batch chunks of this session together
            prompts = []
            for ch in chunks:
                existing = store.find_related_existing(ch, entities=speakers, limit=10)
                ex_str = "\n".join(f"{f.id} | {f.render_compact()}" for f in existing) if existing else "(none)"
                prompts.append([
                    {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": f"SESSION_DATE: {iso_date or 'unknown'}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n{ch}"},
                ])
            outputs = gen.generate_batch(prompts, max_new_tokens=512, batch_size=batch_size)
            for idx, out in enumerate(outputs):
                ops = parse_delta_ops(out)
                store.apply_ops(ops, source_id=f"{sess_id}#c{idx}", session_date=iso_date, speakers=speakers)
            store.sessions_ingested += 1

        # Tier-2 offline batch dreamer: compile EntityDossiers in one batch!
        if compile_dossiers:
            targets = store.dirty_entities(min_facts=3)[:12]
            d_prompts, d_meta = [], []
            for ent in targets:
                facts = store.get_entity_facts(ent, include_inactive=True, limit=60)
                if len(facts) < 3:
                    continue
                facts_str = "\n".join(f"- {f.render_compact()}" for f in facts)
                d_prompts.append([
                    {"role": "system", "content": DOSSIER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"ENTITY: {ent}\nATOMIC_FACTS (chronological):\n{facts_str}"},
                ])
                d_meta.append((ent, facts))
            if d_prompts:
                d_outs = gen.generate_batch(d_prompts, max_new_tokens=400, batch_size=batch_size)
                for (ent, facts), raw in zip(d_meta, d_outs):
                    d_json = _extract_json_obj(raw)
                    if d_json.get("summary"):
                        store.set_dossier(EntityDossier(
                            entity=ent,
                            summary=str(d_json.get("summary", "")).strip(),
                            timeline=[str(x) for x in (d_json.get("timeline") or [])][:12],
                            preferences=[str(x) for x in (d_json.get("preferences") or [])][:10],
                            relationships=[str(x) for x in (d_json.get("relationships") or [])][:8],
                            updated_at=facts[-1].session_date,
                            fact_count=len(facts),
                            dirty=False,
                        ))

        store.save(out_dir / f"{sid}.json")
        print(f"[locomo {sid}] facts={len(store.facts)} active={store.active_fact_count()} dossiers={len(store.dossiers)} turns={len(store.turns)} elapsed={time.time()-t0:.0f}s", flush=True)
        stats.append({"sample_id": sid, "facts": len(store.facts), "active": store.active_fact_count(), "dossiers": len(store.dossiers)})

    meta = {
        "benchmark": "locomo",
        "elapsed_sec": round(time.time() - t0, 1),
        "total_in_tok": gen.total_in_tok,
        "total_out_tok": gen.total_out_tok,
        "total_calls": gen.total_calls,
        "stores": stats,
    }
    (out_dir / "_ingest_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def ingest_longmemeval(
    gen: BatchedHFGenerator,
    data_path: str,
    out_dir: Path,
    batch_size: int = 12,
    limit: int = 500,
) -> dict:
    """Ingest LongMemEval-S using session-hash caching (deduplicates shared haystack sessions!)."""
    data = json.load(open(data_path, encoding="utf-8"))[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Pass 1: collect all unique session chunks across the whole benchmark!
    cache: dict[str, list[dict]] = {}
    unique_jobs: list[tuple[str, str, str]] = []  # (cache_key, iso_date, chunk_text)
    seen_keys: set[str] = set()
    entry_chunks: list[tuple[dict, list[tuple[str, str, str, list[str]]]]] = []

    for e in data:
        sessions = e.get("haystack_sessions", [])
        dates = e.get("haystack_dates", [""] * len(sessions))
        ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
        per_entry = []
        for s_turns, s_date, s_id in zip(sessions, dates, ids):
            iso_obj = parse_session_date(s_date)
            iso_date = iso_obj.isoformat() if iso_obj else s_date
            turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
            kept, _, _ = filter_turns(turns)
            if not kept:
                continue
            lines, chunks = chunk_turns(kept, iso_date, max_chars=3600)
            keys = []
            for ch in chunks:
                ck = hashlib.sha256(f"{iso_date}||{ch}".encode("utf-8")).hexdigest()[:16]
                keys.append(ck)
                if ck not in seen_keys:
                    seen_keys.add(ck)
                    unique_jobs.append((ck, iso_date or "unknown", ch))
            per_entry.append((s_id, iso_date or "", lines, keys))
        entry_chunks.append((e, per_entry))

    print(f"[longmemeval] {len(data)} Qs -> {len(unique_jobs)} unique session chunks to extract!", flush=True)

    # Pass 2: batched GPU extraction of unique chunks
    prompts = [
        [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": f"SESSION_DATE: {dt}\nEXISTING_MEMORIES:\n(none)\n\nSESSION_TRANSCRIPT:\n{ch}"},
        ]
        for _, dt, ch in unique_jobs
    ]
    step = 200
    for i in range(0, len(prompts), step):
        outs = gen.generate_batch(prompts[i : i + step], max_new_tokens=384, batch_size=batch_size)
        for (ck, _, _), raw in zip(unique_jobs[i : i + step], outs):
            cache[ck] = [op.model_dump() for op in parse_delta_ops(raw)]
        print(f"[longmemeval] extracted {min(i+step, len(prompts))}/{len(prompts)} unique chunks ({time.time()-t0:.0f}s)", flush=True)

    # Pass 3: assemble per-question bitemporal OpenDreamStores
    from opendream.schema import DeltaOp
    for e, per_entry in entry_chunks:
        qid = e["question_id"]
        store = OpenDreamStore(namespace=qid)
        for s_id, iso_date, lines, keys in per_entry:
            for line in lines:
                store.turns.append({
                    "session_id": s_id,
                    "date": iso_date,
                    "speaker": line.split(":", 1)[0],
                    "text": line[:1200],  # cap very long assistant walls of text
                })
            for idx, ck in enumerate(keys):
                ops = [DeltaOp(**d) for d in cache.get(ck, [])]
                if ops:
                    store.apply_ops(ops, source_id=f"{s_id}#c{idx}", session_date=iso_date, speakers=["user"])
            store.sessions_ingested += 1
        store.save(out_dir / f"{qid}.json")

    meta = {
        "benchmark": "longmemeval_s",
        "num_questions": len(data),
        "unique_chunks": len(unique_jobs),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_in_tok": gen.total_in_tok,
        "total_out_tok": gen.total_out_tok,
        "total_calls": gen.total_calls,
    }
    (out_dir / "_ingest_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[longmemeval] DONE in {meta['elapsed_sec']}s", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["locomo", "longmemeval"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--no-dossiers", action="store_true")
    args = ap.parse_args()

    gen = BatchedHFGenerator(args.base_model, args.adapter_dir, args.load_in_4bit)
    if args.benchmark == "locomo":
        ingest_locomo(gen, args.data, Path(args.out_dir), batch_size=args.batch_size, compile_dossiers=not args.no_dossiers)
    else:
        ingest_longmemeval(gen, args.data, Path(args.out_dir), batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()
