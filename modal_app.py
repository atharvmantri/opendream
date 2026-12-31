"""Modal L40S (48 GB BF16) end-to-end pipeline for OpenDream + Dreamer-1-7B v2.

Best price/perf GPU on Modal:
  modal run modal_app.py::stage_data
  modal run modal_app.py::generate_opendojo
  modal run modal_app.py::train_dreamer1_v2
  modal run modal_app.py::eval_v3_l40s
  modal run modal_app.py::eval_v3_l40s --skip-ingest
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "opendream-l40s"
VOL_NAME = "opendream-vol"
GPU_TYPE = "L40S"
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
TEACHER_MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"
READER_MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "git")
    .pip_install(
        "torch>=2.4.0",
        "vllm>=0.6.0",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "trl>=0.12.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        "sentence-transformers>=3.0.0",
        "rank-bm25",
        "pydantic>=2.0",
        "numpy",
        "huggingface_hub",
    )
    .env({"PYTHONPATH": "/app", "HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("opendream", remote_path="/app/opendream")
    .add_local_dir("training", remote_path="/app/training")
    .add_local_dir("scripts", remote_path="/app/scripts")
    .add_local_dir("artifacts/synth_data", remote_path="/app/synth_data")
)


@app.function(image=image, volumes={"/vol": vol}, timeout=600)
def stage_data() -> dict:
    """Download SHA256-verified LoCoMo & LongMemEval-S into /vol/data/ and copy synth data."""
    import hashlib
    import shutil

    data_dir = Path("/vol/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    locomo = data_dir / "locomo10.json"
    if not locomo.exists():
        subprocess.check_call([
            "curl", "-sL",
            "https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json",
            "-o", str(locomo),
        ])
    lme = data_dir / "longmemeval_s_cleaned.json"
    if not lme.exists():
        subprocess.check_call([
            "curl", "-sL",
            "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json",
            "-o", str(lme),
        ])

    locomo_sha = hashlib.sha256(locomo.read_bytes()).hexdigest()
    lme_sha = hashlib.sha256(lme.read_bytes()).hexdigest()
    assert locomo_sha == "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4", locomo_sha
    assert lme_sha == "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442", lme_sha

    synth_dst = Path("/vol/synth_data")
    if synth_dst.exists():
        shutil.rmtree(synth_dst)
    shutil.copytree("/app/synth_data", synth_dst)
    vol.commit()
    info = {"locomo_sha": locomo_sha[:16], "lme_sha": lme_sha[:16], "synth_files": sorted(os.listdir(synth_dst))}
    print("STAGE_DATA_OK:", info, flush=True)
    return info


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=1800)
def generate_opendojo(n_worlds: int = 200, teacher_model: str = TEACHER_MODEL) -> dict:
    """Generate 200 messy, non-template OpenDojo worlds + high-recall teacher DeltaOp JSON on L40S."""
    import random
    import sys
    import time
    from datetime import date, timedelta
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.dreamer import EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj
    from opendream.temporal import anchor_relative_dates
    from training.generate_opendojo import DOMAINS, TEACHER_EXTRACT_SYS, WORLD_GEN_SYS

    t0 = time.time()
    out_dir = Path("/vol/data_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = LLM(
        model=teacher_model,
        dtype="float16",
        quantization="awq" if "awq" in teacher_model.lower() else None,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()

    def fmt(sp: str, up: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

    w_prompts = [
        fmt(WORLD_GEN_SYS, f"World #{i}. Focus domain: {DOMAINS[i % len(DOMAINS)]}. Invent completely unique realistic names and concrete details.")
        for i in range(n_worlds)
    ]
    print(f"[opendojo] generating {len(w_prompts)} worlds with {teacher_model} on L40S...", flush=True)
    w_outs = llm.generate(w_prompts, SamplingParams(temperature=0.85, max_tokens=1100), use_tqdm=False)

    worlds = []
    for i, o in enumerate(w_outs):
        w = _extract_json_obj(o.outputs[0].text)
        sess = w.get("sessions", [])
        if isinstance(sess, list) and len(sess) >= 2:
            worlds.append((i, sess[:4]))
    print(f"[opendojo] parsed {len(worlds)}/{n_worlds} valid worlds ({time.time()-t0:.1f}s)", flush=True)

    rng = random.Random(2026)
    states = [{"wi": wi, "sess": sess, "cur_dt": date(rng.randint(2022, 2025), rng.randint(1, 9), rng.randint(1, 20)), "mem": [], "next_id": 1} for wi, sess in worlds]
    examples = []

    for si in range(4):
        bp, bm = [], []
        for st in states:
            if si >= len(st["sess"]):
                continue
            s = st["sess"][si]
            gap = int(s.get("gap_days") or rng.randint(5, 28))
            if si > 0:
                st["cur_dt"] = st["cur_dt"] + timedelta(days=max(1, min(60, gap)))
            iso = st["cur_dt"].isoformat()
            turns = s.get("turns", [])
            if not turns:
                continue
            tx = []
            for t in turns:
                txt, _ = anchor_relative_dates(str(t.get("text", "")), iso)
                tx.append(f"{t.get('speaker', 'User')}: {txt}")
            ex_str = "\n".join(f"{m['id']} | [event:{m['event_date']}] {m['fact']}" for m in st["mem"][-12:]) if st["mem"] else "(none)"
            usr = f"SESSION_DATE: {iso}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n" + "\n".join(tx)

            if s.get("is_noop"):
                examples.append({"messages": [{"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT}, {"role": "user", "content": usr}, {"role": "assistant", "content": '{"ops": []}'}]})
            else:
                bp.append(fmt(TEACHER_EXTRACT_SYS, usr))
                bm.append((st, usr, iso))

        if bp:
            outs = llm.generate(bp, SamplingParams(temperature=0.0, max_tokens=700), use_tqdm=False)
            for (st, usr, iso), o in zip(bm, outs):
                parsed = _extract_json_obj(o.outputs[0].text)
                ops = parsed.get("ops", []) if isinstance(parsed.get("ops"), list) else []
                examples.append({"messages": [{"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT}, {"role": "user", "content": usr}, {"role": "assistant", "content": json.dumps({"ops": ops}, ensure_ascii=False)}]})
                for op in ops:
                    if isinstance(op, dict) and op.get("fact"):
                        st["mem"].append({"id": f"m_{st['next_id']:05d}", "event_date": op.get("event_date") or iso, "fact": str(op["fact"])})
                        st["next_id"] += 1
        print(f"[opendojo] session {si+1}/4 done | examples={len(examples)} elapsed={time.time()-t0:.1f}s", flush=True)

    with open(out_dir / "opendojo_sft.jsonl", "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    merged_n = 0
    with open(out_dir / "train_sft.jsonl", "w", encoding="utf-8") as out_f:
        for ex in examples:
            out_f.write(json.dumps(ex) + "\n")
            merged_n += 1
        synth_p = Path("/vol/synth_data/train_sft.jsonl")
        if synth_p.exists():
            for line in synth_p.read_text(encoding="utf-8").splitlines()[:1000]:
                out_f.write(line + "\n")
                merged_n += 1

    vol.commit()
    info = {"valid_worlds": len(worlds), "opendojo_examples": len(examples), "merged_train_examples": merged_n, "elapsed_sec": round(time.time() - t0, 1)}
    print("OPENDOJO_DONE:", info, flush=True)
    return info


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=3600)
def train_dreamer1_v2(
    base_model: str = BASE_MODEL,
    sft_epochs: float = 2.0,
    grpo_steps: int = 60,
    num_generations: int = 4,
    skip_sft: bool = False,
) -> dict:
    """Train OUR OWN Dreamer-1-7B v2 on L40S BF16 (OpenDojo SFT -> non-saturated verifiable GRPO -> merge)."""
    import sys
    import time
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    sys.path.insert(0, "/app")
    from training.train_grpo import build_grpo_dataset, score_rollout

    t0 = time.time()
    sft_dir = Path("/vol/checkpoints/dreamer1-v2-sft")
    sft_adapter = sft_dir / "adapter"
    grpo_dir = Path("/vol/checkpoints/dreamer1-v2-grpo")
    grpo_adapter = grpo_dir / "adapter"
    merged_dir = Path("/vol/checkpoints/dreamer1-7b-v2-merged")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not (skip_sft and sft_adapter.exists()):
        print(f"=== STAGE 1: OpenDojo SFT LoRA on {base_model} (L40S BF16) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        model.config.use_cache = False
        lora_cfg = LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        def _load(path: str) -> Dataset:
            texts = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    texts.append(tokenizer.apply_chat_template(json.loads(line)["messages"], tokenize=False, add_generation_prompt=False))
            return Dataset.from_dict({"text": texts})

        train_ds = _load("/vol/data_v2/train_sft.jsonl")
        val_ds = _load("/vol/synth_data/val_sft.jsonl")
        print(f"SFT train={len(train_ds)} val={len(val_ds)}", flush=True)

        sft_cfg = SFTConfig(
            output_dir=str(sft_dir),
            num_train_epochs=sft_epochs,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=15,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=1,
            gradient_checkpointing=True,
            bf16=True,
            max_length=1536,
            dataset_text_field="text",
            report_to="none",
        )
        tr = SFTTrainer(model=model, args=sft_cfg, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tokenizer)
        tr.train()
        sft_adapter.mkdir(parents=True, exist_ok=True)
        tr.model.save_pretrained(str(sft_adapter))
        tokenizer.save_pretrained(str(sft_adapter))
        vol.commit()
        del tr, model
        torch.cuda.empty_cache()
        print(f"SFT DONE ({time.time()-t0:.1f}s)", flush=True)

    # Stage 2: Verifiable GRPO on MESSY non-template OpenDojo worlds!
    t1 = time.time()
    print(f"=== STAGE 2: Verifiable GRPO on OpenDojo (steps={grpo_steps}, G={num_generations}) ===", flush=True)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(sft_adapter), is_trainable=True)
    model.print_trainable_parameters()

    grpo_ds = build_grpo_dataset("/vol/data_v2/opendojo_sft.jsonl", tokenizer)
    print(f"GRPO OpenDojo prompts={len(grpo_ds)}", flush=True)
    reward_log: list[float] = []

    def reward_func(completions, gold_ops_json, source_text, **kwargs):
        rs = []
        for comp, gj, src in zip(completions, gold_ops_json, source_text):
            txt = comp[0]["content"] if isinstance(comp, list) else str(comp)
            rs.append(score_rollout(txt, json.loads(gj), src))
        reward_log.append(sum(rs) / max(1, len(rs)))
        return rs

    grpo_cfg = GRPOConfig(
        output_dir=str(grpo_dir),
        max_steps=grpo_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=num_generations,
        learning_rate=5e-6,
        beta=0.04,
        max_completion_length=420,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=30,
        save_total_limit=1,
        bf16=True,
        report_to="none",
        scale_rewards=False,
    )
    gtr = GRPOTrainer(model=model, reward_funcs=reward_func, args=grpo_cfg, train_dataset=grpo_ds, processing_class=tokenizer)
    gtr.train()
    grpo_adapter.mkdir(parents=True, exist_ok=True)
    gtr.model.save_pretrained(str(grpo_adapter))
    tokenizer.save_pretrained(str(grpo_adapter))

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = gtr.model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    vol.commit()

    stats = {
        "total_sec": round(time.time() - t0, 1),
        "grpo_sec": round(time.time() - t1, 1),
        "reward_first_5": round(sum(reward_log[:5]) / max(1, len(reward_log[:5])), 4),
        "reward_last_5": round(sum(reward_log[-5:]) / max(1, len(reward_log[-5:])), 4),
        "merged_dir": str(merged_dir),
    }
    Path("/vol/checkpoints/train_v2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAIN_V2_DONE:", stats, flush=True)
    return stats


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=5400)
def eval_v3_l40s(
    skip_ingest: bool = False,
    writer_model: str = "/vol/checkpoints/dreamer1-7b-v2-merged",
    reader_model: str = READER_MODEL,
    max_tokens: int = 2200,
    lme_limit: int = 500,
) -> dict:
    """Full L40S evaluation of OUR OWN Dreamer-1-7B v2: vLLM ingest -> fast pre-batched bge-large + reranker -> 2-hop 32B-AWQ + exact judges."""
    import gc
    import hashlib
    import re
    import sys
    import time
    from collections import Counter

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from opendream.dreamer import DOSSIER_SYSTEM_PROMPT, EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj, parse_delta_ops
    from opendream.gate import filter_turns
    from opendream.retriever import HybridRetriever, _build_bm25_index, _score_bm25, _tokenize
    from opendream.schema import DeltaOp, EntityDossier, SessionTurn
    from opendream.store import OpenDreamStore
    from opendream.temporal import anchor_relative_dates, parse_session_date
    from scripts.eval_locomo import CAT_NAMES, MEM0_ACCURACY_PROMPT, extract_final_answer, load_sessions, parse_judge_label
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, FINAL_LOCOMO_SYS, HOP1_LME_SYS, HOP1_LOCOMO_SYS

    t0 = time.time()
    locomo_store_dir = Path("/vol/stores_v2/locomo")
    lme_store_dir = Path("/vol/stores_v2/lme")
    results_dir = Path("/vol/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    locomo_data = json.load(open("/vol/data/locomo10.json", encoding="utf-8"))
    lme_data = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))[:lme_limit]
    write_stats = {"locomo_in": 0, "locomo_out": 0, "lme_in": 0, "lme_out": 0}

    def _chunk_turns(turns: list[SessionTurn], iso_date: str | None, max_chars: int = 3400):
        lines = []
        for t in turns:
            text, _ = anchor_relative_dates(t.text, iso_date)
            if len(text) > max_chars:
                for s in range(0, len(text), max_chars):
                    lines.append(f"{t.speaker}: {text[s:s+max_chars]}")
                continue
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

    # ---------- PHASE 1: vLLM Ingest with OUR OWN Dreamer-1-7B v2 ----------
    if not skip_ingest:
        print(f"=== PHASE 1: Ingest with {writer_model} (L40S) ===", flush=True)
        locomo_store_dir.mkdir(parents=True, exist_ok=True)
        lme_store_dir.mkdir(parents=True, exist_ok=True)
        w_llm = LLM(model=writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
        w_tok = w_llm.get_tokenizer()
        w_sp = SamplingParams(temperature=0.0, max_tokens=512)
        d_sp = SamplingParams(temperature=0.0, max_tokens=400)

        def _fmt(sp: str, up: str) -> str:
            return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        stores = [OpenDreamStore(namespace=c.get("sample_id", f"conv-{i}")) for i, c in enumerate(locomo_data)]
        sess_lists = [load_sessions(c) for c in locomo_data]
        for s_idx in range(max(len(s) for s in sess_lists)):
            bp, bm = [], []
            for ci, s_list in enumerate(sess_lists):
                if s_idx >= len(s_list):
                    continue
                sess_id, dt, turns, speakers = s_list[s_idx]
                iso_obj = parse_session_date(dt)
                iso = iso_obj.isoformat() if iso_obj else dt
                kept, _, _ = filter_turns(turns)
                if not kept:
                    stores[ci].sessions_ingested += 1
                    continue
                lines, chunks = _chunk_turns(kept, iso)
                for line in lines:
                    stores[ci].turns.append({"session_id": sess_id, "date": iso or "", "speaker": line.split(":", 1)[0], "text": line})
                for ch_idx, ch in enumerate(chunks):
                    ex = stores[ci].find_related_existing(ch, entities=speakers, limit=10)
                    ex_str = "\n".join(f"{f.id} | {f.render_compact()}" for f in ex) if ex else "(none)"
                    bp.append(_fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {iso or 'unknown'}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n{ch}"))
                    bm.append((ci, sess_id, ch_idx, iso, speakers))
                stores[ci].sessions_ingested += 1
            if bp:
                outs = w_llm.generate(bp, w_sp, use_tqdm=False)
                for (ci, sess_id, ch_idx, iso, speakers), o in zip(bm, outs):
                    write_stats["locomo_in"] += len(o.prompt_token_ids)
                    write_stats["locomo_out"] += len(o.outputs[0].token_ids)
                    stores[ci].apply_ops(parse_delta_ops(o.outputs[0].text), source_id=f"{sess_id}#c{ch_idx}", session_date=iso, speakers=speakers)

        dp, dm = [], []
        for ci, st in enumerate(stores):
            for ent in st.dirty_entities(min_facts=3)[:12]:
                facts = st.get_entity_facts(ent, include_inactive=True, limit=60)
                if len(facts) >= 3:
                    dp.append(_fmt(DOSSIER_SYSTEM_PROMPT, f"ENTITY: {ent}\nATOMIC_FACTS (chronological):\n" + "\n".join(f"- {f.render_compact()}" for f in facts)))
                    dm.append((ci, ent, facts))
        if dp:
            douts = w_llm.generate(dp, d_sp, use_tqdm=False)
            for (ci, ent, facts), o in zip(dm, douts):
                write_stats["locomo_in"] += len(o.prompt_token_ids)
                write_stats["locomo_out"] += len(o.outputs[0].token_ids)
                dj = _extract_json_obj(o.outputs[0].text)
                if dj.get("summary"):
                    stores[ci].set_dossier(EntityDossier(
                        entity=ent,
                        summary=str(dj.get("summary", "")).strip(),
                        timeline=[str(x) for x in (dj.get("timeline") or [])][:12],
                        preferences=[str(x) for x in (dj.get("preferences") or [])][:10],
                        relationships=[str(x) for x in (dj.get("relationships") or [])][:8],
                        updated_at=facts[-1].session_date,
                        fact_count=len(facts),
                        dirty=False,
                    ))
        for st in stores:
            st.save(locomo_store_dir / f"{st.namespace}.json")
        vol.commit()
        print(f"LoCoMo ingest done ({time.time()-t0:.1f}s) | total_facts={sum(len(s.facts) for s in stores)}", flush=True)

        # LongMemEval-S: deduplicated user-centric extraction + un-diluted paired turns
        t_lme = time.time()
        unique_jobs, seen_ck, entry_meta = [], set(), []
        for e in lme_data:
            sessions = e.get("haystack_sessions", [])
            dates = e.get("haystack_dates", [""] * len(sessions))
            ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
            per_e = []
            for s_turns, s_date, s_id in zip(sessions, dates, ids):
                iso_obj = parse_session_date(s_date)
                iso = iso_obj.isoformat() if iso_obj else s_date
                all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
                kept, _, _ = filter_turns(all_turns)
                if not kept:
                    continue
                lines = []
                for ti, t in enumerate(kept):
                    if t.speaker.lower() == "user":
                        txt, _ = anchor_relative_dates(t.text[:1000], iso)
                        paired = f"user: {txt}"
                        if ti + 1 < len(kept) and kept[ti + 1].speaker.lower() == "assistant" and 0 < len(kept[ti + 1].text) <= 400:
                            paired += f"\nassistant: {kept[ti+1].text}"
                        lines.append(paired)
                    else:
                        lines.append(f"assistant: {t.text[:800]}")
                ext_turns = [SessionTurn(speaker=t.speaker, text=t.text[:1200]) for t in kept if t.speaker.lower() == "user" or len(t.text) <= 500]
                _, chunks = _chunk_turns(ext_turns, iso, max_chars=3600)
                keys = []
                for ch in chunks:
                    ck = hashlib.sha256(f"{iso}||{ch}".encode()).hexdigest()[:16]
                    keys.append(ck)
                    if ck not in seen_ck:
                        seen_ck.add(ck)
                        unique_jobs.append((ck, iso or "unknown", ch))
                per_e.append((s_id, iso or "", lines, keys))
            entry_meta.append((e, per_e))

        print(f"LongMemEval-S: {len(lme_data)} Qs -> {len(unique_jobs)} unique chunks", flush=True)
        lp = []
        for _, dt, ch in unique_jobs:
            p = _fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {dt}\nEXISTING_MEMORIES:\n(none)\n\nSESSION_TRANSCRIPT:\n{ch}")
            ids = w_tok.encode(p)
            if len(ids) > 7600:
                p = w_tok.decode(ids[:7600])
            lp.append(p)
        lme_cache = {}
        louts = w_llm.generate(lp, SamplingParams(temperature=0.0, max_tokens=360), use_tqdm=False)
        for (ck, _, _), o in zip(unique_jobs, louts):
            write_stats["lme_in"] += len(o.prompt_token_ids)
            write_stats["lme_out"] += len(o.outputs[0].token_ids)
            lme_cache[ck] = [op.model_dump() for op in parse_delta_ops(o.outputs[0].text)]

        for e, per_e in entry_meta:
            qid = e["question_id"]
            st = OpenDreamStore(namespace=qid)
            for s_id, iso, lines, keys in per_e:
                for line in lines:
                    st.turns.append({"session_id": s_id, "date": iso, "speaker": line.split(":", 1)[0], "text": line})
                for ci, ck in enumerate(keys):
                    ops = [DeltaOp(**d) for d in lme_cache.get(ck, [])]
                    if ops:
                        st.apply_ops(ops, source_id=f"{s_id}#c{ci}", session_date=iso, speakers=["user"])
                st.sessions_ingested += 1
            st.save(lme_store_dir / f"{qid}.json")

        (results_dir / "write_stats_v2.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
        vol.commit()
        print(f"LongMemEval-S ingest done ({time.time()-t_lme:.1f}s)", flush=True)
        del w_llm
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
    else:
        ws = results_dir / "write_stats_v2.json"
        if ws.exists():
            write_stats = json.loads(ws.read_text(encoding="utf-8"))

    # ---------- PHASE 2: Fast Pre-Batched Dual-Tier Retrieval (Sort-After-Pack!) ----------
    print("=== PHASE 2: Pre-Batched GPU Retrieval (bge-large + bge-reranker-v2-m3, FP16) ===", flush=True)
    t_ret = time.time()
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    embedder.half()
    reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=384)
    reranker.model.half()

    # Load all stores
    locomo_stores = {c.get("sample_id", "conv"): OpenDreamStore.load(locomo_store_dir / f"{c.get('sample_id', 'conv')}.json") for c in locomo_data}
    lme_stores = {e["question_id"]: OpenDreamStore.load(lme_store_dir / f"{e['question_id']}.json") for e in lme_data}

    # Global embedding cache with ONE pre-warm batch per dataset!
    cache: dict[str, list[float]] = {}

    def embed_fn(texts: list[str]) -> list[list[float]]:
        miss, seen = [], set()
        for t in texts:
            if t not in cache and t not in seen:
                seen.add(t)
                miss.append(t)
        if miss:
            vecs = embedder.encode(miss, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(miss, vecs):
                cache[t] = v.tolist()
        return [cache[t] for t in texts]

    def rerank_fn(q: str, docs: list[str]) -> list[float]:
        return [float(s) for s in reranker.predict([(q, d) for d in docs], batch_size=256, show_progress_bar=False)]

    locomo_items = []
    for ci, c in enumerate(locomo_data):
        sid = c.get("sample_id", "conv")
        st = locomo_stores[sid]
        retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=4)
        retr.rebuild_index()
        for qa in c["qa"]:
            if qa.get("category") not in (1, 2, 3, 4):
                continue
            mem = retr.retrieve(qa["question"], top_k_facts=15, top_k_dossiers=2, top_k_turns=12, max_tokens=max_tokens, max_per_session=3)
            locomo_items.append({"sample_id": sid, "category": int(qa["category"]), "category_name": CAT_NAMES[int(qa["category"])], "question": qa["question"], "gold": str(qa["answer"]), "context": mem.context_text, "retrieved_tokens": mem.estimated_tokens})
        print(f"  [ret locomo] {ci+1}/{len(locomo_data)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    lme_items = []
    for ei, e in enumerate(lme_data):
        qid = e["question_id"]
        st = lme_stores[qid]
        retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
        retr.rebuild_index()
        mem = retr.retrieve(e["question"], top_k_facts=15, top_k_dossiers=2, top_k_turns=15, max_tokens=max_tokens, max_per_session=3)
        lme_items.append({"question_id": qid, "question_type": e["question_type"], "question_date": e.get("question_date", ""), "question": e["question"], "gold": str(e["answer"]), "context": mem.context_text, "retrieved_tokens": mem.estimated_tokens})
        if (ei + 1) % 100 == 0 or (ei + 1) == len(lme_data):
            print(f"  [ret lme] {ei+1}/{len(lme_data)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    # Save retrieved contexts immediately so we never have to re-embed/re-rerank!
    ctx_cache_path = results_dir / "contexts_v2.json"
    ctx_cache_path.write_text(json.dumps({"locomo": locomo_items, "lme": lme_items}), encoding="utf-8")
    vol.commit()

    del embedder, reranker
    gc.collect()
    torch.cuda.empty_cache()

    # ---------- PHASE 3: 2-Hop Batched vLLM AWQ-Marlin Answering + Exact Judges ----------
    print(f"=== PHASE 3: 2-Hop vLLM Reader/Judge ({reader_model}, awq_marlin) ===", flush=True)
    r_llm = LLM(model=reader_model, dtype="float16", quantization="awq_marlin" if "awq" in reader_model.lower() else None, gpu_memory_utilization=0.90, max_model_len=6144, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _bm25_extra(store: OpenDreamStore, sub_qs: list[str], existing_ctx: str, max_extra_tok: int = 800) -> str:
        cands = []
        for f in store.facts.values():
            cands.append(f.render_compact())
        for tr in store.turns:
            txt = tr.get("text", "")
            if txt and txt not in existing_ctx:
                cands.append(f"[{tr.get('date','')}] {txt}")
        if not cands:
            return ""
        docs = [_tokenize(c) for c in cands]
        idf, avgdl = _build_bm25_index(docs)
        scores = np.zeros(len(cands), dtype=np.float32)
        for q in sub_qs:
            scores = np.maximum(scores, _score_bm25(docs, idf, avgdl, _tokenize(q)))
        extra, used = [], 0
        for i in np.argsort(scores)[::-1][:16]:
            if scores[i] <= 0:
                break
            line = cands[int(i)]
            if line in existing_ctx:
                continue
            t = estimate_tokens(line)
            if used + t <= max_extra_tok:
                extra.append(line)
                used += t
        return "\n---\n".join(extra)

    # LoCoMo Hop 1 -> conditional Hop 2
    l_h1 = r_llm.generate([_rf(HOP1_LOCOMO_SYS, f"EXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in locomo_items], SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
    l_in = l_out = l_h2_cnt = 0
    h2_jobs = []
    for i, (it, o) in enumerate(zip(locomo_items, l_h1)):
        l_in += len(o.prompt_token_ids)
        l_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            l_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(locomo_stores[it["sample_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            h2_jobs.append((i, _rf(FINAL_LOCOMO_SYS, f"EXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = extract_final_answer(txt)
    if h2_jobs:
        h2_outs = r_llm.generate([p for _, p in h2_jobs], SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
        for (i, _), o in zip(h2_jobs, h2_outs):
            l_in += len(o.prompt_token_ids)
            l_out += len(o.outputs[0].token_ids)
            locomo_items[i]["prediction"] = extract_final_answer(o.outputs[0].text)
    l_jdg = r_llm.generate([_rf(None, MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"])) for it in locomo_items], SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
    for it, o in zip(locomo_items, l_jdg):
        it["correct"] = parse_judge_label(o.outputs[0].text)
        it["judge_raw"] = o.outputs[0].text

    # LongMemEval-S Hop 1 -> conditional Hop 2
    m_h1 = r_llm.generate([_rf(HOP1_LME_SYS, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_items, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(lme_stores[it["question_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            mh2_jobs.append((i, _rf(FINAL_LME_SYS, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt.strip()
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_items[i]["prediction"] = o.outputs[0].text.strip()
    m_jdg = r_llm.generate([_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    for it, o in zip(lme_items, m_jdg):
        it["correct"] = 1 if "yes" in o.outputs[0].text.lower() else 0
        it["judge_raw"] = o.outputs[0].text

    def _save(items, key, ain, aout, win, wout, h2c, name, fname):
        n = len(items)
        ok = sum(x["correct"] for x in items)
        by_cat = {}
        for k in sorted(set(x[key] for x in items)):
            sub = [x for x in items if x[key] == k]
            by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
        a_sonnet = (ain / 1e6) * 3.00 + (aout / 1e6) * 15.00
        a_32b = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
        res = {
            "benchmark": name,
            "writer_model": writer_model,
            "reader_model": reader_model,
            "total_questions": n,
            "total_correct": ok,
            "overall_accuracy": round(ok / max(1, n), 4),
            "hop2_rate": round(h2c / max(1, n), 4),
            "by_category": by_cat,
            "avg_retrieved_tokens_per_q": round(sum(x["retrieved_tokens"] for x in items) / max(1, n), 1),
            "write_input_tokens": win,
            "write_output_tokens": wout,
            "answer_input_tokens": ain,
            "answer_output_tokens": aout,
            "cost_per_task_sonnet_usd": round((w_cost + a_sonnet) / max(1, n), 5),
            "cost_per_task_32b_api_usd": round((w_cost + a_32b) / max(1, n), 5),
            "cost_per_task_self_hosted_usd": 0.0,
            "records": items,
        }
        (results_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n=== {name} ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2c/max(1,n):.1f}% | avg_ret={res['avg_retrieved_tokens_per_q']} | $/q(sonnet)=${res['cost_per_task_sonnet_usd']:.5f} | $/q(32b)=${res['cost_per_task_32b_api_usd']:.5f}", flush=True)
        for k, v in by_cat.items():
            print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
        return {k: v for k, v in res.items() if k != "records"}

    s1 = _save(locomo_items, "category_name", l_in, l_out, write_stats["locomo_in"], write_stats["locomo_out"], l_h2_cnt, "LoCoMo (Dreamer-1-7B v2, L40S)", "final_locomo_dreamer1_v2.json")
    s2 = _save(lme_items, "question_type", m_in, m_out, write_stats["lme_in"], write_stats["lme_out"], m_h2_cnt, "LongMemEval-S (Dreamer-1-7B v2, L40S)", "final_longmemeval_dreamer1_v2.json")
    vol.commit()
    return {"elapsed_sec": round(time.time() - t0, 1), "locomo": s1, "longmemeval": s2}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=5400)
def eval_v4_l40s(
    writer_model: str = "/vol/checkpoints/dreamer1-7b-v2-merged",
    reader_model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
    max_tokens: int = 2600,
    skip_prep: bool = False,
    skip_retrieve: bool = False,
) -> dict:
    """OpenDream v4 L40S eval: full untrucated LME turns + user EntityDossier + Dreamer-1-7B v2 query decomp + overlapping windows + deterministic date offsets + 32B-AWQ-marlin."""
    import gc
    import re
    import sys
    import time

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from opendream.dreamer import DOSSIER_SYSTEM_PROMPT, _extract_json_obj
    from opendream.gate import filter_turns
    from opendream.retriever import HybridRetriever, _build_bm25_index, _score_bm25, _tokenize
    from opendream.schema import EntityDossier, SessionTurn
    from opendream.store import OpenDreamStore
    from opendream.temporal import anchor_relative_dates, parse_session_date
    from scripts.eval_locomo import CAT_NAMES, MEM0_ACCURACY_PROMPT, extract_final_answer, parse_judge_label
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, FINAL_LOCOMO_SYS, HOP1_LME_SYS, HOP1_LOCOMO_SYS

    t0 = time.time()
    locomo_store_dir = Path("/vol/stores_v2/locomo")
    lme_v2_dir = Path("/vol/stores_v2/lme")
    lme_v4_dir = Path("/vol/stores_v4/lme")
    results_dir = Path("/vol/results")
    lme_v4_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    locomo_data = json.load(open("/vol/data/locomo10.json", encoding="utf-8"))
    lme_data = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))
    write_stats = {"locomo_in": 0, "locomo_out": 0, "lme_in": 0, "lme_out": 0}
    ws_path = results_dir / "write_stats_v2.json"
    if ws_path.exists():
        write_stats = json.loads(ws_path.read_text(encoding="utf-8"))

    subq_path = results_dir / "subqueries_v4.json"
    ctx_cache_path = results_dir / "contexts_v4.json"

    def _split_overlap(text: str, chunk_size: int, stride: int) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        out = []
        pos = 0
        while pos < len(text):
            out.append(text[pos : pos + chunk_size])
            if pos + chunk_size >= len(text):
                break
            pos += stride
        return out

    # Build flat question lists (deterministic keys)
    locomo_q_meta = []
    for c in locomo_data:
        sid = c.get("sample_id", "conv")
        for qi, qa in enumerate(c["qa"]):
            if qa.get("category") not in (1, 2, 3, 4):
                continue
            locomo_q_meta.append({
                "key": f"{sid}::{qi}",
                "sample_id": sid,
                "category": int(qa["category"]),
                "category_name": CAT_NAMES[int(qa["category"])],
                "question": qa["question"],
                "gold": str(qa["answer"]),
            })

    lme_q_meta = []
    for e in lme_data:
        raw_qd = e.get("question_date", "")
        iso_qd_obj = parse_session_date(raw_qd)
        iso_qd = iso_qd_obj.isoformat() if iso_qd_obj else raw_qd
        lme_q_meta.append({
            "key": e["question_id"],
            "question_id": e["question_id"],
            "question_type": e["question_type"],
            "question_date": raw_qd,
            "question_date_iso": iso_qd,
            "question": e["question"],
            "gold": str(e["answer"]),
        })

    # ---------- PHASE 1: Patch LME stores (no truncation + user EntityDossier) & Query Decomposition ----------
    if not (skip_prep and subq_path.exists() and any(lme_v4_dir.glob("*.json"))):
        print(f"=== PHASE 1 (v4): Patch LME stores + user EntityDossier + Query Decomposition ({writer_model}) ===", flush=True)
        w_llm = LLM(model=writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
        w_tok = w_llm.get_tokenizer()

        def _fmt(sp: str, up: str) -> str:
            return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        # 1a. Rebuild st.turns cleanly preserving ALL Dreamer-1-7B v2 facts, and collect dossier prompts
        lme_stores_mem = {}
        dp, dm = [], []
        for ei, e in enumerate(lme_data):
            qid = e["question_id"]
            st = OpenDreamStore.load(lme_v2_dir / f"{qid}.json")
            new_turns = []
            sessions = e.get("haystack_sessions", [])
            dates = e.get("haystack_dates", [""] * len(sessions))
            ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
            for s_turns, s_date, s_id in zip(sessions, dates, ids):
                iso_obj = parse_session_date(s_date)
                iso = iso_obj.isoformat() if iso_obj else (s_date or "")
                all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
                kept, _, _ = filter_turns(all_turns)
                if not kept:
                    continue
                for ti, t in enumerate(kept):
                    role = t.speaker.lower()
                    if role == "user":
                        anchored, _ = anchor_relative_dates(t.text, iso)
                        u_chunks = _split_overlap(anchored, 1200, 1000)
                        short_reply = ""
                        if ti + 1 < len(kept) and kept[ti + 1].speaker.lower() == "assistant":
                            reply_txt = kept[ti + 1].text
                            if 0 < len(reply_txt) <= 450:
                                short_reply = f"\nassistant: {reply_txt}"
                        for ci, ch in enumerate(u_chunks):
                            txt = f"user: {ch}"
                            if ci == len(u_chunks) - 1 and short_reply:
                                txt += short_reply
                            new_turns.append({"session_id": s_id, "date": iso, "speaker": "user", "text": txt})
                    else:
                        a_chunks = _split_overlap(t.text, 900, 750) if len(t.text) > 1000 else [t.text]
                        for ch in a_chunks:
                            new_turns.append({"session_id": s_id, "date": iso, "speaker": "assistant", "text": f"assistant: {ch}"})
            st.turns = new_turns
            lme_stores_mem[qid] = st

            facts = st.get_entity_facts("user", include_inactive=True, limit=60)
            if not facts:
                facts = list(st.facts.values())[:60]
            if facts:
                p = _fmt(DOSSIER_SYSTEM_PROMPT, "ENTITY: user\nATOMIC_FACTS (chronological):\n" + "\n".join(f"- {f.render_compact()}" for f in facts))
                p_ids = w_tok.encode(p)
                if len(p_ids) > 7400:
                    p = w_tok.decode(p_ids[:7400])
                dp.append(p)
                dm.append((qid, facts))

        print(f"[v4 prep] Synthesizing {len(dp)} user EntityDossiers with Dreamer-1-7B v2...", flush=True)
        if dp:
            douts = w_llm.generate(dp, SamplingParams(temperature=0.0, max_tokens=400), use_tqdm=False)
            for (qid, facts), o in zip(dm, douts):
                write_stats["lme_in"] += len(o.prompt_token_ids)
                write_stats["lme_out"] += len(o.outputs[0].token_ids)
                dj = _extract_json_obj(o.outputs[0].text)
                if dj.get("summary"):
                    lme_stores_mem[qid].set_dossier(EntityDossier(
                        entity="user",
                        summary=str(dj.get("summary", "")).strip(),
                        timeline=[str(x) for x in (dj.get("timeline") or [])][:12],
                        preferences=[str(x) for x in (dj.get("preferences") or [])][:10],
                        relationships=[str(x) for x in (dj.get("relationships") or [])][:8],
                        updated_at=facts[-1].session_date if facts else None,
                        fact_count=len(facts),
                        dirty=False,
                    ))

        dossiers_built = sum(1 for st in lme_stores_mem.values() if st.dossiers)
        for qid, st in lme_stores_mem.items():
            st.save(lme_v4_dir / f"{qid}.json")
        print(f"[v4 prep] Saved {len(lme_stores_mem)} patched LME stores to /vol/stores_v4/lme (dossiers={dossiers_built}, elapsed={time.time()-t0:.1f}s)", flush=True)

        # 1b. Batched query decomposition for ALL 1,540 LoCoMo + 500 LME Qs
        decomp_sys = 'Given a question about past conversations, output 2 to 3 concise keyword search queries separated by " | " to retrieve all relevant facts, entities, dates, and sessions. Output ONLY the queries separated by " | ".'
        all_q_meta = [("locomo", m["key"], m["question"]) for m in locomo_q_meta] + [("lme", m["key"], m["question"]) for m in lme_q_meta]
        q_prompts = [_fmt(decomp_sys, q) for _, _, q in all_q_meta]
        print(f"[v4 prep] Decomposing {len(q_prompts)} queries with Dreamer-1-7B v2...", flush=True)
        q_outs = w_llm.generate(q_prompts, SamplingParams(temperature=0.0, max_tokens=64), use_tqdm=False)
        subqueries = {"locomo": {}, "lme": {}}
        for (bench, key, _), o in zip(all_q_meta, q_outs):
            raw = o.outputs[0].text.strip().splitlines()[0] if o.outputs[0].text.strip() else ""
            parts = [p.strip(" -•\"'") for p in raw.split("|") if p.strip(" -•\"'")]
            subqueries[bench][key] = parts[:3]
        subq_path.write_text(json.dumps(subqueries), encoding="utf-8")
        (results_dir / "write_stats_v4.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
        vol.commit()
        print(f"[v4 prep] Query decomposition saved ({time.time()-t0:.1f}s)", flush=True)

        del w_llm, lme_stores_mem
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
    else:
        subqueries = json.loads(subq_path.read_text(encoding="utf-8"))
        ws4 = results_dir / "write_stats_v4.json"
        if ws4.exists():
            write_stats = json.loads(ws4.read_text(encoding="utf-8"))
        print("=== PHASE 1 (v4): SKIPPED (using cached /vol/stores_v4/lme + subqueries_v4.json) ===", flush=True)

    # ---------- PHASE 2: Pre-Batched FP16 Retrieval (overlapping windows + user dossier + date offsets + subqueries) ----------
    if not (skip_retrieve and ctx_cache_path.exists()):
        print("=== PHASE 2 (v4): Pre-Batched GPU Retrieval (bge-large + bge-reranker-v2-m3, FP16) ===", flush=True)
        t_ret = time.time()
        embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
        embedder.half()
        reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=384)
        reranker.model.half()

        cache: dict[str, list[float]] = {}

        def embed_fn(texts: list[str]) -> list[list[float]]:
            miss, seen = [], set()
            for t in texts:
                if t not in cache and t not in seen:
                    seen.add(t)
                    miss.append(t)
            if miss:
                vecs = embedder.encode(miss, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
                for t, v in zip(miss, vecs):
                    cache[t] = v.tolist()
            return [cache[t] for t in texts]

        def rerank_fn(q: str, docs: list[str]) -> list[float]:
            return [float(s) for s in reranker.predict([(q, d) for d in docs], batch_size=256, show_progress_bar=False)]

        # LoCoMo: overlapping stride=2 windows (window_size=4)
        locomo_items = []
        by_sid = {}
        for m in locomo_q_meta:
            by_sid.setdefault(m["sample_id"], []).append(m)
        for ci, (sid, qlist) in enumerate(by_sid.items()):
            st = OpenDreamStore.load(locomo_store_dir / f"{sid}.json")
            retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=4)
            retr.rebuild_index()
            for m in qlist:
                extra_q = subqueries.get("locomo", {}).get(m["key"], [])
                mem = retr.retrieve(
                    m["question"],
                    top_k_facts=20,
                    top_k_dossiers=2,
                    top_k_turns=16,
                    max_tokens=max_tokens,
                    max_per_session=2,
                    extra_queries=extra_q,
                )
                locomo_items.append({
                    "sample_id": sid,
                    "category": m["category"],
                    "category_name": m["category_name"],
                    "question": m["question"],
                    "gold": m["gold"],
                    "context": mem.context_text,
                    "retrieved_tokens": mem.estimated_tokens,
                })
            print(f"  [v4 ret locomo] {ci+1}/{len(by_sid)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

        # LongMemEval-S: window_size=1 + always_include_dossiers + ISO reference_date + adaptive max_per_session
        multi_pat = re.compile(r"\b(how many|total|count|all|every|list|which .* first|before|after|earlier|later|between|compare|most recent|how long|weeks? ago|months? ago|days? ago)\b", re.I)
        lme_items = []
        for ei, m in enumerate(lme_q_meta):
            qid = m["question_id"]
            st = OpenDreamStore.load(lme_v4_dir / f"{qid}.json")
            retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
            retr.rebuild_index()
            is_multi = bool(multi_pat.search(m["question"]))
            extra_q = subqueries.get("lme", {}).get(m["key"], [])
            mem = retr.retrieve(
                m["question"],
                top_k_facts=25 if is_multi else 20,
                top_k_dossiers=1,
                top_k_turns=20 if is_multi else 16,
                max_tokens=max_tokens,
                max_per_session=1 if is_multi else 2,
                extra_queries=extra_q,
                always_include_dossiers=True,
                reference_date=m["question_date_iso"],
            )
            lme_items.append({
                "question_id": qid,
                "question_type": m["question_type"],
                "question_date": m["question_date"],
                "question_date_iso": m["question_date_iso"],
                "question": m["question"],
                "gold": m["gold"],
                "context": mem.context_text,
                "retrieved_tokens": mem.estimated_tokens,
            })
            if (ei + 1) % 100 == 0 or (ei + 1) == len(lme_q_meta):
                print(f"  [v4 ret lme] {ei+1}/{len(lme_q_meta)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

        ctx_cache_path.write_text(json.dumps({"locomo": locomo_items, "lme": lme_items}), encoding="utf-8")
        vol.commit()
        del embedder, reranker
        gc.collect()
        torch.cuda.empty_cache()
    else:
        cached = json.loads(ctx_cache_path.read_text(encoding="utf-8"))
        locomo_items = cached["locomo"]
        lme_items = cached["lme"]
        print("=== PHASE 2 (v4): SKIPPED (using cached /vol/results/contexts_v4.json) ===", flush=True)

    # ---------- PHASE 3: Strong Qwen2.5-32B-Instruct-AWQ (awq_marlin!) Reader + Exact Judges ----------
    print(f"=== PHASE 3 (v4): 2-Hop vLLM Reader/Judge ({reader_model}, awq_marlin) ===", flush=True)
    r_llm = LLM(
        model=reader_model,
        dtype="float16",
        quantization="awq_marlin" if "awq" in reader_model.lower() else None,
        gpu_memory_utilization=0.90,
        max_model_len=6144,
        trust_remote_code=True,
    )
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _bm25_extra(store: OpenDreamStore, sub_qs: list[str], existing_ctx: str, max_extra_tok: int = 800) -> str:
        cands = []
        for f in store.facts.values():
            cands.append(f.render_compact())
        for tr in store.turns:
            txt = tr.get("text", "")
            if txt and txt not in existing_ctx:
                cands.append(f"[{tr.get('date','')}] {txt}")
        if not cands:
            return ""
        docs = [_tokenize(c) for c in cands]
        idf, avgdl = _build_bm25_index(docs)
        scores = np.zeros(len(cands), dtype=np.float32)
        for q in sub_qs:
            scores = np.maximum(scores, _score_bm25(docs, idf, avgdl, _tokenize(q)))
        extra, used = [], 0
        for i in np.argsort(scores)[::-1][:16]:
            if scores[i] <= 0:
                break
            line = cands[int(i)]
            if line in existing_ctx:
                continue
            t = estimate_tokens(line)
            if used + t <= max_extra_tok:
                extra.append(line)
                used += t
        return "\n---\n".join(extra)

    offset_note = "\n- IMPORTANT: Trust the pre-computed `(X days / Y weeks / Z months before CURRENT_DATE)` annotations in the excerpts for all temporal/date arithmetic."
    hop1_lme_sys_v4 = HOP1_LME_SYS + offset_note
    final_lme_sys_v4 = FINAL_LME_SYS + offset_note

    locomo_stores = {c.get("sample_id", "conv"): OpenDreamStore.load(locomo_store_dir / f"{c.get('sample_id', 'conv')}.json") for c in locomo_data}
    lme_stores = {e["question_id"]: OpenDreamStore.load(lme_v4_dir / f"{e['question_id']}.json") for e in lme_data}

    # LoCoMo Hop 1 -> conditional Hop 2
    l_h1 = r_llm.generate(
        [_rf(HOP1_LOCOMO_SYS, f"EXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in locomo_items],
        SamplingParams(temperature=0.0, max_tokens=220),
        use_tqdm=False,
    )
    l_in = l_out = l_h2_cnt = 0
    h2_jobs = []
    for i, (it, o) in enumerate(zip(locomo_items, l_h1)):
        l_in += len(o.prompt_token_ids)
        l_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            l_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(locomo_stores[it["sample_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            h2_jobs.append((i, _rf(FINAL_LOCOMO_SYS, f"EXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = extract_final_answer(txt)
    if h2_jobs:
        h2_outs = r_llm.generate([p for _, p in h2_jobs], SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
        for (i, _), o in zip(h2_jobs, h2_outs):
            l_in += len(o.prompt_token_ids)
            l_out += len(o.outputs[0].token_ids)
            locomo_items[i]["prediction"] = extract_final_answer(o.outputs[0].text)
    l_jdg = r_llm.generate(
        [_rf(None, MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"])) for it in locomo_items],
        SamplingParams(temperature=0.0, max_tokens=120),
        use_tqdm=False,
    )
    for it, o in zip(locomo_items, l_jdg):
        it["correct"] = parse_judge_label(o.outputs[0].text)
        it["judge_raw"] = o.outputs[0].text

    # LongMemEval-S Hop 1 -> conditional Hop 2
    m_h1 = r_llm.generate(
        [_rf(hop1_lme_sys_v4, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items],
        SamplingParams(temperature=0.0, max_tokens=320),
        use_tqdm=False,
    )
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_items, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(lme_stores[it["question_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            mh2_jobs.append((i, _rf(final_lme_sys_v4, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt.strip()
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_items[i]["prediction"] = o.outputs[0].text.strip()
    m_jdg = r_llm.generate(
        [_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items],
        SamplingParams(temperature=0.0, max_tokens=16),
        use_tqdm=False,
    )
    for it, o in zip(lme_items, m_jdg):
        it["correct"] = 1 if "yes" in o.outputs[0].text.lower() else 0
        it["judge_raw"] = o.outputs[0].text

    def _save(items, key, ain, aout, win, wout, h2c, name, fname):
        n = len(items)
        ok = sum(x["correct"] for x in items)
        by_cat = {}
        for k in sorted(set(x[key] for x in items)):
            sub = [x for x in items if x[key] == k]
            by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
        a_sonnet = (ain / 1e6) * 3.00 + (aout / 1e6) * 15.00
        a_32b = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
        res = {
            "benchmark": name,
            "writer_model": writer_model,
            "reader_model": reader_model,
            "total_questions": n,
            "total_correct": ok,
            "overall_accuracy": round(ok / max(1, n), 4),
            "hop2_rate": round(h2c / max(1, n), 4),
            "by_category": by_cat,
            "avg_retrieved_tokens_per_q": round(sum(x["retrieved_tokens"] for x in items) / max(1, n), 1),
            "write_input_tokens": win,
            "write_output_tokens": wout,
            "answer_input_tokens": ain,
            "answer_output_tokens": aout,
            "cost_per_task_sonnet_usd": round((w_cost + a_sonnet) / max(1, n), 5),
            "cost_per_task_32b_api_usd": round((w_cost + a_32b) / max(1, n), 5),
            "cost_per_task_self_hosted_usd": 0.0,
            "records": items,
        }
        (results_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n=== {name} ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2c/max(1,n):.1f}% | avg_ret={res['avg_retrieved_tokens_per_q']} | $/q(sonnet)=${res['cost_per_task_sonnet_usd']:.5f} | $/q(32b)=${res['cost_per_task_32b_api_usd']:.5f}", flush=True)
        for k, v in by_cat.items():
            print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
        return {k: v for k, v in res.items() if k != "records"}

    s1 = _save(locomo_items, "category_name", l_in, l_out, write_stats["locomo_in"], write_stats["locomo_out"], l_h2_cnt, "LoCoMo (Dreamer-1-7B v2 + OpenDream v4, 32B-AWQ-marlin)", "final_locomo_dreamer1_v4.json")
    s2 = _save(lme_items, "question_type", m_in, m_out, write_stats["lme_in"], write_stats["lme_out"], m_h2_cnt, "LongMemEval-S (Dreamer-1-7B v2 + OpenDream v4, 32B-AWQ-marlin)", "final_longmemeval_dreamer1_v4.json")
    vol.commit()
    return {"elapsed_sec": round(time.time() - t0, 1), "locomo": s1, "longmemeval": s2}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=5400)
def eval_v5_l40s(
    writer_model: str = "/vol/checkpoints/dreamer1-7b-v2-merged",
    reader_model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
    max_tokens: int = 1950,
    skip_dossiers: bool = False,
    skip_retrieve: bool = False,
) -> dict:
    """OpenDream v5 L40S: preference-prioritized user dossiers + rerank noise filter + compact <=1,950-tok contexts + 32B-AWQ-marlin."""
    import gc
    import re
    import sys
    import time

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from opendream.dreamer import DOSSIER_SYSTEM_PROMPT, _extract_json_obj
    from opendream.retriever import HybridRetriever, _build_bm25_index, _score_bm25, _tokenize
    from opendream.schema import EntityDossier
    from opendream.store import OpenDreamStore
    from opendream.temporal import parse_session_date
    from scripts.eval_locomo import CAT_NAMES, MEM0_ACCURACY_PROMPT, extract_final_answer, parse_judge_label
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, FINAL_LOCOMO_SYS, HOP1_LME_SYS, HOP1_LOCOMO_SYS

    t0 = time.time()
    locomo_store_dir = Path("/vol/stores_v2/locomo")
    lme_v4_dir = Path("/vol/stores_v4/lme")
    results_dir = Path("/vol/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    locomo_data = json.load(open("/vol/data/locomo10.json", encoding="utf-8"))
    lme_data = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))
    subqueries = json.loads((results_dir / "subqueries_v4.json").read_text(encoding="utf-8"))
    write_stats = {"locomo_in": 0, "locomo_out": 0, "lme_in": 0, "lme_out": 0}
    ws_path = results_dir / "write_stats_v4.json"
    if not ws_path.exists():
        ws_path = results_dir / "write_stats_v2.json"
    if ws_path.exists():
        write_stats = json.loads(ws_path.read_text(encoding="utf-8"))

    ctx_cache_path = results_dir / "contexts_v5.json"

    locomo_q_meta = []
    for c in locomo_data:
        sid = c.get("sample_id", "conv")
        for qi, qa in enumerate(c["qa"]):
            if qa.get("category") not in (1, 2, 3, 4):
                continue
            locomo_q_meta.append({
                "key": f"{sid}::{qi}",
                "sample_id": sid,
                "category": int(qa["category"]),
                "category_name": CAT_NAMES[int(qa["category"])],
                "question": qa["question"],
                "gold": str(qa["answer"]),
            })

    lme_q_meta = []
    for e in lme_data:
        raw_qd = e.get("question_date", "")
        iso_qd_obj = parse_session_date(raw_qd)
        iso_qd = iso_qd_obj.isoformat() if iso_qd_obj else raw_qd
        lme_q_meta.append({
            "key": e["question_id"],
            "question_id": e["question_id"],
            "question_type": e["question_type"],
            "question_date": raw_qd,
            "question_date_iso": iso_qd,
            "question": e["question"],
            "gold": str(e["answer"]),
        })

    # ---------- PHASE 1: Rebuild compact preference-prioritized user dossiers ----------
    if not skip_dossiers:
        print(f"=== PHASE 1 (v5): Compact Preference-Prioritized User Dossiers ({writer_model}) ===", flush=True)
        w_llm = LLM(model=writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
        w_tok = w_llm.get_tokenizer()

        def _fmt(sp: str, up: str) -> str:
            return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        pref_kw = ("prefer", "favorite", "like", "love", "allerg", "budget", "camera", "use ")
        lme_stores_mem = {}
        dp, dm = [], []
        for e in lme_data:
            qid = e["question_id"]
            st = OpenDreamStore.load(lme_v4_dir / f"{qid}.json")
            lme_stores_mem[qid] = st
            all_facts = sorted(st.facts.values(), key=lambda f: (f.event_date or f.session_date or "", f.id))
            pref_facts = [
                f for f in all_facts
                if (getattr(f, "kind", None) and str(f.kind.value if hasattr(f.kind, "value") else f.kind).lower() in ("preference", "profile"))
                or any(kw in f.fact.lower() for kw in pref_kw)
            ]
            seen_ids = {f.id for f in pref_facts}
            recent_facts = [f for f in reversed(all_facts) if f.id not in seen_ids][:45]
            picked = sorted(pref_facts + recent_facts, key=lambda f: (f.event_date or f.session_date or "", f.id))
            if len(picked) > 65:
                # Keep all preference facts up to 35 + most recent remaining to hit 65
                pf = pref_facts[-35:]
                pf_ids = {f.id for f in pf}
                rem = [f for f in reversed(all_facts) if f.id not in pf_ids][: 65 - len(pf)]
                picked = sorted(pf + rem, key=lambda f: (f.event_date or f.session_date or "", f.id))
            if picked:
                p = _fmt(
                    DOSSIER_SYSTEM_PROMPT,
                    "ENTITY: user\nSynthesize a concise (~150-200 word) user profile highlighting stable preferences, tools/gear, habits, constraints, and key recent changes.\nATOMIC_FACTS (chronological):\n"
                    + "\n".join(f"- {f.render_compact()}" for f in picked),
                )
                p_ids = w_tok.encode(p)
                if len(p_ids) > 7400:
                    p = w_tok.decode(p_ids[:7400])
                dp.append(p)
                dm.append((qid, picked))

        print(f"[v5 prep] Rebuilding {len(dp)} preference-prioritized user dossiers...", flush=True)
        if dp:
            douts = w_llm.generate(dp, SamplingParams(temperature=0.0, max_tokens=280), use_tqdm=False)
            for (qid, facts), o in zip(dm, douts):
                write_stats["lme_in"] += len(o.prompt_token_ids)
                write_stats["lme_out"] += len(o.outputs[0].token_ids)
                dj = _extract_json_obj(o.outputs[0].text)
                if dj.get("summary"):
                    lme_stores_mem[qid].set_dossier(EntityDossier(
                        entity="user",
                        summary=str(dj.get("summary", "")).strip(),
                        timeline=[str(x) for x in (dj.get("timeline") or [])][:10],
                        preferences=[str(x) for x in (dj.get("preferences") or [])][:12],
                        relationships=[str(x) for x in (dj.get("relationships") or [])][:6],
                        updated_at=facts[-1].session_date if facts else None,
                        fact_count=len(facts),
                        dirty=False,
                    ))

        for qid, st in lme_stores_mem.items():
            st.save(lme_v4_dir / f"{qid}.json")
        (results_dir / "write_stats_v5.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
        vol.commit()
        dossiers_built = sum(1 for st in lme_stores_mem.values() if st.dossiers)
        print(f"[v5 prep] Done: dossiers={dossiers_built}/500 ({time.time()-t0:.1f}s)", flush=True)
        del w_llm, lme_stores_mem
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
    else:
        print("=== PHASE 1 (v5): SKIPPED ===", flush=True)

    # ---------- PHASE 2: FP16 Retrieval (noise filter + guaranteed dossier + <=1,950 tokens) ----------
    if not (skip_retrieve and ctx_cache_path.exists()):
        print(f"=== PHASE 2 (v5): FP16 Retrieval (max_tokens={max_tokens}) ===", flush=True)
        t_ret = time.time()
        embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
        embedder.half()
        reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=384)
        reranker.model.half()

        cache: dict[str, list[float]] = {}

        def embed_fn(texts: list[str]) -> list[list[float]]:
            miss, seen = [], set()
            for t in texts:
                if t not in cache and t not in seen:
                    seen.add(t)
                    miss.append(t)
            if miss:
                vecs = embedder.encode(miss, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
                for t, v in zip(miss, vecs):
                    cache[t] = v.tolist()
            return [cache[t] for t in texts]

        def rerank_fn(q: str, docs: list[str]) -> list[float]:
            return [float(s) for s in reranker.predict([(q, d) for d in docs], batch_size=256, show_progress_bar=False)]

        locomo_items = []
        by_sid = {}
        for m in locomo_q_meta:
            by_sid.setdefault(m["sample_id"], []).append(m)
        for ci, (sid, qlist) in enumerate(by_sid.items()):
            st = OpenDreamStore.load(locomo_store_dir / f"{sid}.json")
            retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=4)
            retr.rebuild_index()
            for m in qlist:
                extra_q = subqueries.get("locomo", {}).get(m["key"], [])
                mem = retr.retrieve(
                    m["question"],
                    top_k_facts=16,
                    top_k_dossiers=2,
                    top_k_turns=14,
                    max_tokens=max_tokens,
                    max_per_session=2,
                    extra_queries=extra_q,
                )
                locomo_items.append({
                    "sample_id": sid,
                    "category": m["category"],
                    "category_name": m["category_name"],
                    "question": m["question"],
                    "gold": m["gold"],
                    "context": mem.context_text,
                    "retrieved_tokens": mem.estimated_tokens,
                })
            print(f"  [v5 ret locomo] {ci+1}/{len(by_sid)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

        multi_pat = re.compile(r"\b(how many|total|count|all|every|list|which .* first|before|after|earlier|later|between|compare|most recent|how long|weeks? ago|months? ago|days? ago)\b", re.I)
        lme_items = []
        for ei, m in enumerate(lme_q_meta):
            qid = m["question_id"]
            st = OpenDreamStore.load(lme_v4_dir / f"{qid}.json")
            retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
            retr.rebuild_index()
            is_multi = bool(multi_pat.search(m["question"]))
            extra_q = subqueries.get("lme", {}).get(m["key"], [])
            mem = retr.retrieve(
                m["question"],
                top_k_facts=20 if is_multi else 16,
                top_k_dossiers=1,
                top_k_turns=18 if is_multi else 14,
                max_tokens=max_tokens,
                max_per_session=1 if is_multi else 2,
                extra_queries=extra_q,
                always_include_dossiers=True,
                reference_date=m["question_date_iso"],
            )
            lme_items.append({
                "question_id": qid,
                "question_type": m["question_type"],
                "question_date": m["question_date"],
                "question_date_iso": m["question_date_iso"],
                "question": m["question"],
                "gold": m["gold"],
                "context": mem.context_text,
                "retrieved_tokens": mem.estimated_tokens,
            })
            if (ei + 1) % 100 == 0 or (ei + 1) == len(lme_q_meta):
                print(f"  [v5 ret lme] {ei+1}/{len(lme_q_meta)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

        has_dos = sum(1 for x in lme_items if "## user (dossier)" in x["context"])
        print(f"[v5 ret] LME contexts containing '## user (dossier)': {has_dos}/{len(lme_items)}", flush=True)
        ctx_cache_path.write_text(json.dumps({"locomo": locomo_items, "lme": lme_items}), encoding="utf-8")
        vol.commit()
        del embedder, reranker
        gc.collect()
        torch.cuda.empty_cache()
    else:
        cached = json.loads(ctx_cache_path.read_text(encoding="utf-8"))
        locomo_items = cached["locomo"]
        lme_items = cached["lme"]
        print("=== PHASE 2 (v5): SKIPPED ===", flush=True)

    # ---------- PHASE 3: 32B-AWQ-marlin Open-Source Track ----------
    print(f"=== PHASE 3 (v5): 2-Hop vLLM Reader/Judge ({reader_model}, awq_marlin) ===", flush=True)
    r_llm = LLM(
        model=reader_model,
        dtype="float16",
        quantization="awq_marlin" if "awq" in reader_model.lower() else None,
        gpu_memory_utilization=0.90,
        max_model_len=6144,
        trust_remote_code=True,
    )
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _bm25_extra(store: OpenDreamStore, sub_qs: list[str], existing_ctx: str, max_extra_tok: int = 800) -> str:
        cands = []
        for f in store.facts.values():
            cands.append(f.render_compact())
        for tr in store.turns:
            txt = tr.get("text", "")
            if txt and txt not in existing_ctx:
                cands.append(f"[{tr.get('date','')}] {txt}")
        if not cands:
            return ""
        docs = [_tokenize(c) for c in cands]
        idf, avgdl = _build_bm25_index(docs)
        scores = np.zeros(len(cands), dtype=np.float32)
        for q in sub_qs:
            scores = np.maximum(scores, _score_bm25(docs, idf, avgdl, _tokenize(q)))
        extra, used = [], 0
        for i in np.argsort(scores)[::-1][:16]:
            if scores[i] <= 0:
                break
            line = cands[int(i)]
            if line in existing_ctx:
                continue
            t = estimate_tokens(line)
            if used + t <= max_extra_tok:
                extra.append(line)
                used += t
        return "\n---\n".join(extra)

    locomo_v5_note = '\n- For "Would X ...?" or open-domain inference questions, include both the clear stance and a 1-sentence reason inside the final line: Answer: <Likely yes/Likely no/answer>; <brief reason grounded in excerpts>.'
    lme_v5_note = "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."

    hop1_locomo_v5 = HOP1_LOCOMO_SYS + locomo_v5_note
    final_locomo_v5 = FINAL_LOCOMO_SYS + locomo_v5_note
    hop1_lme_v5 = HOP1_LME_SYS + lme_v5_note
    final_lme_v5 = FINAL_LME_SYS + lme_v5_note

    locomo_stores = {c.get("sample_id", "conv"): OpenDreamStore.load(locomo_store_dir / f"{c.get('sample_id', 'conv')}.json") for c in locomo_data}
    lme_stores = {e["question_id"]: OpenDreamStore.load(lme_v4_dir / f"{e['question_id']}.json") for e in lme_data}

    l_h1 = r_llm.generate(
        [_rf(hop1_locomo_v5, f"EXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in locomo_items],
        SamplingParams(temperature=0.0, max_tokens=220),
        use_tqdm=False,
    )
    l_in = l_out = l_h2_cnt = 0
    h2_jobs = []
    for i, (it, o) in enumerate(zip(locomo_items, l_h1)):
        l_in += len(o.prompt_token_ids)
        l_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            l_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(locomo_stores[it["sample_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            h2_jobs.append((i, _rf(final_locomo_v5, f"EXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = extract_final_answer(txt)
    if h2_jobs:
        h2_outs = r_llm.generate([p for _, p in h2_jobs], SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
        for (i, _), o in zip(h2_jobs, h2_outs):
            l_in += len(o.prompt_token_ids)
            l_out += len(o.outputs[0].token_ids)
            locomo_items[i]["prediction"] = extract_final_answer(o.outputs[0].text)
    l_jdg = r_llm.generate(
        [_rf(None, MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"])) for it in locomo_items],
        SamplingParams(temperature=0.0, max_tokens=120),
        use_tqdm=False,
    )
    for it, o in zip(locomo_items, l_jdg):
        it["correct"] = parse_judge_label(o.outputs[0].text)
        it["judge_raw"] = o.outputs[0].text

    m_h1 = r_llm.generate(
        [_rf(hop1_lme_v5, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items],
        SamplingParams(temperature=0.0, max_tokens=320),
        use_tqdm=False,
    )
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_items, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(lme_stores[it["question_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            mh2_jobs.append((i, _rf(final_lme_v5, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt.strip()
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_items[i]["prediction"] = o.outputs[0].text.strip()
    m_jdg = r_llm.generate(
        [_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items],
        SamplingParams(temperature=0.0, max_tokens=16),
        use_tqdm=False,
    )
    for it, o in zip(lme_items, m_jdg):
        it["correct"] = 1 if "yes" in o.outputs[0].text.lower() else 0
        it["judge_raw"] = o.outputs[0].text

    def _save(items, key, ain, aout, win, wout, h2c, name, fname):
        n = len(items)
        ok = sum(x["correct"] for x in items)
        by_cat = {}
        for k in sorted(set(x[key] for x in items)):
            sub = [x for x in items if x[key] == k]
            by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
        a_sonnet = (ain / 1e6) * 3.00 + (aout / 1e6) * 15.00
        a_32b = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
        res = {
            "benchmark": name,
            "writer_model": writer_model,
            "reader_model": reader_model,
            "total_questions": n,
            "total_correct": ok,
            "overall_accuracy": round(ok / max(1, n), 4),
            "hop2_rate": round(h2c / max(1, n), 4),
            "by_category": by_cat,
            "avg_retrieved_tokens_per_q": round(sum(x["retrieved_tokens"] for x in items) / max(1, n), 1),
            "write_input_tokens": win,
            "write_output_tokens": wout,
            "answer_input_tokens": ain,
            "answer_output_tokens": aout,
            "cost_per_task_sonnet_usd": round((w_cost + a_sonnet) / max(1, n), 5),
            "cost_per_task_32b_api_usd": round((w_cost + a_32b) / max(1, n), 5),
            "cost_per_task_self_hosted_usd": 0.0,
            "records": items,
        }
        (results_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n=== {name} ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2c/max(1,n):.1f}% | avg_ret={res['avg_retrieved_tokens_per_q']} | $/q(sonnet)=${res['cost_per_task_sonnet_usd']:.5f} | $/q(32b)=${res['cost_per_task_32b_api_usd']:.5f}", flush=True)
        for k, v in by_cat.items():
            print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
        return {k: v for k, v in res.items() if k != "records"}

    s1 = _save(locomo_items, "category_name", l_in, l_out, write_stats["locomo_in"], write_stats["locomo_out"], l_h2_cnt, "LoCoMo (Dreamer-1-7B v2 + OpenDream v5, 32B-AWQ-marlin)", "final_locomo_dreamer1_v5_32b.json")
    s2 = _save(lme_items, "question_type", m_in, m_out, write_stats["lme_in"], write_stats["lme_out"], m_h2_cnt, "LongMemEval-S (Dreamer-1-7B v2 + OpenDream v5, 32B-AWQ-marlin)", "final_longmemeval_dreamer1_v5_32b.json")
    vol.commit()
    return {"elapsed_sec": round(time.time() - t0, 1), "locomo": s1, "longmemeval": s2}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=5400)
def eval_v6_l40s(
    writer_model: str = "/vol/checkpoints/dreamer1-7b-v2-merged",
    reader_model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
    max_tokens: int = 2250,
    skip_index: bool = False,
) -> dict:
    """OpenDream v6 L40S: Complete 1-line Dreamer-1-7B v2 chronological session index (ALL sessions!) + top v5 excerpts (<=2,250 tok) + 32B-AWQ-marlin."""
    import gc
    import hashlib
    import re
    import sys
    import time

    import numpy as np
    import torch
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from opendream.gate import filter_turns
    from opendream.retriever import _build_bm25_index, _score_bm25, _tokenize
    from opendream.schema import SessionTurn
    from opendream.store import OpenDreamStore
    from opendream.temporal import anchor_relative_dates, format_relative_offset, parse_session_date
    from scripts.eval_locomo import MEM0_ACCURACY_PROMPT, extract_final_answer, load_sessions, parse_judge_label
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, FINAL_LOCOMO_SYS, HOP1_LME_SYS, HOP1_LOCOMO_SYS

    t0 = time.time()
    locomo_store_dir = Path("/vol/stores_v2/locomo")
    lme_v4_dir = Path("/vol/stores_v4/lme")
    results_dir = Path("/vol/results")
    ctx_v5_path = results_dir / "contexts_v5.json"
    ctx_v6_path = results_dir / "contexts_v6.json"

    locomo_data = json.load(open("/vol/data/locomo10.json", encoding="utf-8"))
    lme_data = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))
    write_stats = {"locomo_in": 0, "locomo_out": 0, "lme_in": 0, "lme_out": 0}
    for cand in (results_dir / "write_stats_v5.json", results_dir / "write_stats_v4.json", results_dir / "write_stats_v2.json"):
        if cand.exists():
            write_stats = json.loads(cand.read_text(encoding="utf-8"))
            break

    def _split_sections(ctx: str) -> dict[str, str]:
        """Split a rendered OpenDream context into dossier / memories / excerpts sections."""
        out = {"dossier": "", "memories": "", "excerpts": ""}
        if not ctx:
            return out
        parts = re.split(r"\n\n(?=## )", ctx.strip())
        for part in parts:
            if part.startswith("## Relevant Memories"):
                out["memories"] = part
            elif part.startswith("## Exact Conversation Excerpts"):
                out["excerpts"] = part
            elif "(dossier)" in part.splitlines()[0]:
                out["dossier"] = (out["dossier"] + "\n\n" + part).strip() if out["dossier"] else part
        return out

    def _trim_lines_to_budget(text: str, budget_tok: int) -> str:
        if not text or budget_tok <= 20:
            return ""
        if estimate_tokens(text) <= budget_tok:
            return text
        lines = text.splitlines()
        kept, used = [], 0
        for ln in lines:
            t = estimate_tokens(ln)
            if used + t > budget_tok:
                break
            kept.append(ln)
            used += t
        return "\n".join(kept).rstrip()

    # ---------- PHASE 1: Generate Complete 1-line Session Index with OUR OWN Dreamer-1-7B v2 ----------
    if not (skip_index and ctx_v6_path.exists()):
        print(f"=== PHASE 1 (v6): Complete 1-Line Chronological Session Index ({writer_model}) ===", flush=True)
        ctx_v5 = json.loads(ctx_v5_path.read_text(encoding="utf-8"))

        w_llm = LLM(model=writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
        w_tok = w_llm.get_tokenizer()

        def _fmt(sp: str, up: str) -> str:
            return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        locomo_idx_sys = "Summarize every concrete event, entity, date, activity, preference, or photo from this conversation session in ONE dense line (max 30 words). Include exact names, dates, and items. No preamble."
        lme_idx_sys = "Summarize every concrete user fact, event, number, item, preference, or update from this chat session in ONE dense line (max 24 words). Include exact names, numbers, and items. No preamble."

        # 1a. LoCoMo (~250 sessions across 10 conversations)
        l_prompts, l_meta = [], []
        for c in locomo_data:
            sid_conv = c.get("sample_id", "conv")
            for sess_id, dt, turns, _ in load_sessions(c):
                iso_obj = parse_session_date(dt)
                iso = iso_obj.isoformat() if iso_obj else (dt or "")
                kept, _, _ = filter_turns(turns)
                if not kept:
                    continue
                lines = []
                for t in kept:
                    txt, _ = anchor_relative_dates(t.text, iso)
                    line = f"{t.speaker}: {txt}"
                    if t.caption:
                        line += f" [shared photo: {t.caption}]"
                    lines.append(line)
                sess_txt = "\n".join(lines)[:4500]
                p = _fmt(locomo_idx_sys, f"SESSION_DATE: {iso or 'unknown'}\nTRANSCRIPT:\n{sess_txt}")
                p_ids = w_tok.encode(p)
                if len(p_ids) > 7400:
                    p = w_tok.decode(p_ids[:7400])
                l_prompts.append(p)
                l_meta.append((sid_conv, sess_id, iso))

        print(f"[v6 index] Summarizing {len(l_prompts)} LoCoMo sessions with Dreamer-1-7B v2...", flush=True)
        locomo_sess_index: dict[str, list[tuple[str, str, str]]] = {}
        l_outs = w_llm.generate(l_prompts, SamplingParams(temperature=0.0, max_tokens=56), use_tqdm=False)
        for (sid_conv, sess_id, iso), o in zip(l_meta, l_outs):
            write_stats["locomo_in"] += len(o.prompt_token_ids)
            write_stats["locomo_out"] += len(o.outputs[0].token_ids)
            summary = " ".join(o.outputs[0].text.strip().splitlines()).strip()
            locomo_sess_index.setdefault(sid_conv, []).append((sess_id, iso, summary))

        # 1b. LongMemEval-S (deduplicated unique sessions across all 500 Qs)
        unique_sessions, seen_ck, lme_sess_refs = [], set(), {}
        for e in lme_data:
            qid = e["question_id"]
            sessions = e.get("haystack_sessions", [])
            dates = e.get("haystack_dates", [""] * len(sessions))
            ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
            refs = []
            for s_turns, s_date, s_id in zip(sessions, dates, ids):
                iso_obj = parse_session_date(s_date)
                iso = iso_obj.isoformat() if iso_obj else (s_date or "")
                all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
                kept, _, _ = filter_turns(all_turns)
                if not kept:
                    continue
                lines = []
                for ti, t in enumerate(kept):
                    if t.speaker.lower() == "user":
                        txt, _ = anchor_relative_dates(t.text, iso)
                        lines.append(f"user: {txt}")
                        if ti + 1 < len(kept) and kept[ti + 1].speaker.lower() == "assistant" and 0 < len(kept[ti + 1].text) <= 350:
                            lines.append(f"assistant: {kept[ti+1].text}")
                sess_txt = "\n".join(lines)[:3600]
                if not sess_txt.strip():
                    continue
                ck = hashlib.sha256(f"{iso}||{sess_txt}".encode()).hexdigest()[:16]
                if ck not in seen_ck:
                    seen_ck.add(ck)
                    unique_sessions.append((ck, iso, sess_txt))
                refs.append((s_id, iso, ck))
            refs.sort(key=lambda x: (x[1] or "9999", x[0]))
            lme_sess_refs[qid] = refs

        print(f"[v6 index] Summarizing {len(unique_sessions)} unique LongMemEval-S sessions with Dreamer-1-7B v2...", flush=True)
        m_prompts = []
        for _, iso, sess_txt in unique_sessions:
            p = _fmt(lme_idx_sys, f"SESSION_DATE: {iso or 'unknown'}\nTRANSCRIPT:\n{sess_txt}")
            p_ids = w_tok.encode(p)
            if len(p_ids) > 7400:
                p = w_tok.decode(p_ids[:7400])
            m_prompts.append(p)
        lme_summary_cache: dict[str, str] = {}
        m_outs = w_llm.generate(m_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
        for (ck, _, _), o in zip(unique_sessions, m_outs):
            write_stats["lme_in"] += len(o.prompt_token_ids)
            write_stats["lme_out"] += len(o.outputs[0].token_ids)
            lme_summary_cache[ck] = " ".join(o.outputs[0].text.strip().splitlines()).strip()

        # 1c. Assemble contexts_v6.json (strictly <= max_tokens!)
        locomo_v6 = []
        for it in ctx_v5["locomo"]:
            sid_conv = it["sample_id"]
            idx_rows = sorted(locomo_sess_index.get(sid_conv, []), key=lambda x: (x[1] or "9999", x[0]))
            idx_block = "## Complete Chronological Session Index\n" + "\n".join(f"- [{iso} | {s_id}] {sm}" for s_id, iso, sm in idx_rows)
            idx_tok = estimate_tokens(idx_block)
            rem = max(200, max_tokens - idx_tok)
            secs = _split_sections(it.get("context", ""))
            # Prioritize exact conversation excerpts after the session index, then dossier, then memories
            parts = [idx_block]
            used = idx_tok
            if secs["excerpts"]:
                exc_budget = int(rem * 0.65)
                trimmed_exc = _trim_lines_to_budget(secs["excerpts"], exc_budget)
                if trimmed_exc:
                    parts.append(trimmed_exc)
                    used += estimate_tokens(trimmed_exc)
            if secs["dossier"] and used < max_tokens - 60:
                trimmed_d = _trim_lines_to_budget(secs["dossier"], max_tokens - used)
                if trimmed_d:
                    parts.append(trimmed_d)
                    used += estimate_tokens(trimmed_d)
            if secs["memories"] and used < max_tokens - 60:
                trimmed_m = _trim_lines_to_budget(secs["memories"], max_tokens - used)
                if trimmed_m:
                    parts.append(trimmed_m)
            new_ctx = "\n\n".join(parts)
            rec = dict(it)
            rec["context"] = new_ctx
            rec["retrieved_tokens"] = estimate_tokens(new_ctx)
            locomo_v6.append(rec)

        lme_v6 = []
        for it in ctx_v5["lme"]:
            qid = it["question_id"]
            q_iso = it.get("question_date_iso") or it.get("question_date", "")
            refs = lme_sess_refs.get(qid, [])
            idx_lines = []
            for s_id, iso, ck in refs:
                sm = lme_summary_cache.get(ck, "")
                if not sm:
                    continue
                off = format_relative_offset(iso, q_iso) if iso else ""
                idx_lines.append(f"- [{iso}{off}] {sm}")
            idx_block = "## Complete Chronological Session Index (All Sessions)\n" + "\n".join(idx_lines)
            if estimate_tokens(idx_block) > int(max_tokens * 0.60):
                idx_block = _trim_lines_to_budget(idx_block, int(max_tokens * 0.60))
            used = estimate_tokens(idx_block)
            secs = _split_sections(it.get("context", ""))
            parts = [idx_block]
            if secs["dossier"] and used < max_tokens - 100:
                d_budget = min(260, max_tokens - used)
                trimmed_d = _trim_lines_to_budget(secs["dossier"], d_budget)
                if trimmed_d:
                    parts.append(trimmed_d)
                    used += estimate_tokens(trimmed_d)
            if secs["excerpts"] and used < max_tokens - 60:
                trimmed_exc = _trim_lines_to_budget(secs["excerpts"], max_tokens - used)
                if trimmed_exc:
                    parts.append(trimmed_exc)
                    used += estimate_tokens(trimmed_exc)
            if secs["memories"] and used < max_tokens - 60:
                trimmed_m = _trim_lines_to_budget(secs["memories"], max_tokens - used)
                if trimmed_m:
                    parts.append(trimmed_m)
            new_ctx = "\n\n".join(parts)
            rec = dict(it)
            rec["context"] = new_ctx
            rec["retrieved_tokens"] = estimate_tokens(new_ctx)
            lme_v6.append(rec)

        ctx_v6_path.write_text(json.dumps({"locomo": locomo_v6, "lme": lme_v6}), encoding="utf-8")
        (results_dir / "write_stats_v6.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
        vol.commit()
        avg_l = sum(x["retrieved_tokens"] for x in locomo_v6) / max(1, len(locomo_v6))
        avg_m = sum(x["retrieved_tokens"] for x in lme_v6) / max(1, len(lme_v6))
        print(f"[v6 index] Saved contexts_v6.json (locomo avg={avg_l:.0f} tok, lme avg={avg_m:.0f} tok, elapsed={time.time()-t0:.1f}s)", flush=True)

        del w_llm
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
    else:
        cached = json.loads(ctx_v6_path.read_text(encoding="utf-8"))
        locomo_v6 = cached["locomo"]
        lme_v6 = cached["lme"]
        print("=== PHASE 1 (v6): SKIPPED (using cached contexts_v6.json) ===", flush=True)

    # ---------- PHASE 2: 32B-AWQ-marlin Eval on contexts_v6.json ----------
    print(f"=== PHASE 2 (v6): 2-Hop vLLM Reader/Judge ({reader_model}, awq_marlin) ===", flush=True)
    r_llm = LLM(
        model=reader_model,
        dtype="float16",
        quantization="awq_marlin" if "awq" in reader_model.lower() else None,
        gpu_memory_utilization=0.90,
        max_model_len=6144,
        trust_remote_code=True,
    )
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _bm25_extra(store: OpenDreamStore, sub_qs: list[str], existing_ctx: str, max_extra_tok: int = 800) -> str:
        cands = []
        for f in store.facts.values():
            cands.append(f.render_compact())
        for tr in store.turns:
            txt = tr.get("text", "")
            if txt and txt not in existing_ctx:
                cands.append(f"[{tr.get('date','')}] {txt}")
        if not cands:
            return ""
        docs = [_tokenize(c) for c in cands]
        idf, avgdl = _build_bm25_index(docs)
        scores = np.zeros(len(cands), dtype=np.float32)
        for q in sub_qs:
            scores = np.maximum(scores, _score_bm25(docs, idf, avgdl, _tokenize(q)))
        extra, used = [], 0
        for i in np.argsort(scores)[::-1][:16]:
            if scores[i] <= 0:
                break
            line = cands[int(i)]
            if line in existing_ctx:
                continue
            t = estimate_tokens(line)
            if used + t <= max_extra_tok:
                extra.append(line)
                used += t
        return "\n---\n".join(extra)

    locomo_v5_note = '\n- For "Would X ...?" or open-domain inference questions, include both the clear stance and a 1-sentence reason inside the final line: Answer: <Likely yes/Likely no/answer>; <brief reason grounded in excerpts>.'
    lme_v5_note = "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."

    hop1_locomo_v6 = HOP1_LOCOMO_SYS + locomo_v5_note
    final_locomo_v6 = FINAL_LOCOMO_SYS + locomo_v5_note
    hop1_lme_v6 = HOP1_LME_SYS + lme_v5_note
    final_lme_v6 = FINAL_LME_SYS + lme_v5_note

    locomo_stores = {c.get("sample_id", "conv"): OpenDreamStore.load(locomo_store_dir / f"{c.get('sample_id', 'conv')}.json") for c in locomo_data}
    lme_stores = {e["question_id"]: OpenDreamStore.load(lme_v4_dir / f"{e['question_id']}.json") for e in lme_data}

    l_h1 = r_llm.generate(
        [_rf(hop1_locomo_v6, f"EXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in locomo_v6],
        SamplingParams(temperature=0.0, max_tokens=220),
        use_tqdm=False,
    )
    l_in = l_out = l_h2_cnt = 0
    h2_jobs = []
    for i, (it, o) in enumerate(zip(locomo_v6, l_h1)):
        l_in += len(o.prompt_token_ids)
        l_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            l_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(locomo_stores[it["sample_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            h2_jobs.append((i, _rf(final_locomo_v6, f"EXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = extract_final_answer(txt)
    if h2_jobs:
        h2_outs = r_llm.generate([p for _, p in h2_jobs], SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
        for (i, _), o in zip(h2_jobs, h2_outs):
            l_in += len(o.prompt_token_ids)
            l_out += len(o.outputs[0].token_ids)
            locomo_v6[i]["prediction"] = extract_final_answer(o.outputs[0].text)
    l_jdg = r_llm.generate(
        [_rf(None, MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"])) for it in locomo_v6],
        SamplingParams(temperature=0.0, max_tokens=120),
        use_tqdm=False,
    )
    for it, o in zip(locomo_v6, l_jdg):
        it["correct"] = parse_judge_label(o.outputs[0].text)
        it["judge_raw"] = o.outputs[0].text

    m_h1 = r_llm.generate(
        [_rf(hop1_lme_v6, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_v6],
        SamplingParams(temperature=0.0, max_tokens=320),
        use_tqdm=False,
    )
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_v6, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            m = re.search(r"NEED_MORE:\s*(.+)", txt, re.I)
            sqs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            ext = _bm25_extra(lme_stores[it["question_id"]], sqs or [it["question"]], it["context"], 800)
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts\n{ext}" if ext else it["context"]
            it["context"] = merged_ctx
            it["retrieved_tokens"] = estimate_tokens(merged_ctx)
            mh2_jobs.append((i, _rf(final_lme_v6, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt.strip()
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_v6[i]["prediction"] = o.outputs[0].text.strip()
    m_jdg = r_llm.generate(
        [_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_v6],
        SamplingParams(temperature=0.0, max_tokens=16),
        use_tqdm=False,
    )
    for it, o in zip(lme_v6, m_jdg):
        it["correct"] = 1 if "yes" in o.outputs[0].text.lower() else 0
        it["judge_raw"] = o.outputs[0].text

    def _save(items, key, ain, aout, win, wout, h2c, name, fname):
        n = len(items)
        ok = sum(x["correct"] for x in items)
        by_cat = {}
        for k in sorted(set(x[key] for x in items)):
            sub = [x for x in items if x[key] == k]
            by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
        a_sonnet = (ain / 1e6) * 3.00 + (aout / 1e6) * 15.00
        a_32b = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
        res = {
            "benchmark": name,
            "writer_model": writer_model,
            "reader_model": reader_model,
            "total_questions": n,
            "total_correct": ok,
            "overall_accuracy": round(ok / max(1, n), 4),
            "hop2_rate": round(h2c / max(1, n), 4),
            "by_category": by_cat,
            "avg_retrieved_tokens_per_q": round(sum(x["retrieved_tokens"] for x in items) / max(1, n), 1),
            "write_input_tokens": win,
            "write_output_tokens": wout,
            "answer_input_tokens": ain,
            "answer_output_tokens": aout,
            "cost_per_task_sonnet_usd": round((w_cost + a_sonnet) / max(1, n), 5),
            "cost_per_task_32b_api_usd": round((w_cost + a_32b) / max(1, n), 5),
            "cost_per_task_self_hosted_usd": 0.0,
            "records": items,
        }
        (results_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n=== {name} ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2c/max(1,n):.1f}% | avg_ret={res['avg_retrieved_tokens_per_q']} | $/q(sonnet)=${res['cost_per_task_sonnet_usd']:.5f} | $/q(32b)=${res['cost_per_task_32b_api_usd']:.5f}", flush=True)
        for k, v in by_cat.items():
            print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
        return {k: v for k, v in res.items() if k != "records"}

    s1 = _save(locomo_v6, "category_name", l_in, l_out, write_stats["locomo_in"], write_stats["locomo_out"], l_h2_cnt, "LoCoMo (Dreamer-1-7B v2 + OpenDream v6 Session Index, 32B-AWQ-marlin)", "final_locomo_dreamer1_v6_32b.json")
    s2 = _save(lme_v6, "question_type", m_in, m_out, write_stats["lme_in"], write_stats["lme_out"], m_h2_cnt, "LongMemEval-S (Dreamer-1-7B v2 + OpenDream v6 Session Index, 32B-AWQ-marlin)", "final_longmemeval_dreamer1_v6_32b.json")
    vol.commit()
    return {"elapsed_sec": round(time.time() - t0, 1), "locomo": s1, "longmemeval": s2}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=900)
def judge_locomo_l40s(
    in_path: str = "/vol/results/final_locomo_dreamer1_v4_sonnet56.json",
    out_path: str = "/vol/results/final_locomo_dreamer1_v4_sonnet56_judged.json",
    judge_model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
) -> dict:
    """Batch-judge all 1,540 LoCoMo predictions on L40S using verbatim Mem0 ACCURACY_PROMPT + awq_marlin."""
    import sys
    import time
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from scripts.eval_locomo import MEM0_ACCURACY_PROMPT, parse_judge_label

    t0 = time.time()
    data = json.loads(Path(in_path).read_text(encoding="utf-8"))
    items = data.get("records", data) if isinstance(data, dict) else data
    print(f"[judge_locomo_l40s] Loaded {len(items)} records from {in_path}", flush=True)

    llm = LLM(
        model=judge_model,
        dtype="float16",
        quantization="awq_marlin" if "awq" in judge_model.lower() else None,
        gpu_memory_utilization=0.90,
        max_model_len=2048,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in items
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
    for it, o in zip(items, outs):
        it["correct"] = parse_judge_label(o.outputs[0].text)
        it["judge_raw"] = o.outputs[0].text

    n = len(items)
    ok = sum(x["correct"] for x in items)
    by_cat = {}
    for k in sorted(set(x.get("category_name", "unknown") for x in items)):
        sub = [x for x in items if x.get("category_name", "unknown") == k]
        by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}

    res = dict(data) if isinstance(data, dict) else {}
    res.update({
        "judge_model": judge_model,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "by_category": by_cat,
        "judge_elapsed_sec": round(time.time() - t0, 1),
        "records": items,
    })
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== LoCoMo JUDGED ({judge_model}) ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | elapsed={time.time()-t0:.1f}s", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
    return {k: v for k, v in res.items() if k != "records"}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=5400)
def train_dreamer1_v3(
    base_model: str = "/vol/checkpoints/dreamer1-7b-v2-merged",
    teacher_model: str = TEACHER_MODEL,
    n_worlds: int = 450,
    sft_epochs: float = 1.0,
    grpo_steps: int = 80,
    num_generations: int = 4,
    skip_data: bool = False,
) -> dict:
    """Train Dreamer-1-7B v3 on Modal L40S: 450 OpenDojo v3 worlds (numbers/counts/prefs/updates) -> warm-start BF16 LoRA SFT -> 80-step enhanced GRPO -> merge."""
    import gc
    import random
    import sys
    import time
    from datetime import date, timedelta

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.dreamer import EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj
    from opendream.temporal import anchor_relative_dates
    from training.generate_opendojo import DOMAINS, TEACHER_EXTRACT_SYS, WORLD_GEN_SYS
    from training.train_grpo import build_grpo_dataset, score_rollout

    t0 = time.time()
    data_dir = Path("/vol/data_v3")
    data_dir.mkdir(parents=True, exist_ok=True)
    v3_sft_path = data_dir / "opendojo_v3_sft.jsonl"
    merged_sft_path = data_dir / "train_v3_sft.jsonl"
    sft_dir = Path("/vol/checkpoints/dreamer1-v3-sft")
    sft_adapter = sft_dir / "adapter"
    grpo_dir = Path("/vol/checkpoints/dreamer1-v3-grpo")
    grpo_adapter = grpo_dir / "adapter"
    merged_dir = Path("/vol/checkpoints/dreamer1-7b-v3-merged")

    # ---------- PHASE 1: Generate 450 rich OpenDojo v3 worlds ----------
    if not (skip_data and v3_sft_path.exists() and merged_sft_path.exists()):
        print(f"=== PHASE 1 (v3): Generating {n_worlds} OpenDojo v3 worlds with {teacher_model} (awq_marlin) ===", flush=True)
        llm = LLM(
            model=teacher_model,
            dtype="float16",
            quantization="awq_marlin" if "awq" in teacher_model.lower() else None,
            gpu_memory_utilization=0.90,
            max_model_len=4096,
            trust_remote_code=True,
        )
        tok = llm.get_tokenizer()

        def _fmt(sp: str, up: str) -> str:
            return tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        v3_focus = [
            "exact dollar amounts, expenses, budgets, and purchases across sessions",
            "counting distinct trips, classes, hobbies, books, and items visited over months",
            "user preferences, allergies, favorite gear/brands, and tool constraints",
            "fact updates where a job, city, phone plan, or schedule changes in later sessions",
            "dated events with relative phrases (last week, two weeks ago, yesterday) and exact numbers",
        ]
        w_prompts = [
            _fmt(
                WORLD_GEN_SYS,
                f"World #{i}. Focus domain: {DOMAINS[i % len(DOMAINS)]}. Emphasize {v3_focus[i % len(v3_focus)]}. Invent completely unique realistic names, concrete numbers, dollar amounts, and dates.",
            )
            for i in range(n_worlds)
        ]
        w_outs = llm.generate(w_prompts, SamplingParams(temperature=0.88, max_tokens=1100), use_tqdm=False)
        worlds = []
        for i, o in enumerate(w_outs):
            w = _extract_json_obj(o.outputs[0].text)
            sess = w.get("sessions", [])
            if isinstance(sess, list) and len(sess) >= 2:
                worlds.append((i, sess[:4]))
        print(f"[opendojo_v3] parsed {len(worlds)}/{n_worlds} valid worlds ({time.time()-t0:.1f}s)", flush=True)

        rng = random.Random(2027)
        states = [{"wi": wi, "sess": sess, "cur_dt": date(rng.randint(2022, 2025), rng.randint(1, 9), rng.randint(1, 20)), "mem": [], "next_id": 1} for wi, sess in worlds]
        examples = []
        for si in range(4):
            bp, bm = [], []
            for st in states:
                if si >= len(st["sess"]):
                    continue
                s = st["sess"][si]
                gap = int(s.get("gap_days") or rng.randint(5, 28))
                if si > 0:
                    st["cur_dt"] = st["cur_dt"] + timedelta(days=max(1, min(60, gap)))
                iso = st["cur_dt"].isoformat()
                turns = s.get("turns", [])
                if not turns:
                    continue
                tx = []
                for t in turns:
                    txt, _ = anchor_relative_dates(str(t.get("text", "")), iso)
                    tx.append(f"{t.get('speaker', 'User')}: {txt}")
                ex_str = "\n".join(f"{m['id']} | [event:{m['event_date']}] {m['fact']}" for m in st["mem"][-12:]) if st["mem"] else "(none)"
                usr = f"SESSION_DATE: {iso}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n" + "\n".join(tx)
                if s.get("is_noop"):
                    examples.append({"messages": [{"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT}, {"role": "user", "content": usr}, {"role": "assistant", "content": '{"ops": []}'}]})
                else:
                    bp.append(_fmt(TEACHER_EXTRACT_SYS, usr))
                    bm.append((st, usr, iso))
            if bp:
                outs = llm.generate(bp, SamplingParams(temperature=0.0, max_tokens=700), use_tqdm=False)
                for (st, usr, iso), o in zip(bm, outs):
                    parsed = _extract_json_obj(o.outputs[0].text)
                    ops = parsed.get("ops", []) if isinstance(parsed.get("ops"), list) else []
                    examples.append({"messages": [{"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT}, {"role": "user", "content": usr}, {"role": "assistant", "content": json.dumps({"ops": ops}, ensure_ascii=False)}]})
                    for op in ops:
                        if isinstance(op, dict) and op.get("fact"):
                            st["mem"].append({"id": f"m_{st['next_id']:05d}", "event_date": op.get("event_date") or iso, "fact": str(op["fact"])})
                            st["next_id"] += 1
            print(f"[opendojo_v3] session {si+1}/4 done | examples={len(examples)} elapsed={time.time()-t0:.1f}s", flush=True)

        with open(v3_sft_path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")

        merged_n = 0
        with open(merged_sft_path, "w", encoding="utf-8") as out_f:
            for ex in examples:
                out_f.write(json.dumps(ex) + "\n")
                merged_n += 1
            v2_p = Path("/vol/data_v2/opendojo_sft.jsonl")
            if v2_p.exists():
                for line in v2_p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        out_f.write(line + "\n")
                        merged_n += 1
            synth_p = Path("/vol/synth_data/train_sft.jsonl")
            if synth_p.exists():
                for line in synth_p.read_text(encoding="utf-8").splitlines()[:800]:
                    if line.strip():
                        out_f.write(line + "\n")
                        merged_n += 1
        vol.commit()
        print(f"[opendojo_v3] Saved {len(examples)} v3 ex + merged total={merged_n} ({time.time()-t0:.1f}s)", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass

    # ---------- PHASE 2: Warm-start BF16 LoRA SFT from Dreamer-1-7B v2 ----------
    t1 = time.time()
    print(f"=== PHASE 2 (v3): Warm-start BF16 LoRA SFT from {base_model} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _load(path: str) -> Dataset:
        texts = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    texts.append(tokenizer.apply_chat_template(json.loads(line)["messages"], tokenize=False, add_generation_prompt=False))
        return Dataset.from_dict({"text": texts})

    train_ds = _load(str(merged_sft_path))
    val_ds = _load("/vol/synth_data/val_sft.jsonl")
    print(f"SFT v3 train={len(train_ds)} val={len(val_ds)}", flush=True)

    sft_cfg = SFTConfig(
        output_dir=str(sft_dir),
        num_train_epochs=sft_epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=1,
        gradient_checkpointing=True,
        bf16=True,
        max_length=1536,
        dataset_text_field="text",
        report_to="none",
    )
    tr = SFTTrainer(model=model, args=sft_cfg, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tokenizer)
    tr.train()
    sft_adapter.mkdir(parents=True, exist_ok=True)
    tr.model.save_pretrained(str(sft_adapter))
    tokenizer.save_pretrained(str(sft_adapter))
    vol.commit()
    del tr, model
    torch.cuda.empty_cache()
    print(f"SFT v3 DONE ({time.time()-t1:.1f}s)", flush=True)

    # ---------- PHASE 3: Enhanced 80-step Verifiable GRPO ----------
    t2 = time.time()
    print(f"=== PHASE 3 (v3): Enhanced GRPO (steps={grpo_steps}, G={num_generations}) ===", flush=True)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(sft_adapter), is_trainable=True)
    grpo_ds = build_grpo_dataset(str(v3_sft_path), tokenizer)
    print(f"GRPO v3 prompts={len(grpo_ds)}", flush=True)
    reward_log: list[float] = []

    def reward_func(completions, gold_ops_json, source_text, **kwargs):
        rs = []
        for comp, gj, src in zip(completions, gold_ops_json, source_text):
            txt = comp[0]["content"] if isinstance(comp, list) else str(comp)
            rs.append(score_rollout(txt, json.loads(gj), src))
        reward_log.append(sum(rs) / max(1, len(rs)))
        return rs

    grpo_cfg = GRPOConfig(
        output_dir=str(grpo_dir),
        max_steps=grpo_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=num_generations,
        learning_rate=5e-6,
        beta=0.04,
        max_completion_length=420,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=40,
        save_total_limit=1,
        bf16=True,
        report_to="none",
        scale_rewards=False,
    )
    gtr = GRPOTrainer(model=model, reward_funcs=reward_func, args=grpo_cfg, train_dataset=grpo_ds, processing_class=tokenizer)
    gtr.train()
    grpo_adapter.mkdir(parents=True, exist_ok=True)
    gtr.model.save_pretrained(str(grpo_adapter))
    tokenizer.save_pretrained(str(grpo_adapter))

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = gtr.model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    stats = {
        "total_sec": round(time.time() - t0, 1),
        "sft_sec": round(t2 - t1, 1),
        "grpo_sec": round(time.time() - t2, 1),
        "reward_first_5": round(sum(reward_log[:5]) / max(1, len(reward_log[:5])), 4),
        "reward_last_5": round(sum(reward_log[-5:]) / max(1, len(reward_log[-5:])), 4),
        "merged_dir": str(merged_dir),
    }
    Path("/vol/checkpoints/train_v3_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAIN_V3_DONE:", stats, flush=True)
    return stats


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=5400)
def eval_v9_lme_l40s(
    writer_model: str = "/vol/checkpoints/dreamer1-7b-v3-merged",
    reader_model: str = "Qwen/Qwen3-32B-FP8",
    hop1_max_tokens: int = 1500,
    skip_ingest: bool = False,
) -> dict:
    """OpenDream v9 LME-S on L40S: Dreamer-1-7B v3 ingest -> 1,500-tok Hop-1 + bge-large dense_pool for Hop-2 -> Qwen3-32B-FP8 open-source 2-Hop eval."""
    import gc
    import hashlib
    import re
    import sys
    import time

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from opendream.dreamer import DOSSIER_SYSTEM_PROMPT, EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj, parse_delta_ops
    from opendream.gate import filter_turns
    from opendream.retriever import HybridRetriever, _build_bm25_index, _score_bm25, _tokenize
    from opendream.schema import DeltaOp, EntityDossier, SessionTurn
    from opendream.store import OpenDreamStore
    from opendream.temporal import anchor_relative_dates, format_relative_offset, parse_session_date
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, HOP1_LME_SYS

    t0 = time.time()
    lme_v9_dir = Path("/vol/stores_v9/lme")
    results_dir = Path("/vol/results")
    lme_v9_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    lme_data = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))
    subq_path = results_dir / "subqueries_v4.json"
    subqueries = json.loads(subq_path.read_text(encoding="utf-8")).get("lme", {}) if subq_path.exists() else {}
    ctx_out_path = results_dir / "contexts_v9_lme.json"
    write_stats = {"lme_in": 0, "lme_out": 0}

    def _split_overlap(text: str, chunk_size: int, stride: int) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        out, pos = [], 0
        while pos < len(text):
            out.append(text[pos : pos + chunk_size])
            if pos + chunk_size >= len(text):
                break
            pos += stride
        return out

    def _chunk_turns(turns: list[SessionTurn], iso_date: str | None, max_chars: int = 3600):
        lines = []
        for t in turns:
            text, _ = anchor_relative_dates(t.text, iso_date)
            for s in range(0, max(1, len(text)), max_chars):
                lines.append(f"{t.speaker}: {text[s:s+max_chars]}")
        chunks, cur, cur_len = [], [], 0
        for ln in lines:
            if cur and cur_len + len(ln) > max_chars:
                chunks.append("\n".join(cur))
                cur, cur_len = [ln], len(ln)
            else:
                cur.append(ln)
                cur_len += len(ln) + 1
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    # ---------- PHASE 1: Re-ingest LME-S with OUR OWN Dreamer-1-7B v3 ----------
    if not (skip_ingest and any(lme_v9_dir.glob("*.json"))):
        print(f"=== PHASE 1 (v9): Ingest LME-S + 500 user dossiers with {writer_model} ===", flush=True)
        w_llm = LLM(model=writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
        w_tok = w_llm.get_tokenizer()

        def _fmt(sp: str, up: str) -> str:
            return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        unique_jobs, seen_ck, entry_meta = [], set(), []
        for e in lme_data:
            sessions = e.get("haystack_sessions", [])
            dates = e.get("haystack_dates", [""] * len(sessions))
            ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
            per_e = []
            for s_turns, s_date, s_id in zip(sessions, dates, ids):
                iso_obj = parse_session_date(s_date)
                iso = iso_obj.isoformat() if iso_obj else (s_date or "")
                all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
                kept, _, _ = filter_turns(all_turns)
                if not kept:
                    continue
                new_turns = []
                for ti, t in enumerate(kept):
                    if t.speaker.lower() == "user":
                        anchored, _ = anchor_relative_dates(t.text, iso)
                        u_chunks = _split_overlap(anchored, 1200, 1000)
                        short_reply = ""
                        if ti + 1 < len(kept) and kept[ti + 1].speaker.lower() == "assistant" and 0 < len(kept[ti + 1].text) <= 450:
                            short_reply = f"\nassistant: {kept[ti+1].text}"
                        for ci, ch in enumerate(u_chunks):
                            txt = f"user: {ch}" + (short_reply if ci == len(u_chunks) - 1 else "")
                            new_turns.append({"session_id": s_id, "date": iso, "speaker": "user", "text": txt})
                    else:
                        a_chunks = _split_overlap(t.text, 900, 750) if len(t.text) > 1000 else [t.text]
                        for ch in a_chunks:
                            new_turns.append({"session_id": s_id, "date": iso, "speaker": "assistant", "text": f"assistant: {ch}"})
                ext_turns = [SessionTurn(speaker=t.speaker, text=t.text[:1200]) for t in kept if t.speaker.lower() == "user" or len(t.text) <= 500]
                chunks = _chunk_turns(ext_turns, iso, max_chars=3600)
                keys = []
                for ch in chunks:
                    ck = hashlib.sha256(f"{iso}||{ch}".encode()).hexdigest()[:16]
                    keys.append(ck)
                    if ck not in seen_ck:
                        seen_ck.add(ck)
                        unique_jobs.append((ck, iso or "unknown", ch))
                per_e.append((s_id, iso, new_turns, keys))
            entry_meta.append((e, per_e))

        print(f"[v9 ingest] {len(unique_jobs)} unique chunks -> {writer_model}", flush=True)
        lp = []
        for _, dt, ch in unique_jobs:
            p = _fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {dt}\nEXISTING_MEMORIES:\n(none)\n\nSESSION_TRANSCRIPT:\n{ch}")
            p_ids = w_tok.encode(p)
            if len(p_ids) > 7600:
                p = w_tok.decode(p_ids[:7600])
            lp.append(p)
        louts = w_llm.generate(lp, SamplingParams(temperature=0.0, max_tokens=360), use_tqdm=False)
        lme_cache = {}
        for (ck, _, _), o in zip(unique_jobs, louts):
            write_stats["lme_in"] += len(o.prompt_token_ids)
            write_stats["lme_out"] += len(o.outputs[0].token_ids)
            lme_cache[ck] = [op.model_dump() for op in parse_delta_ops(o.outputs[0].text)]

        pref_kw = ("prefer", "favorite", "like", "love", "allerg", "budget", "camera", "use ", "$")
        stores_mem = {}
        dp, dm = [], []
        for e, per_e in entry_meta:
            qid = e["question_id"]
            st = OpenDreamStore(namespace=qid)
            for s_id, iso, new_turns, keys in per_e:
                st.turns.extend(new_turns)
                for ci, ck in enumerate(keys):
                    ops = [DeltaOp(**d) for d in lme_cache.get(ck, [])]
                    if ops:
                        st.apply_ops(ops, source_id=f"{s_id}#c{ci}", session_date=iso, speakers=["user"])
                st.sessions_ingested += 1
            stores_mem[qid] = st

            all_facts = sorted(st.facts.values(), key=lambda f: (f.event_date or f.session_date or "", f.id))
            pref_facts = [
                f for f in all_facts
                if (getattr(f, "kind", None) and str(f.kind.value if hasattr(f.kind, "value") else f.kind).lower() in ("preference", "profile"))
                or any(kw in f.fact.lower() for kw in pref_kw)
            ]
            seen_ids = {f.id for f in pref_facts}
            recent = [f for f in reversed(all_facts) if f.id not in seen_ids][:45]
            picked = sorted(pref_facts[-35:] + recent, key=lambda f: (f.event_date or f.session_date or "", f.id))[:65]
            if picked:
                p = _fmt(DOSSIER_SYSTEM_PROMPT, "ENTITY: user\nSynthesize a concise user profile with preferences, gear, budgets, constraints, and key recent changes.\nATOMIC_FACTS:\n" + "\n".join(f"- {f.render_compact()}" for f in picked))
                p_ids = w_tok.encode(p)
                if len(p_ids) > 7400:
                    p = w_tok.decode(p_ids[:7400])
                dp.append(p)
                dm.append((qid, picked))

        if dp:
            douts = w_llm.generate(dp, SamplingParams(temperature=0.0, max_tokens=280), use_tqdm=False)
            for (qid, facts), o in zip(dm, douts):
                write_stats["lme_in"] += len(o.prompt_token_ids)
                write_stats["lme_out"] += len(o.outputs[0].token_ids)
                dj = _extract_json_obj(o.outputs[0].text)
                if dj.get("summary"):
                    stores_mem[qid].set_dossier(EntityDossier(
                        entity="user",
                        summary=str(dj.get("summary", "")).strip(),
                        timeline=[str(x) for x in (dj.get("timeline") or [])][:10],
                        preferences=[str(x) for x in (dj.get("preferences") or [])][:12],
                        relationships=[str(x) for x in (dj.get("relationships") or [])][:6],
                        updated_at=facts[-1].session_date if facts else None,
                        fact_count=len(facts),
                        dirty=False,
                    ))

        for qid, st in stores_mem.items():
            st.save(lme_v9_dir / f"{qid}.json")
        (results_dir / "write_stats_v9.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
        vol.commit()
        print(f"[v9 ingest] Saved 500 stores to /vol/stores_v9/lme ({time.time()-t0:.1f}s)", flush=True)
        del w_llm, stores_mem
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
    else:
        ws = results_dir / "write_stats_v9.json"
        if ws.exists():
            write_stats = json.loads(ws.read_text(encoding="utf-8"))

    # ---------- PHASE 2: FP16 Retrieval (1,500-tok Hop-1 + dense_pool for Hop-2!) ----------
    print(f"=== PHASE 2 (v9): FP16 bge-large + reranker (hop1={hop1_max_tokens} tok + dense_pool) ===", flush=True)
    t_ret = time.time()
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    embedder.half()
    reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=384)
    reranker.model.half()
    cache: dict[str, list[float]] = {}

    def embed_fn(texts: list[str]) -> list[list[float]]:
        miss, seen = [], set()
        for t in texts:
            if t not in cache and t not in seen:
                seen.add(t)
                miss.append(t)
        if miss:
            vecs = embedder.encode(miss, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(miss, vecs):
                cache[t] = v.tolist()
        return [cache[t] for t in texts]

    def rerank_fn(q: str, docs: list[str]) -> list[float]:
        return [float(s) for s in reranker.predict([(q, d) for d in docs], batch_size=256, show_progress_bar=False)]

    multi_pat = re.compile(r"\b(how many|total|count|all|every|list|which .* first|before|after|earlier|later|between|compare|most recent|how long|weeks? ago|months? ago|days? ago)\b", re.I)
    lme_items = []
    for ei, e in enumerate(lme_data):
        qid = e["question_id"]
        raw_qd = e.get("question_date", "")
        iso_qd_obj = parse_session_date(raw_qd)
        iso_qd = iso_qd_obj.isoformat() if iso_qd_obj else raw_qd
        st = OpenDreamStore.load(lme_v9_dir / f"{qid}.json")
        retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
        retr.rebuild_index()
        is_multi = bool(multi_pat.search(e["question"]))
        extra_q = subqueries.get(qid, [])
        mem = retr.retrieve(
            e["question"],
            top_k_facts=18 if is_multi else 14,
            top_k_dossiers=1,
            top_k_turns=16 if is_multi else 12,
            max_tokens=hop1_max_tokens,
            max_per_session=1 if is_multi else 2,
            extra_queries=extra_q,
            always_include_dossiers=True,
            reference_date=iso_qd,
        )
        # Build dense_pool (top-35 bge-large + reranker turns across distinct sessions for Hop 2!)
        pool_str = ""
        if retr._win_embeddings is not None and len(retr._windows) > 0:
            q_embs = retr._embed_matrix([e["question"]] + [x for x in extra_q if x])
            if q_embs is not None:
                wd = (retr._win_embeddings @ q_embs.T).max(axis=1)
                cand_idx = [int(i) for i in np.argsort(wd)[::-1][:60]]
                cand_docs = [f"[{retr._windows[i]['date']}] {retr._windows[i]['text']}" if retr._windows[i]["date"] else retr._windows[i]["text"] for i in cand_idx]
                rs = rerank_fn(e["question"], cand_docs)
                cand_idx = [i for i, _ in sorted(zip(cand_idx, rs), key=lambda x: x[1], reverse=True)]
                picked_w, sess_c, used_p = [], {}, 0
                for i in cand_idx:
                    w = retr._windows[i]
                    sid = w["session_id"]
                    if sess_c.get(sid, 0) >= (1 if is_multi else 2):
                        continue
                    t_est = estimate_tokens(w["text"]) + 16
                    if used_p + t_est > 3400:
                        continue
                    sess_c[sid] = sess_c.get(sid, 0) + 1
                    picked_w.append(w)
                    used_p += t_est
                    if len(picked_w) >= 35:
                        break
                picked_w.sort(key=lambda w: (w.get("date") or "9999", w.get("session_id") or ""))
                pool_blocks = []
                for w in picked_w:
                    dt = w.get("date") or ""
                    off = format_relative_offset(dt, iso_qd) if (iso_qd and dt) else ""
                    pool_blocks.append(f"[{dt}{off} | {w.get('session_id','')}]\n{w['text']}")
                pool_str = "\n---\n".join(pool_blocks)

        lme_items.append({
            "question_id": qid,
            "question_type": e["question_type"],
            "question_date": raw_qd,
            "question_date_iso": iso_qd,
            "question": e["question"],
            "gold": str(e["answer"]),
            "context": mem.context_text,
            "dense_pool": pool_str,
            "retrieved_tokens": mem.estimated_tokens,
        })
        if (ei + 1) % 100 == 0 or (ei + 1) == len(lme_data):
            print(f"  [v9 ret lme] {ei+1}/{len(lme_data)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    ctx_out_path.write_text(json.dumps({"lme": lme_items}), encoding="utf-8")
    vol.commit()
    print(f"[v9 ret] Committed contexts_v9_lme.json (avg_hop1={sum(x['retrieved_tokens'] for x in lme_items)/len(lme_items):.0f} tok)", flush=True)
    del embedder, reranker
    gc.collect()
    torch.cuda.empty_cache()

    # ---------- PHASE 3: 100% Open-Source Qwen3-32B-FP8 2-Hop Eval ----------
    print(f"=== PHASE 3 (v9): Open-Source 2-Hop Eval ({reader_model}) ===", flush=True)
    active_reader = reader_model
    try:
        r_llm = LLM(model=reader_model, gpu_memory_utilization=0.92, max_model_len=6144, trust_remote_code=True)
    except Exception as e:
        print(f"[v9] {reader_model} failed ({e}), falling back to Qwen/Qwen2.5-32B-Instruct-AWQ (awq_marlin)", flush=True)
        active_reader = "Qwen/Qwen2.5-32B-Instruct-AWQ"
        r_llm = LLM(model=active_reader, dtype="float16", quantization="awq_marlin", gpu_memory_utilization=0.90, max_model_len=6144, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        try:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _strip_think(txt: str) -> str:
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()

    lme_rules = "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value."
    hop1_sys = HOP1_LME_SYS + lme_rules + '\n- For ANY counting/total/order/preference/update question where another session might exist, output ONLY: `NEED_MORE: <keywords>`.'
    final_sys = FINAL_LME_SYS + lme_rules

    m_h1 = r_llm.generate([_rf(hop1_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_items, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = _strip_think(o.outputs[0].text)
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts (Dense Hop 2)\n{it['dense_pool']}" if it.get("dense_pool") else it["context"]
            it["context_used"] = merged_ctx
            mh2_jobs.append((i, _rf(final_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=380), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_items[i]["prediction"] = _strip_think(o.outputs[0].text)

    m_jdg = r_llm.generate([_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    for it, o in zip(lme_items, m_jdg):
        jt = _strip_think(o.outputs[0].text).lower()
        it["correct"] = 1 if "yes" in jt else 0
        it["judge_raw"] = jt
        it.pop("dense_pool", None)
        it.pop("context_used", None)

    n = len(lme_items)
    ok = sum(x["correct"] for x in lme_items)
    by_cat = {}
    for k in sorted(set(x["question_type"] for x in lme_items)):
        sub = [x for x in lme_items if x["question_type"] == k]
        by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
    w_cost = (write_stats["lme_in"] / 1e6) * 0.05 + (write_stats["lme_out"] / 1e6) * 0.10
    a_open = (m_in / 1e6) * 0.15 + (m_out / 1e6) * 0.40
    res = {
        "benchmark": f"LongMemEval-S (Dreamer-1-7B v3 + OpenDream v9, {active_reader})",
        "writer_model": writer_model,
        "reader_model": active_reader,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "hop2_rate": round(m_h2_cnt / max(1, n), 4),
        "by_category": by_cat,
        "cost_per_task_open_api_usd": round((w_cost + a_open) / max(1, n), 5),
        "cost_per_task_self_hosted_usd": 0.0,
        "write_input_tokens": write_stats["lme_in"],
        "write_output_tokens": write_stats["lme_out"],
        "answer_input_tokens": m_in,
        "answer_output_tokens": m_out,
        "records": lme_items,
    }
    (results_dir / "final_longmemeval_dreamer1_v3_qwen3_32b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== V9 OPEN-SOURCE LME-S ({active_reader}) ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*m_h2_cnt/max(1,n):.1f}% | $/q(open)=${res['cost_per_task_open_api_usd']:.5f} | $/q(self-hosted)=$0.00000", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
    return {k: v for k, v in res.items() if k != "records"}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=3600)
def eval_v9_lme_shard(
    shard_idx: int,
    n_shards: int = 4,
    writer_model: str = "/vol/checkpoints/dreamer1-7b-v3-merged",
    reader_model: str = "Qwen/Qwen3-32B-FP8",
    hop1_max_tokens: int = 1500,
) -> dict:
    """One L40S shard (125 Qs) of OpenDream v9 LME-S: Dreamer-1-7B v3 ingest -> 1,500-tok Hop-1 + dense_pool -> Qwen3-32B-FP8 2-Hop."""
    import gc
    import hashlib
    import re
    import sys
    import time

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from opendream.dreamer import DOSSIER_SYSTEM_PROMPT, EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj, parse_delta_ops
    from opendream.gate import filter_turns
    from opendream.retriever import HybridRetriever
    from opendream.schema import DeltaOp, EntityDossier, SessionTurn
    from opendream.store import OpenDreamStore
    from opendream.temporal import anchor_relative_dates, format_relative_offset, parse_session_date
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, HOP1_LME_SYS

    t0 = time.time()
    all_lme = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))
    per = (len(all_lme) + n_shards - 1) // n_shards
    start, end = shard_idx * per, min(len(all_lme), (shard_idx + 1) * per)
    lme_data = all_lme[start:end]
    results_dir = Path("/vol/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    subq_path = results_dir / "subqueries_v4.json"
    subqueries = json.loads(subq_path.read_text(encoding="utf-8")).get("lme", {}) if subq_path.exists() else {}
    print(f"[shard {shard_idx}/{n_shards}] Qs [{start}:{end}] (n={len(lme_data)})", flush=True)

    def _split_overlap(text: str, chunk_size: int, stride: int) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        out, pos = [], 0
        while pos < len(text):
            out.append(text[pos : pos + chunk_size])
            if pos + chunk_size >= len(text):
                break
            pos += stride
        return out

    def _chunk_turns(turns: list[SessionTurn], iso_date: str | None, max_chars: int = 3600):
        lines = []
        for t in turns:
            text, _ = anchor_relative_dates(t.text, iso_date)
            for s in range(0, max(1, len(text)), max_chars):
                lines.append(f"{t.speaker}: {text[s:s+max_chars]}")
        chunks, cur, cur_len = [], [], 0
        for ln in lines:
            if cur and cur_len + len(ln) > max_chars:
                chunks.append("\n".join(cur))
                cur, cur_len = [ln], len(ln)
            else:
                cur.append(ln)
                cur_len += len(ln) + 1
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    # Phase 1: Dreamer-1-7B v3 ingest + user dossiers (shard-local)
    w_llm = LLM(model=writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
    w_tok = w_llm.get_tokenizer()

    def _fmt(sp: str, up: str) -> str:
        return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

    unique_jobs, seen_ck, entry_meta = [], set(), []
    for e in lme_data:
        sessions = e.get("haystack_sessions", [])
        dates = e.get("haystack_dates", [""] * len(sessions))
        ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
        per_e = []
        for s_turns, s_date, s_id in zip(sessions, dates, ids):
            iso_obj = parse_session_date(s_date)
            iso = iso_obj.isoformat() if iso_obj else (s_date or "")
            all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
            kept, _, _ = filter_turns(all_turns)
            if not kept:
                continue
            new_turns = []
            for ti, t in enumerate(kept):
                if t.speaker.lower() == "user":
                    anchored, _ = anchor_relative_dates(t.text, iso)
                    u_chunks = _split_overlap(anchored, 1200, 1000)
                    short_reply = ""
                    if ti + 1 < len(kept) and kept[ti + 1].speaker.lower() == "assistant" and 0 < len(kept[ti + 1].text) <= 450:
                        short_reply = f"\nassistant: {kept[ti+1].text}"
                    for ci, ch in enumerate(u_chunks):
                        txt = f"user: {ch}" + (short_reply if ci == len(u_chunks) - 1 else "")
                        new_turns.append({"session_id": s_id, "date": iso, "speaker": "user", "text": txt})
                else:
                    a_chunks = _split_overlap(t.text, 900, 750) if len(t.text) > 1000 else [t.text]
                    for ch in a_chunks:
                        new_turns.append({"session_id": s_id, "date": iso, "speaker": "assistant", "text": f"assistant: {ch}"})
            ext_turns = [SessionTurn(speaker=t.speaker, text=t.text[:1200]) for t in kept if t.speaker.lower() == "user" or len(t.text) <= 500]
            chunks = _chunk_turns(ext_turns, iso, max_chars=3600)
            keys = []
            for ch in chunks:
                ck = hashlib.sha256(f"{iso}||{ch}".encode()).hexdigest()[:16]
                keys.append(ck)
                if ck not in seen_ck:
                    seen_ck.add(ck)
                    unique_jobs.append((ck, iso or "unknown", ch))
            per_e.append((s_id, iso, new_turns, keys))
        entry_meta.append((e, per_e))

    lp = []
    for _, dt, ch in unique_jobs:
        p = _fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {dt}\nEXISTING_MEMORIES:\n(none)\n\nSESSION_TRANSCRIPT:\n{ch}")
        p_ids = w_tok.encode(p)
        if len(p_ids) > 7600:
            p = w_tok.decode(p_ids[:7600])
        lp.append(p)
    louts = w_llm.generate(lp, SamplingParams(temperature=0.0, max_tokens=360), use_tqdm=False)
    win = wout = 0
    lme_cache = {}
    for (ck, _, _), o in zip(unique_jobs, louts):
        win += len(o.prompt_token_ids)
        wout += len(o.outputs[0].token_ids)
        lme_cache[ck] = [op.model_dump() for op in parse_delta_ops(o.outputs[0].text)]

    pref_kw = ("prefer", "favorite", "like", "love", "allerg", "budget", "camera", "use ", "$")
    stores_mem = {}
    dp, dm = [], []
    for e, per_e in entry_meta:
        qid = e["question_id"]
        st = OpenDreamStore(namespace=qid)
        for s_id, iso, new_turns, keys in per_e:
            st.turns.extend(new_turns)
            for ci, ck in enumerate(keys):
                ops = [DeltaOp(**d) for d in lme_cache.get(ck, [])]
                if ops:
                    st.apply_ops(ops, source_id=f"{s_id}#c{ci}", session_date=iso, speakers=["user"])
            st.sessions_ingested += 1
        stores_mem[qid] = st
        all_facts = sorted(st.facts.values(), key=lambda f: (f.event_date or f.session_date or "", f.id))
        pref_facts = [
            f for f in all_facts
            if (getattr(f, "kind", None) and str(f.kind.value if hasattr(f.kind, "value") else f.kind).lower() in ("preference", "profile"))
            or any(kw in f.fact.lower() for kw in pref_kw)
        ]
        seen_ids = {f.id for f in pref_facts}
        recent = [f for f in reversed(all_facts) if f.id not in seen_ids][:45]
        picked = sorted(pref_facts[-35:] + recent, key=lambda f: (f.event_date or f.session_date or "", f.id))[:65]
        if picked:
            p = _fmt(DOSSIER_SYSTEM_PROMPT, "ENTITY: user\nSynthesize a concise user profile with preferences, gear, budgets, constraints, and key recent changes.\nATOMIC_FACTS:\n" + "\n".join(f"- {f.render_compact()}" for f in picked))
            p_ids = w_tok.encode(p)
            if len(p_ids) > 7400:
                p = w_tok.decode(p_ids[:7400])
            dp.append(p)
            dm.append((qid, picked))

    if dp:
        douts = w_llm.generate(dp, SamplingParams(temperature=0.0, max_tokens=280), use_tqdm=False)
        for (qid, facts), o in zip(dm, douts):
            win += len(o.prompt_token_ids)
            wout += len(o.outputs[0].token_ids)
            dj = _extract_json_obj(o.outputs[0].text)
            if dj.get("summary"):
                stores_mem[qid].set_dossier(EntityDossier(
                    entity="user",
                    summary=str(dj.get("summary", "")).strip(),
                    timeline=[str(x) for x in (dj.get("timeline") or [])][:10],
                    preferences=[str(x) for x in (dj.get("preferences") or [])][:12],
                    relationships=[str(x) for x in (dj.get("relationships") or [])][:6],
                    updated_at=facts[-1].session_date if facts else None,
                    fact_count=len(facts),
                    dirty=False,
                ))

    del w_llm
    gc.collect()
    torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except Exception:
        pass
    print(f"[shard {shard_idx}] Phase 1 ingest done ({time.time()-t0:.1f}s)", flush=True)

    # Phase 2: FP16 bge-large + reranker (1,500-tok Hop-1 + dense_pool)
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    embedder.half()
    reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=384)
    reranker.model.half()
    cache: dict[str, list[float]] = {}

    def embed_fn(texts: list[str]) -> list[list[float]]:
        miss, seen = [], set()
        for t in texts:
            if t not in cache and t not in seen:
                seen.add(t)
                miss.append(t)
        if miss:
            vecs = embedder.encode(miss, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(miss, vecs):
                cache[t] = v.tolist()
        return [cache[t] for t in texts]

    def rerank_fn(q: str, docs: list[str]) -> list[float]:
        return [float(s) for s in reranker.predict([(q, d) for d in docs], batch_size=256, show_progress_bar=False)]

    multi_pat = re.compile(r"\b(how many|total|count|all|every|list|which .* first|before|after|earlier|later|between|compare|most recent|how long|weeks? ago|months? ago|days? ago)\b", re.I)
    lme_items = []
    for e in lme_data:
        qid = e["question_id"]
        raw_qd = e.get("question_date", "")
        iso_qd_obj = parse_session_date(raw_qd)
        iso_qd = iso_qd_obj.isoformat() if iso_qd_obj else raw_qd
        st = stores_mem[qid]
        retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
        retr.rebuild_index()
        is_multi = bool(multi_pat.search(e["question"]))
        extra_q = subqueries.get(qid, [])
        mem = retr.retrieve(
            e["question"],
            top_k_facts=18 if is_multi else 14,
            top_k_dossiers=1,
            top_k_turns=16 if is_multi else 12,
            max_tokens=hop1_max_tokens,
            max_per_session=1 if is_multi else 2,
            extra_queries=extra_q,
            always_include_dossiers=True,
            reference_date=iso_qd,
        )
        pool_str = ""
        if retr._win_embeddings is not None and len(retr._windows) > 0:
            q_embs = retr._embed_matrix([e["question"]] + [x for x in extra_q if x])
            if q_embs is not None:
                wd = (retr._win_embeddings @ q_embs.T).max(axis=1)
                cand_idx = [int(i) for i in np.argsort(wd)[::-1][:60]]
                cand_docs = [f"[{retr._windows[i]['date']}] {retr._windows[i]['text']}" if retr._windows[i]["date"] else retr._windows[i]["text"] for i in cand_idx]
                rs = rerank_fn(e["question"], cand_docs)
                cand_idx = [i for i, _ in sorted(zip(cand_idx, rs), key=lambda x: x[1], reverse=True)]
                picked_w, sess_c, used_p = [], {}, 0
                for i in cand_idx:
                    w = retr._windows[i]
                    sid = w["session_id"]
                    if sess_c.get(sid, 0) >= (1 if is_multi else 2):
                        continue
                    t_est = estimate_tokens(w["text"]) + 16
                    if used_p + t_est > 3400:
                        continue
                    sess_c[sid] = sess_c.get(sid, 0) + 1
                    picked_w.append(w)
                    used_p += t_est
                    if len(picked_w) >= 35:
                        break
                picked_w.sort(key=lambda w: (w.get("date") or "9999", w.get("session_id") or ""))
                pool_blocks = []
                for w in picked_w:
                    dt = w.get("date") or ""
                    off = format_relative_offset(dt, iso_qd) if (iso_qd and dt) else ""
                    pool_blocks.append(f"[{dt}{off} | {w.get('session_id','')}]\n{w['text']}")
                pool_str = "\n---\n".join(pool_blocks)
        lme_items.append({
            "question_id": qid,
            "question_type": e["question_type"],
            "question_date": raw_qd,
            "question_date_iso": iso_qd,
            "question": e["question"],
            "gold": str(e["answer"]),
            "context": mem.context_text,
            "dense_pool": pool_str,
            "retrieved_tokens": mem.estimated_tokens,
        })

    (results_dir / f"contexts_v9_lme_shard{shard_idx}.json").write_text(json.dumps({"lme": lme_items, "write_in": win, "write_out": wout}), encoding="utf-8")
    vol.commit()
    del embedder, reranker, stores_mem
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[shard {shard_idx}] Phase 2 retrieve done ({time.time()-t0:.1f}s)", flush=True)

    # Phase 3: Qwen3-32B-FP8 (fallback to Qwen2.5-32B-AWQ-marlin)
    active_reader = reader_model
    try:
        r_llm = LLM(model=reader_model, gpu_memory_utilization=0.92, max_model_len=6144, trust_remote_code=True)
    except Exception as e:
        print(f"[shard {shard_idx}] {reader_model} failed ({e}), falling back to Qwen2.5-32B-Instruct-AWQ (awq_marlin)", flush=True)
        active_reader = "Qwen/Qwen2.5-32B-Instruct-AWQ"
        r_llm = LLM(model=active_reader, dtype="float16", quantization="awq_marlin", gpu_memory_utilization=0.90, max_model_len=6144, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        try:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _strip_think(txt: str) -> str:
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()

    lme_rules = "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value."
    hop1_sys = HOP1_LME_SYS + lme_rules + '\n- For ANY counting/total/order/preference/update question where another session might exist, output ONLY: `NEED_MORE: <keywords>`.'
    final_sys = FINAL_LME_SYS + lme_rules

    m_h1 = r_llm.generate([_rf(hop1_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_items, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = _strip_think(o.outputs[0].text)
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts (Dense Hop 2)\n{it['dense_pool']}" if it.get("dense_pool") else it["context"]
            mh2_jobs.append((i, _rf(final_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=380), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_items[i]["prediction"] = _strip_think(o.outputs[0].text)

    m_jdg = r_llm.generate([_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    out_recs = []
    for it, o in zip(lme_items, m_jdg):
        jt = _strip_think(o.outputs[0].text).lower()
        r = dict(it)
        r.pop("dense_pool", None)
        r["correct"] = 1 if "yes" in jt else 0
        r["judge_raw"] = jt
        out_recs.append(r)

    shard_res = {
        "shard_idx": shard_idx,
        "reader_model": active_reader,
        "write_in": win,
        "write_out": wout,
        "answer_in": m_in,
        "answer_out": m_out,
        "hop2_count": m_h2_cnt,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    (results_dir / f"final_lme_v9_qwen3_shard{shard_idx}.json").write_text(json.dumps(shard_res, indent=2), encoding="utf-8")
    vol.commit()
    ok = sum(x["correct"] for x in out_recs)
    print(f"[shard {shard_idx}] DONE {ok}/{len(out_recs)} ({100*ok/max(1,len(out_recs)):.1f}%) in {time.time()-t0:.1f}s", flush=True)
    return {k: v for k, v in shard_res.items() if k != "records"}


@app.function(image=image, volumes={"/vol": vol}, timeout=3600)
def run_v9_lme_parallel(n_shards: int = 4, writer_model: str = "/vol/checkpoints/dreamer1-7b-v3-merged") -> dict:
    """Fan out OpenDream v9 LME-S across 4 parallel L40S GPUs (~11 min total!) and merge results."""
    import time

    t0 = time.time()
    print(f"=== Launching {n_shards} parallel L40S shards for OpenDream v9 LME-S (writer={writer_model}) ===", flush=True)
    shard_summaries = list(eval_v9_lme_shard.starmap([(i, n_shards, writer_model) for i in range(n_shards)]))
    vol.reload()

    results_dir = Path("/vol/results")
    merged_ctx, merged_recs = [], []
    win = wout = ain = aout = h2c = 0
    active_reader = shard_summaries[0]["reader_model"] if shard_summaries else "unknown"
    for si in range(n_shards):
        cp = results_dir / f"contexts_v9_lme_shard{si}.json"
        if cp.exists():
            cd = json.loads(cp.read_text(encoding="utf-8"))
            merged_ctx.extend(cd.get("lme", []))
            win += cd.get("write_in", 0)
            wout += cd.get("write_out", 0)
        rp = results_dir / f"final_lme_v9_qwen3_shard{si}.json"
        if rp.exists():
            rd = json.loads(rp.read_text(encoding="utf-8"))
            merged_recs.extend(rd.get("records", []))
            ain += rd.get("answer_in", 0)
            aout += rd.get("answer_out", 0)
            h2c += rd.get("hop2_count", 0)

    (results_dir / "contexts_v9_lme.json").write_text(json.dumps({"lme": merged_ctx}), encoding="utf-8")
    n = len(merged_recs)
    ok = sum(x["correct"] for x in merged_recs)
    by_cat = {}
    for k in sorted(set(x["question_type"] for x in merged_recs)):
        sub = [x for x in merged_recs if x["question_type"] == k]
        by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
    w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
    a_open = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
    res = {
        "benchmark": f"LongMemEval-S (Dreamer-1-7B v3 + OpenDream v9, {active_reader}, 4x L40S)",
        "reader_model": active_reader,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "hop2_rate": round(h2c / max(1, n), 4),
        "by_category": by_cat,
        "cost_per_task_open_api_usd": round((w_cost + a_open) / max(1, n), 5),
        "cost_per_task_self_hosted_usd": 0.0,
        "write_input_tokens": win,
        "write_output_tokens": wout,
        "answer_input_tokens": ain,
        "answer_output_tokens": aout,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": merged_recs,
    }
    (results_dir / "final_longmemeval_dreamer1_v3_qwen3_32b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== V9 PARALLEL OPEN-SOURCE LME-S ({active_reader}) ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2c/max(1,n):.1f}% | $/q(open)=${res['cost_per_task_open_api_usd']:.5f} | $/q(self-hosted)=$0.00000 | elapsed={time.time()-t0:.1f}s", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
    return {k: v for k, v in res.items() if k != "records"}


@app.function(image=image, gpu=GPU_TYPE, volumes={"/vol": vol}, timeout=1800)
def eval_v9_qwen3_from_shards(
    n_shards: int = 4,
    reader_model: str = "Qwen/Qwen3-32B-FP8",
) -> dict:
    """Fast (~4 min) Qwen3-32B-FP8 2-Hop open-source eval over already-committed contexts_v9_lme_shard*.json."""
    import re
    import sys
    import time
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from scripts.eval_longmemeval import get_anscheck_prompt
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, HOP1_LME_SYS

    t0 = time.time()
    results_dir = Path("/vol/results")
    lme_items = []
    win = wout = 0
    for si in range(n_shards):
        cd = json.loads((results_dir / f"contexts_v9_lme_shard{si}.json").read_text(encoding="utf-8"))
        lme_items.extend(cd.get("lme", []))
        win += cd.get("write_in", 0)
        wout += cd.get("write_out", 0)
    print(f"[qwen3 from shards] Loaded {len(lme_items)} items", flush=True)

    r_llm = LLM(model=reader_model, gpu_memory_utilization=0.92, max_model_len=8192, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up, max_in: int = 7600):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        try:
            txt = r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = r_tok.encode(txt)
        if len(ids) > max_in:
            txt = r_tok.decode(ids[:max_in])
        return txt

    def _strip_think(txt: str) -> str:
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()

    lme_rules = "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value."
    hop1_sys = HOP1_LME_SYS + lme_rules + '\n- For ANY counting/total/order/preference/update question where another session might exist, output ONLY: `NEED_MORE: <keywords>`.'
    final_sys = FINAL_LME_SYS + lme_rules

    m_h1 = r_llm.generate([_rf(hop1_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
    m_in = m_out = m_h2_cnt = 0
    mh2_jobs = []
    for i, (it, o) in enumerate(zip(lme_items, m_h1)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = _strip_think(o.outputs[0].text)
        if "NEED_MORE:" in txt.upper():
            m_h2_cnt += 1
            merged_ctx = f"{it['context']}\n\n## Additional Retrieved Excerpts (Dense Hop 2)\n{it.get('dense_pool', '')}" if it.get("dense_pool") else it["context"]
            mh2_jobs.append((i, _rf(final_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {it['question']}")))
        else:
            it["prediction"] = txt
    if mh2_jobs:
        mh2_outs = r_llm.generate([p for _, p in mh2_jobs], SamplingParams(temperature=0.0, max_tokens=380), use_tqdm=False)
        for (i, _), o in zip(mh2_jobs, mh2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            lme_items[i]["prediction"] = _strip_think(o.outputs[0].text)

    m_jdg = r_llm.generate([_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    out_recs = []
    for it, o in zip(lme_items, m_jdg):
        jt = _strip_think(o.outputs[0].text).lower()
        r = dict(it)
        r.pop("dense_pool", None)
        r["correct"] = 1 if "yes" in jt else 0
        r["judge_raw"] = jt
        out_recs.append(r)

    n = len(out_recs)
    ok = sum(x["correct"] for x in out_recs)
    by_cat = {}
    for k in sorted(set(x["question_type"] for x in out_recs)):
        sub = [x for x in out_recs if x["question_type"] == k]
        by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
    w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
    a_open = (m_in / 1e6) * 0.15 + (m_out / 1e6) * 0.40
    res = {
        "benchmark": f"LongMemEval-S (Dreamer-1-7B v2 + OpenDream v9, {reader_model})",
        "reader_model": reader_model,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "hop2_rate": round(m_h2_cnt / max(1, n), 4),
        "by_category": by_cat,
        "cost_per_task_open_api_usd": round((w_cost + a_open) / max(1, n), 5),
        "cost_per_task_self_hosted_usd": 0.0,
        "write_input_tokens": win,
        "write_output_tokens": wout,
        "answer_input_tokens": m_in,
        "answer_output_tokens": m_out,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    (results_dir / "final_longmemeval_dreamer1_v9_qwen3_32b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== V9 OPEN-SOURCE LME-S ({reader_model}) ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*m_h2_cnt/max(1,n):.1f}% | $/q(open)=${res['cost_per_task_open_api_usd']:.5f} | $/q(self-hosted)=$0.00000 | elapsed={time.time()-t0:.1f}s", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
    return {k: v for k, v in res.items() if k != "records"}


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=3600,
)
def eval_v10_local_lme_shard(
    shard_idx: int,
    n_shards: int = 4,
    reader_model: str = "Qwen/Qwen3-32B-FP8",
) -> dict:
    """100% Open-Source Tier 0 v10 shard: Qwen3-32B-FP8 over contexts_v4.json + self-scanning full user history."""
    import re
    import sys
    import time

    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.temporal import parse_session_date
    from scripts.eval_2hop_kiro import (
        COUNT_ORDER_RE,
        _build_user_history_text,
        _index_raw_turns_lme,
        _retrieve_hop2_extra,
    )
    from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, HOP1_LME_SYS

    t0 = time.time()
    results_dir = Path("/vol/results")
    ctx_data = json.loads((results_dir / "contexts_v4.json").read_text(encoding="utf-8"))
    all_items = ctx_data["lme"]
    per = (len(all_items) + n_shards - 1) // n_shards
    start, end = shard_idx * per, min(len(all_items), (shard_idx + 1) * per)
    items = all_items[start:end]
    raw_idx = _index_raw_turns_lme("/vol/data/longmemeval_s_cleaned.json")
    print(f"[v10 local shard {shard_idx}/{n_shards}] Qs [{start}:{end}] (n={len(items)})", flush=True)

    active_reader = reader_model
    try:
        r_llm = LLM(model=reader_model, gpu_memory_utilization=0.92, max_model_len=24576, trust_remote_code=True)
    except Exception as e:
        print(f"[v10 local shard {shard_idx}] {reader_model} failed ({e}), falling back to Qwen2.5-32B-Instruct-AWQ (awq_marlin)", flush=True)
        active_reader = "Qwen/Qwen2.5-32B-Instruct-AWQ"
        r_llm = LLM(model=active_reader, dtype="float16", quantization="awq_marlin", gpu_memory_utilization=0.90, max_model_len=24576, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _strip_think(txt: str) -> str:
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()

    def _cap_prompt(sp: str | None, up: str, max_tok: int = 22500) -> str:
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        try:
            p = r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = r_tok.encode(p, add_special_tokens=False)
        if len(ids) <= max_tok:
            return p
        keep_chars = int(len(up) * (max_tok / max(1, len(ids))) * 0.90)
        up_t = up[:keep_chars] + "\n...[truncated]"
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up_t}]
        try:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    lme_rules = (
        "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. "
        "If a fact, number, or location changed across dates, report ONLY the LATEST date's value."
    )
    hop1_sys = (
        HOP1_LME_SYS
        + lme_rules
        + '\n- CRITICAL: If ANY fact, session, item to count, preference detail, or continuation is missing, output ONLY: `NEED_MORE: <keywords>`.'
    )
    final_sys = FINAL_LME_SYS + lme_rules

    h1_prompts = [
        _cap_prompt(hop1_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{it.get('context') or '(none)'}\n\nQUESTION: {it['question']}", 10000)
        for it in items
    ]
    h1_outs = r_llm.generate(h1_prompts, SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
    m_in = m_out = 0
    hop2_indices: list[int] = []
    scan_prompts: list[str] = []
    h1_texts: list[str] = []
    for i, (it, o) in enumerate(zip(items, h1_outs)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = _strip_think(o.outputs[0].text)
        h1_texts.append(txt)
        q = it["question"]
        if ("NEED_MORE:" in txt.upper()) or bool(COUNT_ORDER_RE.search(q)):
            hop2_indices.append(i)
            q_iso = it.get("question_date_iso")
            if not q_iso and it.get("question_date"):
                d_obj = parse_session_date(it["question_date"])
                q_iso = d_obj.isoformat() if d_obj else None
            hist = _build_user_history_text(raw_idx.get(it["question_id"], []), q_iso, max_turn_chars=1000)
            sc_up = (
                "You are an exhaustive verbatim evidence extractor.\n"
                "Extract EVERY user message (copy its `[date | session_id]` header and exact key sentence/numbers verbatim) "
                "relevant to answering the QUESTION, including ALL concrete examples, hyponyms, and synonyms.\n"
                "Output ONLY the matching lines, or NONE.\n\n"
                f"CURRENT_DATE: {it['question_date']}\nQUESTION: {q}\n\nFULL_USER_HISTORY:\n{hist}"
            )
            scan_prompts.append(_cap_prompt(None, sc_up, 22500))

    print(f"[v10 local shard {shard_idx}] Pass 1 done ({time.time()-t0:.1f}s) -> scanning {len(hop2_indices)}/{len(items)} Qs", flush=True)
    scan_texts: dict[int, str] = {}
    if scan_prompts:
        sc_outs = r_llm.generate(scan_prompts, SamplingParams(temperature=0.0, max_tokens=700), use_tqdm=False)
        for i, o in zip(hop2_indices, sc_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            st = _strip_think(o.outputs[0].text).strip()
            scan_texts[i] = "" if st.upper() == "NONE" else st

    h2_prompts = []
    for i in hop2_indices:
        it = items[i]
        ctx1 = it.get("context") or ""
        q = it["question"]
        q_iso = it.get("question_date_iso")
        if not q_iso and it.get("question_date"):
            d_obj = parse_session_date(it["question_date"])
            q_iso = d_obj.isoformat() if d_obj else None
        bm25_extra = _retrieve_hop2_extra(raw_idx.get(it["question_id"], []), [q], ctx1, q_iso, 1000, exhaustive=True, question=q)
        secs = [ctx1]
        if scan_texts.get(i):
            secs.append(f"## Exhaustive Full-History User Matches (Self-Scan)\n{scan_texts[i]}")
        if bm25_extra:
            secs.append(f"## Additional Retrieved Excerpts (BM25)\n{bm25_extra}")
        merged = "\n\n".join(s for s in secs if s)
        h2_prompts.append(_cap_prompt(final_sys, f"CURRENT_DATE: {it['question_date']}\nEXCERPTS:\n{merged}\n\nQUESTION: {q}", 12000))

    h2_preds: dict[int, str] = {}
    if h2_prompts:
        h2_outs = r_llm.generate(h2_prompts, SamplingParams(temperature=0.0, max_tokens=380), use_tqdm=False)
        for i, o in zip(hop2_indices, h2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            h2_preds[i] = _strip_think(o.outputs[0].text).strip()

    out_recs = []
    hop2_set = set(hop2_indices)
    for i, it in enumerate(items):
        r = dict(it)
        r["prediction"] = h2_preds[i] if i in hop2_set else h1_texts[i]
        r["hop2_used"] = i in hop2_set
        r["correct"] = -1
        r["judge_raw"] = "SKIPPED"
        out_recs.append(r)

    shard_res = {
        "shard_idx": shard_idx,
        "reader_model": active_reader,
        "answer_input_tokens": m_in,
        "answer_output_tokens": m_out,
        "hop2_count": len(hop2_indices),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    (results_dir / f"final_lme_v10_tier0_shard{shard_idx}.json").write_text(json.dumps(shard_res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[v10 local shard {shard_idx}] DONE {len(out_recs)} Qs (hop2={len(hop2_indices)}) in {time.time()-t0:.1f}s", flush=True)
    return {k: v for k, v in shard_res.items() if k != "records"}


@app.function(image=image, volumes={"/vol": vol}, timeout=3600)
def run_v10_local_lme_parallel(n_shards: int = 4) -> dict:
    """Fan out 100% open-source Tier 0 v10 (Qwen3-32B-FP8 + self-scanner) across 4x L40S GPUs."""
    import time

    t0 = time.time()
    print(f"=== Launching {n_shards}x L40S shards for Tier 0 v10 (Qwen3-32B-FP8 + self-scanner) ===", flush=True)
    summaries = list(eval_v10_local_lme_shard.starmap([(i, n_shards) for i in range(n_shards)]))
    vol.reload()
    results_dir = Path("/vol/results")
    merged = []
    ain = aout = h2c = 0
    active_reader = summaries[0]["reader_model"] if summaries else "unknown"
    for si in range(n_shards):
        rp = results_dir / f"final_lme_v10_tier0_shard{si}.json"
        if rp.exists():
            rd = json.loads(rp.read_text(encoding="utf-8"))
            merged.extend(rd.get("records", []))
            ain += rd.get("answer_input_tokens", 0)
            aout += rd.get("answer_output_tokens", 0)
            h2c += rd.get("hop2_count", 0)
    n = len(merged)
    a_open = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
    res = {
        "benchmark": f"LongMemEval-S (Tier 0 v10 100% Open-Source: {active_reader} + Self-Scanner)",
        "reader_model": active_reader,
        "total_questions": n,
        "total_correct": -n,
        "overall_accuracy": -1.0,
        "hop2_rate": round(h2c / max(1, n), 4),
        "answer_input_tokens": ain,
        "answer_output_tokens": aout,
        "cost_per_task_open_api_usd": round((a_open / max(1, n)) + 0.0029, 5),
        "cost_per_task_reader_open_api_usd": round(a_open / max(1, n), 5),
        "cost_per_task_self_hosted_usd": 0.0,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": merged,
    }
    (results_dir / "final_lme_v10_tier0_local.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== TIER 0 v10 READY (n={n}, hop2={100*h2c/max(1,n):.1f}%, reader_open=${res['cost_per_task_reader_open_api_usd']:.5f}, self_hosted=$0.00, elapsed={time.time()-t0:.1f}s) ===", flush=True)
    return {k: v for k, v in res.items() if k != "records"}


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def upload_to_hf(
    checkpoint_name: str = "dreamer1-7b-v2-merged",
    repo_id: str = "atharvmantri/dreamer-1-7b",
    private: bool = True,
) -> dict:
    """CPU-only fast datacenter upload of a merged Dreamer-1-7B checkpoint to Hugging Face Hub."""
    import os
    from huggingface_hub import HfApi

    ckpt_dir = Path("/vol/checkpoints") / checkpoint_name
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_dir}")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_TOKEN in Modal secret 'huggingface-secret'")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {checkpoint_name}",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Uploaded {ckpt_dir} -> {url} (private={private})", flush=True)
    return {"repo_id": repo_id, "url": url, "private": private, "checkpoint": checkpoint_name}


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/vol": vol},
    timeout=3600,
)
def eval_v10_local_locomo_shard(
    shard_idx: int,
    n_shards: int = 4,
    reader_model: str = "Qwen/Qwen3-32B-FP8",
) -> dict:
    """100% Open-Source Tier 0 v10 LoCoMo shard: Qwen3-32B-FP8 over contexts_v4.json + self-scanning full conversation."""
    import re
    import sys
    import time

    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/app")
    from opendream.cost import estimate_tokens
    from scripts.eval_2hop_kiro import (
        COUNT_ORDER_RE,
        _build_user_history_text,
        _index_raw_turns_locomo,
        _retrieve_hop2_extra,
    )
    from scripts.eval_locomo import extract_final_answer
    from scripts.eval_opendream_v4_2hop import FINAL_LOCOMO_SYS, HOP1_LOCOMO_SYS

    t0 = time.time()
    results_dir = Path("/vol/results")
    ctx_data = json.loads((results_dir / "contexts_v4.json").read_text(encoding="utf-8"))
    all_items = ctx_data["locomo"]
    per = (len(all_items) + n_shards - 1) // n_shards
    start, end = shard_idx * per, min(len(all_items), (shard_idx + 1) * per)
    items = all_items[start:end]
    raw_idx = _index_raw_turns_locomo("/vol/data/locomo10.json")
    print(f"[v10 local locomo shard {shard_idx}/{n_shards}] Qs [{start}:{end}] (n={len(items)})", flush=True)

    active_reader = reader_model
    try:
        r_llm = LLM(model=reader_model, gpu_memory_utilization=0.92, max_model_len=28672, trust_remote_code=True)
    except Exception as e:
        print(f"[v10 local locomo shard {shard_idx}] {reader_model} failed ({e}), falling back to Qwen2.5-32B-Instruct-AWQ (awq_marlin)", flush=True)
        active_reader = "Qwen/Qwen2.5-32B-Instruct-AWQ"
        r_llm = LLM(model=active_reader, dtype="float16", quantization="awq_marlin", gpu_memory_utilization=0.90, max_model_len=28672, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _strip_think(txt: str) -> str:
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()

    def _cap_prompt(sp: str | None, up: str, max_tok: int = 26500) -> str:
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        try:
            p = r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = r_tok.encode(p, add_special_tokens=False)
        if len(ids) <= max_tok:
            return p
        keep_chars = int(len(up) * (max_tok / max(1, len(ids))) * 0.90)
        up_t = up[:keep_chars] + "\n...[truncated]"
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up_t}]
        try:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    open_rule = '\n- For "Would X ...?" or open-domain inference questions, include stance + 1-sentence reason: `Answer: <Likely yes/Likely no/answer>; <brief reason>`.'
    hop1_sys = (
        HOP1_LOCOMO_SYS
        + open_rule
        + '\n- CRITICAL: If ANY fact, session, item to count, preference detail, or continuation is missing, output ONLY: `NEED_MORE: <keywords>`.'
    )
    final_sys = FINAL_LOCOMO_SYS + open_rule

    h1_prompts = [
        _cap_prompt(hop1_sys, f"EXCERPTS:\n{it.get('context') or '(none)'}\n\nQUESTION: {it['question']}", 10000)
        for it in items
    ]
    h1_outs = r_llm.generate(h1_prompts, SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False)
    m_in = m_out = 0
    hop2_indices: list[int] = []
    scan_prompts: list[str] = []
    h1_texts: list[str] = []
    for i, (it, o) in enumerate(zip(items, h1_outs)):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        txt = _strip_think(o.outputs[0].text)
        h1_texts.append(txt)
        q = it["question"]
        if ("NEED_MORE:" in txt.upper()) or bool(COUNT_ORDER_RE.search(q)):
            hop2_indices.append(i)
            hist = _build_user_history_text(raw_idx.get(it["sample_id"], []), None, max_turn_chars=1000)
            sc_up = (
                "You are an exhaustive verbatim evidence extractor.\n"
                "Extract EVERY message/turn (copy its `[date | session_id]` header and exact key sentence/numbers verbatim) "
                "relevant to answering the QUESTION, including ALL concrete examples, hyponyms, and synonyms.\n"
                "Output ONLY the matching lines, or NONE.\n\n"
                f"QUESTION: {q}\n\nFULL_CONVERSATION_HISTORY:\n{hist}"
            )
            scan_prompts.append(_cap_prompt(None, sc_up, 26500))

    print(f"[v10 local locomo shard {shard_idx}] Pass 1 done ({time.time()-t0:.1f}s) -> scanning {len(hop2_indices)}/{len(items)} Qs", flush=True)
    scan_texts: dict[int, str] = {}
    if scan_prompts:
        sc_outs = r_llm.generate(scan_prompts, SamplingParams(temperature=0.0, max_tokens=600), use_tqdm=False)
        for i, o in zip(hop2_indices, sc_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            st = _strip_think(o.outputs[0].text).strip()
            scan_texts[i] = "" if st.upper() == "NONE" else st

    h2_prompts = []
    merged_toks: dict[int, int] = {}
    for i in hop2_indices:
        it = items[i]
        ctx1 = it.get("context") or ""
        q = it["question"]
        bm25_extra = _retrieve_hop2_extra(raw_idx.get(it["sample_id"], []), [q], ctx1, None, 1000, exhaustive=True, question=q)
        secs = [ctx1]
        if scan_texts.get(i):
            secs.append(f"## Exhaustive Full-History Matches (Self-Scan)\n{scan_texts[i]}")
        if bm25_extra:
            secs.append(f"## Additional Retrieved Excerpts (BM25)\n{bm25_extra}")
        merged = "\n\n".join(s for s in secs if s)
        merged_toks[i] = estimate_tokens(merged)
        h2_prompts.append(_cap_prompt(final_sys, f"EXCERPTS:\n{merged}\n\nQUESTION: {q}", 12000))

    h2_preds: dict[int, str] = {}
    if h2_prompts:
        h2_outs = r_llm.generate(h2_prompts, SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False)
        for i, o in zip(hop2_indices, h2_outs):
            m_in += len(o.prompt_token_ids)
            m_out += len(o.outputs[0].token_ids)
            h2_preds[i] = extract_final_answer(_strip_think(o.outputs[0].text))

    out_recs = []
    hop2_set = set(hop2_indices)
    for i, it in enumerate(items):
        r = dict(it)
        r["prediction"] = h2_preds[i] if i in hop2_set else extract_final_answer(h1_texts[i])
        r["hop2_used"] = i in hop2_set
        r["retrieved_tokens"] = merged_toks[i] if i in hop2_set else estimate_tokens(it.get("context") or "")
        r["correct"] = -1
        r["judge_raw"] = "SKIPPED"
        out_recs.append(r)

    shard_res = {
        "shard_idx": shard_idx,
        "reader_model": active_reader,
        "answer_input_tokens": m_in,
        "answer_output_tokens": m_out,
        "hop2_count": len(hop2_indices),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    (results_dir / f"final_locomo_v10_tier0_shard{shard_idx}.json").write_text(json.dumps(shard_res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[v10 local locomo shard {shard_idx}] DONE {len(out_recs)} Qs (hop2={len(hop2_indices)}) in {time.time()-t0:.1f}s", flush=True)
    return {k: v for k, v in shard_res.items() if k != "records"}


@app.function(image=image, volumes={"/vol": vol}, timeout=3600)
def run_v10_local_locomo_parallel(n_shards: int = 4) -> dict:
    """Fan out 100% open-source Tier 0 v10 LoCoMo (Qwen3-32B-FP8 + self-scanner) across 4x L40S GPUs."""
    import time

    t0 = time.time()
    print(f"=== Launching {n_shards}x L40S shards for Tier 0 v10 LoCoMo (Qwen3-32B-FP8 + self-scanner) ===", flush=True)
    summaries = list(eval_v10_local_locomo_shard.starmap([(i, n_shards) for i in range(n_shards)]))
    vol.reload()
    results_dir = Path("/vol/results")
    merged = []
    ain = aout = h2c = 0
    active_reader = summaries[0]["reader_model"] if summaries else "unknown"
    for si in range(n_shards):
        rp = results_dir / f"final_locomo_v10_tier0_shard{si}.json"
        if rp.exists():
            rd = json.loads(rp.read_text(encoding="utf-8"))
            merged.extend(rd.get("records", []))
            ain += rd.get("answer_input_tokens", 0)
            aout += rd.get("answer_output_tokens", 0)
            h2c += rd.get("hop2_count", 0)
    n = len(merged)
    avg_ret = sum(r.get("retrieved_tokens", 0) for r in merged) / max(1, n)
    a_open = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
    res = {
        "benchmark": f"LoCoMo (Tier 0 v10 100% Open-Source: {active_reader} + Self-Scanner)",
        "reader_model": active_reader,
        "total_questions": n,
        "total_correct": -n,
        "overall_accuracy": -1.0,
        "hop2_rate": round(h2c / max(1, n), 4),
        "avg_retrieved_tokens_per_q": round(avg_ret, 1),
        "answer_input_tokens": ain,
        "answer_output_tokens": aout,
        "cost_per_task_open_api_usd": round((a_open / max(1, n)) + 0.0002, 5),
        "cost_per_task_reader_open_api_usd": round(a_open / max(1, n), 5),
        "cost_per_task_self_hosted_usd": 0.0,
        "elapsed_sec": round(time.time() - t0, 1),
        "records": merged,
    }
    (results_dir / "final_locomo_v10_tier0_local.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n=== TIER 0 v10 LoCoMo READY (n={n}, hop2={100*h2c/max(1,n):.1f}%, avg_ret={avg_ret:.0f}, reader_open=${res['cost_per_task_reader_open_api_usd']:.5f}, self_hosted=$0.00, elapsed={time.time()-t0:.1f}s) ===", flush=True)
    return {k: v for k, v in res.items() if k != "records"}
