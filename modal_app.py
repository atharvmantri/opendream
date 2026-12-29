"""Modal H100 (80GB) + vLLM cloud pipeline for OpenDream + Dreamer-1-7B.

Commands:
  modal run modal_app.py::stage_data
  modal run modal_app.py::train_dreamer1
  modal run modal_app.py::eval_cloud
  modal run modal_app.py::eval_cloud --skip-ingest   # fast ~2 min retrieval/prompt iteration!
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "opendream-h100"
VOL_NAME = "opendream-vol"
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
READER_MODEL = "Qwen/Qwen2.5-72B-Instruct-AWQ"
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
    assert locomo_sha == "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4", f"Bad LoCoMo SHA: {locomo_sha}"
    assert lme_sha == "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442", f"Bad LME SHA: {lme_sha}"

    synth_dst = Path("/vol/synth_data")
    if synth_dst.exists():
        shutil.rmtree(synth_dst)
    shutil.copytree("/app/synth_data", synth_dst)
    vol.commit()
    info = {
        "locomo_sha": locomo_sha[:16],
        "lme_sha": lme_sha[:16],
        "synth_files": sorted(os.listdir(synth_dst)),
    }
    print("STAGE_DATA_OK:", info, flush=True)
    return info


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3600)
def train_dreamer1(
    base_model: str = BASE_MODEL,
    sft_epochs: float = 2.0,
    grpo_steps: int = 120,
    num_generations: int = 4,
    skip_sft: bool = False,
) -> dict:
    """Train Dreamer-1-7B on H100 (BF16 LoRA SFT -> Closed-Loop GRPO -> Merged safetensors)."""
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
    sft_dir = Path("/vol/checkpoints/dreamer1-sft")
    sft_adapter = sft_dir / "adapter"
    grpo_dir = Path("/vol/checkpoints/dreamer1-grpo")
    grpo_adapter = grpo_dir / "adapter"
    merged_dir = Path("/vol/checkpoints/dreamer1-7b-merged")

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -------- Stage 1: BF16 LoRA SFT --------
    if not (skip_sft and sft_adapter.exists()):
        print(f"=== STAGE 1: SFT LoRA on {base_model} (H100 BF16) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        def _load_ds(path: str) -> Dataset:
            texts = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    texts.append(tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False))
            return Dataset.from_dict({"text": texts})

        train_ds = _load_ds("/vol/synth_data/train_sft.jsonl")
        val_ds = _load_ds("/vol/synth_data/val_sft.jsonl")
        print(f"SFT train={len(train_ds)} val={len(val_ds)}", flush=True)

        sft_cfg = SFTConfig(
            output_dir=str(sft_dir),
            num_train_epochs=sft_epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=15,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=1,
            bf16=True,
            max_length=1536,
            dataset_text_field="text",
            report_to="none",
        )
        sft_trainer = SFTTrainer(
            model=model,
            args=sft_cfg,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
        )
        sft_trainer.train()
        sft_adapter.mkdir(parents=True, exist_ok=True)
        sft_trainer.model.save_pretrained(str(sft_adapter))
        tokenizer.save_pretrained(str(sft_adapter))
        vol.commit()
        del sft_trainer, model
        torch.cuda.empty_cache()
        print(f"SFT DONE in {time.time()-t0:.0f}s", flush=True)

    # -------- Stage 2: Closed-Loop GRPO on H100 BF16 --------
    t1 = time.time()
    print(f"=== STAGE 2: Closed-Loop GRPO (steps={grpo_steps}, G={num_generations}) ===", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(sft_adapter), is_trainable=True)
    model.print_trainable_parameters()

    grpo_ds = build_grpo_dataset("/vol/synth_data/train_sft.jsonl", tokenizer)
    print(f"GRPO prioritized prompts={len(grpo_ds)}", flush=True)

    reward_log: list[float] = []

    def reward_func(completions, gold_ops_json, source_text, **kwargs):
        rs = []
        for comp, g_json, src in zip(completions, gold_ops_json, source_text):
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            r = score_rollout(text, json.loads(g_json), src)
            rs.append(r)
        reward_log.append(sum(rs) / max(1, len(rs)))
        return rs

    grpo_cfg = GRPOConfig(
        output_dir=str(grpo_dir),
        max_steps=grpo_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=num_generations,
        learning_rate=5e-6,
        beta=0.04,
        max_completion_length=384,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=40,
        save_total_limit=1,
        bf16=True,
        report_to="none",
        scale_rewards=False,
    )
    grpo_trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=grpo_cfg,
        train_dataset=grpo_ds,
        processing_class=tokenizer,
    )
    grpo_trainer.train()

    grpo_adapter.mkdir(parents=True, exist_ok=True)
    grpo_trainer.model.save_pretrained(str(grpo_adapter))
    tokenizer.save_pretrained(str(grpo_adapter))

    # Merge into standalone HF checkpoint for fast vLLM serving & GGUF export
    print(f"Merging GRPO LoRA into {merged_dir} ...", flush=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = grpo_trainer.model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    vol.commit()

    stats = {
        "total_sec": round(time.time() - t0, 1),
        "grpo_sec": round(time.time() - t1, 1),
        "merged_dir": str(merged_dir),
        "reward_first_10_mean": round(sum(reward_log[:10]) / max(1, len(reward_log[:10])), 4),
        "reward_last_10_mean": round(sum(reward_log[-10:]) / max(1, len(reward_log[-10:])), 4),
    }
    Path("/vol/checkpoints/train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAIN_DONE:", stats, flush=True)
    return stats


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=900)
def merge_sft_adapter(base_model: str = BASE_MODEL) -> dict:
    """Fast ~25s merge of trained SFT LoRA adapter into /vol/checkpoints/dreamer1-7b-merged."""
    import time
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    sft_adapter = Path("/vol/checkpoints/dreamer1-sft/adapter")
    merged_dir = Path("/vol/checkpoints/dreamer1-7b-merged")
    merged_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, str(sft_adapter)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    vol.commit()
    info = {"merged_dir": str(merged_dir), "elapsed_sec": round(time.time() - t0, 1)}
    print("MERGE_DONE:", info, flush=True)
    return info


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3600)
def eval_cloud(
    skip_ingest: bool = False,
    use_base_writer: bool = False,
    bench: str = "both",
    reader_model: str = READER_MODEL,
    top_k_facts: int = 15,
    top_k_dossiers: int = 2,
    top_k_turns: int = 15,
    max_tokens: int = 2600,
    lme_limit: int = 500,
) -> dict:
    """Full cloud H100 evaluation: vLLM ingest -> BGE-large + BGE-reranker -> vLLM 32B answer & exact judge."""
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
    from opendream.dreamer import (
        DOSSIER_SYSTEM_PROMPT,
        EXTRACTOR_SYSTEM_PROMPT,
        _extract_json_obj,
        parse_delta_ops,
    )
    from opendream.gate import filter_turns
    from opendream.retriever import HybridRetriever
    from opendream.schema import DeltaOp, EntityDossier, SessionTurn
    from opendream.store import OpenDreamStore
    from opendream.temporal import anchor_relative_dates, parse_session_date
    from scripts.eval_locomo import (
        CAT_NAMES,
        MEM0_ACCURACY_PROMPT,
        READER_SYSTEM_PROMPT as LOCOMO_READER_PROMPT,
        extract_final_answer,
        load_sessions,
        parse_judge_label,
    )
    from scripts.eval_longmemeval import (
        READER_SYSTEM_PROMPT as LME_READER_PROMPT,
        get_anscheck_prompt,
    )

    t0 = time.time()
    writer_path = BASE_MODEL if use_base_writer else "/vol/checkpoints/dreamer1-7b-merged"
    store_tag = "base" if use_base_writer else "dreamer1"
    locomo_store_dir = Path(f"/vol/stores/locomo_{store_tag}")
    lme_store_dir = Path(f"/vol/stores/lme_{store_tag}")
    results_dir = Path("/vol/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    locomo_data = json.load(open("/vol/data/locomo10.json", encoding="utf-8"))
    lme_data = json.load(open("/vol/data/longmemeval_s_cleaned.json", encoding="utf-8"))[:lme_limit]

    write_stats = {"locomo_in": 0, "locomo_out": 0, "lme_in": 0, "lme_out": 0}

    def _chunk_turns(turns: list[SessionTurn], iso_date: str | None, max_chars: int = 3400):
        lines = []
        for t in turns:
            text, _ = anchor_relative_dates(t.text, iso_date)
            # Split ultra-long single turns (e.g. LongMemEval code/essay pastes) so chunks stay well within max_model_len
            if len(text) > max_chars:
                for start in range(0, len(text), max_chars):
                    lines.append(f"{t.speaker}: {text[start:start+max_chars]}")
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

    # ================= PHASE 1: vLLM BATCHED INGESTION =================
    if not skip_ingest:
        print(f"=== PHASE 1: vLLM Ingestion with {writer_path} ===", flush=True)
        locomo_store_dir.mkdir(parents=True, exist_ok=True)
        lme_store_dir.mkdir(parents=True, exist_ok=True)

        w_llm = LLM(
            model=writer_path,
            dtype="bfloat16",
            gpu_memory_utilization=0.88,
            max_model_len=8192,
            trust_remote_code=True,
        )
        w_tok = w_llm.get_tokenizer()
        w_sp = SamplingParams(temperature=0.0, max_tokens=512)
        d_sp = SamplingParams(temperature=0.0, max_tokens=400)

        def _fmt(sys_p: str, usr_p: str) -> str:
            return w_tok.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tokenize=False,
                add_generation_prompt=True,
            )

        # 1A. LoCoMo: step session-by-session across ALL 10 convs in parallel batches!
        locomo_stores = [OpenDreamStore(namespace=c.get("sample_id", f"conv-{i}")) for i, c in enumerate(locomo_data)]
        locomo_sessions = [load_sessions(c) for c in locomo_data]
        max_sess = max(len(s) for s in locomo_sessions)

        for s_idx in range(max_sess):
            batch_prompts = []
            batch_meta = []
            for ci, s_list in enumerate(locomo_sessions):
                if s_idx >= len(s_list):
                    continue
                sess_id, dt, turns, speakers = s_list[s_idx]
                iso_obj = parse_session_date(dt)
                iso_date = iso_obj.isoformat() if iso_obj else dt
                kept, _, _ = filter_turns(turns)
                if not kept:
                    locomo_stores[ci].sessions_ingested += 1
                    continue
                lines, chunks = _chunk_turns(kept, iso_date)
                for line in lines:
                    locomo_stores[ci].turns.append({
                        "session_id": sess_id,
                        "date": iso_date or "",
                        "speaker": line.split(":", 1)[0],
                        "text": line,
                    })
                for ch_idx, ch in enumerate(chunks):
                    existing = locomo_stores[ci].find_related_existing(ch, entities=speakers, limit=10)
                    ex_str = "\n".join(f"{f.id} | {f.render_compact()}" for f in existing) if existing else "(none)"
                    batch_prompts.append(_fmt(
                        EXTRACTOR_SYSTEM_PROMPT,
                        f"SESSION_DATE: {iso_date or 'unknown'}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n{ch}",
                    ))
                    batch_meta.append((ci, sess_id, ch_idx, iso_date, speakers))
                locomo_stores[ci].sessions_ingested += 1

            if batch_prompts:
                outs = w_llm.generate(batch_prompts, w_sp, use_tqdm=False)
                for (ci, sess_id, ch_idx, iso_date, speakers), o in zip(batch_meta, outs):
                    txt = o.outputs[0].text
                    write_stats["locomo_in"] += len(o.prompt_token_ids)
                    write_stats["locomo_out"] += len(o.outputs[0].token_ids)
                    ops = parse_delta_ops(txt)
                    locomo_stores[ci].apply_ops(ops, source_id=f"{sess_id}#c{ch_idx}", session_date=iso_date, speakers=speakers)

        # Tier-2 offline batch dreamer: compile EntityDossiers across all 10 convs in ONE vLLM batch
        d_prompts, d_meta = [], []
        for ci, st in enumerate(locomo_stores):
            for ent in st.dirty_entities(min_facts=3)[:12]:
                facts = st.get_entity_facts(ent, include_inactive=True, limit=60)
                if len(facts) < 3:
                    continue
                facts_str = "\n".join(f"- {f.render_compact()}" for f in facts)
                d_prompts.append(_fmt(DOSSIER_SYSTEM_PROMPT, f"ENTITY: {ent}\nATOMIC_FACTS (chronological):\n{facts_str}"))
                d_meta.append((ci, ent, facts))
        if d_prompts:
            d_outs = w_llm.generate(d_prompts, d_sp, use_tqdm=False)
            for (ci, ent, facts), o in zip(d_meta, d_outs):
                write_stats["locomo_in"] += len(o.prompt_token_ids)
                write_stats["locomo_out"] += len(o.outputs[0].token_ids)
                dj = _extract_json_obj(o.outputs[0].text)
                if dj.get("summary"):
                    locomo_stores[ci].set_dossier(EntityDossier(
                        entity=ent,
                        summary=str(dj.get("summary", "")).strip(),
                        timeline=[str(x) for x in (dj.get("timeline") or [])][:12],
                        preferences=[str(x) for x in (dj.get("preferences") or [])][:10],
                        relationships=[str(x) for x in (dj.get("relationships") or [])][:8],
                        updated_at=facts[-1].session_date,
                        fact_count=len(facts),
                        dirty=False,
                    ))

        for ci, st in enumerate(locomo_stores):
            st.save(locomo_store_dir / f"{st.namespace}.json")
        vol.commit()
        print(f"LoCoMo ingest done in {time.time()-t0:.1f}s | total_facts={sum(len(s.facts) for s in locomo_stores)}", flush=True)

        # 1B. LongMemEval-S: deduplicate unique USER-centric session chunks (assistant walls stay in store.turns!)
        # Cuts ~92K chunks -> ~8-12K chunks (~10x faster + less noise in atomic facts!)
        t_lme = time.time()
        unique_jobs: list[tuple[str, str, str]] = []
        seen_ck: set[str] = set()
        entry_meta = []
        for e in lme_data:
            sessions = e.get("haystack_sessions", [])
            dates = e.get("haystack_dates", [""] * len(sessions))
            ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
            per_e = []
            for s_turns, s_date, s_id in zip(sessions, dates, ids):
                iso_obj = parse_session_date(s_date)
                iso_date = iso_obj.isoformat() if iso_obj else s_date
                all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
                kept, _, _ = filter_turns(all_turns)
                if not kept:
                    continue
                # Full anchored lines go into verbatim turn index (capped per turn for fast BM25)
                lines = []
                for t in kept:
                    txt, _ = anchor_relative_dates(t.text[:1000], iso_date)
                    lines.append(f"{t.speaker}: {txt}")
                # Extraction focuses on user turns + concise assistant replies (<500 chars)
                ext_turns = [
                    SessionTurn(speaker=t.speaker, text=t.text[:1200])
                    for t in kept
                    if t.speaker.lower() == "user" or len(t.text) <= 500
                ]
                _, chunks = _chunk_turns(ext_turns, iso_date, max_chars=3600)
                keys = []
                for ch in chunks:
                    ck = hashlib.sha256(f"{iso_date}||{ch}".encode("utf-8")).hexdigest()[:16]
                    keys.append(ck)
                    if ck not in seen_ck:
                        seen_ck.add(ck)
                        unique_jobs.append((ck, iso_date or "unknown", ch))
                per_e.append((s_id, iso_date or "", lines, keys))
            entry_meta.append((e, per_e))

        print(f"LongMemEval-S: {len(lme_data)} Qs -> {len(unique_jobs)} unique chunks", flush=True)
        lme_prompts = []
        for _, dt, ch in unique_jobs:
            p = _fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {dt}\nEXISTING_MEMORIES:\n(none)\n\nSESSION_TRANSCRIPT:\n{ch}")
            ids = w_tok.encode(p)
            if len(ids) > 7600:
                p = w_tok.decode(ids[:7600])
            lme_prompts.append(p)
        lme_cache: dict[str, list[dict]] = {}
        outs = w_llm.generate(lme_prompts, SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
        for (ck, _, _), o in zip(unique_jobs, outs):
            write_stats["lme_in"] += len(o.prompt_token_ids)
            write_stats["lme_out"] += len(o.outputs[0].token_ids)
            lme_cache[ck] = [op.model_dump() for op in parse_delta_ops(o.outputs[0].text)]

        for e, per_e in entry_meta:
            qid = e["question_id"]
            st = OpenDreamStore(namespace=qid)
            for s_id, iso_date, lines, keys in per_e:
                for line in lines:
                    st.turns.append({
                        "session_id": s_id,
                        "date": iso_date,
                        "speaker": line.split(":", 1)[0],
                        "text": line[:1000],
                    })
                for ch_idx, ck in enumerate(keys):
                    ops = [DeltaOp(**d) for d in lme_cache.get(ck, [])]
                    if ops:
                        st.apply_ops(ops, source_id=f"{s_id}#c{ch_idx}", session_date=iso_date, speakers=["user"])
                st.sessions_ingested += 1
            st.save(lme_store_dir / f"{qid}.json")

        vol.commit()
        print(f"LongMemEval-S ingest done in {time.time()-t_lme:.1f}s", flush=True)

        # Free writer vLLM cleanly before loading retriever & 32B reader
        del w_llm
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
        (results_dir / f"write_stats_{store_tag}.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
    else:
        ws_path = results_dir / f"write_stats_{store_tag}.json"
        if ws_path.exists():
            write_stats = json.loads(ws_path.read_text(encoding="utf-8"))

    run_locomo = bench in ("both", "locomo")
    run_lme = bench in ("both", "longmemeval")

    # ================= PHASE 2: GPU RETRIEVAL (BGE-LARGE + RERANKER-V2-M3, CACHED!) =================
    print(f"=== PHASE 2: GPU Retrieval (bench={bench}, bge-large + bge-reranker-v2-m3, global cache) ===", flush=True)
    t_ret = time.time()
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    reranker = CrossEncoder(RERANK_MODEL, device="cuda", max_length=384)
    embed_cache: dict[str, list[float]] = {}

    def embed_fn(texts: list[str]) -> list[list[float]]:
        missing_txt = []
        seen_local: set[str] = set()
        for t in texts:
            if t not in embed_cache and t not in seen_local:
                seen_local.add(t)
                missing_txt.append(t)
        if missing_txt:
            vecs = embedder.encode(missing_txt, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(missing_txt, vecs):
                embed_cache[t] = v.tolist()
        return [embed_cache[t] for t in texts]

    def rerank_fn(query: str, docs: list[str]) -> list[float]:
        pairs = [(query, d) for d in docs]
        scores = reranker.predict(pairs, batch_size=128, show_progress_bar=False)
        return [float(s) for s in scores]

    # Retrieve LoCoMo (window_size=2 for short conversational exchanges)
    locomo_items = []
    if run_locomo:
        for ci, c in enumerate(locomo_data):
            sid = c.get("sample_id", "conv")
            st = OpenDreamStore.load(locomo_store_dir / f"{sid}.json")
            retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=2)
            retr.rebuild_index()
            for qa in c["qa"]:
                if qa.get("category") not in (1, 2, 3, 4):
                    continue
                mem = retr.retrieve(
                    qa["question"],
                    top_k_facts=top_k_facts,
                    top_k_dossiers=top_k_dossiers,
                    top_k_turns=top_k_turns,
                    max_tokens=max_tokens,
                )
                locomo_items.append({
                    "sample_id": sid,
                    "category": int(qa["category"]),
                    "category_name": CAT_NAMES[int(qa["category"])],
                    "question": qa["question"],
                    "gold": str(qa["answer"]),
                    "context": mem.context_text,
                    "retrieved_tokens": mem.estimated_tokens,
                })
            print(f"  [ret locomo] {ci+1}/{len(locomo_data)} cache={len(embed_cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    # Retrieve LongMemEval-S (window_size=1 so user facts are NEVER diluted by 1,000-char assistant essays!)
    lme_items = []
    if run_lme:
        for ei, e in enumerate(lme_data):
            qid = e["question_id"]
            st = OpenDreamStore.load(lme_store_dir / f"{qid}.json")
            retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
            retr.rebuild_index()
            mem = retr.retrieve(
                e["question"],
                top_k_facts=top_k_facts,
                top_k_dossiers=top_k_dossiers,
                top_k_turns=top_k_turns,
                max_tokens=max_tokens,
            )
            lme_items.append({
                "question_id": qid,
                "question_type": e["question_type"],
                "question_date": e.get("question_date", ""),
                "question": e["question"],
                "gold": str(e["answer"]),
                "context": mem.context_text,
                "retrieved_tokens": mem.estimated_tokens,
            })
            if (ei + 1) % 50 == 0 or (ei + 1) == len(lme_data):
                print(f"  [ret lme] {ei+1}/{len(lme_data)} cache={len(embed_cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    print(f"Retrieval done in {time.time()-t_ret:.1f}s (LoCoMo={len(locomo_items)}, LME={len(lme_items)})", flush=True)
    del embedder, reranker
    gc.collect()
    torch.cuda.empty_cache()

    # ================= PHASE 3: vLLM 32B BATCHED ANSWERING & EXACT JUDGING =================
    print(f"=== PHASE 3: vLLM Reader/Judge ({reader_model}) ===", flush=True)
    t_ans = time.time()
    r_llm = LLM(
        model=reader_model,
        dtype="float16",
        quantization="awq" if "awq" in reader_model.lower() else None,
        gpu_memory_utilization=0.92,
        max_model_len=6144,
        trust_remote_code=True,
    )
    r_tok = r_llm.get_tokenizer()

    def _r_fmt(sys_p: str | None, usr_p: str) -> str:
        msgs = []
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        msgs.append({"role": "user", "content": usr_p})
        return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Answer & Judge LoCoMo
    locomo_ans_in = 0
    locomo_ans_out = 0
    if run_locomo:
        locomo_ans_prompts = [
            _r_fmt(LOCOMO_READER_PROMPT, f"MEMORIES:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}")
            for it in locomo_items
        ]
        locomo_ans_outs = r_llm.generate(locomo_ans_prompts, SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
        for it, o in zip(locomo_items, locomo_ans_outs):
            locomo_ans_in += len(o.prompt_token_ids)
            locomo_ans_out += len(o.outputs[0].token_ids)
            it["prediction"] = extract_final_answer(o.outputs[0].text)

        locomo_judge_prompts = [
            _r_fmt(None, MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"]))
            for it in locomo_items
        ]
        locomo_judge_outs = r_llm.generate(locomo_judge_prompts, SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
        for it, o in zip(locomo_items, locomo_judge_outs):
            it["correct"] = parse_judge_label(o.outputs[0].text)
            it["judge_raw"] = o.outputs[0].text

    # Answer & Judge LongMemEval-S
    lme_ans_in = 0
    lme_ans_out = 0
    if run_lme:
        lme_ans_prompts = [
            _r_fmt(LME_READER_PROMPT, f"CURRENT_DATE: {it['question_date']}\nMEMORIES:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}")
            for it in lme_items
        ]
        lme_ans_outs = r_llm.generate(lme_ans_prompts, SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
        for it, o in zip(lme_items, lme_ans_outs):
            lme_ans_in += len(o.prompt_token_ids)
            lme_ans_out += len(o.outputs[0].token_ids)
            it["prediction"] = extract_final_answer(o.outputs[0].text)

        lme_judge_prompts = [
            _r_fmt(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"]))
            for it in lme_items
        ]
        lme_judge_outs = r_llm.generate(lme_judge_prompts, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        for it, o in zip(lme_items, lme_judge_outs):
            it["correct"] = 1 if "yes" in o.outputs[0].text.lower() else 0
            it["judge_raw"] = o.outputs[0].text

    print(f"Answer+Judge done in {time.time()-t_ans:.1f}s", flush=True)

    # Compute summaries & cost ($/task at published API rates: Qwen-7B $0.05/$0.10, Sonnet 5.5 $3/$15 per 1M)
    def _summarize(items, key_field, ans_in, ans_out, w_in, w_out, name):
        n = len(items)
        ok = sum(x["correct"] for x in items)
        by_cat = {}
        for k in sorted(set(x[key_field] for x in items)):
            sub = [x for x in items if x[key_field] == k]
            by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        avg_ret = sum(x["retrieved_tokens"] for x in items) / max(1, n)
        w_cost = (w_in / 1e6) * 0.05 + (w_out / 1e6) * 0.10
        a_cost_sonnet = (ans_in / 1e6) * 3.00 + (ans_out / 1e6) * 15.00
        a_cost_haiku = (ans_in / 1e6) * 0.80 + (ans_out / 1e6) * 4.00
        a_cost_32b_api = (ans_in / 1e6) * 0.15 + (ans_out / 1e6) * 0.40
        return {
            "benchmark": name,
            "writer_model": writer_path,
            "reader_model": reader_model,
            "total_questions": n,
            "total_correct": ok,
            "overall_accuracy": round(ok / max(1, n), 4),
            "by_category": by_cat,
            "avg_retrieved_tokens_per_q": round(avg_ret, 1),
            "write_input_tokens": w_in,
            "write_output_tokens": w_out,
            "answer_input_tokens": ans_in,
            "answer_output_tokens": ans_out,
            "cost_per_task_sonnet_usd": round((w_cost + a_cost_sonnet) / max(1, n), 5),
            "cost_per_task_haiku_usd": round((w_cost + a_cost_haiku) / max(1, n), 5),
            "cost_per_task_32b_api_usd": round((w_cost + a_cost_32b_api) / max(1, n), 5),
            "cost_per_task_self_hosted_usd": 0.0,
            "records": items,
        }

    short = {"tag": store_tag, "bench": bench, "elapsed_sec": round(time.time() - t0, 1)}
    if run_locomo:
        locomo_sum = _summarize(locomo_items, "category_name", locomo_ans_in, locomo_ans_out, write_stats["locomo_in"], write_stats["locomo_out"], "LoCoMo (1,540 Qs, Mem0 judge)")
        (results_dir / f"final_locomo_{store_tag}_v3.json").write_text(json.dumps(locomo_sum, indent=2), encoding="utf-8")
        short["locomo"] = {k: v for k, v in locomo_sum.items() if k != "records"}
    if run_lme:
        lme_sum = _summarize(lme_items, "question_type", lme_ans_in, lme_ans_out, write_stats["lme_in"], write_stats["lme_out"], "LongMemEval-S (500 Qs)")
        (results_dir / f"final_longmemeval_{store_tag}_v3.json").write_text(json.dumps(lme_sum, indent=2), encoding="utf-8")
    if run_lme:
        short["longmemeval"] = {k: v for k, v in lme_sum.items() if k != "records"}
    vol.commit()
    print("\n=== FINAL CLOUD RESULTS ===", flush=True)
    print(json.dumps(short, indent=2), flush=True)
    return short
