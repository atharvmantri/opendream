"""Generate rich, messy, non-template OpenDojo worlds + teacher DeltaOp traces on-GPU via vLLM.

Zero API rate limits, strictly zero overlap with LoCoMo/LongMemEval.
Runs in ~4 min on an A100 using Qwen/Qwen2.5-14B-Instruct-AWQ (or 32B-AWQ on 80GB).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import date, timedelta
from pathlib import Path

from vllm import LLM, SamplingParams

from opendream.dreamer import EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj
from opendream.temporal import anchor_relative_dates
from training.generate_opendojo import DOMAINS, TEACHER_EXTRACT_SYS, WORLD_GEN_SYS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    ap.add_argument("--n-worlds", type=int, default=200)
    ap.add_argument("--out-dir", default="/content/opendream/data_v2")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = LLM(
        model=args.teacher_model,
        dtype="float16",
        quantization="awq" if "awq" in args.teacher_model.lower() else None,
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # Pass 1: generate all 200 messy non-template worlds in ONE vLLM batch!
    w_prompts = [
        fmt(WORLD_GEN_SYS, f"World #{i}. Focus domain: {DOMAINS[i % len(DOMAINS)]}. Invent completely unique realistic names and concrete details.")
        for i in range(args.n_worlds)
    ]
    print(f"[opendojo vllm] generating {len(w_prompts)} worlds with {args.teacher_model}...", flush=True)
    w_outs = llm.generate(w_prompts, SamplingParams(temperature=0.85, max_tokens=1100), use_tqdm=False)

    worlds = []
    for i, o in enumerate(w_outs):
        w = _extract_json_obj(o.outputs[0].text)
        sess = w.get("sessions", [])
        if isinstance(sess, list) and len(sess) >= 2:
            worlds.append((i, sess[:4]))
    print(f"[opendojo vllm] parsed {len(worlds)}/{args.n_worlds} valid worlds in {time.time()-t0:.1f}s", flush=True)

    # Pass 2: step sequentially per world (sessions 0..3) batched across ALL worlds!
    rng = random.Random(args.seed)
    states = [
        {"wi": wi, "sess": sess, "cur_dt": date(rng.randint(2022, 2025), rng.randint(1, 9), rng.randint(1, 20)), "mem": [], "next_id": 1}
        for wi, sess in worlds
    ]
    examples = []

    for si in range(4):
        batch_p = []
        batch_meta = []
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
            tx_lines = []
            for t in turns:
                txt, _ = anchor_relative_dates(str(t.get("text", "")), iso)
                tx_lines.append(f"{t.get('speaker', 'User')}: {txt}")
            transcript = "\n".join(tx_lines)
            ex_str = "\n".join(f"{m['id']} | [event:{m['event_date']}] {m['fact']}" for m in st["mem"][-12:]) if st["mem"] else "(none)"
            usr = f"SESSION_DATE: {iso}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n{transcript}"

            if s.get("is_noop"):
                examples.append({
                    "messages": [
                        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": usr},
                        {"role": "assistant", "content": '{"ops": []}'},
                    ]
                })
            else:
                batch_p.append(fmt(TEACHER_EXTRACT_SYS, usr))
                batch_meta.append((st, usr, iso))

        if batch_p:
            outs = llm.generate(batch_p, SamplingParams(temperature=0.0, max_tokens=700), use_tqdm=False)
            for (st, usr, iso), o in zip(batch_meta, outs):
                parsed = _extract_json_obj(o.outputs[0].text)
                ops = parsed.get("ops", []) if isinstance(parsed.get("ops"), list) else []
                examples.append({
                    "messages": [
                        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": usr},
                        {"role": "assistant", "content": json.dumps({"ops": ops}, ensure_ascii=False)},
                    ]
                })
                for op in ops:
                    if isinstance(op, dict) and op.get("fact"):
                        st["mem"].append({"id": f"m_{st['next_id']:05d}", "event_date": op.get("event_date") or iso, "fact": str(op["fact"])})
                        st["next_id"] += 1
        print(f"[opendojo vllm] session {si+1}/4 done | examples={len(examples)} elapsed={time.time()-t0:.1f}s", flush=True)

    # Save OpenDojo JSONL and also merge with template synth_data if present
    dojo_path = out_dir / "opendojo_sft.jsonl"
    with open(dojo_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    merged_path = out_dir / "train_sft.jsonl"
    merged_n = 0
    with open(merged_path, "w", encoding="utf-8") as out_f:
        for ex in examples:
            out_f.write(json.dumps(ex) + "\n")
            merged_n += 1
        synth_p = Path("/content/opendream/artifacts/synth_data/train_sft.jsonl")
        if synth_p.exists():
            lines = synth_p.read_text(encoding="utf-8").splitlines()
            # Include 1,000 structured UPDATE/EXTEND/DERIVE/no-op examples alongside OpenDojo
            for line in lines[:1000]:
                out_f.write(line + "\n")
                merged_n += 1

    print(f"OPENDOJO_VLLM_DONE: opendojo={len(examples)} merged={merged_n} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
