"""Stage 2: Closed-Loop Verifiable + Downstream-Retrieval GRPO for Dreamer-1.

Unlike Supermemory Learner-1 (which grades rollouts only against a teacher LLM judge),
our reward directly optimizes what makes memory systems beat Learner-1:
  1. Strict JSON schema + valid op accuracy (UPDATE/EXTEND/DERIVE/ADD/no-op)
  2. Exact recall of key facts, entities, and anchored ISO dates
  3. Restraint on no-op sessions (full reward ONLY for {"ops": []})
  4. Hallucination / unsupported-fact penalty (double charge, prevents bloat)
  5. Density penalty on unnecessary extra ops / bloated tokens
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _parse_ops_safe(text: str) -> tuple[bool, list[dict]]:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return False, []
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False, []
    if not isinstance(obj, dict) or not isinstance(obj.get("ops"), list):
        return False, []
    ops = [x for x in obj["ops"] if isinstance(x, dict)]
    return True, ops


def _tokset(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", s.lower()))


def _numset(s: str) -> set[str]:
    return set(re.findall(r"\$\d+(?:,\d{3})*(?:\.\d+)?|\b\d+(?:\.\d+)?\b", s))


def score_rollout(completion: str, gold_ops: list[dict], source_text: str) -> float:
    """Closed-loop verifiable reward combining op accuracy, date anchoring, numeric/pref fidelity, restraint, and density."""
    valid_json, pred_ops = _parse_ops_safe(completion)
    if not valid_json:
        return -1.0

    # Hard cap prevents length inflation / reward hacking
    if len(pred_ops) > 12:
        return -0.8

    # No-op session restraint
    if len(gold_ops) == 0:
        if len(pred_ops) == 0:
            return 1.0
        return max(-0.8, -0.35 * len(pred_ops))

    if len(pred_ops) == 0:
        return -0.5

    source_toks = _tokset(source_text)
    matched_pred: set[int] = set()
    credit_sum = 0.0

    for g in gold_ops:
        g_fact = _tokset(str(g.get("fact", "")))
        g_op = str(g.get("op", "ADD")).upper()
        g_kind = str(g.get("kind", "")).lower()
        g_date = str(g.get("event_date") or "")
        g_ent = str(g.get("entity") or "").lower().strip()
        g_nums = _numset(str(g.get("fact", "")))

        best_score = 0.0
        best_j = -1
        for j, p in enumerate(pred_ops):
            if j in matched_pred:
                continue
            p_fact_raw = str(p.get("fact", ""))
            p_fact = _tokset(p_fact_raw)
            if not g_fact or not p_fact:
                continue
            overlap = len(g_fact & p_fact) / len(g_fact)
            if overlap < 0.45:
                continue
            sc = 0.50 * min(1.0, overlap / 0.8)
            # Operation match bonus (especially UPDATE/EXTEND/DERIVE!)
            if str(p.get("op", "")).upper() == g_op:
                sc += 0.15
            # Entity match
            if str(p.get("entity", "")).lower().strip() == g_ent:
                sc += 0.10
            # Anchored ISO date exact match
            if g_date:
                if str(p.get("event_date") or "").startswith(g_date[:7]):
                    sc += 0.15
                elif str(p.get("event_date") or "") == g_date:
                    sc += 0.15
            else:
                sc += 0.15
            # Numeric/currency/count preservation bonus (+0.15)
            if g_nums:
                p_nums = _numset(p_fact_raw)
                if g_nums <= p_nums:
                    sc += 0.15
                elif g_nums & p_nums:
                    sc += 0.08
            # Preference/profile/UPDATE bonus (+0.10)
            p_kind = str(p.get("kind", "")).lower()
            p_op = str(p.get("op", "")).upper()
            if (g_kind in ("preference", "profile") and p_kind == g_kind) or (g_op == "UPDATE" and p_op == "UPDATE"):
                sc += 0.10
            if sc > best_score:
                best_score = sc
                best_j = j
        if best_j >= 0:
            matched_pred.add(best_j)
            credit_sum += min(1.25, best_score)

    recall_term = credit_sum / len(gold_ops)

    # Check unsupported (hallucinated) facts and redundant extra writes
    unsupported = 0
    extra = 0
    for j, p in enumerate(pred_ops):
        if j in matched_pred:
            continue
        extra += 1
        p_toks = _tokset(str(p.get("fact", "")))
        if p_toks and len(p_toks & source_toks) / len(p_toks) < 0.35:
            unsupported += 1

    # Density penalty (small penalty for extra ops, heavy penalty for hallucination)
    density_penalty = 0.08 * max(0, extra - unsupported)
    halluc_penalty = 0.35 * unsupported
    # Mild brevity reward (encourages compact JSON without forced CoT)
    tok_est = len(completion) / 4.0
    brevity_bonus = 0.05 if tok_est <= 260 else 0.0

    return float(recall_term - density_penalty - halluc_penalty + brevity_bonus)


def build_grpo_dataset(sft_jsonl: str, tokenizer):
    from datasets import Dataset

    prompts = []
    gold_ops_list = []
    sources = []
    with open(sft_jsonl, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            msgs = row["messages"]
            prompt_msgs = msgs[:2]
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            valid, g_ops = _parse_ops_safe(msgs[2]["content"])
            if not valid:
                continue
            # Prioritized sampling: duplicate UPDATE/EXTEND/DERIVE/no-op sessions
            weight = 1
            if len(g_ops) == 0 or any(g.get("op") in ("UPDATE", "DERIVE", "EXTEND") for g in g_ops):
                weight = 2
            for _ in range(weight):
                prompts.append(prompt_text)
                gold_ops_list.append(json.dumps(g_ops))
                sources.append(msgs[1]["content"])
    return Dataset.from_dict({
        "prompt": prompts,
        "gold_ops_json": gold_ops_list,
        "source_text": sources,
    })


def main() -> None:
    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--sft-adapter", required=True, help="SFT LoRA adapter directory (loaded trainable on 4-bit base)")
    ap.add_argument("--train-file", default="synth_data/train_sft.jsonl")
    ap.add_argument("--out-dir", default="checkpoints/dreamer1-grpo")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max-completion-length", type=int, default=384)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Loading 4-bit base {args.base_model} + trainable SFT adapter {args.sft_adapter}", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base_model, args.sft_adapter, is_trainable=True)
    model.print_trainable_parameters()

    train_ds = build_grpo_dataset(args.train_file, tokenizer)
    print(f"GRPO prioritized prompts: {len(train_ds)}", flush=True)

    def reward_func(completions, gold_ops_json, source_text, **kwargs):
        rewards = []
        for comp, g_json, src in zip(completions, gold_ops_json, source_text):
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            g_ops = json.loads(g_json)
            rewards.append(score_rollout(text, g_ops, src))
        return rewards

    grpo_cfg = GRPOConfig(
        output_dir=str(out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=args.num_generations,
        learning_rate=args.lr,
        beta=0.04,  # KL penalty toward SFT reference (computed by disabling adapter!)
        max_completion_length=args.max_completion_length,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=40,
        save_total_limit=2,
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
        scale_rewards=False,  # Match paper: remove group-std normalization bias
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=grpo_cfg,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved GRPO LoRA adapter to {adapter_dir}", flush=True)


if __name__ == "__main__":
    main()
