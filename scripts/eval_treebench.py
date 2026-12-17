#!/usr/bin/env python
"""TreeBench evaluation for the ECRD reproduction.

Modes:
  base       : greedy Qwen2.5-VL baseline (no evidence, no logits processor)
  vdgd       : supervisor-only strict=True (pure evidence distribution, no mixing, no GRIT)
  supervisor : ECRD distribution supervisor without GRIT
  ecrd       : full ECRD (supervisor + uncertainty-triggered GRIT visual decider)

Per-question records are appended to <out-dir>/predictions.jsonl (resumable);
the aggregate summary is written to <out-dir>/summary.json.
"""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ECRD_DEBUG_GRIT", "0")

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, LogitsProcessorList, Qwen2_5_VLForConditionalGeneration

from ecrd import ECRDLogitsProcessor, Evidence, EvidenceScorer, GRITClient, MixedGapTrigger
from ecrd.grit_client import resolve_attn_implementation
from ecrd.prompts import GLOBAL_DESCRIPTION_PROMPT
from vlmeval_matching import can_infer

ROOT = Path(__file__).resolve().parents[2]

CATEGORY_ALIASES = {
    "Attr": "Perception/Attributes",
    "Attr.": "Perception/Attributes",
    "OCR": "Perception/OCR",
    "Phys": "Perception/Physical State",
    "Mat": "Perception/Material",
    "Obj": "Perception/Object Retrieval",
    "Persp": "Reasoning/Perspective Transform",
    "Order": "Reasoning/Ordering",
    "Comp": "Reasoning/Comparison",
    "Contain": "Reasoning/Spatial Containment",
    "Contact": "Reasoning/Contact and Occlusion",
}

_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)

SUM_KEYS = [
    "total_sec", "global_desc_sec", "main_gen_sec", "grit_sec", "scorer_sec",
    "main_prompt_tokens", "main_completion_tokens",
    "global_desc_prompt_tokens", "global_desc_completion_tokens",
    "main_total_prompt_tokens", "main_total_completion_tokens",
    "grit_prompt_tokens", "grit_completion_tokens",
    "grit_triggers", "grit_forced", "grit_evidence_added", "grit_none_evidence", "grit_errors",
]


def greedy_config(model, max_new_tokens: int):
    cfg = copy.deepcopy(model.generation_config)
    cfg.do_sample = False
    cfg.max_new_tokens = max_new_tokens
    cfg.temperature = None
    cfg.top_p = None
    cfg.top_k = None
    return cfg


def build_choices(row) -> dict:
    choices = {}
    for letter in "ABCDEFGHIJK":
        text = (row.get(letter) or "").strip().strip("'\"")
        if text:
            choices[letter] = text
    return choices


def predict_choice(text: str, choices: dict):
    text = text or ""
    m = _ANS_RE.search(text)
    if m:
        pred = can_infer(m.group(1), choices)
        if pred:
            return str(pred).upper()
    pred = can_infer(text, choices)
    return str(pred).upper() if pred else None


def load_rows(path: Path, category: str, limit: int, seed: int):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if category:
        rows = [r for r in rows if r["category"] == category]
    rows.sort(key=lambda r: int(r["index"]))
    if limit and 0 < limit < len(rows):
        rows = sorted(random.Random(seed).sample(rows, limit), key=lambda r: int(r["index"]))
    return rows


def build_user_text(row) -> str:
    return f"Question: {row['question'].strip()}\nOptions://n{row['multi-choice options'].strip()}"


def build_messages(image_uri: str, user_text: str):
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": image_uri},
            {"type": "text", "text": user_text + "\n\nThink step by step and put the final answer in <answer>...</answer>."},
        ],
    }]


def encode_messages(processor, messages):
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    return processor(text=[chat], images=images, videos=videos, padding=True, return_tensors="pt")


@torch.inference_mode()
def generate_global_description(model, processor, image_uri: str, instruction: str, max_new_tokens: int):
    prompt = GLOBAL_DESCRIPTION_PROMPT.format(instruction=instruction)
    messages = [{"role": "user", "content": [{"type": "image", "image": image_uri}, {"type": "text", "text": prompt}]}]
    inputs = encode_messages(processor, messages).to(model.device)
    n_prompt = int(inputs.input_ids.shape[1])
    t0 = time.perf_counter()
    out = model.generate(**inputs, generation_config=greedy_config(model, max_new_tokens), use_cache=True)
    sec = time.perf_counter() - t0
    gen_ids = out[:, n_prompt:]
    text = processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    return text, {"sec": sec, "prompt_tokens": n_prompt, "completion_tokens": int(gen_ids.shape[1])}


@torch.inference_mode()
def run_question(row, args, model, processor, scorer, proc, grit):
    qid = int(row["index"])
    gold = str(row["answer"]).strip().upper()
    user_text = build_user_text(row)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    try:
        tmp.write(base64.b64decode(row["image"]))
        tmp.close()
        image_uri = "file://" + os.path.abspath(tmp.name)
        t_all = time.perf_counter()
        rec = {"index": qid, "category": row["category"], "gold": gold, "mode": args.mode}

        desc = ""
        desc_sec = 0.0
        desc_prompt = desc_comp = 0
        if proc is not None:
            scorer.reset()
            desc, dstat = generate_global_description(model, processor, image_uri, user_text, args.desc_max_new_tokens)
            scorer.add_evidence(Evidence(id="global-0", text=desc, source="global", time_step=0))
            desc_sec = dstat["sec"]
            desc_prompt = dstat["prompt_tokens"]
            desc_comp = dstat["completion_tokens"]
            proc.reset()
            if args.mode == "ecrd":
                def hook(image, question, prefix_text, candidates, _qid=str(qid)):
                    return grit.decide_next_token(
                        image=image, question=question, prefix_text=prefix_text,
                        candidates=candidates, qid=_qid, max_new_tokens=args.grit_max_new_tokens,
                    )
                proc.set_grit_runtime(
                    hook=hook,
                    trigger=MixedGapTrigger(gap_thresh=args.delta, min_k=2, cooldown=5),
                    evidence_pool=scorer,
                    question=user_text,
                    image=image_uri,
                )

        messages = build_messages(image_uri, user_text)
        inputs = encode_messages(processor, messages).to(model.device)
        main_prompt = int(inputs.input_ids.shape[1])
        gen_kwargs = dict(generation_config=greedy_config(model, args.max_new_tokens), use_cache=True)
        if proc is not None:
            gen_kwargs["logits_processor"] = LogitsProcessorList([proc])
        t0 = time.perf_counter()
        out = model.generate(**inputs, **gen_kwargs)
        main_sec = time.perf_counter() - t0
        gen_ids = out[:, main_prompt:]
        text = processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        main_comp = int(gen_ids.shape[1])
        choices = build_choices(row)
        pred = predict_choice(text, choices)

        rec.update({
            "pred": pred,
            "correct": pred == gold,
            "text": text,
            "global_desc": desc,
            "global_desc_sec": round(desc_sec, 4),
            "main_gen_sec": round(main_sec, 4),
            "total_sec": round(time.perf_counter() - t_all, 4),
            "main_prompt_tokens": main_prompt,
            "main_completion_tokens": main_comp,
            "global_desc_prompt_tokens": desc_prompt,
            "global_desc_completion_tokens": desc_comp,
            "main_total_prompt_tokens": main_prompt + desc_prompt,
            "main_total_completion_tokens": main_comp + desc_comp,
            "grit_sec": 0.0,
            "scorer_sec": 0.0,
            "grit_prompt_tokens": 0,
            "grit_completion_tokens": 0,
            "grit_triggers": 0,
            "grit_forced": 0,
            "grit_evidence_added": 0,
            "grit_none_evidence": 0,
            "grit_errors": 0,
            "evidence_count": 0,
            "grit_events": [],
        })
        if proc is not None:
            st = proc.stats
            rec.update({
                "grit_sec": round(st["grit_time_sec"], 4),
                "scorer_sec": round(st["scorer_time_sec"], 4),
                "grit_prompt_tokens": st["grit_prompt_tokens"],
                "grit_completion_tokens": st["grit_completion_tokens"],
                "grit_triggers": st["grit_triggers"],
                "grit_forced": st["grit_forced"],
                "grit_evidence_added": st["grit_evidence_added"],
                "grit_none_evidence": st["grit_none_evidence"],
                "grit_errors": st["grit_errors"],
                "evidence_count": scorer.num_evidences(),
                "grit_events": st["events"],
            })
        return rec
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def current_records(rows, done):
    return [done[int(r["index"])] for r in rows if int(r["index"]) in done]


def summarize(records, meta):
    n = len(records)
    correct = sum(1 for r in records if r.get("correct"))
    totals = {k: round(sum(float(r.get(k, 0) or 0) for r in records), 4) for k in SUM_KEYS}
    summary = dict(meta)
    summary.update({
        "num_questions": n,
        "num_correct": correct,
        "accuracy": round(correct / n, 4) if n else None,
        "accuracy_pct": round(100.0 * correct / n, 2) if n else None,
        "avg_sec_per_question": round(totals["total_sec"] / n, 3) if n else None,
        **{f"sum_{k}": v for k, v in totals.items()},
    })
    return summary


def main():
    ap = argparse.ArgumentParser(description="Evaluate ECRD on TreeBench (e.g. --category Attr).")
    ap.add_argument("--mode", default="ecrd", choices=["base", "vdgd", "supervisor", "ecrd"])
    ap.add_argument("--category", default=None, help="TreeBench category alias (e.g. Attr) or full category name")
    ap.add_argument("--limit", type=int, default=0, help="optional subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=str(ROOT / "models/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--grit-model", default=str(ROOT / "models/GRIT-20-Qwen2.5-VL-3B"))
    ap.add_argument("--data", default=str(ROOT / "data/TreeBench/TreeBench.tsv"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--desc-max-new-tokens", type=int, default=256)
    ap.add_argument("--grit-max-new-tokens", type=int, default=64)
    ap.add_argument("--delta", type=float, default=0.08)
    ap.add_argument("--max-pixels", type=int, default=None)
    ap.add_argument("--attn-implementation", default="auto", choices=["auto", "sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--grit-load-in-4bit", action="store_true")
    ap.add_argument("--grit-load-in-8bit", action="store_true")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.grit_load_in_4bit and args.grit_load_in_8bit:
        ap.error("choose at most one of --grit-load-in-4bit / --grit-load-in-8bit")

    category = CATEGORY_ALIASES.get(args.category, args.category)
    rows = load_rows(Path(args.data), category, args.limit, args.seed)
    tag = (category or "all").replace("/", "_").replace(" ", "_")
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parents[1] / "runs" / f"treebench_{args.mode}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"

    done = {}
    if args.resume and pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[int(rec["index"])] = rec
    elif pred_path.exists():
        pred_path.unlink()

    todo = [r for r in rows if int(r["index"]) not in done]
    print(f"[eval] mode={args.mode} category={category} rows={len(rows)} done={len(done)} todo={len(todo)} out={out_dir}", flush=True)

    meta = {
        "mode": args.mode,
        "category": category,
        "limit": args.limit,
        "seed": args.seed,
        "model": args.model,
        "grit_model": args.grit_model if args.mode == "ecrd" else None,
        "max_new_tokens": args.max_new_tokens,
        "desc_max_new_tokens": args.desc_max_new_tokens,
        "grit_max_new_tokens": args.grit_max_new_tokens,
        "delta": args.delta,
        "max_pixels": args.max_pixels,
        "attn_implementation": args.attn_implementation,
        "grit_load_in_4bit": bool(args.grit_load_in_4bit),
        "grit_load_in_8bit": bool(args.grit_load_in_8bit),
    }

    if todo:
        proc_kwargs = {"trust_remote_code": True}
        if args.max_pixels is not None:
            proc_kwargs["max_pixels"] = int(args.max_pixels)
        processor = AutoProcessor.from_pretrained(args.model, **proc_kwargs)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=resolve_attn_implementation(args.attn_implementation),
            trust_remote_code=True,
        ).eval()

        scorer = proc = grit = None
        if args.mode != "base":
            scorer = EvidenceScorer(model=model, tokenizer=processor.tokenizer, max_prefix_len=128)
            proc = ECRDLogitsProcessor(
                scorer=scorer, tokenizer=processor.tokenizer, min_k=1, max_k=64,
                strict=(args.mode == "vdgd"),
            )
            if args.mode == "ecrd":
                grit = GRITClient(
                    model_id=args.grit_model,
                    torch_dtype=torch.bfloat16,
                    attn_implementation=args.attn_implementation,
                    load_in_4bit=args.grit_load_in_4bit,
                    load_in_8bit=args.grit_load_in_8bit,
                    max_pixels=args.max_pixels,
                )

        with open(pred_path, "a", encoding="utf-8") as fp:
            for i, row in enumerate(todo, 1):
                rec = run_question(row, args, model, processor, scorer, proc, grit)
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fp.flush()
                done[int(rec["index"])] = rec
                print(f"[eval] {i}/{len(todo)} idx={rec['index']} pred={rec['pred']} gold={rec['gold']} "
                      f"ok={rec['correct']} t={rec['total_sec']:.1f}s grit={rec['grit_triggers']}/{rec['grit_evidence_added']}",
                      flush=True)
                summary_path.write_text(json.dumps(summarize(current_records(rows, done), meta), ensure_ascii=False, indent=2), encoding="utf-8")

    records = current_records(rows, done)
    summary = summarize(records, meta)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[eval] summary:", json.dumps({
        k: summary[k] for k in ["mode", "category", "num_questions", "num_correct", "accuracy_pct", "avg_sec_per_question"]
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
