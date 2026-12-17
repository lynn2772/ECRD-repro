#!/usr/bin/env python
"""Minimal Qwen2.5-VL + ECRD demo.

This script is intentionally small: it shows how to attach ECRD as a HuggingFace
LogitsProcessor. For LLaVA/InternVL, keep the ECRD objects the same and replace
only the model-specific image/chat preprocessing.
"""
from __future__ import annotations
import argparse
import copy
import os
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, LogitsProcessorList
from qwen_vl_utils import process_vision_info

from ecrd import Evidence, EvidenceScorer, ECRDLogitsProcessor, MixedGapTrigger, GRITClient
from ecrd.grit_client import resolve_attn_implementation
from ecrd.prompts import GLOBAL_DESCRIPTION_PROMPT


def _greedy_gen_config(model, max_new_tokens: int):
    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.max_new_tokens = max_new_tokens
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    return gen_cfg


def build_messages(image: str, question: str):
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question + "\n\nThink step by step and put the final answer in <answer>...</answer>."},
        ],
    }]


@torch.inference_mode()
def generate_global_description(model, processor, image: str, question: str, max_new_tokens: int = 256) -> str:
    prompt = GLOBAL_DESCRIPTION_PROMPT.format(instruction=question)
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)
    inputs = processor(text=[chat], images=img_inputs, videos=vid_inputs, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, generation_config=_greedy_gen_config(model, max_new_tokens), use_cache=True)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--image", required=True, help="local path or file:// URI")
    ap.add_argument("--question", required=True)
    ap.add_argument("--use-grit", action="store_true")
    ap.add_argument("--grit-model", default="yfan1997/GRIT-20-Qwen2.5-VL-3B")
    ap.add_argument("--delta", type=float, default=0.08)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--attn-implementation", default="auto", choices=["auto", "sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--grit-load-in-4bit", action="store_true")
    ap.add_argument("--grit-load-in-8bit", action="store_true")
    ap.add_argument("--max-pixels", type=int, default=None)
    args = ap.parse_args()

    image_uri = args.image if args.image.startswith("file://") else "file://" + os.path.abspath(args.image)
    proc_kwargs = {"trust_remote_code": True}
    if args.max_pixels is not None:
        proc_kwargs["max_pixels"] = args.max_pixels
    processor = AutoProcessor.from_pretrained(args.model, **proc_kwargs)
    attn_impl = resolve_attn_implementation(args.attn_implementation)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attn_impl,
        trust_remote_code=True,
    ).eval()

    desc = generate_global_description(model, processor, image_uri, args.question)
    scorer = EvidenceScorer(model=model, tokenizer=processor.tokenizer, max_prefix_len=128)
    scorer.add_evidence(Evidence(id="global-0", text=desc, source="global", time_step=0))

    proc = ECRDLogitsProcessor(scorer=scorer, tokenizer=processor.tokenizer, min_k=1, max_k=64)

    if args.use_grit:
        grit = GRITClient(
            model_id=args.grit_model,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            load_in_4bit=args.grit_load_in_4bit,
            load_in_8bit=args.grit_load_in_8bit,
            max_pixels=args.max_pixels,
        )
        def hook(image, question, prefix_text, candidates):
            return grit.decide_next_token(
                image=image,
                question=question,
                prefix_text=prefix_text,
                candidates=candidates,
                max_new_tokens=64,
            )
        proc.set_grit_runtime(
            hook=hook,
            trigger=MixedGapTrigger(gap_thresh=args.delta, min_k=2, cooldown=5),
            evidence_pool=scorer,
            question=args.question,
            image=image_uri,
        )

    messages = build_messages(image_uri, args.question)
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(messages)
    inputs = processor(text=[chat], images=img_inputs, videos=vid_inputs, padding=True, return_tensors="pt").to(model.device)
    gen = model.generate(
        **inputs,
        generation_config=_greedy_gen_config(model, args.max_new_tokens),
        use_cache=True,
        logits_processor=LogitsProcessorList([proc]),
    )
    text = processor.batch_decode(gen[:, inputs.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    print(text)


if __name__ == "__main__":
    main()
