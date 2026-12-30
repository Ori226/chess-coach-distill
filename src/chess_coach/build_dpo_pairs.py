#!/usr/bin/env python3
"""Generate DPO preference pairs (chosen=teacher, rejected=hallucinated student) using LLM Judge."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

import torch

from chess_coach.eval_llm_judge import judge_one, load_model, load_openrouter_key

BASE_DIR = Path.cwd()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DPO preference pairs from SFT mistakes.")
    parser.add_argument("--base", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--lora", type=Path, default=BASE_DIR / "chess_qwen35_2b_en_pro_lora")
    parser.add_argument("--train", type=Path, default=BASE_DIR / "dataset_en_pro/train.jsonl")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "dataset_en_dpo/pairs.jsonl")
    parser.add_argument("--judge", default="deepseek/deepseek-v4.1-flash-1214")
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()

    api_key = load_openrouter_key()
    items = [json.loads(l) for l in args.train.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    model, tok = load_model(args.base, args.lora)

    candidates = []
    for idx, item in enumerate(items, start=1):
        msgs = item["messages"]
        try:
            prompt_text = tok.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)

        inp = tok(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
            )
        ans = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        candidates.append({"messages": msgs, "student": ans})
        if idx % 40 == 0 or idx == len(items):
            print(f"Generated {idx}/{len(items)} student candidates...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        judgments = list(
            pool.map(
                lambda c: judge_one(api_key, args.judge, c["messages"][0]["content"], c["messages"][-1]["content"], c["student"]),
                candidates,
            )
        )

    pairs = []
    for c, j in zip(candidates, judgments):
        if j.get("score", 0) > 0 and j.get("factual_error") is True:
            pairs.append(
                {
                    "prompt_messages": c["messages"][:-1],
                    "chosen": c["messages"][-1]["content"],
                    "rejected": c["student"],
                    "judge_reason": j.get("reason", ""),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + ("\n" if pairs else ""),
        encoding="utf-8",
    )
    print(f"Saved {len(pairs)} DPO preference pairs (out of {len(candidates)} candidates) to {args.out}")


if __name__ == "__main__":
    main()
