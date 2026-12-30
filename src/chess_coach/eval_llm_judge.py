#!/usr/bin/env python3
"""Evaluate model outputs with deterministic checks + LLM-as-a-Judge (DeepSeek v4.1 Flash)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
)

from chess_coach.board_tools import build_live_tool_context

BASE_DIR = Path.cwd()
ENV_FILE = Path.cwd() / ".env"


def load_openrouter_key() -> str:
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPEN_ROUTER_CHESS=") or line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def load_model(base_name: str, lora_dir: Path):
    tok = AutoTokenizer.from_pretrained(base_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    cfg = AutoConfig.from_pretrained(base_name)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    cls = Qwen3_5ForConditionalGeneration if "Qwen3_5" in arch else AutoModelForCausalLM
    model = cls.from_pretrained(base_name, quantization_config=bnb_cfg, device_map="auto")
    model = PeftModel.from_pretrained(model, str(lora_dir))
    model.eval()
    return model, tok


def judge_one(api_key: str, judge_model: str, system_prompt: str, teacher_ans: str, student_ans: str) -> dict:
    judge_sys = (
        "You are a strict chess coach evaluator. Compare the Student answer against the Stockfish facts "
        "in the Context and the Teacher reference. Check for factual/semantic chess errors "
        "(e.g., wrong piece color, claiming a piece was captured when it wasn't, wrong piece type, or invented tactics). "
        'Reply ONLY with valid JSON: {"score": <int 1-5>, "factual_error": <true|false>, "reason": "<short English reason>"}'
    )
    user_msg = (
        f"CONTEXT:\n{system_prompt}\n\n"
        f"TEACHER REFERENCE:\n{teacher_ans}\n\n"
        f"STUDENT ANSWER:\n{student_ans}"
    )
    payload = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": judge_sys},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 220,
        "reasoning": {"effort": "none"},
    }
    for attempt in range(4):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                return json.loads(m.group(0))
        except Exception:
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
    return {"score": 0, "factual_error": True, "reason": "judge_failed"}


def extract_moves_from_system(sys_text: str) -> tuple[str, str]:
    played, best = "", ""
    for line in sys_text.splitlines():
        if "Played move (blunder):" in line or "המהלך ששוחק (טעות):" in line:
            val = line.split(":", 1)[1].strip()
            played = val.split()[0].rstrip("+#")
        elif "Stockfish best move:" in line or "המהלך הטוב ביותר של Stockfish:" in line:
            val = line.split(":", 1)[1].strip()
            best = val.split()[0].rstrip("+#")
    return played, best


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate student model with deterministic + LLM Judge.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--puzzles", type=Path, default=BASE_DIR / "puzzles.json")
    parser.add_argument("--judge", default="deepseek/deepseek-v4.1-flash-1214")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--use-board-tools", action="store_true")
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    api_key = load_openrouter_key()
    val_items = [json.loads(l) for l in args.val.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    puzzles_by_id = {p["id"]: p for p in json.loads(args.puzzles.read_text(encoding="utf-8"))["puzzles"]}

    model, tok = load_model(args.base, args.lora)
    records = []
    losses = []

    for item in val_items:
        msgs = [dict(m) for m in item["messages"]]
        played_san, best_san = extract_moves_from_system(msgs[0]["content"])
        if args.use_board_tools:
            fen = ""
            for sline in msgs[0]["content"].splitlines():
                if sline.startswith("- Position (FEN):"):
                    fen = sline.split(":", 1)[1].strip()
                    break
            tool_ctx = build_live_tool_context(fen, f"{played_san} {best_san} {msgs[0]['content']}")
            if tool_ctx:
                msgs[0]["content"] = f"{msgs[0]['content']}\n\n{tool_ctx}"
        try:
            full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)

        full_ids = tok(full_text, add_special_tokens=False)["input_ids"][:768]
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
        with torch.no_grad():
            loss = model(
                input_ids=torch.tensor([full_ids], device=model.device),
                labels=torch.tensor([labels], device=model.device),
            ).loss.item()
        losses.append(loss)

        inp = tok(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        ans = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        records.append({
            "puzzle_id": item["puzzle_id"],
            "played_san": played_san,
            "best_san": best_san,
            "sys": msgs[0]["content"],
            "teacher": msgs[-1]["content"],
            "student": ans,
        })

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        judgments = list(
            pool.map(lambda r: judge_one(api_key, args.judge, r["sys"], r["teacher"], r["student"]), records)
        )

    valid_j = [j for j in judgments if j.get("score", 0) > 0]
    mentions_both = sum(
        1 for r in records
        if r["played_san"] and r["best_san"] and r["played_san"] in r["student"] and r["best_san"] in r["student"]
    )
    clean_lang = sum(1 for r in records if not any("\u4e00" <= c <= "\u9fff" for c in r["student"]))
    factual_errors = sum(1 for j in valid_j if j.get("factual_error"))
    avg_score = sum(j["score"] for j in valid_j) / len(valid_j) if valid_j else 0.0

    summary = {
        "total": len(records),
        "mean_loss": round(sum(losses) / len(losses), 4),
        "mean_ppl": round(math.exp(sum(losses) / len(losses)), 2),
        "clean_lang": clean_lang,
        "mentions_both": mentions_both,
        "judged": len(valid_j),
        "avg_judge_score_1_to_5": round(avg_score, 2),
        "factual_error_count": factual_errors,
        "factual_error_pct": round(100 * factual_errors / len(valid_j), 1) if valid_j else 0.0,
    }
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    if args.save_json:
        out_rows = [
            {
                "puzzle_id": r["puzzle_id"],
                "played_san": r["played_san"],
                "best_san": r["best_san"],
                "student": r["student"],
                "teacher": r["teacher"],
                "judge": j,
            }
            for r, j in zip(records, judgments)
        ]
        args.save_json.write_text(json.dumps({"summary": summary, "results": out_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed eval to {args.save_json}")
    print("\n--- SAMPLE 3 EXAMPLES ---")
    for i in range(min(3, len(records))):
        r, j = records[i], judgments[i]
        print(f"\n[Val #{i+1} | played={r['played_san']} | best={r['best_san']}]")
        print("STUDENT:", r["student"])
        print("JUDGE:", j)


if __name__ == "__main__":
    main()
