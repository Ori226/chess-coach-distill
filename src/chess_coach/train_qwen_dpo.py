#!/usr/bin/env python3
"""Lightweight DPO fine-tuning in pure PyTorch + PEFT on precomputed reference logprobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
)

BASE_DIR = Path.cwd()


def encode_pair_response(tok, prompt_msgs: list[dict], response: str, max_len: int = 768):
    full_msgs = [*prompt_msgs, {"role": "assistant", "content": response}]
    try:
        full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"][:max_len]
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
    return torch.tensor([full_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


def sequence_logprob(model, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=input_ids).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = torch.where(mask, shift_labels, torch.zeros_like(shift_labels))
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = torch.gather(log_probs, -1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask).sum(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO training on SFT adapter.")
    parser.add_argument("--base", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--sft-lora", type=Path, default=BASE_DIR / "chess_qwen35_2b_en_pro_lora")
    parser.add_argument("--pairs", type=Path, default=BASE_DIR / "dataset_en_dpo/pairs.jsonl")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "chess_qwen35_2b_en_dpo_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    cfg = AutoConfig.from_pretrained(args.base)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    cls = Qwen3_5ForConditionalGeneration if "Qwen3_5" in arch else AutoModelForCausalLM

    base_model = cls.from_pretrained(args.base, quantization_config=bnb_cfg, device_map="auto")
    model = PeftModel.from_pretrained(base_model, str(args.sft_lora), is_trainable=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    raw_pairs = [json.loads(l) for l in args.pairs.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(raw_pairs)} DPO pairs. Precomputing reference logprobs...")

    model.eval()
    cached = []
    for p in raw_pairs:
        c_ids, c_lbl = encode_pair_response(tok, p["prompt_messages"], p["chosen"])
        r_ids, r_lbl = encode_pair_response(tok, p["prompt_messages"], p["rejected"])
        with torch.no_grad():
            ref_c = sequence_logprob(model, c_ids.to(model.device), c_lbl.to(model.device)).item()
            ref_r = sequence_logprob(model, r_ids.to(model.device), r_lbl.to(model.device)).item()
        cached.append((c_ids, c_lbl, ref_c, r_ids, r_lbl, ref_r))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()

    step = 0
    for ep in range(1, args.epochs + 1):
        ep_losses = []
        optimizer.zero_grad()
        for idx, (c_ids, c_lbl, ref_c, r_ids, r_lbl, ref_r) in enumerate(cached, start=1):
            pi_c = sequence_logprob(model, c_ids.to(model.device), c_lbl.to(model.device))
            pi_r = sequence_logprob(model, r_ids.to(model.device), r_lbl.to(model.device))
            logits_diff = (pi_c - ref_c) - (pi_r - ref_r)
            loss = -F.logsigmoid(args.beta * logits_diff).mean()
            (loss / args.grad_accum).backward()
            ep_losses.append(loss.item())

            if idx % args.grad_accum == 0 or idx == len(cached):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                step += 1
        print(f"Epoch {ep}/{args.epochs} | mean DPO loss: {sum(ep_losses)/len(ep_losses):.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    tok.save_pretrained(str(args.out))
    print(f"Saved DPO-tuned adapter to {args.out}")


if __name__ == "__main__":
    main()
