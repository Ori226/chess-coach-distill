#!/usr/bin/env python3
"""Lightweight Group Relative Policy Optimization (GRPO) using $0-cost deterministic chess rewards."""

from __future__ import annotations

import argparse
import json
import random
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

from chess_coach.chess_reward import score_response

BASE_DIR = Path.cwd()


def sequence_logprobs(model, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Return per-token log-probabilities for the completion tokens [prompt_len:]."""
    out = model(input_ids=full_ids.unsqueeze(0))
    logits = out.logits[0, prompt_len - 1 : -1, :]  # align with tokens [prompt_len:]
    target = full_ids[prompt_len:]
    logp = F.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO fine-tuning with deterministic chess rewards.")
    parser.add_argument("--base", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--init-lora", type=Path, default=BASE_DIR / "chess_qwen35_2b_en_tools_v4_lora")
    parser.add_argument("--ref-lora", type=Path, default=None, help="Reference adapter for KL (defaults to --init-lora)")
    parser.add_argument("--train-jsonl", type=Path, default=BASE_DIR / "dataset_en_tools_v4/train.jsonl")
    parser.add_argument("--puzzles", type=Path, default=BASE_DIR / "puzzles.json")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "chess_qwen35_2b_en_grpo_lora")
    parser.add_argument("--steps", type=int, default=80, help="Number of prompt steps")
    parser.add_argument("--group-size", type=int, default=4, help="Completions per prompt (G)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    puzzles_by_id = {p["id"]: p for p in json.loads(args.puzzles.read_text(encoding="utf-8"))["puzzles"]}
    train_items = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    random.shuffle(train_items)
    train_items = train_items[: args.steps]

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

    ref_path = args.ref_lora or args.init_lora
    model = PeftModel.from_pretrained(base_model, str(args.init_lora), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(ref_path), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    reward_history: list[float] = []
    skipped = 0
    grad_accum = 4
    opt.zero_grad()

    for step, item in enumerate(train_items, start=1):
        puzzle = puzzles_by_id[item["puzzle_id"]]
        prompt_msgs = item["messages"][:-1]
        try:
            prompt_text = tok.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

        prompt_ids = tok(prompt_text, return_tensors="pt").to(model.device)
        prompt_len = prompt_ids["input_ids"].shape[1]

        # 1. Sample G rollouts from current policy
        model.eval()
        model.set_adapter("policy")
        with torch.no_grad():
            gen_out = model.generate(
                **prompt_ids,
                max_new_tokens=150,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                num_return_sequences=args.group_size,
                pad_token_id=tok.pad_token_id,
            )

        completions_ids = []
        rewards = []
        for g in range(args.group_size):
            seq = gen_out[g]
            comp = seq[prompt_len:]
            # Trim trailing pad tokens
            non_pad = (comp != tok.pad_token_id).nonzero(as_tuple=True)[0]
            if len(non_pad) == 0:
                continue
            last_idx = int(non_pad[-1].item()) + 1
            comp = comp[:last_idx]
            full_seq = torch.cat([prompt_ids["input_ids"][0], comp])
            text = tok.decode(comp, skip_special_tokens=True).strip()
            res = score_response(text, puzzle)
            completions_ids.append(full_seq)
            rewards.append(res["reward"])

        if len(rewards) < 2:
            skipped += 1
            continue

        r_t = torch.tensor(rewards, dtype=torch.float32)
        reward_history.append(float(r_t.mean().item()))
        std = float(r_t.std().item())
        if std < 1e-6:
            skipped += 1
            continue
        advs = (r_t - r_t.mean()) / (std + 1e-6)

        # 2. Compute policy gradient + KL loss against frozen "ref" adapter
        model.train()
        total_loss_val = 0.0
        for g_idx, full_seq in enumerate(completions_ids):
            with torch.no_grad():
                model.set_adapter("ref")
                ref_lp = sequence_logprobs(model, full_seq, prompt_len)

            model.set_adapter("policy")
            pol_lp = sequence_logprobs(model, full_seq, prompt_len)

            # Schulman unbiased KL approximation per token
            log_ratio = ref_lp - pol_lp
            kl = torch.exp(log_ratio) - log_ratio - 1.0
            adv = advs[g_idx].to(pol_lp.device)

            # Reinforce with baseline (on-policy) + KL penalty
            loss_g = -(adv * pol_lp.mean() - args.beta * kl.mean()) / (len(completions_ids) * grad_accum)
            loss_g.backward()
            total_loss_val += float(loss_g.item())

        if step % grad_accum == 0 or step == len(train_items):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()

        if step % 10 == 0 or step == len(train_items):
            recent_r = sum(reward_history[-10:]) / max(1, len(reward_history[-10:]))
            print(f"[Step {step:3d}/{len(train_items)}] recent_mean_reward={recent_r:.3f} | skipped={skipped}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("policy")
    model.save_pretrained(str(args.output_dir))
    tok.save_pretrained(str(args.output_dir))
    print(f"Saved GRPO adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
