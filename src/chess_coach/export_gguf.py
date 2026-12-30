#!/usr/bin/env python3
"""Merge a QLoRA adapter into Qwen2.5-1.5B-Instruct in FP16 for GGUF conversion."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path.cwd()


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model (FP16).")
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lora", type=Path, default=BASE_DIR / "chess_qwen_lora_v2")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "merged_he_fp16")
    args = parser.parse_args()

    print(f"Loading base model {args.base} in float16...")
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    print(f"Merging LoRA adapter from {args.lora}...")
    model = PeftModel.from_pretrained(model, str(args.lora))
    model = model.merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out), safe_serialization=True)
    tok.save_pretrained(str(args.out))
    print(f"Saved merged FP16 model to {args.out}")


if __name__ == "__main__":
    main()
