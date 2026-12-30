#!/usr/bin/env python3
"""QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the Stockfish chess explanation dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

BASE_DIR = Path.cwd()
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "chess_qwen_lora"


class ChessChatDataset(Dataset):
    """Tokenize chat examples and mask prompt tokens (-100) so loss is only on assistant reply."""

    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 896):
        self.samples = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            msgs = item["messages"]
            prompt_msgs = msgs[:-1]
            try:
                full_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
                prompt_text = tokenizer.apply_chat_template(
                    prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                full_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                prompt_text = tokenizer.apply_chat_template(
                    prompt_msgs, tokenize=False, add_generation_prompt=True
                )
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate_fn(batch: list[dict], pad_id: int) -> dict:
    max_len = max(x["input_ids"].size(0) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - x["input_ids"].size(0)
        input_ids.append(torch.cat([x["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        attention_mask.append(torch.cat([x["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((pad,), -100, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }


def generate_sample(model, tokenizer, messages: list[dict]) -> str:
    try:
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA training for chess explanations.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=896)
    args = parser.parse_args()

    train_path = args.dataset_dir / "train.jsonl"
    val_path = args.dataset_dir / "val.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    cfg = AutoConfig.from_pretrained(args.model)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    model_cls = Qwen3_5ForConditionalGeneration if "Qwen3_5" in arch else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = ChessChatDataset(train_path, tokenizer, max_len=args.max_len)
    val_ds = ChessChatDataset(val_path, tokenizer, max_len=args.max_len)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    val_sample_msgs = json.loads(val_path.read_text(encoding="utf-8").splitlines()[0])["messages"]
    model.eval()
    before_sample = generate_sample(model, tokenizer, val_sample_msgs)
    print("\n--- BEFORE TRAINING (Val #1) ---\n", before_sample)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    pre_eval = trainer.evaluate()
    print(f"\nBefore eval_loss: {pre_eval['eval_loss']:.4f} (ppl: {math.exp(pre_eval['eval_loss']):.2f})")

    trainer.train()

    print("\n=== PERPLEXITY BY EPOCH ===")
    print(f"Epoch 0 (Before): eval_loss={pre_eval['eval_loss']:.4f} | perplexity={math.exp(pre_eval['eval_loss']):.2f}")
    for entry in trainer.state.log_history:
        if "eval_loss" in entry:
            ep = entry.get("epoch", "?")
            el = entry["eval_loss"]
            print(f"Epoch {ep}: eval_loss={el:.4f} | perplexity={math.exp(el):.2f}")

    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    model.eval()
    after_sample = generate_sample(model, tokenizer, val_sample_msgs)
    print("\n--- AFTER TRAINING (Val #1) ---\n", after_sample)
    print("\n--- TEACHER TARGET (Val #1) ---\n", val_sample_msgs[-1]["content"])


if __name__ == "__main__":
    main()
