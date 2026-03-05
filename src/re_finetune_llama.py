#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


INSTRUCTION_TMPL = """You are a clinical/biomedical relation extraction model.
Given text with entity markers <e1>...</e1> and <e2>...</e2>, output exactly one relation label.
Allowed labels: {labels}
Return only the label."""


@dataclass
class PackedExample:
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune LLaMA-style CausalLM for RE SFT")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with train/dev/test.jsonl and labels.json")
    p.add_argument("--model-name", required=True, help="e.g., meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_train_example(tokenizer, text: str, label: str, label_space: List[str], max_len: int) -> PackedExample:
    instruction = INSTRUCTION_TMPL.format(labels=", ".join(label_space))
    prompt = f"{instruction}\n\nText:\n{text}\n\nAnswer:"
    target = f" {label}"
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    prompt_max = max(1, max_len - len(target_ids))
    prompt_ids = prompt_ids[:prompt_max]
    input_ids = prompt_ids + target_ids
    labels = ([-100] * len(prompt_ids)) + target_ids
    attention = [1] * len(input_ids)

    pad_len = max_len - len(input_ids)
    if pad_len > 0:
        input_ids += [tokenizer.pad_token_id] * pad_len
        attention += [0] * pad_len
        labels += [-100] * pad_len
    else:
        input_ids = input_ids[:max_len]
        attention = attention[:max_len]
        labels = labels[:max_len]
    return PackedExample(input_ids=input_ids, attention_mask=attention, labels=labels)


def normalize_prediction(raw: str, labels: List[str], none_label: str) -> str:
    txt = raw.strip()
    for lb in sorted(labels, key=len, reverse=True):
        if re.search(rf"\b{re.escape(lb)}\b", txt, flags=re.IGNORECASE):
            return lb
    return none_label


def compute_micro_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, none_id: int) -> Dict[str, float]:
    labels = sorted(set(int(x) for x in y_true.tolist()) | set(int(x) for x in y_pred.tolist()))
    pos_labels = [lb for lb in labels if lb != none_id]
    if not pos_labels:
        return {"f1_micro": 0.0, "f1_macro": 0.0}
    tp_sum, fp_sum, fn_sum = 0, 0, 0
    per_f1 = []
    for lb in pos_labels:
        tp = int(((y_true == lb) & (y_pred == lb)).sum())
        fp = int(((y_true != lb) & (y_pred == lb)).sum())
        fn = int(((y_true == lb) & (y_pred != lb)).sum())
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_f1.append(f1)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
    p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
    r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
    return {
        "f1_micro": 2 * p * r / (p + r) if (p + r) else 0.0,
        "f1_macro": float(np.mean(per_f1)) if per_f1 else 0.0,
    }


def evaluate_generation(model, tokenizer, ds_split, labels: List[str], none_label: str, max_new_tokens: int = 10) -> Dict[str, float]:
    label2id = {lb: i for i, lb in enumerate(labels)}
    y_true, y_pred = [], []
    model.eval()
    instruction = INSTRUCTION_TMPL.format(labels=", ".join(labels))
    for ex in ds_split:
        prompt = f"{instruction}\n\nText:\n{ex['text']}\n\nAnswer:"
        toks = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**toks, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        gen = out[0][toks["input_ids"].shape[1] :]
        pred_text = tokenizer.decode(gen, skip_special_tokens=True)
        pred = normalize_prediction(pred_text, labels, none_label)
        y_true.append(label2id[ex["label"]])
        y_pred.append(label2id[pred])
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    none_id = label2id[none_label]
    acc = float((y_true_arr == y_pred_arr).mean())
    f1s = compute_micro_macro_f1(y_true_arr, y_pred_arr, none_id)
    return {"accuracy": acc, **f1s}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labels: List[str] = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    none_label = "No Relations" if "No Relations" in labels else "No_Relation"

    raw = load_dataset(
        "json",
        data_files={
            "train": str(args.data_dir / "train.jsonl"),
            "validation": str(args.data_dir / "dev.jsonl"),
            "test": str(args.data_dir / "test.jsonl"),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def tok_fn(batch):
        packed = [build_train_example(tokenizer, t, l, labels, args.max_length) for t, l in zip(batch["text"], batch["label"])]
        return {
            "input_ids": [x.input_ids for x in packed],
            "attention_mask": [x.attention_mask for x in packed],
            "labels": [x.labels for x in packed],
        }

    train_tok = raw["train"].map(tok_fn, batched=True, remove_columns=raw["train"].column_names)
    val_tok = raw["validation"].map(tok_fn, batched=True, remove_columns=raw["validation"].column_names)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False

    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=False,
        report_to=[],
        gradient_checkpointing=True,
        bf16=torch.cuda.is_available(),
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "best_model"))
    tokenizer.save_pretrained(str(args.output_dir / "best_model"))

    val_metrics = evaluate_generation(model, tokenizer, raw["validation"], labels, none_label)
    test_metrics = evaluate_generation(model, tokenizer, raw["test"], labels, none_label)
    summary = {
        "model_name": args.model_name,
        "data_dir": str(args.data_dir),
        "hyperparameters": {
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "max_length": args.max_length,
            "padding_side": tokenizer.padding_side,
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
