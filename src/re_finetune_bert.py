#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune a BERT-style model for RE classification")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing train/dev/test.jsonl and labels.json")
    p.add_argument("--model-name", default="emilyalsentzer/Bio_ClinicalBERT")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def compute_micro_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, none_id: int) -> Dict[str, float]:
    labels = sorted(set(int(x) for x in y_true.tolist()) | set(int(x) for x in y_pred.tolist()))
    pos_labels = [lb for lb in labels if lb != none_id]
    if not pos_labels:
        return {"f1_micro": 0.0, "f1_macro": 0.0}

    tp_sum, fp_sum, fn_sum = 0, 0, 0
    f1s: List[float] = []
    for lb in pos_labels:
        tp = int(((y_true == lb) & (y_pred == lb)).sum())
        fp = int(((y_true != lb) & (y_pred == lb)).sum())
        fn = int(((y_true == lb) & (y_pred != lb)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
    micro_prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
    micro_rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
    micro_f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) if (micro_prec + micro_rec) else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return {"f1_micro": micro_f1, "f1_macro": macro_f1}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labels = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    label2id = {lb: i for i, lb in enumerate(labels)}
    id2label = {i: lb for lb, i in label2id.items()}
    none_label = "No Relations" if "No Relations" in label2id else "No_Relation"
    none_id = label2id.get(none_label, 0)

    ds: DatasetDict = load_dataset(
        "json",
        data_files={
            "train": str(args.data_dir / "train.jsonl"),
            "validation": str(args.data_dir / "dev.jsonl"),
            "test": str(args.data_dir / "test.jsonl"),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    def preprocess(batch: Dict[str, List[str]]) -> Dict[str, List[int]]:
        out = tokenizer(batch["text"], truncation=True, max_length=args.max_length)
        out["labels"] = [label2id[x] for x in batch["label"]]
        return out

    tokenized = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=-1)
        acc = float((y_pred == y_true).mean())
        f1s = compute_micro_macro_f1(y_true, y_pred, none_id)
        return {"accuracy": acc, **f1s}

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        greater_is_better=True,
        report_to=[],
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    val_metrics = trainer.evaluate(tokenized["validation"])
    test_metrics = trainer.evaluate(tokenized["test"])

    trainer.save_model(str(args.output_dir / "best_model"))
    tokenizer.save_pretrained(str(args.output_dir / "best_model"))

    summary = {
        "model_name": args.model_name,
        "data_dir": str(args.data_dir),
        "hyperparameters": {
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "max_length": args.max_length,
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
