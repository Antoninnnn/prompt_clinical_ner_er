#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect RE fine-tuning metrics into Table-2 style outputs")
    p.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "re_table2",
        help="Directory containing per-run subdirs with metrics.json",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "re_table2_summary",
    )
    p.add_argument(
        "--metric-key",
        default="f1_micro",
        choices=["f1_micro", "f1_macro", "accuracy"],
        help="Metric shown in summary table",
    )
    return p.parse_args()


def detect_dataset(path_text: str) -> str:
    low = path_text.lower()
    if "i2b2" in low:
        return "i2b2"
    if "biored" in low:
        return "BioRED"
    return "unknown"


def detect_model(model_name: str) -> str:
    low = model_name.lower()
    if "bio_clinicalbert" in low or "bioclinicalbert" in low:
        return "Bio ClinicalBERT"
    if "llama-3.2-1b" in low:
        return "Llama-3.2-1B-Instruct"
    if "llama-3.2-3b" in low:
        return "Llama-3.2-3B-Instruct"
    return model_name


def read_metrics(metrics_path: Path) -> Dict:
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def to_markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return "No rows."
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metric_files = sorted(args.results_root.glob("*/metrics.json"))
    if not metric_files:
        print(f"No metrics found in: {args.results_root}")
        return

    rows_long: List[Dict[str, str]] = []
    pivot: Dict[Tuple[str, str], str] = {}
    model_order = ["Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct", "Bio ClinicalBERT"]
    dataset_order = ["i2b2", "BioRED"]

    for mp in metric_files:
        data = read_metrics(mp)
        model = detect_model(str(data.get("model_name", mp.parent.name)))
        dataset = detect_dataset(str(data.get("data_dir", mp.parent.name)))
        tm = data.get("test_metrics", {})
        metric_val = tm.get(args.metric_key)
        if metric_val is None:
            continue
        metric_pct = f"{100.0 * float(metric_val):.2f}"
        pivot[(dataset, model)] = metric_pct
        rows_long.append(
            {
                "run_dir": str(mp.parent),
                "dataset": dataset,
                "model": model,
                "metric_key": args.metric_key,
                "metric_value_pct": metric_pct,
                "test_accuracy": f"{100.0 * float(tm.get('accuracy', 0.0)):.2f}",
                "test_f1_micro": f"{100.0 * float(tm.get('f1_micro', 0.0)):.2f}",
                "test_f1_macro": f"{100.0 * float(tm.get('f1_macro', 0.0)):.2f}",
            }
        )

    long_csv = args.output_dir / "re_results_long.csv"
    with long_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_dir",
                "dataset",
                "model",
                "metric_key",
                "metric_value_pct",
                "test_accuracy",
                "test_f1_micro",
                "test_f1_macro",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_long)

    table_headers = ["Model", "i2b2 RE", "BioRED RE"]
    table_rows: List[List[str]] = []
    for model in model_order:
        i2b2 = pivot.get(("i2b2", model), "NA")
        biored = pivot.get(("BioRED", model), "NA")
        table_rows.append([model, i2b2, biored])

    summary_csv = args.output_dir / "re_table2_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(table_headers)
        writer.writerows(table_rows)

    md = []
    md.append(f"# RE Table-2 Style Summary ({args.metric_key})")
    md.append("")
    md.append(to_markdown_table(table_headers, table_rows))
    md.append("")
    md.append("Values are percentages from `test_metrics`.")
    summary_md = args.output_dir / "re_table2_summary.md"
    summary_md.write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote: {long_csv}")
    print(f"Wrote: {summary_csv}")
    print(f"Wrote: {summary_md}")


if __name__ == "__main__":
    main()
