#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Strict entity-level BIO evaluation.
- STRICT BIO decoding
- STRICT span + type + BIO-inside-span match
- ONLY evaluate 6 predefined entity types
- Still report illegal entity types (not counted in metrics)
"""

from __future__ import annotations
import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict


# ============================================================
# 1. Only evaluate these 6 types
# ============================================================

ENTITY_TYPES = [
    "OCCURRENCE",
    "PROBLEM",
    "TEST",
    "TREATMENT",
    "EVIDENTIAL",
    "CLINICAL_DEPT",
]

ALLOWED_TYPES = set(ENTITY_TYPES)


# ============================================================
# IO
# ============================================================

def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    s = content.lstrip()
    if not s:
        return []

    if s[0] == "[":
        obj = json.loads(content)
        if not isinstance(obj, list):
            raise ValueError("Top-level JSON must be list.")
        return obj

    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            return [obj]
        if isinstance(obj, list):
            return obj
    except json.JSONDecodeError:
        pass

    out = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


# ============================================================
# BIO utils
# ============================================================

@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    etype: str


def split_bio(tag: str) -> Tuple[str, Optional[str]]:
    if tag is None:
        return "O", None
    tag = str(tag).strip()
    if tag == "O":
        return "O", None
    if "-" not in tag:
        return "O", None
    pref, typ = tag.split("-", 1)
    if pref not in ("B", "I"):
        return "O", None
    if not typ:
        return "O", None
    return pref, typ


def bio_to_entities_strict(labels: List[str]) -> List[Entity]:
    ents: List[Entity] = []
    cur_type: Optional[str] = None
    cur_start: Optional[int] = None

    def close(i: int):
        nonlocal cur_type, cur_start
        if cur_type is not None:
            ents.append(Entity(cur_start, i, cur_type))
        cur_type, cur_start = None, None

    for i, t in enumerate(labels):
        pref, typ = split_bio(t)

        if pref == "O" or typ is None:
            close(i)
            continue

        if pref == "B":
            close(i)
            cur_type, cur_start = typ, i
            continue

        if pref == "I":
            if cur_type is None:
                continue
            if typ != cur_type:
                close(i)
                continue

    close(len(labels))
    return ents


# ============================================================
# Normalize for scoring (ONLY 6 types)
# ============================================================

def normalize_to_allowed(labels: List[str]) -> List[str]:
    out = []
    for t in labels:
        pref, typ = split_bio(t)
        if pref == "O" or typ is None:
            out.append("O")
        elif typ not in ALLOWED_TYPES:
            out.append("O")
        else:
            out.append(f"{pref}-{typ}")
    return out


# ============================================================
# Strict scoring (ONLY 6 types count)
# ============================================================

def score_record(gold_labels: List[str], pred_labels: List[str]):
    n = min(len(gold_labels), len(pred_labels))

    gl_raw = [str(x) for x in gold_labels[:n]]
    pl_raw = [str(x) for x in pred_labels[:n]]

    # normalize for scoring
    gl = normalize_to_allowed(gl_raw)
    pl = normalize_to_allowed(pl_raw)

    gold_ents = bio_to_entities_strict(gl)
    pred_ents = bio_to_entities_strict(pl)

    gold_keys = {(e.start, e.end, e.etype) for e in gold_ents}
    pred_keys = {(e.start, e.end, e.etype) for e in pred_ents}

    tp = 0
    matched = set()

    for key in gold_keys:
        if key in pred_keys:
            s, e, _ = key
            if gl[s:e] == pl[s:e]:
                tp += 1
                matched.add(key)

    fp = len(pred_keys - matched)
    fn = len(gold_keys) - tp

    # illegal types (from raw labels)
    illegal_pred_types = set()
    illegal_gold_types = set()

    for t in pl_raw:
        pref, typ = split_bio(t)
        if typ and typ not in ALLOWED_TYPES:
            illegal_pred_types.add(typ)

    for t in gl_raw:
        pref, typ = split_bio(t)
        if typ and typ not in ALLOWED_TYPES:
            illegal_gold_types.add(typ)

    return tp, fp, fn, illegal_gold_types, illegal_pred_types


# ============================================================
# Metrics
# ============================================================

def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",
                    default="/Users/suxinqi/QA/data/BIO_data_process/llm_bio_sentence_dump_llama3-70b-instruct/llm_outputs_with_gold.jsonl")
    ap.add_argument("--tokens_key", default="tokens")
    ap.add_argument("--gold_labels_key", default="gold_labels")
    ap.add_argument("--pred_labels_key", default="pred_labels")
    args = ap.parse_args()

    data = load_json_or_jsonl(args.input)

    total_tp = total_fp = total_fn = 0

    per_type_counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    illegal_pred_global = set()
    illegal_gold_global = set()

    for rec in data:
        gold_labels = rec.get(args.gold_labels_key)
        pred_labels = rec.get(args.pred_labels_key)

        if not isinstance(gold_labels, list) or not isinstance(pred_labels, list):
            continue

        tp, fp, fn, illegal_gold, illegal_pred = score_record(gold_labels, pred_labels)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        illegal_pred_global |= illegal_pred
        illegal_gold_global |= illegal_gold

        # per-type accumulation (only 6 types)
        gl = normalize_to_allowed(gold_labels)
        pl = normalize_to_allowed(pred_labels)

        gold_ents = bio_to_entities_strict(gl)
        pred_ents = bio_to_entities_strict(pl)

        gold_by_type = defaultdict(list)
        pred_by_type = defaultdict(list)

        for e in gold_ents:
            gold_by_type[e.etype].append(e)
        for e in pred_ents:
            pred_by_type[e.etype].append(e)

        for t in ENTITY_TYPES:
            gold_keys = {(e.start, e.end, e.etype) for e in gold_by_type[t]}
            pred_keys = {(e.start, e.end, e.etype) for e in pred_by_type[t]}

            ttp = 0
            matched = set()

            for key in gold_keys:
                if key in pred_keys:
                    s, e, _ = key
                    if gl[s:e] == pl[s:e]:
                        ttp += 1
                        matched.add(key)

            tfp = len(pred_keys - matched)
            tfn = len(gold_keys) - ttp

            per_type_counts[t]["tp"] += ttp
            per_type_counts[t]["fp"] += tfp
            per_type_counts[t]["fn"] += tfn

    # overall micro
    P, R, F1 = prf(total_tp, total_fp, total_fn)

    print("#" * 80)
    print("STRICT entity-level micro scores (ONLY 6 types)")
    print(f"TP={total_tp} FP={total_fp} FN={total_fn}")
    print(f"Precision={P:.4f} Recall={R:.4f} F1={F1:.4f}")

    print("\nPer-type (ONLY 6 types):")
    macro_list = []
    for t in ENTITY_TYPES:
        c = per_type_counts[t]
        p, r, f = prf(c["tp"], c["fp"], c["fn"])
        macro_list.append(f)
        print(f"{t:18s} TP={c['tp']:6d} FP={c['fp']:6d} FN={c['fn']:6d} "
              f"P={p:.4f} R={r:.4f} F1={f:.4f}")

    macro_f1 = sum(macro_list) / len(macro_list)
    print("\nMacro-F1 (fixed 6 types):", f"{macro_f1:.4f}")

    print("\nIllegal GOLD types (not counted):", sorted(illegal_gold_global))
    print("Illegal PRED types (not counted):", sorted(illegal_pred_global))


if __name__ == "__main__":
    main()