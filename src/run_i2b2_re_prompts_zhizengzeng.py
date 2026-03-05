#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

RELATIONS = ["TrIP", "TrWP", "TrCP", "TrAP", "TrNAP", "TeRP", "TeCP", "PIP", "No Relations"]
PAIR_RELATIONS = ["TrIP", "TrWP", "TrCP", "TrAP", "TrNAP", "TeRP", "TeCP", "PIP"]
SOURCE_TO_RELATIONS = {
    "treatment": ["TrIP", "TrWP", "TrCP", "TrAP", "TrNAP"],
    "test": ["TeRP", "TeCP"],
    "problem": ["PIP"],
}


APPENDIX_B51 = """In the clinical text, your goal is to determine connections between medical problems, treatments, and tests.
The markers @problem$, @test$, and @treatment$ are used to tag these entities in the text.
Categorize the relation between two entities as one of the following options:
Treatment improves medical problem (TrIP)
Treatment worsens medical problem (TrWP)
Treatment causes medical problem (TrCP)
Treatment is administered for medical problem (TrAP)
Treatment is not administered because of medical problem (TrNAP)
Test reveals medical problem (TeRP)
Test conducted to investigate medical problem (TeCP)
Medical problem indicates medical problem (PIP)
No Relations
Return one label only: TrIP, TrWP, TrCP, TrAP, TrNAP, TeRP, TeCP, PIP, or No Relations."""

APPENDIX_B52 = """In the clinical text, your goal is to identify entities related to a given entity through a specific relation.
The markers @problem$, @test$, and @treatment$ are used to tag these entities in the text.
The relations between entities can be one of the following:
Treatment improves medical problem (TrIP)
Treatment worsens medical problem (TrWP)
Treatment causes medical problem (TrCP)
Treatment is administered for medical problem (TrAP)
Treatment is not administered because of medical problem (TrNAP)
Test reveals medical problem (TeRP)
Test conducted to investigate medical problem (TeCP)
Medical problem indicates medical problem (PIP)
No Relations
Return JSON only: {"entities": ["medical_problem_1", "medical_problem_2"]}. Use [] when none."""

APPENDIX_B53 = """In the clinical text, your goal is to extract all entity pairs that have a specific relation.
The markers @problem$, @test$, and @treatment$ may be used to tag entities in the text, but you need to identify the entities involved in the given relation.
The relations between entities can be one of the following:
Treatment improves medical problem (TrIP)
Treatment worsens medical problem (TrWP)
Treatment causes medical problem (TrCP)
Treatment is administered for medical problem (TrAP)
Treatment is not administered because of medical problem (TrNAP)
Test reveals medical problem (TeRP)
Test conducted to investigate medical problem (TeCP)
Medical problem indicates medical problem (PIP)
No Relations
Return JSON only: {"pairs": [["entity_a", "entity_b"], ["entity_c", "entity_d"]]}. Use [] when none."""


@dataclass(frozen=True)
class Concept:
    doc_id: str
    line: int
    start: int
    end: int
    etype: str
    text: str

    @property
    def key(self) -> Tuple[int, int, int, str]:
        return (self.line, self.start, self.end, self.etype)


@dataclass(frozen=True)
class Relation:
    head: Concept
    label: str
    tail: Concept


CON_RE = re.compile(
    r'^c="(?P<text>.*?)"\s+(?P<l1>\d+):(?P<s>\d+)\s+(?P<l2>\d+):(?P<e>\d+)\|\|t="(?P<t>[a-z_]+)"$',
    re.IGNORECASE,
)
REL_RE = re.compile(
    r'^c="(?P<h_text>.*?)"\s+(?P<h_l1>\d+):(?P<h_s>\d+)\s+(?P<h_l2>\d+):(?P<h_e>\d+)'
    r'\|\|r="(?P<rel>[A-Za-z]+)"\|\|c="(?P<t_text>.*?)"\s+'
    r'(?P<t_l1>\d+):(?P<t_s>\d+)\s+(?P<t_l2>\d+):(?P<t_e>\d+)$'
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run i2b2 relation prompts through Zhizengzeng")
    p.add_argument("--test-dir", default="2010 i2b2/test_data")
    p.add_argument("--concept-dir", default="2010 i2b2/reference_standard_for_test_data/concepts")
    p.add_argument("--rel-dir", default="2010 i2b2/reference_standard_for_test_data/rel")
    p.add_argument("--output-dir", default="outputs/zhizengzeng_re")
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--base-url", default=os.getenv("ZHIZENGZENG_BASE_URL", "https://api.zhizengzeng.com/v1"))
    p.add_argument("--api-key-env", default="ZHIZENGZENG_API_KEY")
    p.add_argument("--max-docs", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--sleep-seconds", type=float, default=0.2)
    p.add_argument("--max-retries", type=int, default=3)
    return p.parse_args()


def read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def parse_concepts(doc_id: str, path: Path) -> List[Concept]:
    out: List[Concept] = []
    for line in read_lines(path):
        m = CON_RE.match(line.strip())
        if not m:
            continue
        l1, l2 = int(m.group("l1")), int(m.group("l2"))
        if l1 != l2:
            continue
        out.append(
            Concept(
                doc_id=doc_id,
                line=l1,
                start=int(m.group("s")),
                end=int(m.group("e")),
                etype=m.group("t").lower(),
                text=m.group("text").strip(),
            )
        )
    return out


def parse_relations(path: Path, concept_by_key: Dict[Tuple[int, int, int, str], Concept]) -> List[Relation]:
    out: List[Relation] = []
    for raw in read_lines(path):
        m = REL_RE.match(raw.strip())
        if not m:
            continue
        h_key_candidates = [
            (int(m.group("h_l1")), int(m.group("h_s")), int(m.group("h_e")), "treatment"),
            (int(m.group("h_l1")), int(m.group("h_s")), int(m.group("h_e")), "test"),
            (int(m.group("h_l1")), int(m.group("h_s")), int(m.group("h_e")), "problem"),
        ]
        t_key = (int(m.group("t_l1")), int(m.group("t_s")), int(m.group("t_e")), "problem")
        head = None
        for h_key in h_key_candidates:
            if h_key in concept_by_key:
                head = concept_by_key[h_key]
                break
        tail = concept_by_key.get(t_key)
        if head is None or tail is None:
            continue
        out.append(Relation(head=head, label=m.group("rel"), tail=tail))
    return out


def mark_line(tokens: List[str], marks: Sequence[Tuple[Concept, str]]) -> str:
    # Replace mentions with marker tokens based on i2b2 token indices.
    idx_to_marker: Dict[int, Tuple[int, str]] = {}
    for c, marker in sorted(marks, key=lambda x: x[0].start, reverse=True):
        idx_to_marker[c.start] = (c.end, marker)
    result: List[str] = []
    i = 0
    while i < len(tokens):
        if i in idx_to_marker:
            end, marker = idx_to_marker[i]
            result.append(marker)
            i = end + 1
        else:
            result.append(tokens[i])
            i += 1
    return " ".join(result)


def parse_label(text: str) -> str:
    clean = text.strip()
    for r in RELATIONS:
        if re.search(rf"\b{re.escape(r)}\b", clean, flags=re.IGNORECASE):
            return r
    if re.search(r"\bno\s+relations?\b", clean, flags=re.IGNORECASE):
        return "No Relations"
    return "No Relations"


def parse_json_entities(text: str, key: str) -> List[str]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return []
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
    value = obj.get(key, [])
    if not isinstance(value, list):
        return []
    out: List[str] = []
    for item in value:
        if isinstance(item, str):
            out.append(item.strip().lower())
        elif isinstance(item, list):
            out.append("||".join(str(x).strip().lower() for x in item))
    return out


def macro_f1(gold: List[str], pred: List[str], labels: List[str]) -> float:
    f1s: List[float] = []
    for lb in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lb and p == lb)
        fp = sum(1 for g, p in zip(gold, pred) if g != lb and p == lb)
        fn = sum(1 for g, p in zip(gold, pred) if g == lb and p != lb)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def run_chat(client, model: str, sys_prompt: str, user_prompt: str, temperature: float, max_retries: int) -> str:
    err = None
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.0)
    raise RuntimeError(f"API failed after retries: {err}")


def normalize_pair(a: str, b: str) -> str:
    return f"{a.strip().lower()}||{b.strip().lower()}"


def main() -> None:
    args = parse_args()
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("Missing dependency: openai. Install with `pip install openai`.") from e

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise ValueError(f"Missing API key in ${args.api_key_env}")

    test_dir = Path(args.test_dir)
    concept_dir = Path(args.concept_dir)
    rel_dir = Path(args.rel_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=args.base_url, api_key=api_key)
    doc_ids = sorted(p.stem for p in test_dir.glob("*.txt"))
    if args.max_docs > 0:
        doc_ids = doc_ids[: args.max_docs]

    b51_gold: List[str] = []
    b51_pred: List[str] = []
    b52_hits = 0
    b52_total = 0
    b53_hits = 0
    b53_total = 0
    records = []

    for doc_id in doc_ids:
        lines = read_lines(test_dir / f"{doc_id}.txt")
        concepts = parse_concepts(doc_id, concept_dir / f"{doc_id}.con")
        concept_by_key = {c.key: c for c in concepts}
        relations = parse_relations(rel_dir / f"{doc_id}.rel", concept_by_key)
        rel_lookup = {(r.head.key, r.tail.key): r.label for r in relations}
        by_line: Dict[int, List[Concept]] = {}
        for c in concepts:
            by_line.setdefault(c.line, []).append(c)

        for line_id, ents in by_line.items():
            if not (0 <= line_id - 1 < len(lines)):
                continue
            toks = lines[line_id - 1].split()
            problems = [e for e in ents if e.etype == "problem"]
            tests = [e for e in ents if e.etype == "test"]
            treatments = [e for e in ents if e.etype == "treatment"]

            candidates: List[Tuple[Concept, Concept]] = []
            for h in treatments:
                for t in problems:
                    candidates.append((h, t))
            for h in tests:
                for t in problems:
                    candidates.append((h, t))
            for h in problems:
                for t in problems:
                    if h.key != t.key:
                        candidates.append((h, t))

            for head, tail in candidates:
                input_text = mark_line(
                    toks,
                    [(head, f"@{head.etype}$"), (tail, f"@{tail.etype}$")],
                )
                out = run_chat(
                    client,
                    args.model,
                    APPENDIX_B51,
                    f"Input:\n{input_text}\nOutput:",
                    args.temperature,
                    args.max_retries,
                )
                pred = parse_label(out)
                gold = rel_lookup.get((head.key, tail.key), "No Relations")
                b51_gold.append(gold)
                b51_pred.append(pred)

                records.append(
                    {
                        "doc_id": doc_id,
                        "line": line_id,
                        "prompt": "B5.1_E+E_to_R",
                        "input": input_text,
                        "gold": gold,
                        "pred": pred,
                        "raw_output": out,
                    }
                )
                time.sleep(args.sleep_seconds)

            for source in treatments + tests + problems:
                for rel in SOURCE_TO_RELATIONS[source.etype]:
                    input_text = mark_line(toks, [(source, f"@{source.etype}$")])
                    query = f"Find any medical problem that has relation {rel} with the @{source.etype}$."
                    out = run_chat(
                        client,
                        args.model,
                        APPENDIX_B52,
                        f"Input:\n{input_text}\n{query}\nOutput:",
                        args.temperature,
                        args.max_retries,
                    )
                    pred_entities = set(parse_json_entities(out, "entities"))
                    gold_entities = {
                        r.tail.text.strip().lower()
                        for r in relations
                        if r.head.key == source.key and r.label == rel
                    }
                    b52_hits += int(pred_entities == gold_entities)
                    b52_total += 1
                    records.append(
                        {
                            "doc_id": doc_id,
                            "line": line_id,
                            "prompt": "B5.2_E+R_to_E",
                            "input": input_text,
                            "query_relation": rel,
                            "gold_entities": sorted(gold_entities),
                            "pred_entities": sorted(pred_entities),
                            "raw_output": out,
                        }
                    )
                    time.sleep(args.sleep_seconds)

            for rel in PAIR_RELATIONS:
                out = run_chat(
                    client,
                    args.model,
                    APPENDIX_B53,
                    (
                        "Input:\n"
                        f"{lines[line_id - 1]}\n"
                        f"Find all instances where relation = {rel}.\nOutput:"
                    ),
                    args.temperature,
                    args.max_retries,
                )
                pred_pairs_raw = parse_json_entities(out, "pairs")
                pred_pairs = set()
                for x in pred_pairs_raw:
                    parts = x.split("||")
                    if len(parts) == 2:
                        pred_pairs.add(normalize_pair(parts[0], parts[1]))

                gold_pairs = {
                    normalize_pair(r.head.text, r.tail.text)
                    for r in relations
                    if r.label == rel and r.head.line == line_id and r.tail.line == line_id
                }
                b53_hits += int(pred_pairs == gold_pairs)
                b53_total += 1
                records.append(
                    {
                        "doc_id": doc_id,
                        "line": line_id,
                        "prompt": "B5.3_R_to_E+E",
                        "query_relation": rel,
                        "gold_pairs": sorted(gold_pairs),
                        "pred_pairs": sorted(pred_pairs),
                        "raw_output": out,
                    }
                )
                time.sleep(args.sleep_seconds)

    metrics = {
        "docs_used": len(doc_ids),
        "B5.1_macro_f1": macro_f1(b51_gold, b51_pred, RELATIONS),
        "B5.1_n": len(b51_gold),
        "B5.2_accuracy": (b52_hits / b52_total) if b52_total else 0.0,
        "B5.2_n": b52_total,
        "B5.3_accuracy": (b53_hits / b53_total) if b53_total else 0.0,
        "B5.3_n": b53_total,
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps(metrics, indent=2))
    print(f"Saved: {out_dir / 'metrics.json'}")
    print(f"Saved: {out_dir / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
