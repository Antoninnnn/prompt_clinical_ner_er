#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


I2B2_LABELS = ["No Relations", "TrIP", "TrWP", "TrCP", "TrAP", "TrNAP", "TeRP", "TeCP", "PIP"]
I2B2_SOURCE_TYPES = {"treatment", "test", "problem"}
I2B2_ALLOWED_TAIL = {"problem"}
CON_RE = re.compile(
    r'^c="(?P<text>.*?)"\s+(?P<l1>\d+):(?P<s>\d+)\s+(?P<l2>\d+):(?P<e>\d+)\|\|t="(?P<t>[a-z_]+)"$',
    re.IGNORECASE,
)
REL_RE = re.compile(
    r'^c="(?P<h_text>.*?)"\s+(?P<h_l1>\d+):(?P<h_s>\d+)\s+(?P<h_l2>\d+):(?P<h_e>\d+)'
    r'\|\|r="(?P<rel>[A-Za-z]+)"\|\|c="(?P<t_text>.*?)"\s+'
    r'(?P<t_l1>\d+):(?P<t_s>\d+)\s+(?P<t_l2>\d+):(?P<t_e>\d+)$'
)


@dataclass(frozen=True)
class Mention:
    mention_id: str
    doc_id: str
    etype: str
    text: str
    line: Optional[int]
    tok_start: Optional[int]
    tok_end: Optional[int]
    char_start: Optional[int]
    char_end: Optional[int]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare RE fine-tuning data for i2b2 and BioRED")
    p.add_argument("--dataset", choices=["i2b2", "biored"], required=True)
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "prepared_re")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-ratio", type=float, default=0.1, help="Used only for i2b2 train/dev split")
    return p.parse_args()


def read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def safe_text(text: str) -> str:
    return " ".join(text.strip().split())


def mark_token_line(tokens: List[str], e1_start: int, e1_end: int, e2_start: int, e2_end: int) -> str:
    if e1_start > e2_start:
        (e1_start, e1_end, e2_start, e2_end) = (e2_start, e2_end, e1_start, e1_end)
        flip = True
    else:
        flip = False

    out: List[str] = []
    i = 0
    while i < len(tokens):
        if i == e1_start:
            out.append("<e1>")
            out.extend(tokens[e1_start : e1_end + 1])
            out.append("</e1>")
            i = e1_end + 1
            continue
        if i == e2_start:
            out.append("<e2>")
            out.extend(tokens[e2_start : e2_end + 1])
            out.append("</e2>")
            i = e2_end + 1
            continue
        out.append(tokens[i])
        i += 1

    text = " ".join(out)
    if not flip:
        return text
    return (
        text.replace("<e1>", "<tmp>").replace("</e1>", "</tmp>").replace("<e2>", "<e1>").replace("</e2>", "</e1>")
        .replace("<tmp>", "<e2>")
        .replace("</tmp>", "</e2>")
    )


def mark_char_context(full_text: str, m1: Mention, m2: Mention, window: int = 220) -> str:
    if m1.char_start is None or m1.char_end is None or m2.char_start is None or m2.char_end is None:
        return safe_text(full_text[:900])
    if m1.char_start > m2.char_start:
        m1, m2 = m2, m1
        flip = True
    else:
        flip = False

    left = max(0, m1.char_start - window)
    right = min(len(full_text), m2.char_end + window)
    seg = full_text[left:right]
    s1 = m1.char_start - left
    e1 = m1.char_end - left
    s2 = m2.char_start - left
    e2 = m2.char_end - left

    marked = (
        seg[:s1]
        + "<e1>"
        + seg[s1:e1]
        + "</e1>"
        + seg[e1:s2]
        + "<e2>"
        + seg[s2:e2]
        + "</e2>"
        + seg[e2:]
    )
    marked = safe_text(marked)
    if not flip:
        return marked
    return (
        marked.replace("<e1>", "<tmp>").replace("</e1>", "</tmp>").replace("<e2>", "<e1>").replace("</e2>", "</e1>")
        .replace("<tmp>", "<e2>")
        .replace("</tmp>", "</e2>")
    )


def parse_i2b2_concepts(doc_id: str, path: Path) -> List[Mention]:
    mentions: List[Mention] = []
    for idx, raw in enumerate(read_lines(path)):
        m = CON_RE.match(raw.strip())
        if not m:
            continue
        l1, l2 = int(m.group("l1")), int(m.group("l2"))
        if l1 != l2:
            continue
        mentions.append(
            Mention(
                mention_id=f"{doc_id}:c{idx}",
                doc_id=doc_id,
                etype=m.group("t").lower(),
                text=safe_text(m.group("text")),
                line=l1,
                tok_start=int(m.group("s")),
                tok_end=int(m.group("e")),
                char_start=None,
                char_end=None,
            )
        )
    return mentions


def _build_i2b2_lookup(mentions: Sequence[Mention]) -> Tuple[Dict[Tuple[int, int, int], Mention], Dict[Tuple[int, int, int, str], Mention]]:
    by_span: Dict[Tuple[int, int, int], Mention] = {}
    by_span_text: Dict[Tuple[int, int, int, str], Mention] = {}
    for m in mentions:
        key = (m.line or -1, m.tok_start or -1, m.tok_end or -1)
        by_span[key] = m
        by_span_text[(key[0], key[1], key[2], m.text.lower())] = m
    return by_span, by_span_text


def parse_i2b2_relations(path: Path, mentions: Sequence[Mention]) -> Dict[Tuple[str, str], str]:
    by_span, by_span_text = _build_i2b2_lookup(mentions)
    rels: Dict[Tuple[str, str], str] = {}
    for raw in read_lines(path):
        m = REL_RE.match(raw.strip())
        if not m:
            continue
        hl, hs, he = int(m.group("h_l1")), int(m.group("h_s")), int(m.group("h_e"))
        tl, ts, te = int(m.group("t_l1")), int(m.group("t_s")), int(m.group("t_e"))
        htxt = safe_text(m.group("h_text")).lower()
        ttxt = safe_text(m.group("t_text")).lower()
        head = by_span_text.get((hl, hs, he, htxt)) or by_span.get((hl, hs, he))
        tail = by_span_text.get((tl, ts, te, ttxt)) or by_span.get((tl, ts, te))
        label = m.group("rel")
        if not head or not tail or label not in I2B2_LABELS:
            continue
        rels[(head.mention_id, tail.mention_id)] = label
    return rels


def build_i2b2_instances(txt_path: Path, con_path: Path, rel_path: Path) -> List[dict]:
    doc_id = txt_path.stem
    lines = read_lines(txt_path)
    mentions = parse_i2b2_concepts(doc_id, con_path)
    pos = parse_i2b2_relations(rel_path, mentions)
    by_line: Dict[int, List[Mention]] = defaultdict(list)
    for m in mentions:
        if m.line is not None:
            by_line[m.line].append(m)

    instances: List[dict] = []
    for line_no, mlist in by_line.items():
        if line_no - 1 < 0 or line_no - 1 >= len(lines):
            continue
        tokens = lines[line_no - 1].split()
        for src in mlist:
            for tgt in mlist:
                if src.mention_id == tgt.mention_id:
                    continue
                if src.etype not in I2B2_SOURCE_TYPES or tgt.etype not in I2B2_ALLOWED_TAIL:
                    continue
                if src.tok_start is None or src.tok_end is None or tgt.tok_start is None or tgt.tok_end is None:
                    continue
                if src.tok_end >= len(tokens) or tgt.tok_end >= len(tokens):
                    continue
                if src.tok_start <= tgt.tok_end and tgt.tok_start <= src.tok_end:
                    continue
                text = mark_token_line(tokens, src.tok_start, src.tok_end, tgt.tok_start, tgt.tok_end)
                label = pos.get((src.mention_id, tgt.mention_id), "No Relations")
                instances.append(
                    {
                        "id": f"{doc_id}:{line_no}:{src.mention_id}->{tgt.mention_id}",
                        "dataset": "i2b2",
                        "doc_id": doc_id,
                        "text": text,
                        "label": label,
                        "source_type": src.etype,
                        "target_type": tgt.etype,
                    }
                )
    return instances


def collect_i2b2_docs(base: Path, split: str) -> List[Tuple[Path, Path, Path]]:
    docs: List[Tuple[Path, Path, Path]] = []
    if split == "train":
        for group in ["beth", "partners"]:
            root = base / "2010 i2b2" / "concept_assertion_relation_training_data" / group
            txt_dir = root / "txt"
            con_dir = root / "concept"
            rel_dir = root / "rel"
            for txt_path in sorted(txt_dir.glob("*.txt")):
                stem = txt_path.stem
                con_path = con_dir / f"{stem}.con"
                rel_path = rel_dir / f"{stem}.rel"
                if con_path.exists() and rel_path.exists():
                    docs.append((txt_path, con_path, rel_path))
    elif split == "test":
        root = base / "2010 i2b2"
        txt_dir = root / "test_data"
        ref_dir = root / "reference_standard_for_test_data"
        for txt_path in sorted(txt_dir.glob("*.txt")):
            stem = txt_path.stem
            con_path = ref_dir / "concepts" / f"{stem}.con"
            rel_path = ref_dir / "rel" / f"{stem}.rel"
            if con_path.exists() and rel_path.exists():
                docs.append((txt_path, con_path, rel_path))
    else:
        raise ValueError(split)
    return docs


def prepare_i2b2(base: Path, out_dir: Path, seed: int, dev_ratio: float) -> None:
    train_docs = collect_i2b2_docs(base, "train")
    test_docs = collect_i2b2_docs(base, "test")
    rng = random.Random(seed)
    rng.shuffle(train_docs)
    dev_count = max(1, int(len(train_docs) * dev_ratio))
    dev_docs = train_docs[:dev_count]
    pure_train_docs = train_docs[dev_count:]

    split_to_docs = {"train": pure_train_docs, "dev": dev_docs, "test": test_docs}
    out_dir.mkdir(parents=True, exist_ok=True)

    for split, docs in split_to_docs.items():
        rows: List[dict] = []
        for txt_path, con_path, rel_path in docs:
            rows.extend(build_i2b2_instances(txt_path, con_path, rel_path))
        write_jsonl(out_dir / f"{split}.jsonl", rows)
        print(f"[i2b2] {split}: {len(rows)} instances from {len(docs)} docs")

    (out_dir / "labels.json").write_text(json.dumps(I2B2_LABELS, indent=2), encoding="utf-8")


def build_biored_mentions(doc: dict) -> Tuple[List[Mention], str]:
    full_parts: List[str] = []
    mentions: List[Mention] = []
    for pidx, passage in enumerate(doc.get("passages", [])):
        ptext = passage.get("text", "")
        poffset = int(passage.get("offset", 0))
        full_parts.append(ptext)
        for ann in passage.get("annotations", []):
            infons = ann.get("infons", {})
            etype = infons.get("type", "Unknown")
            ent_id = infons.get("identifier", ann.get("id", f"{doc.get('id')}_ann"))
            locs = ann.get("locations") or []
            if not locs:
                continue
            loc = locs[0]
            start = int(loc.get("offset", poffset))
            length = int(loc.get("length", len(ann.get("text", ""))))
            text = ann.get("text", "")
            mentions.append(
                Mention(
                    mention_id=str(ent_id),
                    doc_id=str(doc.get("id")),
                    etype=str(etype),
                    text=safe_text(text),
                    line=None,
                    tok_start=None,
                    tok_end=None,
                    char_start=start,
                    char_end=start + length,
                )
            )
    full_text = "\n".join(full_parts)
    return mentions, full_text


def build_biored_relations(doc: dict) -> Dict[Tuple[str, str], str]:
    rels: Dict[Tuple[str, str], str] = {}
    for rel in doc.get("relations", []):
        inf = rel.get("infons", {})
        e1 = str(inf.get("entity1", "")).strip()
        e2 = str(inf.get("entity2", "")).strip()
        r = str(inf.get("type", "")).strip()
        if not e1 or not e2 or not r:
            continue
        rels[(e1, e2)] = r
    return rels


def load_biored_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def prepare_biored(base: Path, out_dir: Path) -> None:
    data_dir = base / "BioRED"
    train_raw = load_biored_file(data_dir / "Train.BioC.JSON")
    dev_raw = load_biored_file(data_dir / "Dev.BioC.JSON")
    test_raw = load_biored_file(data_dir / "Test.BioC.JSON")

    positive_type_pairs: set[Tuple[str, str]] = set()
    labels = {"No_Relation"}
    for doc in train_raw.get("documents", []):
        mentions, _ = build_biored_mentions(doc)
        m_by_id: Dict[str, Mention] = {}
        for m in mentions:
            if m.mention_id not in m_by_id:
                m_by_id[m.mention_id] = m
        for (e1, e2), rel in build_biored_relations(doc).items():
            if e1 in m_by_id and e2 in m_by_id:
                positive_type_pairs.add((m_by_id[e1].etype, m_by_id[e2].etype))
                labels.add(rel)

    label_list = ["No_Relation"] + sorted(lb for lb in labels if lb != "No_Relation")

    def build_split(raw: dict) -> List[dict]:
        rows: List[dict] = []
        for doc in raw.get("documents", []):
            mentions, full_text = build_biored_mentions(doc)
            m_by_id: Dict[str, Mention] = {}
            for m in mentions:
                if m.mention_id not in m_by_id:
                    m_by_id[m.mention_id] = m
            ent_ids = sorted(m_by_id.keys())
            rels = build_biored_relations(doc)
            for e1 in ent_ids:
                for e2 in ent_ids:
                    if e1 == e2:
                        continue
                    m1 = m_by_id[e1]
                    m2 = m_by_id[e2]
                    if positive_type_pairs and (m1.etype, m2.etype) not in positive_type_pairs:
                        continue
                    label = rels.get((e1, e2), "No_Relation")
                    rows.append(
                        {
                            "id": f"{doc.get('id')}:{e1}->{e2}",
                            "dataset": "biored",
                            "doc_id": str(doc.get("id")),
                            "text": mark_char_context(full_text, m1, m2),
                            "label": label,
                            "source_type": m1.etype,
                            "target_type": m2.etype,
                        }
                    )
        return rows

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, raw in [("train", train_raw), ("dev", dev_raw), ("test", test_raw)]:
        rows = build_split(raw)
        write_jsonl(out_dir / f"{split}.jsonl", rows)
        print(f"[BioRED] {split}: {len(rows)} instances")
    (out_dir / "labels.json").write_text(json.dumps(label_list, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir / args.dataset
    if args.dataset == "i2b2":
        prepare_i2b2(args.project_root, out_dir, args.seed, args.dev_ratio)
    else:
        prepare_biored(args.project_root, out_dir)
    print(f"Saved prepared data to: {out_dir}")


if __name__ == "__main__":
    main()
