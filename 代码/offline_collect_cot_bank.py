#!/usr/bin/env python3
"""Offline: build scored multi-node CoT bank for RCTS-style distillation.

v1 smoke source = weak_mc traces (4 expert nodes / question).
Schema supports R rounds per role for future live VL collection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from expert_context_mcts import EXPERT_ORDER, experts_from_trace_steps

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
DEFAULT_TRACES = [
    ROOT
    / "rl_training/prm/results/weak_mc_20261120_193405/by_dataset/pmcvqa/traces_weak_mc.jsonl",
    ROOT
    / "rl_training/prm/results/weak_mc_20261120_193405/by_dataset/medx/traces_weak_mc.jsonl",
    ROOT
    / "rl_training/prm/results/weak_mc_20261120_193405/by_dataset/mmmu/traces_weak_mc.jsonl",
    ROOT
    / "rl_training/prm/results/weak_mc_20261120_193405/by_dataset/omnimedvqa/traces_weak_mc.jsonl",
]


def score_node(
    answer: str,
    gold: str,
    confidence: float,
    majority: Optional[str] = None,
) -> float:
    ans = (answer or "").upper()[:1]
    g = (gold or "").upper()[:1]
    conf = max(0.0, min(1.0, float(confidence or 0.0)))
    correct = 1.0 if ans and g and ans == g else 0.0
    agree = 1.0 if majority and ans == majority else 0.0
    # outcome-heavy; process terms secondary
    return 0.7 * correct + 0.2 * conf + 0.1 * agree


def options_block(opts: Dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted((opts or {}).items()))


def retrieval_text(question: str, options: Dict[str, str], role: str, cot: str, answer: str) -> str:
    return (
        f"Q: {question}\n{options_block(options)}\n"
        f"[{role}] {cot}\nAnswer: {answer}"
    ).strip()


def trace_to_docs(tr: Dict[str, Any], min_score: float) -> List[Dict[str, Any]]:
    gold = str(tr.get("gold") or "").upper()[:1]
    ctxs = experts_from_trace_steps(tr.get("steps") or [])
    if not ctxs:
        return []
    from collections import Counter

    maj = Counter(c.answer for c in ctxs).most_common(1)[0][0]
    docs = []
    # path-level doc: full 4-expert chain
    rounds = []
    for c in ctxs:
        s = score_node(c.answer, gold, c.confidence, maj)
        rounds.append(
            {
                "role": c.expert_id,
                "round": 1,
                "text": c.reason,
                "answer": c.answer,
                "confidence": c.confidence,
                "score": s,
            }
        )
    path_score = sum(r["score"] for r in rounds) / max(1, len(rounds))
    if path_score >= min_score:
        cot_join = "\n\n".join(
            f"[{r['role']} r{r['round']}] {r['text'][:500]}\n→ {r['answer']}" for r in rounds
        )
        docs.append(
            {
                "doc_id": f"{tr.get('dataset')}::{tr.get('q_id')}::path",
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": tr.get("question"),
                "options": tr.get("options") or {},
                "image_path": tr.get("image_path"),
                "gold": gold,
                "doc_type": "path",
                "rounds": rounds,
                "answer": maj,
                "score": path_score,
                "retrieval_text": retrieval_text(
                    str(tr.get("question") or ""),
                    tr.get("options") or {},
                    "quad_path",
                    cot_join,
                    maj,
                ),
            }
        )
    # node-level docs (finer retrieval)
    for c in ctxs:
        s = score_node(c.answer, gold, c.confidence, maj)
        if s < min_score:
            continue
        docs.append(
            {
                "doc_id": f"{tr.get('dataset')}::{tr.get('q_id')}::{c.expert_id}",
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": tr.get("question"),
                "options": tr.get("options") or {},
                "image_path": tr.get("image_path"),
                "gold": gold,
                "doc_type": "node",
                "role": c.expert_id,
                "rounds": [
                    {
                        "role": c.expert_id,
                        "round": 1,
                        "text": c.reason,
                        "answer": c.answer,
                        "confidence": c.confidence,
                        "score": s,
                    }
                ],
                "answer": c.answer,
                "score": s,
                "retrieval_text": retrieval_text(
                    str(tr.get("question") or ""),
                    tr.get("options") or {},
                    c.expert_id,
                    c.reason,
                    c.answer,
                ),
            }
        )
    return docs


def fewshot_block(doc: Dict[str, Any]) -> str:
    opts = options_block(doc.get("options") or {})
    body = []
    for r in doc.get("rounds") or []:
        body.append(
            f"[{r.get('role')} round {r.get('round')}] (score={r.get('score', 0):.2f})\n"
            f"{(r.get('text') or '')[:400]}\n→ {r.get('answer')}"
        )
    return (
        f"[Retrieved scored CoT | {doc.get('doc_id')} | score={doc.get('score', 0):.2f}]\n"
        f"Q: {doc.get('question')}\n{opts}\n"
        + "\n\n".join(body)
        + f"\nFinal: {doc.get('answer')}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="*", default=[str(p) for p in DEFAULT_TRACES])
    ap.add_argument("--min_score", type=float, default=0.45)
    ap.add_argument("--doc_types", default="path,node", help="path and/or node")
    ap.add_argument("--out", default=str(BRIDGE / "kb" / "cot_bank.jsonl"))
    args = ap.parse_args()
    want = {x.strip() for x in args.doc_types.split(",") if x.strip()}

    docs: List[Dict[str, Any]] = []
    n_tr = 0
    for path in args.traces:
        p = Path(path)
        if not p.is_file():
            print(f"[skip] {p}")
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            tr = json.loads(line)
            n_tr += 1
            for d in trace_to_docs(tr, args.min_score):
                if d.get("doc_type") in want:
                    docs.append(d)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    meta = {
        "n_traces": n_tr,
        "n_docs": len(docs),
        "min_score": args.min_score,
        "doc_types": sorted(want),
        "out": str(out),
        "note": "v1 from weak_mc (1 round/role). Live R=3 collection plugs into same schema.",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
