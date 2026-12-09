#!/usr/bin/env python3
"""RCTS-style offline CoT collection: GIVE ANSWER FIRST, then 4 experts write CoTs.

Aligned with RCTS-RAG `get_CoT_VQA_v1`:
  system: "thought process based on the answer"
  user:   Question + Answer → step-by-step rationale that leads to that answer

Unlike collect_live_cot_4x3.py (experts independently predict answers), here every
expert's answer is fixed to the provided target (default=gold). Only the reasoning
text is generated. This yields cleaner positive CoT bank docs for retrieval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))

from offline_collect_cot_bank import options_block, retrieval_text, score_node  # noqa: E402
from expert_context_mcts import EXPERT_ORDER  # noqa: E402
from collect_live_cot_4x3 import (  # noqa: E402
    DEFAULT_TRACES,
    done_qids,
    load_questions_from_traces,
)

ROLE_HINT = {
    "global": "Global Expert — overall layout / macro pattern only",
    "local": "Local Expert — fine local detail / boundaries only",
    "crossregion": "Cross-region Expert — compare regions / symmetry only",
    "clinical": "Clinical Expert — diagnosis / clinical meaning only",
}


def answer_conditioned_prompt(question: str, options_text: str, answer: str) -> str:
    """RCTS get_CoT_VQA_v1 adapted to four role-specific rationales."""
    ans = answer.upper()[:1]
    return (
        "You are a medical imaging coordinator. The CORRECT answer is already known.\n"
        "Simulate FOUR experts. Each must look at the attached image and write a "
        "detailed rationale that LOGICALLY LEADS TO the given answer from their role.\n"
        "Do NOT propose a different answer. Every expert's \"answer\" field MUST be "
        f"exactly \"{ans}\".\n\n"
        "Roles:\n"
        "- global: overall layout / macro pattern (no fine detail / clinical jargon dump)\n"
        "- local: local detail / boundaries (no global / clinical)\n"
        "- crossregion: compare regions / symmetry\n"
        "- clinical: diagnosis / clinical meaning grounded in image+history\n\n"
        "Output STRICT JSON only:\n"
        "{\n"
        f'  "global": {{"answer":"{ans}","confidence":0.0-1.0,"reason":"...>=40 words..."}},\n'
        f'  "local": {{"answer":"{ans}","confidence":0.0-1.0,"reason":"..."}},\n'
        f'  "crossregion": {{"answer":"{ans}","confidence":0.0-1.0,"reason":"..."}},\n'
        f'  "clinical": {{"answer":"{ans}","confidence":0.0-1.0,"reason":"..."}}\n'
        "}\n\n"
        f"[Question]\n{question}\n\n[Options]\n{options_text}\n\n"
        f"[Answer]\n{ans}\n\n"
        "System: Describe the thought process step-by-step so each step logically "
        "leads to the final answer. Let's think step by step.\n"
    )


def refine_answer_conditioned_prompt(
    question: str,
    options_text: str,
    answer: str,
    prev: Dict[str, Dict[str, Any]],
    round_idx: int,
) -> str:
    ans = answer.upper()[:1]
    blocks = []
    for role in EXPERT_ORDER:
        p = prev.get(role) or {}
        blocks.append(
            f"[{role}] prev_conf={p.get('confidence')}\n"
            f"prev_reason: {(p.get('reason') or '')[:500]}"
        )
    return (
        f"Round {round_idx}: each expert must CRITIQUE & DEEPEN their own previous "
        f"rationale from their role only, still leading to answer {ans}.\n"
        "Do not copy previous text. Add new visual evidence from the image.\n"
        f'Every \"answer\" field MUST remain \"{ans}\". Output STRICT JSON.\n\n'
        f"[Question]\n{question}\n\n[Options]\n{options_text}\n\n"
        f"[Answer]\n{ans}\n\n"
        "[Previous round]\n" + "\n\n".join(blocks) + "\n"
    )


def parse_experts_force_answer(
    data: Dict[str, Any], forced: str
) -> Dict[str, Dict[str, Any]]:
    forced = forced.upper()[:1]
    out: Dict[str, Dict[str, Any]] = {}
    for role in EXPERT_ORDER:
        info = data.get(role) or {}
        if not isinstance(info, dict):
            continue
        try:
            conf = float(info.get("confidence") or 0.7)
        except (TypeError, ValueError):
            conf = 0.7
        conf = max(0.0, min(1.0, conf))
        reason = str(info.get("reason") or "").strip()
        if reason:
            out[role] = {"answer": forced, "confidence": conf, "reason": reason}
    return out


def call_round(
    rpm,
    prompt: str,
    image_b64: str,
    model: str,
    temperature: float,
    max_tokens: int,
    forced_answer: str,
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    resp = rpm.call_ollama(
        prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        images=[image_b64],
    )
    data = rpm.extract_json_from_text(resp) or {}
    experts = parse_experts_force_answer(
        data if isinstance(data, dict) else {}, forced_answer
    )
    return experts, resp or ""


def collect_one(
    rpm,
    q: Dict[str, Any],
    *,
    model: str,
    rounds: int,
    temperature: float,
    max_tokens: int,
    answer_source: str = "gold",
) -> Optional[Dict[str, Any]]:
    dataset = str(q.get("dataset") or "")
    if dataset not in rpm.DATASET_CONFIG:
        print(f"[skip] unknown dataset {dataset}", flush=True)
        return None
    conf = rpm.DATASET_CONFIG[dataset]
    try:
        img_path = rpm.resolve_image_path(conf, str(q.get("image_path") or ""))
        image_b64 = rpm.encode_image_to_base64(str(img_path))
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] image {q.get('q_id')}: {exc}", flush=True)
        return None

    question = str(q.get("question") or "")
    opts = q.get("options") or {}
    options_text = options_block(opts)
    gold = str(q.get("gold") or "").upper()[:1]
    if answer_source == "gold":
        target = gold
    else:
        target = str(q.get("target_answer") or gold).upper()[:1]
    if not target:
        print(f"[skip] no target answer for {q.get('q_id')}", flush=True)
        return None

    by_round: List[Dict[str, Dict[str, Any]]] = []
    raw_rounds: List[str] = []
    prev: Dict[str, Dict[str, Any]] = {}
    t0 = time.time()
    for r in range(1, rounds + 1):
        prompt = (
            answer_conditioned_prompt(question, options_text, target)
            if r == 1
            else refine_answer_conditioned_prompt(
                question, options_text, target, prev, r
            )
        )
        experts, raw = call_round(
            rpm, prompt, image_b64, model, temperature, max_tokens, target
        )
        if not experts and prev:
            experts = prev
        by_round.append(experts)
        raw_rounds.append(raw[:2000])
        prev = experts or prev
        print(
            f"  r{r}: target={target} | "
            + ", ".join(
                f"{k}:{'ok' if experts.get(k) else 'MISS'}" for k in EXPERT_ORDER
            ),
            flush=True,
        )

    node_rounds: List[Dict[str, Any]] = []
    for r_idx, experts in enumerate(by_round, 1):
        for role in EXPERT_ORDER:
            e = experts.get(role) or {}
            if not e:
                continue
            node_rounds.append(
                {
                    "role": role,
                    "round": r_idx,
                    "text": e.get("reason") or "",
                    "answer": target,  # forced
                    "confidence": float(e.get("confidence") or 0.7),
                }
            )

    for nr in node_rounds:
        # answer==gold by construction when answer_source=gold
        nr["score"] = score_node(nr["answer"], gold, nr["confidence"], majority=target)

    return {
        "q_id": q.get("q_id"),
        "dataset": dataset,
        "image_path": q.get("image_path"),
        "question": question,
        "options": opts,
        "gold": gold,
        "target_answer": target,
        "model": model,
        "n_rounds": rounds,
        "rounds": node_rounds,
        "majority": target,
        "elapsed_sec": round(time.time() - t0, 1),
        "raw_preview": raw_rounds,
        "source": "rcts_answer_conditioned",
        "answer_source": answer_source,
    }


def traces_to_docs(tr: Dict[str, Any], min_score: float) -> List[Dict[str, Any]]:
    gold = str(tr.get("gold") or "").upper()[:1]
    target = str(tr.get("target_answer") or gold).upper()[:1]
    rounds = list(tr.get("rounds") or [])
    if not rounds:
        return []
    docs: List[Dict[str, Any]] = []
    path_score = sum(float(r.get("score") or 0) for r in rounds) / max(1, len(rounds))
    if path_score >= min_score:
        cot_join = "\n\n".join(
            f"[{r.get('role')} r{r.get('round')}] {(r.get('text') or '')[:500]}\n→ {r.get('answer')}"
            for r in rounds
        )
        docs.append(
            {
                "doc_id": f"{tr.get('dataset')}::{tr.get('q_id')}::ans_path",
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": tr.get("question"),
                "options": tr.get("options") or {},
                "image_path": tr.get("image_path"),
                "gold": gold,
                "doc_type": "path",
                "rounds": rounds,
                "answer": target,
                "score": path_score,
                "retrieval_text": retrieval_text(
                    str(tr.get("question") or ""),
                    tr.get("options") or {},
                    "rcts_ans_path",
                    cot_join,
                    target,
                ),
                "source": "rcts_answer_conditioned",
            }
        )
    for r in rounds:
        s = float(r.get("score") or 0)
        if s < min_score:
            continue
        role = r.get("role")
        rnd = r.get("round")
        docs.append(
            {
                "doc_id": f"{tr.get('dataset')}::{tr.get('q_id')}::{role}_r{rnd}_ans",
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": tr.get("question"),
                "options": tr.get("options") or {},
                "image_path": tr.get("image_path"),
                "gold": gold,
                "doc_type": "node",
                "role": role,
                "rounds": [r],
                "answer": r.get("answer"),
                "score": s,
                "retrieval_text": retrieval_text(
                    str(tr.get("question") or ""),
                    tr.get("options") or {},
                    str(role),
                    str(r.get("text") or ""),
                    str(r.get("answer") or ""),
                ),
                "source": "rcts_answer_conditioned",
            }
        )
    return docs


def export_bank(traces_path: Path, bank_path: Path, min_score: float) -> Dict[str, Any]:
    docs: List[Dict[str, Any]] = []
    n_tr = 0
    for line in traces_path.read_text().splitlines():
        if not line.strip():
            continue
        tr = json.loads(line)
        n_tr += 1
        docs.extend(traces_to_docs(tr, min_score))
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    with bank_path.open("w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    meta = {
        "n_traces": n_tr,
        "n_docs": len(docs),
        "min_score": min_score,
        "source": "rcts_answer_conditioned",
        "traces": str(traces_path),
        "out": str(bank_path),
    }
    bank_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    import run_pmc_vqa as rpm

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5vl:32b")
    ap.add_argument("--rounds", type=int, default=1, help="refine rounds (smoke=1)")
    ap.add_argument("--limit", type=int, default=4, help="max questions (smoke=4)")
    ap.add_argument("--dataset", default="pmcvqa", help="filter one dataset or 'all'")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max_tokens", type=int, default=1800)
    ap.add_argument("--min_score", type=float, default=0.45)
    ap.add_argument(
        "--answer_source",
        default="gold",
        choices=["gold"],
        help="offline bank uses gold (RCTS)",
    )
    ap.add_argument(
        "--out_traces",
        default=str(BRIDGE / "kb" / "answer_cot_traces_smoke.jsonl"),
    )
    ap.add_argument(
        "--out_bank",
        default=str(BRIDGE / "kb" / "cot_bank_answer_cond_smoke.jsonl"),
    )
    args = ap.parse_args()

    qs = load_questions_from_traces(DEFAULT_TRACES, limit=0)
    if args.dataset != "all":
        qs = [q for q in qs if q.get("dataset") == args.dataset]
    qs = qs[: max(0, args.limit)]

    out_traces = Path(args.out_traces)
    out_traces.parent.mkdir(parents=True, exist_ok=True)
    done = done_qids(out_traces)
    print(
        f"RCTS answer-conditioned CoT | model={args.model} rounds={args.rounds} "
        f"n={len(qs)} done={len(done)} out={out_traces}",
        flush=True,
    )

    n_new = 0
    with out_traces.open("a") as fout:
        for i, q in enumerate(qs, 1):
            qid = q.get("q_id")
            if qid in done:
                print(f"[{i}/{len(qs)}] skip done {qid}", flush=True)
                continue
            print(
                f"[{i}/{len(qs)}] {q.get('dataset')} {qid} gold={q.get('gold')}",
                flush=True,
            )
            tr = collect_one(
                rpm,
                q,
                model=args.model,
                rounds=args.rounds,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                answer_source=args.answer_source,
            )
            if not tr:
                continue
            fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
            fout.flush()
            n_new += 1
            print(
                f"  saved roles={len(tr['rounds'])} elapsed={tr['elapsed_sec']}s",
                flush=True,
            )

    meta = export_bank(out_traces, Path(args.out_bank), args.min_score)
    print("BANK", json.dumps(meta, indent=2), flush=True)
    print(f"NEW traces this run: {n_new}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
