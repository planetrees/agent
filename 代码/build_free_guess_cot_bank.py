#!/usr/bin/env python3
"""Collect FREE-GUESS CoTs (no gold in prompt) for ablation vs answer-conditioned Scheme C.

Writes to kb/free_guess_cot/ and can build question-only FAISS for Answer_with_CoT eval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from build_scheme_c_cot_bank import (  # noqa: E402
    DEFAULT_EMB,
    DEFAULT_QUOTAS,
    build_faiss,
    done_keys,
    iter_kb_candidates,
    load_eval_exclude_uids,
)
from expert_context_mcts import EXPERT_ORDER  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from scheme_c_rewards import index_text_question_only  # noqa: E402

DEFAULT_OUT = BRIDGE / "kb" / "free_guess_cot"


def export_free_bank(traces_path: Path, bank_path: Path, min_conf: float) -> Dict[str, Any]:
    """Keep free-guess paths by confidence only (do NOT filter by gold match)."""
    docs = []
    n_tr = 0
    with traces_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            tr = json.loads(line)
            n_tr += 1
            rounds = list(tr.get("rounds") or [])
            if not rounds:
                continue
            confs = [float(r.get("confidence") or r.get("score") or 0.5) for r in rounds]
            path_score = sum(confs) / max(1, len(confs))
            if path_score < min_conf:
                continue
            q = str(tr.get("question") or "")
            opts = tr.get("options") or {}
            uid = str(tr.get("uid") or f"{tr.get('dataset')}::{tr.get('q_id')}")
            index_text = tr.get("index_text") or index_text_question_only(q, opts)
            cot_join = "\n\n".join(
                f"[{r.get('role')} r{r.get('round')}] {(r.get('text') or '')[:500]}" for r in rounds
            )
            docs.append(
                {
                    "doc_id": f"{uid}::free_path",
                    "uid": uid,
                    "q_id": tr.get("q_id"),
                    "dataset": tr.get("dataset"),
                    "question": q,
                    "options": opts,
                    "image_path": tr.get("image_path"),
                    "gold": tr.get("gold") or "",
                    "answer": tr.get("majority") or tr.get("target_answer") or "",
                    "answer_text": tr.get("answer_text") or "",
                    "doc_type": "path",
                    "rounds": rounds,
                    "score": path_score,
                    "index_text": index_text,
                    "cot_text": cot_join,
                    "source": "free_guess_cot",
                }
            )
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    with bank_path.open("w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return {"n_traces": n_tr, "n_docs": len(docs), "min_conf": min_conf, "source": "free_guess_cot"}


def collect_free_guess(rpm, q: Dict[str, Any], *, model: str, temperature: float, max_tokens: int) -> Optional[Dict[str, Any]]:
    """Four experts answer WITHOUT being told the gold answer."""
    opts = q.get("options") or {}
    img_path = Path(str(q.get("image_path") or ""))
    if not img_path.is_file():
        # try dataset resolver
        try:
            conf = rpm.DATASET_CONFIG.get(q.get("dataset"))
            if conf:
                img_path = Path(rpm.resolve_image_path(conf, q.get("image_path") or ""))
        except Exception:
            pass
    if not img_path.is_file():
        print(f"[skip] missing image {q.get('uid')}", flush=True)
        return None
    try:
        image_b64 = rpm.encode_image_to_base64(str(img_path))
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] encode {q.get('uid')}: {exc}", flush=True)
        return None

    question = str(q.get("question") or "")
    options_text = options_block(opts) if opts else "(open-ended)"
    letters = "|".join(sorted(opts.keys())) if opts else "free-text"
    prompt = (
        "You are a medical imaging coordinator. Simulate FOUR experts who independently "
        "answer the question from the image. They do NOT know any gold label.\n"
        "Roles: global / local / crossregion / clinical\n"
        "Output STRICT JSON only:\n"
        "{\n"
        f'  "global": {{"answer":"{letters} or text","confidence":0.0-1.0,"reason":"...>=30 words..."}},\n'
        f'  "local": {{"answer":"...","confidence":0.0-1.0,"reason":"..."}},\n'
        f'  "crossregion": {{"answer":"...","confidence":0.0-1.0,"reason":"..."}},\n'
        f'  "clinical": {{"answer":"...","confidence":0.0-1.0,"reason":"..."}}\n'
        "}\n\n"
        f"[Question]\n{question}\n\n[Options]\n{options_text}\n"
    )
    t0 = time.time()
    resp = rpm.call_ollama(prompt, model=model, temperature=temperature, max_tokens=max_tokens, images=[image_b64])
    data = rpm.extract_json_from_text(resp) or {}
    rounds = []
    for role in EXPERT_ORDER:
        e = data.get(role) or {}
        if not isinstance(e, dict):
            continue
        ans = str(e.get("answer") or "").strip()
        reason = str(e.get("reason") or "").strip()
        if not reason:
            continue
        rounds.append(
            {
                "role": role,
                "round": 1,
                "text": reason,
                "answer": ans,
                "confidence": float(e.get("confidence") or 0.5),
                "score": float(e.get("confidence") or 0.5),
            }
        )
    if len(rounds) < 2:
        print(f"[skip] parse fail {q.get('uid')}", flush=True)
        return None
    # majority among free answers for bank label (may be wrong — that's the ablation)
    from collections import Counter

    maj = Counter(str(r["answer"]).strip().upper()[:1] if opts else str(r["answer"]).strip().lower() for r in rounds)
    majority = maj.most_common(1)[0][0] if maj else ""
    return {
        "uid": q.get("uid") or f"{q.get('dataset')}::{q.get('q_id')}",
        "q_id": q.get("q_id"),
        "dataset": q.get("dataset"),
        "image_path": str(img_path),
        "question": question,
        "options": opts,
        "gold": q.get("gold") or "",
        "answer_text": q.get("answer_text") or "",
        "target_answer": majority,
        "model": model,
        "n_rounds": 1,
        "rounds": rounds,
        "majority": majority,
        "elapsed_sec": round(time.time() - t0, 1),
        "source": "free_guess_cot",
        "answer_source": "free_majority",
        "index_text": index_text_question_only(question, opts),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--datasets", default="medx")
    ap.add_argument("--model", default="qwen2.5vl:32b")
    ap.add_argument("--sleep_between", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=107)
    ap.add_argument("--min_score", type=float, default=0.35)
    ap.add_argument("--emb_model", default=DEFAULT_EMB)
    args = ap.parse_args()

    import run_pmc_vqa as rpm

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traces = out / "free_guess_traces.jsonl"
    bank = out / "cot_bank.jsonl"
    index_dir = out / "faiss_path"

    exclude = load_eval_exclude_uids()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    quotas = {d: DEFAULT_QUOTAS.get(d, 120) for d in datasets}
    pool = iter_kb_candidates(datasets, quotas, exclude, args.seed)
    done = done_keys(traces)
    pool = [q for q in pool if q["uid"] not in done and q["q_id"] not in done]
    print(f"[free_guess] todo={min(len(pool), args.max_new)}/{len(pool)}", flush=True)

    n_new = 0
    with traces.open("a") as fout:
        for i, q in enumerate(pool, 1):
            if n_new >= args.max_new:
                break
            print(f"[{i}] {q['dataset']} {q['uid']}", flush=True)
            tr = collect_free_guess(rpm, q, model=args.model, temperature=0.3, max_tokens=1800)
            if not tr:
                continue
            # stash index_text for export compatibility
            fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
            fout.flush()
            n_new += 1
            print(f"  saved roles={len(tr['rounds'])} maj={tr['majority']} +{n_new}", flush=True)
            if args.sleep_between > 0:
                time.sleep(args.sleep_between)

    meta = export_free_bank(traces, bank, args.min_score)
    print("[bank]", json.dumps(meta, indent=2), flush=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "7"))
    faiss_meta = build_faiss(bank, index_dir, args.emb_model)
    print("[faiss]", json.dumps(faiss_meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
