#!/usr/bin/env python3
"""Scheme-C CoT-RAG online eval on an existing mm_tree VQA jsonl.

Reuses bare answers from mm_tree rows; only calls VLM for Answer_with_CoT.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from build_cot_faiss import CotFaissRetriever  # noqa: E402
from eval_mm_tree import _is_vqa_ok, load_eval_dataset  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from run_full_rcts_answer_cot import (  # noqa: E402
    allowed_letters,
    call_vlm,
    format_cot_context,
    prompt_answer_with_cot,
    question_only_text,
)
from scheme_c_rewards import index_text_question_only  # noqa: E402


def retrieve_peers(
    retriever: CotFaissRetriever,
    q: Dict[str, Any],
    top_k: int,
    same_dataset: bool,
) -> List[Dict[str, Any]]:
    q_text = index_text_question_only(q.get("question") or "", q.get("options") or {})
    if not (q.get("options") or {}):
        q_text = question_only_text(q.get("question") or "", {})
    exclude = {str(q.get("q_id") or ""), str(q.get("uid") or "")}
    # also exclude by stripping dataset:: prefix variants
    uid = str(q.get("uid") or "")
    if "::" in uid:
        exclude.add(uid.split("::", 1)[1])
    raw_k = top_k * 8 if same_dataset else top_k * 3
    pairs = retriever.search(q_text, top_k=raw_k, exclude_qids=exclude)
    hits: List[Dict[str, Any]] = []
    seen: Set[str] = set(exclude)
    for rec, sim in pairs:
        rqid = str(rec.get("q_id") or "")
        ruid = str(rec.get("uid") or "")
        key = rqid or ruid
        if key in seen:
            continue
        if same_dataset and rec.get("dataset") and q.get("dataset") and rec.get("dataset") != q.get("dataset"):
            continue
        seen.add(key)
        hits.append({**rec, "sim": float(sim)})
        if len(hits) >= top_k:
            break
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="medx")
    ap.add_argument("--mm_tree_jsonl", required=True)
    ap.add_argument("--faiss_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--same_dataset_retrieval", action="store_true")
    ap.add_argument("--model", default="qwen2.5vl:32b")
    ap.add_argument("--eval_temp", type=float, default=0.0)
    ap.add_argument("--eval_max_tokens", type=int, default=600)
    args = ap.parse_args()

    import run_pmc_vqa as rpm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cot_rag_{args.dataset}.jsonl"
    summary_path = out_dir / f"cot_rag_{args.dataset}_summary.json"

    tree_by_uid = {}
    with open(args.mm_tree_jsonl) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tree_by_uid[r["uid"]] = r

    items = load_eval_dataset(args.dataset, "vqa")
    items = [it for it in items if it["uid"] in tree_by_uid]
    print(f"[cot_rag] dataset={args.dataset} n={len(items)} faiss={args.faiss_dir}", flush=True)

    done = set()
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                try:
                    done.add(json.loads(line)["uid"])
                except Exception:
                    pass

    retriever = CotFaissRetriever(args.faiss_dir)
    conf = rpm.DATASET_CONFIG.get(args.dataset)

    n_bare = n_cot = 0
    with out_path.open("a") as fout:
        for i, it in enumerate(items, 1):
            uid = it["uid"]
            if uid in done:
                continue
            tree = tree_by_uid[uid]
            bare = tree.get("bare") or ""
            gold = tree.get("gold") or it.get("gold") or ""

            q = {
                "uid": uid,
                "q_id": it.get("q_id") or (uid.split("::", 1)[-1] if "::" in uid else uid),
                "dataset": args.dataset,
                "question": it.get("question") or it.get("Question") or "",
                "options": it.get("options") or {},
                "image_path": it.get("image_path") or it.get("Figure_path") or "",
                "gold": gold,
            }
            # options may be Choice A/B style
            if not q["options"]:
                opts = {}
                for letter in "ABCDEF":
                    val = it.get(f"Choice {letter}") or it.get(letter)
                    if val:
                        opts[letter] = str(val).strip()
                q["options"] = opts
            if not q["question"]:
                q["question"] = str(it.get("Question") or it.get("question") or "")

            try:
                if conf is not None and q["image_path"]:
                    img_path = rpm.resolve_image_path(conf, q["image_path"])
                    image_b64 = rpm.encode_image_to_base64(str(img_path))
                else:
                    # specialty / unified items may already hold absolute paths
                    image_b64 = rpm.encode_image_to_base64(str(q["image_path"]))
            except Exception as exc:  # noqa: BLE001
                print(f"  [skip] image {uid}: {exc}", flush=True)
                continue

            opts_txt = options_block(q["options"])
            letters = allowed_letters(q["options"], str(gold)[:1] if gold else "")
            valid_set = set(letters.split("|"))

            hits = retrieve_peers(
                retriever, q, top_k=args.top_k, same_dataset=args.same_dataset_retrieval
            )
            cot_block = format_cot_context(hits)
            t0 = time.time()
            cot_ans, cot_raw = call_vlm(
                rpm,
                prompt_answer_with_cot(q["question"], opts_txt, cot_block, letters),
                image_b64,
                args.model,
                args.eval_temp,
                args.eval_max_tokens,
                valid_set,
            )
            row = {
                "uid": uid,
                "dataset": args.dataset,
                "gold": gold,
                "bare": bare,
                "cot_ans": cot_ans,
                "cot_raw": (cot_raw or "")[:800],
                "n_hits": len(hits),
                "hit_uids": [h.get("uid") for h in hits],
                "hit_sims": [round(float(h.get("sim") or 0), 4) for h in hits],
                "elapsed_sec": round(time.time() - t0, 2),
                "source": "scheme_c_cot_rag",
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            bare_ok = _is_vqa_ok(bare, {"gold": gold, "answer_type": tree.get("answer_type", "closed")})
            cot_ok = _is_vqa_ok(cot_ans, {"gold": gold, "answer_type": tree.get("answer_type", "closed")})
            n_bare += int(bare_ok)
            n_cot += int(cot_ok)
            print(
                f"[{i}/{len(items)}] {uid} bare={bare} cot={cot_ans} gold={gold} "
                f"hits={len(hits)} ok={int(bare_ok)}→{int(cot_ok)}",
                flush=True,
            )

    # final summary over all written rows
    rows = [json.loads(l) for l in out_path.open() if l.strip()]
    bare_ok = sum(1 for r in rows if _is_vqa_ok(r.get("bare", ""), r))
    cot_ok = sum(1 for r in rows if _is_vqa_ok(r.get("cot_ans", ""), r))
    fix = sum(
        1
        for r in rows
        if (not _is_vqa_ok(r.get("bare", ""), r)) and _is_vqa_ok(r.get("cot_ans", ""), r)
    )
    brk = sum(
        1
        for r in rows
        if _is_vqa_ok(r.get("bare", ""), r) and (not _is_vqa_ok(r.get("cot_ans", ""), r))
    )
    summary = {
        "n": len(rows),
        "bare_acc": round(bare_ok / max(len(rows), 1), 4),
        "cot_acc": round(cot_ok / max(len(rows), 1), 4),
        "delta": round((cot_ok - bare_ok) / max(len(rows), 1), 4),
        "fix": fix,
        "brk": brk,
        "faiss": str(args.faiss_dir),
        "mm_tree_jsonl": str(args.mm_tree_jsonl),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("[summary]", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
