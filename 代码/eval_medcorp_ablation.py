#!/usr/bin/env python3
"""MedCorp external-text retrieval: does a pure-text medical corpus help?

This is the ablation that answers the paper's central claim in reverse:
**can external text knowledge replace image-aligned cases?** Our prediction, from
the OpenMedReason negative result, is no — and this script measures it.

Arms (same questions, same backbone, only the prompt context differs):
  A0 bare                : no retrieval
  A3 medcorp_only        : top-k textbook passages pasted as === DOCUMENTS ===
  A4 online_plus_medcorp : retrieved neighbor films (B1) + MedCorp passages in one prompt

Reuses the frozen/72B `bare` answers so every arm is strictly paired. Only the
new arms cost VLM calls.

Usage:
  python3 eval_medcorp_ablation.py --dataset medx --n 100 \\
      --mm_tree_jsonl results/proof/mm_tree_72b/mm_tree_medx_vqa_sharded_coreset.jsonl \\
      --out_dir results/proof/medcorp_ablation/medx --top_k 3 --model qwen2.5vl:72b
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BRIDGE = Path(__file__).resolve().parent
sys.path.insert(0, str(BRIDGE))
sys.path.insert(0, str(BRIDGE.parent))

from eval_mm_tree import _is_vqa_ok  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from run_full_rcts_answer_cot import allowed_letters, call_vlm, question_only_text  # noqa: E402

MEDCORP_ROOT = Path("/home/wtchen/ZJ/ReflecTool-main/medcorps")
_FTS_STOP = {
    "the", "a", "an", "of", "in", "on", "is", "are", "was", "were", "what", "which",
    "this", "that", "these", "those", "and", "or", "to", "for", "with", "shown",
    "image", "figure", "following", "most", "likely", "best", "describe", "patient",
}


# --------------------------------------------------------------------------- corpus
class MedCorpBM25:
    """FTS5-backed keyword retrieval over MedCorp textbooks (125,847 chunks)."""

    name = "medcorp_bm25"

    def __init__(self, sources: tuple[str, ...] = ("textbooks",)):
        self.dbs: List[sqlite3.Connection] = []
        for src in sources:
            db = MEDCORP_ROOT / src / "index" / "bm25_sqlite" / "fts.db"
            if db.exists():
                self.dbs.append(sqlite3.connect(f"file:{db}?mode=ro", uri=True))
        if not self.dbs:
            raise FileNotFoundError(f"no MedCorp FTS db under {MEDCORP_ROOT}")

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        terms = [t for t in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", (query or "").lower())
                 if t not in _FTS_STOP]
        if not terms:
            return []
        # OR the terms so a long question does not return zero rows.
        match = " OR ".join(f'"{t}"' for t in terms[:12])
        hits: List[Dict[str, Any]] = []
        for con in self.dbs:
            try:
                rows = con.execute(
                    """
                    select d.title, d.content
                    from fts join docs d on d.rowid = fts.rowid
                    where fts match ? order by rank limit ?
                    """,
                    (match, top_k),
                ).fetchall()
            except sqlite3.Error:
                continue
            for title, content in rows:
                hits.append({"title": title, "text": content})
        return hits[:top_k]


def format_medcorp_block(hits: List[Dict[str, Any]], max_chars: int = 320) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        txt = re.sub(r"\s+", " ", h.get("text") or "")[:max_chars]
        parts.append(f"[{i}] ({h.get('title', '')}) {txt}")
    return "\n".join(parts)


# --------------------------------------------------------------------------- prompts
def prompt_medcorp_only(question: str, opts_txt: str, block: str, letters: str) -> str:
    return (
        "You are a medical imaging VQA assistant.\n"
        "Use ONLY the reference passages below as background knowledge, then answer about "
        "the CURRENT image.\n"
        f'Output STRICT JSON only: {{"answer":"{letters}","reason":"..."}}\n\n'
        f"[REFERENCE PASSAGES]\n{block}\n\n"
        f"[CURRENT QUESTION]\n{question}\n\n[CURRENT OPTIONS]\n{opts_txt}\n"
    )


def load_hit_records(rows: List[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
    """Map (shard, uid) for the neighbors already stored on the mm_tree rows."""
    from eval_mm_tree import get_shard_paths

    need: Dict[str, set] = {}
    for row in rows:
        for shard, uid in zip(row.get("hit_shards") or [], row.get("hit_uids") or []):
            need.setdefault(str(shard), set()).add(str(uid))
    found: Dict[tuple, Dict[str, Any]] = {}
    paths = get_shard_paths("sharded_coreset")
    for shard, uids in need.items():
        bank = paths.get(shard)
        if bank is None:
            continue
        rec_path = bank / "records.jsonl"
        if not rec_path.exists():
            continue
        with rec_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = str(rec.get("uid") or "")
                if uid in uids:
                    found[(shard, uid)] = rec
    print(f"[medcorp] neighbor records {len(found)}/{sum(len(v) for v in need.values())}", flush=True)
    return found


def call_films_plus_medcorp(rpm, q, img_b64, hit_recs, block, model, letters, valid):
    """A4: the same neighbor films as B1, plus MedCorp passages in the final turn."""
    from mm_tree_search import _ollama_chat, path_to_b64
    from rcts_variants import answer_text_of

    sys_msg = (
        "You are a medical visual question answering expert. Each reference turn shows a retrieved "
        "medical image and its verified answer. Compare the CURRENT image against those films — they are "
        "DIFFERENT patients. Textbook passages are background knowledge only. "
        f'ALWAYS start with "Final Answer: X" (one of {letters}), then "BECAUSE:" and one visual sentence '
        "grounded in the CURRENT image."
    )
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    n_films = 0
    for rec in hit_recs:
        img_path = rec.get("resolved_image_path") or rec.get("image_path") or ""
        try:
            h_img = path_to_b64(str(img_path), max_side=448)
        except Exception:
            continue
        ans_ref = answer_text_of(rec) or str(rec.get("gold") or "")
        msgs.append({
            "role": "user",
            "content": f"Reference Case Question: {rec.get('question', '')}",
            "images": [h_img],
        })
        msgs.append({"role": "assistant", "content": f"Final Answer: {str(ans_ref)[:420]}"})
        n_films += 1
    if n_films == 0:
        return "", "", 0
    q_txt = (
        f"Now evaluate THIS new patient image.\nQuestion: {q['question']}\n{options_block(q.get('options') or {})}\n\n"
        f"[EXTERNAL TEXTBOOK PASSAGES]\n{block}\n\n"
        f'Start with "Final Answer: X" (one of {letters}), then "BECAUSE:" and one visual sentence about the CURRENT image.'
    )
    msgs.append({"role": "user", "content": q_txt, "images": [img_b64]})
    ans, raw = _ollama_chat(rpm, msgs, model, "closed", valid, temperature=0.0, max_tokens=220)
    return ans, raw, n_films


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mm_tree_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--n", type=int, default=0, help="limit rows (0 = all)")
    ap.add_argument("--model", default="qwen2.5vl:72b")
    args = ap.parse_args()

    import run_pmc_vqa as rpm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"medcorp_{args.dataset}.jsonl"
    summary_path = out_dir / f"medcorp_{args.dataset}_summary.json"

    rows = [json.loads(l) for l in Path(args.mm_tree_jsonl).open() if l.strip()]
    if args.n > 0:
        rows = rows[: args.n]

    done = set()
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                done.add(json.loads(line)["uid"])
    todo = [r for r in rows if r["uid"] not in done]

    retr = MedCorpBM25()
    hit_index = load_hit_records(rows)
    print(f"[medcorp] {len(rows)} rows, todo={len(todo)} top_k={args.top_k} model={args.model}", flush=True)

    from eval_mm_tree import load_eval_dataset  # local import: heavy

    items = {r["uid"]: r for r in load_eval_dataset(args.dataset, "vqa")}

    with out_path.open("a") as fout:
        for i, row in enumerate(todo, 1):
            q = items.get(row["uid"])
            if q is None:
                continue
            opts = q.get("options") or {}
            if not opts:
                continue
            opts_txt = options_block(opts)
            gold = str(q.get("gold") or row.get("gold") or "")
            letters = allowed_letters(opts, gold[:1] if gold else "")
            valid = set(letters.split("|")) if letters else set()

            import run_pmc_vqa as _rpm

            try:
                conf_path = _rpm.resolve_image_path(q["image_path"])
            except Exception:  # noqa: BLE001
                conf_path = q["image_path"]
            img_b64 = rpm.encode_image_to_base64(str(conf_path))

            query = question_only_text(q["question"], opts)
            t0 = time.time()
            hits = retr.search(query, top_k=args.top_k)
            block = format_medcorp_block(hits)
            hit_recs = []
            for shard, uid in zip(row.get("hit_shards") or [], row.get("hit_uids") or []):
                rec_hit = hit_index.get((str(shard), str(uid)))
                if rec_hit:
                    hit_recs.append(rec_hit)

            only_ans, _ = call_vlm(
                rpm, prompt_medcorp_only(q["question"], opts_txt, block, letters),
                img_b64, args.model, 0.0, 260, valid,
            )
            fused_ans, _, n_films = call_films_plus_medcorp(
                rpm, q, img_b64, hit_recs, block, args.model, letters, valid,
            )

            rec = {
                "uid": row["uid"],
                "gold": gold,
                "answer_type": row.get("answer_type") or "closed",
                "bare": row.get("bare"),
                "B1_online": ((row.get("branches") or {}).get("B1") or {}).get("ans"),
                "medcorp_only": only_ans,
                "online_plus_medcorp": fused_ans,
                "n_films": n_films,
                "medcorp_block_head": block[:600],
                "medcorp_titles": [h.get("title") for h in hits],
                "elapsed_sec": round(time.time() - t0, 2),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 5 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} elapsed={rec['elapsed_sec']:.0f}s films={n_films}", flush=True)

    written = [json.loads(l) for l in out_path.open() if l.strip()]

    def _acc(field: str) -> float:
        if not written:
            return 0.0
        ok = sum(1 for r in written if _is_vqa_ok(r.get(field) or "", r))
        return ok / len(written)

    bare_a = _acc("bare")
    only_a = _acc("medcorp_only")
    fused_a = _acc("online_plus_medcorp")
    b1_a = _acc("B1_online")
    summary = {
        "dataset": args.dataset,
        "n": len(written),
        "top_k": args.top_k,
        "model": args.model,
        "bare_acc": round(bare_a, 4),
        "B1_online_acc": round(b1_a, 4),
        "medcorp_only_acc": round(only_a, 4),
        "online_plus_medcorp_acc": round(fused_a, 4),
        "delta_only_vs_bare": round(only_a - bare_a, 4),
        "delta_B1_vs_bare": round(b1_a - bare_a, 4),
        "delta_fused_vs_bare": round(fused_a - bare_a, 4),
        "delta_fused_vs_B1": round(fused_a - b1_a, 4),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
