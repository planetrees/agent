#!/usr/bin/env python3
"""Scheme C offline bank builder (RCTS answer-conditioned CoT).

Phases:
  1) Import existing answer-conditioned traces (no VLM)
  2) Optionally collect more from KB train jsonls (gold / answer_text)
  3) Export docs + FAISS with Question(+Options)-only embeddings

Designed to run without touching the live 11DS MM-Tree job:
  - VLM collection should wait for run_mm_tree_final_11ds.sh (see launcher)
  - FAISS embed uses CUDA_VISIBLE_DEVICES (default GPU 7)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from collect_answer_conditioned_cot import (  # noqa: E402
    collect_one,
    parse_experts_force_answer,
    answer_conditioned_prompt,
)
from expert_context_mcts import EXPERT_ORDER  # noqa: E402
from offline_collect_cot_bank import options_block, score_node  # noqa: E402
from scheme_c_rewards import index_text_question_only  # noqa: E402

KB_ROOT = Path("/home/wtchen/ZJ/datasets/med_kb_unified")
DEFAULT_OUT = BRIDGE / "kb" / "scheme_c"
DEFAULT_EMB = "/home/wtchen/ZJ/models/MedCPT-Query-Encoder"

# Priority for hard-problem storytelling first
DEFAULT_QUOTAS = {
    "medx": 800,
    "mmmu": 200,
    "vqarad": 400,
    "slake": 400,
    "pmcvqa": 600,
    "omnimedvqa": 400,
    "pathvqa": 300,
}


def done_keys(path: Path) -> Set[str]:
    done: Set[str] = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = str(r.get("uid") or r.get("q_id") or "")
            if k:
                done.add(k)
    return done


def load_eval_exclude_uids() -> Set[str]:
    """Exclude currently evaluated test uids to avoid train/test leakage into CoT bank."""
    exclude: Set[str] = set()
    mm = BRIDGE / "results" / "proof" / "mm_tree"
    if not mm.exists():
        return exclude
    for p in mm.glob("mm_tree_*_sharded_coreset.jsonl"):
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uid = str(r.get("uid") or "")
                if uid:
                    exclude.add(uid)
                    # also bare q_id forms
                    if "::" in uid:
                        exclude.add(uid.split("::", 1)[1])
    return exclude


def normalize_kb_row(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    ds = str(r.get("dataset") or "").strip()
    qid = str(r.get("q_id") or "").strip()
    uid = str(r.get("uid") or f"{ds}::{qid}")
    question = str(r.get("question") or "").strip()
    opts = r.get("options") or {}
    if not isinstance(opts, dict):
        opts = {}
    gold = str(r.get("gold") or "").strip()
    ans_text = str(r.get("answer_text") or r.get("answer") or "").strip()
    # Target for answer-conditioned generation
    if opts and gold:
        target = gold.upper()[:1]
        target_text = opts.get(target) or opts.get(gold) or ans_text
    elif ans_text:
        target = ans_text
        target_text = ans_text
    else:
        return None
    img = str(r.get("image_path") or "")
    if not question or not img or not target:
        return None
    return {
        "uid": uid,
        "q_id": qid or uid,
        "dataset": ds,
        "image_path": img,
        "question": question,
        "options": {str(k): str(v) for k, v in opts.items()},
        "gold": gold.upper()[:1] if gold and len(gold) <= 2 else gold,
        "answer_text": ans_text or str(target_text or ""),
        "target_answer": target if (opts and gold) else str(target),
        "answer_type": r.get("answer_type") or ("mcq" if opts else "open"),
        "meta": r.get("meta") or {},
    }


def iter_kb_candidates(
    datasets: List[str],
    quotas: Dict[str, int],
    exclude: Set[str],
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for ds in datasets:
        path = KB_ROOT / f"kb_{ds}.jsonl"
        if not path.exists():
            print(f"[warn] missing {path}", flush=True)
            continue
        rows: List[Dict[str, Any]] = []
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                # Prefer non-test splits when annotated; for MedXpertQA the unified KB
                # labels almost all rows as hf_split=test, so only rely on eval-uid exclude.
                meta = raw.get("meta") or {}
                hf_split = str(meta.get("hf_split") or "").lower()
                if ds != "medx" and hf_split in {"test", "validation", "val"}:
                    continue
                q = normalize_kb_row(raw)
                if not q:
                    continue
                if q["uid"] in exclude or q["q_id"] in exclude:
                    continue
                # skip official test sources for datasets where train KB exists
                src = str(raw.get("source") or "")
                if "test" in src.lower() and ds in {"slake", "vqarad", "pathvqa"}:
                    continue
                rows.append(q)
        rng.shuffle(rows)
        take = quotas.get(ds, 0)
        chosen = rows[:take]
        print(f"[pool] {ds}: available={len(rows)} take={len(chosen)}", flush=True)
        out.extend(chosen)
    return out


def import_existing_traces(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(dst)
    n = 0
    if not src.exists():
        print(f"[import] skip missing {src}", flush=True)
        return 0
    with src.open() as fin, dst.open("a") as fout:
        for line in fin:
            if not line.strip():
                continue
            tr = json.loads(line)
            uid = str(tr.get("uid") or f"{tr.get('dataset')}::{tr.get('q_id')}")
            if uid in done:
                continue
            tr.setdefault("uid", uid)
            tr.setdefault("source", "rcts_answer_conditioned")
            fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
            done.add(uid)
            n += 1
    print(f"[import] +{n} from {src} -> {dst}", flush=True)
    return n


def traces_to_scheme_c_docs(tr: Dict[str, Any], min_score: float) -> List[Dict[str, Any]]:
    gold = str(tr.get("gold") or "").strip()
    target = str(tr.get("target_answer") or gold).strip()
    rounds = list(tr.get("rounds") or [])
    if not rounds:
        return []
    # Re-score lightly: answer-conditioned nodes already forced to target
    for nr in rounds:
        ans = str(nr.get("answer") or target)
        conf = float(nr.get("confidence") or 0.7)
        if gold and len(gold) <= 2 and len(ans) <= 2:
            nr["score"] = score_node(ans, gold, conf, majority=target[:1] if target else None)
        else:
            # open: construction-correct if non-empty rationale
            ok = 1.0 if (ans and (nr.get("text") or "").strip()) else 0.0
            nr["score"] = 0.7 * ok + 0.3 * conf

    docs: List[Dict[str, Any]] = []
    path_score = sum(float(r.get("score") or 0) for r in rounds) / max(1, len(rounds))
    q = str(tr.get("question") or "")
    opts = tr.get("options") or {}
    uid = str(tr.get("uid") or f"{tr.get('dataset')}::{tr.get('q_id')}")
    index_text = index_text_question_only(q, opts)

    if path_score >= min_score:
        cot_join = "\n\n".join(
            f"[{r.get('role')} r{r.get('round')}] {(r.get('text') or '')[:500]}"
            for r in rounds
        )
        docs.append(
            {
                "doc_id": f"{uid}::ans_path",
                "uid": uid,
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": q,
                "options": opts,
                "image_path": tr.get("image_path"),
                "gold": gold,
                "answer": target,
                "answer_text": tr.get("answer_text") or "",
                "doc_type": "path",
                "rounds": rounds,
                "score": path_score,
                "index_text": index_text,  # FAISS embedding field
                "cot_text": cot_join,
                "source": "scheme_c_answer_conditioned",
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
                "doc_id": f"{uid}::{role}_r{rnd}",
                "uid": uid,
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": q,
                "options": opts,
                "image_path": tr.get("image_path"),
                "gold": gold,
                "answer": r.get("answer") or target,
                "doc_type": "node",
                "role": role,
                "rounds": [r],
                "score": s,
                "index_text": index_text,
                "cot_text": str(r.get("text") or ""),
                "source": "scheme_c_answer_conditioned",
            }
        )
    return docs


def export_bank(traces_path: Path, bank_path: Path, min_score: float) -> Dict[str, Any]:
    docs: List[Dict[str, Any]] = []
    n_tr = 0
    with traces_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            tr = json.loads(line)
            n_tr += 1
            docs.extend(traces_to_scheme_c_docs(tr, min_score))
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    with bank_path.open("w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    meta = {
        "n_traces": n_tr,
        "n_docs": len(docs),
        "min_score": min_score,
        "source": "scheme_c_answer_conditioned",
        "index_field": "index_text",
        "index_policy": "question+options only (no answer/CoT)",
        "traces": str(traces_path),
        "out": str(bank_path),
    }
    bank_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def build_faiss(bank_path: Path, index_dir: Path, model_name: str) -> Dict[str, Any]:
    import faiss
    from build_cot_faiss import embed_texts

    docs = [json.loads(l) for l in bank_path.read_text().splitlines() if l.strip()]
    # Prefer path docs for cleaner retrieval units; fall back to all
    path_docs = [d for d in docs if d.get("doc_type") == "path"]
    use_docs = path_docs if path_docs else docs
    texts = [d.get("index_text") or index_text_question_only(d.get("question") or "", d.get("options") or {}) for d in use_docs]
    print(f"[faiss] embedding {len(texts)} docs on device={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}", flush=True)
    emb = embed_texts(texts, model_name)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    (index_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in use_docs) + "\n"
    )
    meta = {
        "n_docs": len(use_docs),
        "dim": int(emb.shape[1]),
        "bank": str(bank_path),
        "model_name": model_name,
        "index_field": "index_text",
        "scheme": "C",
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def collect_open_or_mcq(
    rpm,
    q: Dict[str, Any],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
) -> Optional[Dict[str, Any]]:
    """Answer-conditioned collect supporting MCQ letters and open answer_text."""
    opts = q.get("options") or {}
    target = str(q.get("target_answer") or q.get("gold") or "").strip()
    if not target:
        return None

    # Reuse collect_one for MCQ letter targets
    if opts and len(target) <= 2 and target.upper()[:1] in opts:
        q_mcq = dict(q)
        q_mcq["gold"] = target.upper()[:1]
        q_mcq["target_answer"] = target.upper()[:1]
        # collect_one resolves images via DATASET_CONFIG; fall back below if fails
        try:
            tr = collect_one(
                rpm,
                q_mcq,
                model=model,
                rounds=1,
                temperature=temperature,
                max_tokens=max_tokens,
                answer_source="gold",
            )
            if tr:
                tr["uid"] = q.get("uid") or f"{q.get('dataset')}::{q.get('q_id')}"
                tr["answer_text"] = q.get("answer_text") or ""
                return tr
        except Exception as exc:  # noqa: BLE001
            print(f"[collect_one fallback] {q.get('uid')}: {exc}", flush=True)

    # Open / direct image path path
    img_path = Path(str(q.get("image_path") or ""))
    if not img_path.is_file():
        print(f"[skip] missing image {img_path}", flush=True)
        return None
    try:
        image_b64 = rpm.encode_image_to_base64(str(img_path))
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] encode {img_path}: {exc}", flush=True)
        return None

    question = str(q.get("question") or "")
    options_text = options_block(opts) if opts else "(open-ended)"
    # For open answers, force the textual answer in the prompt
    prompt = (
        "You are a medical imaging coordinator. The CORRECT answer is already known.\n"
        "Simulate FOUR experts. Each must look at the attached image and write a "
        "detailed rationale that LOGICALLY LEADS TO the given answer from their role.\n"
        "Do NOT propose a different answer. Every expert's \"answer\" field MUST be "
        f"exactly the given answer string.\n\n"
        "Roles: global / local / crossregion / clinical\n"
        "Output STRICT JSON only:\n"
        "{\n"
        f'  "global": {{"answer":{json.dumps(target)},"confidence":0.0-1.0,"reason":"...>=40 words..."}},\n'
        f'  "local": {{"answer":{json.dumps(target)},"confidence":0.0-1.0,"reason":"..."}},\n'
        f'  "crossregion": {{"answer":{json.dumps(target)},"confidence":0.0-1.0,"reason":"..."}},\n'
        f'  "clinical": {{"answer":{json.dumps(target)},"confidence":0.0-1.0,"reason":"..."}}\n'
        "}\n\n"
        f"[Question]\n{question}\n\n[Options]\n{options_text}\n\n"
        f"[Answer]\n{target}\n"
    )
    t0 = time.time()
    resp = rpm.call_ollama(
        prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        images=[image_b64],
    )
    data = rpm.extract_json_from_text(resp) or {}
    # Force answers to target text
    experts: Dict[str, Dict[str, Any]] = {}
    if isinstance(data, dict):
        for role in EXPERT_ORDER:
            info = data.get(role) or {}
            if not isinstance(info, dict):
                continue
            reason = str(info.get("reason") or "").strip()
            if not reason:
                continue
            try:
                conf = float(info.get("confidence") or 0.7)
            except (TypeError, ValueError):
                conf = 0.7
            experts[role] = {
                "answer": target,
                "confidence": max(0.0, min(1.0, conf)),
                "reason": reason,
            }
    if not experts:
        return None
    node_rounds = [
        {
            "role": role,
            "round": 1,
            "text": e["reason"],
            "answer": target,
            "confidence": e["confidence"],
            "score": 0.7 + 0.3 * float(e["confidence"]),
        }
        for role, e in experts.items()
    ]
    return {
        "uid": q.get("uid"),
        "q_id": q.get("q_id"),
        "dataset": q.get("dataset"),
        "image_path": str(img_path),
        "question": question,
        "options": opts,
        "gold": q.get("gold") or "",
        "answer_text": q.get("answer_text") or target,
        "target_answer": target,
        "model": model,
        "n_rounds": 1,
        "rounds": node_rounds,
        "majority": target,
        "elapsed_sec": round(time.time() - t0, 1),
        "source": "scheme_c_answer_conditioned",
        "answer_source": "gold_or_answer_text",
    }


def mm_tree_running() -> bool:
    try:
        import subprocess

        out = subprocess.check_output(["ps", "aux"], text=True)
        return "run_mm_tree_final_11ds.sh" in out or "eval_mm_tree.py run" in out
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--min_score", type=float, default=0.45)
    ap.add_argument("--emb_model", default=DEFAULT_EMB)
    ap.add_argument("--seed", type=int, default=107)
    ap.add_argument("--import_only", action="store_true", help="Only import existing traces + export/FAISS")
    ap.add_argument("--collect", action="store_true", help="Collect new answer-conditioned CoTs via Ollama")
    ap.add_argument("--wait_for_mm_tree", action="store_true", help="Block while 11DS job holds Ollama")
    ap.add_argument("--sleep_between", type=float, default=8.0)
    ap.add_argument("--model", default="qwen2.5vl:32b")
    ap.add_argument("--max_new", type=int, default=200, help="Max new traces this run")
    ap.add_argument("--datasets", default="medx,mmmu,vqarad,slake,pmcvqa,omnimedvqa,pathvqa")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_path = out_dir / "answer_cot_traces.jsonl"
    bank_path = out_dir / "cot_bank.jsonl"
    index_dir = out_dir / "faiss_path"

    # Phase 1: import prior offline RCTS answer-conditioned traces
    import_existing_traces(
        BRIDGE / "results" / "full_rcts_answer_cot_4x99" / "offline" / "answer_cot_traces.jsonl",
        traces_path,
    )
    import_existing_traces(BRIDGE / "kb" / "answer_cot_traces_smoke.jsonl", traces_path)

    if args.collect:
        if args.wait_for_mm_tree:
            while mm_tree_running():
                print(
                    f"[wait] 11DS MM-Tree still running; not touching Ollama. sleep 120s  ({time.strftime('%F %T')})",
                    flush=True,
                )
                time.sleep(120)

        import run_pmc_vqa as rpm

        exclude = load_eval_exclude_uids()
        print(f"[exclude] {len(exclude)} eval uids", flush=True)
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        pool = iter_kb_candidates(datasets, DEFAULT_QUOTAS, exclude, args.seed)
        done = done_keys(traces_path)
        pool = [q for q in pool if q["uid"] not in done and q["q_id"] not in done]
        print(f"[collect] todo={min(len(pool), args.max_new)}/{len(pool)} model={args.model}", flush=True)

        n_new = 0
        with traces_path.open("a") as fout:
            for i, q in enumerate(pool, 1):
                if n_new >= args.max_new:
                    break
                if args.wait_for_mm_tree and mm_tree_running():
                    print("[pause] MM-Tree resumed/still active; stopping collect to protect experiment", flush=True)
                    break
                print(
                    f"[{i}] {q['dataset']} {q['uid']} target={str(q['target_answer'])[:40]}",
                    flush=True,
                )
                tr = collect_open_or_mcq(
                    rpm,
                    q,
                    model=args.model,
                    temperature=0.2,
                    max_tokens=1800,
                )
                if not tr:
                    continue
                fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
                fout.flush()
                n_new += 1
                print(f"  saved roles={len(tr.get('rounds') or [])} +{n_new}", flush=True)
                if args.sleep_between > 0:
                    time.sleep(args.sleep_between)
        print(f"[collect] new_traces={n_new}", flush=True)

    meta = export_bank(traces_path, bank_path, args.min_score)
    print("[bank]", json.dumps(meta, indent=2), flush=True)
    faiss_meta = build_faiss(bank_path, index_dir, args.emb_model)
    print("[faiss]", json.dumps(faiss_meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
