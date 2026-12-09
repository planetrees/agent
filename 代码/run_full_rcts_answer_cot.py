#!/usr/bin/env python3
"""Full 4×99 RCTS-faithful experiment:
  1) Offline CoT bank: give gold answer FIRST → 4 experts write role-specific CoTs
     across all 4 paper datasets (pmcvqa, medx, mmmu, omnimedvqa; 99 each, seed=107).
  2) Build MedCPT FAISS index over QUESTION + OPTIONS ONLY (NO answer, NO CoT in
     index embedding, matching RCTS `question_vdb_construct` so retrieval comparison
     cannot see the answer).
  3) Online A/B eval on the exact same 4×99 datasets:
     - strict self-exclusion (`exclude_qids={q_id}`) so a question never retrieves
       its own bank entry;
     - Arm A: bare VLM (`qwen2.5vl:32b`, no retrieval);
     - Arm B: RCTS `Answer_with_CoT` (top-k distinct peer 4-expert CoTs as THOUGHT PROCESS).

Fully resume-safe at both offline collection and online evaluation stages.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from build_cot_faiss import CotFaissRetriever, embed_texts  # noqa: E402
from expert_context_mcts import EXPERT_ORDER  # noqa: E402
from offline_collect_cot_bank import options_block, score_node  # noqa: E402

DATASETS = ("pmcvqa", "medx", "mmmu", "omnimedvqa")
DEFAULT_EMB = "/home/wtchen/ZJ/models/MedCPT-Query-Encoder"


def normalize_paper_question(ds: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert run_pmc_vqa question dict into canonical schema."""
    opts: Dict[str, str] = {}
    for letter in ("A", "B", "C", "D", "E", "F"):
        val = raw.get(f"Choice {letter}")
        if val is not None and str(val).strip():
            text = str(val).strip()
            # strip redundant leading "A:" / "A." if present
            text = re.sub(rf"^{letter}\s*[:\.\)]\s*", "", text).strip()
            opts[letter] = text
    gold = str(raw.get("Answer_label") or "").strip().upper()[:1]
    ans_text = str(raw.get("Answer") or "").strip()
    qid = str(raw.get("q_id") or raw.get("id") or "")
    return {
        "q_id": qid,
        "uid": f"{ds}::{qid}",
        "dataset": ds,
        "image_path": str(raw.get("Figure_path") or ""),
        "question": str(raw.get("Question") or "").strip(),
        "options": opts,
        "gold": gold,
        "answer_text": ans_text,
    }


def load_all_paper_questions(
    rpm, datasets: List[str], num_questions: int, seed: int
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        qs = rpm.load_questions(ds, num_questions, True, seed)
        for raw in qs:
            rows.append(normalize_paper_question(ds, raw))
    return rows


def allowed_letters(opts: Dict[str, str], gold: str = "") -> str:
    keys = sorted(set(opts.keys()) | ({gold} if gold else set()))
    if not keys:
        keys = ["A", "B", "C", "D"]
    return "|".join(keys)


def answer_conditioned_prompt(
    question: str, options_text: str, answer: str, answer_text: str = ""
) -> str:
    """RCTS get_CoT_VQA_v1 adapted to 4 role-specific experts."""
    ans = answer.upper()[:1]
    ans_display = f"{ans} ({answer_text})" if answer_text else ans
    return (
        "You are a medical imaging coordinator. The CORRECT answer is already known.\n"
        "Simulate FOUR experts. Each must look at the attached image and write a "
        "detailed rationale that LOGICALLY LEADS TO the given answer from their role.\n"
        "Do NOT propose a different answer. Every expert's \"answer\" field MUST be "
        f'exactly "{ans}".\n\n'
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
        f"[Answer]\n{ans_display}\n\n"
        "System: Describe the thought process step-by-step so each step logically "
        "leads to the final answer. Let's think step by step.\n"
    )


def parse_experts_force_answer(
    data: Dict[str, Any], forced: str
) -> Dict[str, Dict[str, Any]]:
    forced = forced.upper()[:1]
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(data, dict):
        return out
    for role in EXPERT_ORDER:
        info = data.get(role) or {}
        if not isinstance(info, dict):
            continue
        try:
            conf = float(info.get("confidence") or 0.75)
        except (TypeError, ValueError):
            conf = 0.75
        conf = max(0.0, min(1.0, conf))
        reason = str(info.get("reason") or "").strip()
        if reason:
            out[role] = {"answer": forced, "confidence": conf, "reason": reason}
    return out


def collect_one(
    rpm,
    q: Dict[str, Any],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
) -> Optional[Dict[str, Any]]:
    ds = q["dataset"]
    conf = rpm.DATASET_CONFIG[ds]
    try:
        img_path = rpm.resolve_image_path(conf, q["image_path"])
        image_b64 = rpm.encode_image_to_base64(str(img_path))
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] image {q['uid']}: {exc}", flush=True)
        return None

    gold = q["gold"]
    if not gold:
        print(f"  [skip] no gold {q['uid']}", flush=True)
        return None

    options_text = options_block(q["options"])
    prompt = answer_conditioned_prompt(
        q["question"], options_text, gold, q.get("answer_text", "")
    )
    t0 = time.time()
    experts: Dict[str, Dict[str, Any]] = {}
    raw = ""
    for attempt in range(2):
        resp = rpm.call_ollama(
            prompt,
            model=model,
            temperature=temperature if attempt == 0 else 0.0,
            max_tokens=max_tokens,
            images=[image_b64],
        )
        raw = resp or ""
        data = rpm.extract_json_from_text(raw) or {}
        experts = parse_experts_force_answer(data, gold)
        if len(experts) >= 3:
            break
        print(f"    retry attempt={attempt+1} parsed={len(experts)}", flush=True)

    # Fallback: if JSON completely failed, wrap raw text as clinical rationale so doc isn't lost
    if not experts and raw.strip():
        experts["clinical"] = {
            "answer": gold,
            "confidence": 0.6,
            "reason": raw.strip()[:800],
        }

    node_rounds: List[Dict[str, Any]] = []
    for role in EXPERT_ORDER:
        e = experts.get(role)
        if not e:
            continue
        node_rounds.append(
            {
                "role": role,
                "round": 1,
                "text": e["reason"],
                "answer": gold,
                "confidence": float(e["confidence"]),
                "score": score_node(gold, gold, float(e["confidence"]), majority=gold),
            }
        )

    return {
        "uid": q["uid"],
        "q_id": q["q_id"],
        "dataset": ds,
        "image_path": q["image_path"],
        "question": q["question"],
        "options": q["options"],
        "gold": gold,
        "answer_text": q.get("answer_text", ""),
        "target_answer": gold,
        "model": model,
        "n_rounds": 1,
        "rounds": node_rounds,
        "majority": gold,
        "elapsed_sec": round(time.time() - t0, 1),
        "source": "rcts_answer_conditioned_4x99",
    }


def question_only_text(question: str, options: Dict[str, str]) -> str:
    """RCTS question_vdb_construct: embed ONLY Question + Options (NO answer, NO CoT)."""
    return f"Q: {question}\n{options_block(options)}".strip()


def export_bank_and_faiss(
    traces_path: Path,
    bank_path: Path,
    nodes_path: Path,
    index_dir: Path,
    emb_model: str,
) -> Dict[str, Any]:
    import faiss

    path_docs: List[Dict[str, Any]] = []
    node_docs: List[Dict[str, Any]] = []
    seen = set()
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        tr = json.loads(line)
        uid = tr.get("uid") or f"{tr.get('dataset')}::{tr.get('q_id')}"
        if uid in seen:
            continue
        seen.add(uid)
        rounds = list(tr.get("rounds") or [])
        if not rounds:
            continue
        q_embed = question_only_text(tr.get("question") or "", tr.get("options") or {})
        path_score = sum(float(r.get("score") or 0) for r in rounds) / len(rounds)
        path_docs.append(
            {
                "doc_id": f"{uid}::path",
                "uid": uid,
                "q_id": tr.get("q_id"),
                "dataset": tr.get("dataset"),
                "question": tr.get("question"),
                "options": tr.get("options") or {},
                "image_path": tr.get("image_path"),
                "gold": tr.get("gold"),
                "answer_text": tr.get("answer_text", ""),
                "doc_type": "path",
                "rounds": rounds,
                "answer": tr.get("target_answer") or tr.get("gold"),
                "score": path_score,
                "status": tr.get("status", "legacy"),
                "value": tr.get("value"),
                "blind": tr.get("blind"),
                # CRITICAL: retrieval_text contains ONLY Q + Options (no answer!)
                "retrieval_text": q_embed,
                "source": tr.get("source"),
            }
        )
        for r in rounds:
            node_docs.append(
                {
                    "doc_id": f"{uid}::{r.get('role')}_r{r.get('round')}",
                    "uid": uid,
                    "q_id": tr.get("q_id"),
                    "dataset": tr.get("dataset"),
                    "question": tr.get("question"),
                    "options": tr.get("options") or {},
                    "role": r.get("role"),
                    "rounds": [r],
                    "answer": r.get("answer"),
                    "score": float(r.get("score") or 0),
                    "retrieval_text": q_embed,
                    "source": tr.get("source"),
                }
            )

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    with bank_path.open("w", encoding="utf-8") as f:
        for d in path_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with nodes_path.open("w", encoding="utf-8") as f:
        for d in node_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    texts = [d["retrieval_text"] for d in path_docs]
    embs = embed_texts(texts, emb_model)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    with (index_dir / "records.jsonl").open("w", encoding="utf-8") as f:
        for d in path_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    meta = {
        "n_docs": len(path_docs),
        "n_nodes": len(node_docs),
        "dim": int(embs.shape[1]),
        "bank": str(bank_path),
        "model_name": emb_model,
        "index_fields": "question+options ONLY (no answer, no CoT)",
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def retrieve_peers(
    retriever: CotFaissRetriever,
    q: Dict[str, Any],
    top_k: int,
    same_dataset: bool = False,
) -> List[Dict[str, Any]]:
    q_text = question_only_text(q["question"], q["options"])
    exclude = {str(q["q_id"])}
    # fetch extra if filtering by dataset
    raw_k = top_k * 6 if same_dataset else top_k
    pairs = retriever.search(q_text, top_k=raw_k, exclude_qids=exclude)
    hits: List[Dict[str, Any]] = []
    seen_qids = {str(q["q_id"])}
    for rec, sim in pairs:
        rqid = str(rec.get("q_id") or "")
        if rqid in seen_qids:
            continue
        if same_dataset and rec.get("dataset") != q["dataset"]:
            continue
        seen_qids.add(rqid)
        hits.append({**rec, "sim": float(sim)})
        if len(hits) >= top_k:
            break
    return hits


def format_cot_context(hits: List[Dict[str, Any]]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        rounds = h.get("rounds") or []
        cot_lines = "\n".join(
            f"  [{r.get('role')}] {(r.get('text') or '')[:320]}"
            for r in rounds
        )
        ans_label = h.get("answer") or ""
        ans_txt = h.get("answer_text") or ""
        ans_disp = f"{ans_label} ({ans_txt})" if ans_txt else ans_label
        parts.append(
            f"### Reference Case {i} (sim={h.get('sim', 0.0):.3f})\n"
            f"Question: {(h.get('question') or '')[:240]}\n"
            f"Expert Reasoning:\n{cot_lines}\n"
            f"Reference Answer: {ans_disp}"
        )
    return "\n\n".join(parts)


def prompt_bare(question: str, options_text: str, letters: str) -> str:
    return (
        "You are a medical imaging VQA assistant. Look carefully at the image and answer.\n"
        f'Output STRICT JSON only: {{"answer":"{letters}","reason":"..."}}\n\n'
        f"[Question]\n{question}\n\n[Options]\n{options_text}\n"
    )


def prompt_answer_with_cot(
    question: str, options_text: str, cot_block: str, letters: str
) -> str:
    """RCTS Answer_with_CoT_VQA_v1: peer THOUGHT PROCESS as guidance, verify on current image."""
    return (
        "You are a medical imaging VQA assistant.\n"
        "Use the THOUGHT PROCESS from retrieved similar medical cases below as reasoning "
        "guidance (domain patterns & visual cues), then carefully inspect the CURRENT image "
        "to answer the CURRENT question.\n"
        f'Output STRICT JSON only: {{"answer":"{letters}","reason":"..."}}\n\n'
        f"[THOUGHT PROCESS FROM SIMILAR CASES]\n{cot_block}\n\n"
        f"[CURRENT QUESTION]\n{question}\n\n[CURRENT OPTIONS]\n{options_text}\n\n"
        "Based on the current image and the reasoning patterns above, give your final answer.\n"
    )


def extract_answer_letter(rpm, resp: str, valid_set: set) -> str:
    data = rpm.extract_json_from_text(resp) or {}
    if isinstance(data, dict):
        a = str(data.get("answer") or "").strip().upper()[:1]
        if a in valid_set:
            return a
    # regex fallbacks
    m = re.search(r'"answer"\s*:\s*"([A-J])"', resp or "", re.IGNORECASE)
    if m and m.group(1).upper() in valid_set:
        return m.group(1).upper()
    m = re.search(r'\b(?:final\s+)?answer\s*[:\-is]+\s*\(?([A-J])\)?\b', resp or "", re.IGNORECASE)
    if m and m.group(1).upper() in valid_set:
        return m.group(1).upper()
    return ""


def call_vlm(
    rpm,
    prompt: str,
    image_b64: str,
    model: str,
    temperature: float,
    max_tokens: int,
    valid_set: set,
) -> Tuple[str, str]:
    resp = rpm.call_ollama(
        prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        images=[image_b64],
    )
    ans = extract_answer_letter(rpm, resp or "", valid_set)
    return ans, (resp or "")[:1000]


def write_eval_summary(
    eval_path: Path, out_dir: Path, datasets: List[str], args_ns
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    # dedup by uid preserving latest
    by_uid = {r["uid"]: r for r in rows}
    rows = list(by_uid.values())

    by_ds: Dict[str, Any] = {}
    tot_n = tot_bare = tot_cot = 0
    for ds in datasets:
        sub = [r for r in rows if r["dataset"] == ds]
        if not sub:
            continue
        n = len(sub)
        b_ok = sum(1 for r in sub if r["bare_correct"])
        c_ok = sum(1 for r in sub if r["with_cot_correct"])
        wins = sum(1 for r in sub if r["with_cot_correct"] and not r["bare_correct"])
        losses = sum(1 for r in sub if r["bare_correct"] and not r["with_cot_correct"])
        by_ds[ds] = {
            "n": n,
            "bare_ok": b_ok,
            "with_cot_ok": c_ok,
            "bare_acc": b_ok / n,
            "with_cot_acc": c_ok / n,
            "delta": (c_ok - b_ok) / n,
            "wins": wins,
            "losses": losses,
        }
        tot_n += n
        tot_bare += b_ok
        tot_cot += c_ok

    summary = {
        "protocol": (
            f"RCTS answer-conditioned 4-expert CoT bank (4×{args_ns.num_questions}, "
            f"seed={args_ns.seed}) + MedCPT question-only FAISS (no answer in index, "
            f"self-exclude q_id) → Online bare vs Answer_with_CoT (top_k={args_ns.top_k}) "
            f"@ {args_ns.model}"
        ),
        "datasets": by_ds,
        "all": {
            "n": tot_n,
            "bare_ok": tot_bare,
            "with_cot_ok": tot_cot,
            "bare_acc": (tot_bare / tot_n) if tot_n else 0.0,
            "with_cot_acc": (tot_cot / tot_n) if tot_n else 0.0,
            "delta": ((tot_cot - tot_bare) / tot_n) if tot_n else 0.0,
        },
    }
    (out_dir / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Full RCTS Answer-Conditioned 4-Expert CoT Eval (4×99)",
        "",
        f"- Protocol: {summary['protocol']}",
        f"- Same-dataset retrieval filter: `{args_ns.same_dataset_retrieval}`",
        "",
        "| Dataset | n | Bare | +RCTS CoT | Δ | Wins / Losses |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        if ds not in by_ds:
            continue
        s = by_ds[ds]
        lines.append(
            f"| {ds} | {s['n']} | {s['bare_acc']:.3f} ({s['bare_ok']}/{s['n']}) | "
            f"{s['with_cot_acc']:.3f} ({s['with_cot_ok']}/{s['n']}) | "
            f"{s['delta']:+.3f} | +{s['wins']} / -{s['losses']} |"
        )
    a = summary["all"]
    lines.append(
        f"| **all** | **{a['n']}** | **{a['bare_acc']:.3f}** ({a['bare_ok']}/{a['n']}) | "
        f"**{a['with_cot_acc']:.3f}** ({a['with_cot_ok']}/{a['n']}) | "
        f"**{a['delta']:+.3f}** | — |"
    )
    lines.append("")
    (out_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> int:
    import run_pmc_vqa as rpm

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--num_questions", type=int, default=99)
    ap.add_argument("--seed", type=int, default=107)
    ap.add_argument("--model", default="qwen2.5vl:32b")
    ap.add_argument("--emb_model", default=DEFAULT_EMB)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--same_dataset_retrieval", action="store_true")
    ap.add_argument("--collect_temp", type=float, default=0.2)
    ap.add_argument("--eval_temp", type=float, default=0.0)
    ap.add_argument("--collect_max_tokens", type=int, default=1600)
    ap.add_argument("--eval_max_tokens", type=int, default=600)
    ap.add_argument("--skip_collect", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument(
        "--workdir",
        default=str(BRIDGE / "results" / "full_rcts_answer_cot_4x99"),
    )
    args = ap.parse_args()

    work = Path(args.workdir)
    off_dir = work / "offline"
    on_dir = work / "online"
    off_dir.mkdir(parents=True, exist_ok=True)
    on_dir.mkdir(parents=True, exist_ok=True)

    traces_path = off_dir / "answer_cot_traces.jsonl"
    bank_path = off_dir / "cot_bank_path.jsonl"
    nodes_path = off_dir / "cot_bank_nodes.jsonl"
    index_dir = off_dir / "faiss_path"
    eval_path = on_dir / "eval_per_question.jsonl"

    t_start = time.time()
    all_qs = load_all_paper_questions(rpm, list(args.datasets), args.num_questions, args.seed)
    print(
        f"=== FULL RCTS ANSWER-COT PIPELINE ===\n"
        f"datasets={args.datasets} total_q={len(all_qs)} model={args.model} "
        f"top_k={args.top_k} workdir={work}",
        flush=True,
    )

    # ---------- STAGE 1: OFFLINE ANSWER-CONDITIONED 4-EXPERT COT BANK ----------
    if not args.skip_collect:
        done_uids = set()
        if traces_path.exists():
            for line in traces_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        tr = json.loads(line)
                        done_uids.add(tr.get("uid") or f"{tr.get('dataset')}::{tr.get('q_id')}")
                    except json.JSONDecodeError:
                        pass
        print(
            f"\n[STAGE 1/3] Offline answer-conditioned CoT collect: "
            f"total={len(all_qs)} done={len(done_uids)} remaining={len(all_qs)-len(done_uids)}",
            flush=True,
        )
        with traces_path.open("a", encoding="utf-8") as fout:
            for idx, q in enumerate(all_qs, 1):
                if q["uid"] in done_uids:
                    continue
                print(
                    f"[collect {idx}/{len(all_qs)}] {q['uid']} gold={q['gold']}",
                    flush=True,
                )
                tr = collect_one(
                    rpm,
                    q,
                    model=args.model,
                    temperature=args.collect_temp,
                    max_tokens=args.collect_max_tokens,
                )
                if not tr:
                    continue
                fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
                fout.flush()
                done_uids.add(q["uid"])
                print(
                    f"  saved roles={len(tr['rounds'])} elapsed={tr['elapsed_sec']}s "
                    f"(done={len(done_uids)}/{len(all_qs)})",
                    flush=True,
                )

    # ---------- STAGE 2: EXPORT BANK + QUESTION-ONLY MEDCPT FAISS ----------
    print("\n[STAGE 2/3] Export bank & build question-only MedCPT FAISS", flush=True)
    faiss_meta = export_bank_and_faiss(
        traces_path, bank_path, nodes_path, index_dir, args.emb_model
    )
    print("  FAISS META:", json.dumps(faiss_meta), flush=True)

    if args.skip_eval:
        print("skip_eval set; stopping after offline bank.", flush=True)
        return 0

    # ---------- STAGE 3: ONLINE EVAL ON ALL 4 DATASETS ----------
    retriever = CotFaissRetriever(index_dir)
    eval_done = set()
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    eval_done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    pass

    print(
        f"\n[STAGE 3/3] Online A/B eval (bare vs Answer_with_CoT): "
        f"total={len(all_qs)} done={len(eval_done)} remaining={len(all_qs)-len(eval_done)}",
        flush=True,
    )
    with eval_path.open("a", encoding="utf-8") as feval:
        for ds in args.datasets:
            ds_qs = [q for q in all_qs if q["dataset"] == ds]
            print(f"\n---- Online Eval Dataset: {ds} (n={len(ds_qs)}) ----", flush=True)
            conf = rpm.DATASET_CONFIG[ds]
            for i, q in enumerate(ds_qs, 1):
                if q["uid"] in eval_done:
                    continue
                try:
                    img_path = rpm.resolve_image_path(conf, q["image_path"])
                    image_b64 = rpm.encode_image_to_base64(str(img_path))
                except Exception as exc:  # noqa: BLE001
                    print(f"  [skip eval] image {q['uid']}: {exc}", flush=True)
                    continue

                t0 = time.time()
                opts_txt = options_block(q["options"])
                letters = allowed_letters(q["options"], q["gold"])
                valid_set = set(letters.split("|"))

                bare_ans, bare_raw = call_vlm(
                    rpm,
                    prompt_bare(q["question"], opts_txt, letters),
                    image_b64,
                    args.model,
                    args.eval_temp,
                    args.eval_max_tokens,
                    valid_set,
                )
                hits = retrieve_peers(
                    retriever,
                    q,
                    top_k=args.top_k,
                    same_dataset=args.same_dataset_retrieval,
                )
                cot_block = format_cot_context(hits)
                cot_ans, cot_raw = call_vlm(
                    rpm,
                    prompt_answer_with_cot(q["question"], opts_txt, cot_block, letters),
                    image_b64,
                    args.model,
                    args.eval_temp,
                    args.eval_max_tokens,
                    valid_set,
                )

                gold = q["gold"]
                row = {
                    "uid": q["uid"],
                    "q_id": q["q_id"],
                    "dataset": ds,
                    "gold": gold,
                    "bare_answer": bare_ans,
                    "bare_correct": bare_ans == gold,
                    "with_cot_answer": cot_ans,
                    "with_cot_correct": cot_ans == gold,
                    "n_hits": len(hits),
                    "hit_uids": [h.get("uid") for h in hits],
                    "hit_sims": [round(float(h.get("sim") or 0.0), 4) for h in hits],
                    "elapsed_sec": round(time.time() - t0, 1),
                    "bare_raw": bare_raw[:400],
                    "with_cot_raw": cot_raw[:400],
                }
                feval.write(json.dumps(row, ensure_ascii=False) + "\n")
                feval.flush()
                eval_done.add(q["uid"])
                print(
                    f"  [{ds} {i}/{len(ds_qs)}] {q['q_id']} gold={gold} "
                    f"bare={bare_ans or '?'}({'✓' if row['bare_correct'] else '✗'}) "
                    f"cot={cot_ans or '?'}({'✓' if row['with_cot_correct'] else '✗'}) "
                    f"hits={len(hits)} {row['elapsed_sec']}s",
                    flush=True,
                )
            # update summary after each dataset
            summary = write_eval_summary(eval_path, on_dir, list(args.datasets), args)
            if ds in summary["datasets"]:
                s = summary["datasets"][ds]
                print(
                    f"[DONE {ds}] bare={s['bare_acc']:.3f} with_cot={s['with_cot_acc']:.3f} "
                    f"delta={s['delta']:+.3f} (+{s['wins']}/-{s['losses']})",
                    flush=True,
                )

    summary = write_eval_summary(eval_path, on_dir, list(args.datasets), args)
    print(
        f"\n=== ALL DONE ({round((time.time()-t_start)/60, 1)} min) ===",
        flush=True,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
