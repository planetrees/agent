#!/usr/bin/env python3
"""RCTS-faithful Multimodal (CLIP Image + MedCPT Text RRF) RAG + Multi-Turn ICL + Gating / PRA Routing.

Faithfully aligns with RCTS-RAG-main:
  1. Dual-channel retrieval: CLIP ViT-L/14 image FAISS + MedCPT text FAISS fused via RRF (k=60)
     (exact formula from RCTS-RAG-main/module/utils/compute_similarity.py).
  2. Multi-turn multimodal ICL with neighbour images + conclusion-first 'BECAUSE:' CoT
     (exact format from RCTS-RAG-main/module/RAG/answer.py).
  3. Routing / Gating signals collected per question:
     - Simple-question direct-answer consistency: bare_s1, bare_s2 (T=0.6) -> bare_agree in {1,2,3}
     - PRA retrieval dependency (hat_r_dep) & quality (hat_r_qual) via local qwen3-4b-pra-reward-v1.0
     - Multimodal similarity signals: top_img_sim, top_txt_sim, top_rrf, top_ce

Commands:
  run     Run multimodal arms (MM_TXT_G, MM_ICL) + routing signals (bare samples, PRA hat_r_dep).
  report  Compare bare vs TXT_G vs MM_TXT_G vs MM_ICL + Easy/PRA/Image/Full gates & RCTS arbitration.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from chain_construct import load_image  # noqa: E402
from diagnose_chain_interference import ctx_G  # noqa: E402
from mm_retriever import ClipImageEncoder, MedCPTTextEncoder, MultimodalRetriever, build_mm_bank, pick_device  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from online_rerank import read_jsonl  # noqa: E402
from proof_experiments import compare  # noqa: E402
from rcts_variants import CrossReranker, answer_text_of, scrub_letters  # noqa: E402
from reward import PraReward, blind_text  # noqa: E402
from run_full_rcts_answer_cot import (  # noqa: E402
    allowed_letters,
    call_vlm,
    extract_answer_letter,
    prompt_answer_with_cot,
    prompt_bare,
    question_only_text,
)

OUT = BRIDGE / "results/proof"
RELIABLE = BRIDGE / "results/reliable"


def _compact_cot(h: Dict[str, Any]) -> str:
    opts = h.get("options") or {}
    parts = []
    for r in (h.get("rounds") or []):
        t = scrub_letters((r.get("text") or "").strip(), opts)
        if t:
            parts.append(f"[{r.get('role', 'step')}] {t[:200]}")
    return " ".join(parts)[:620]


def extract_mm_icl_letter(rpm, resp: str, valid: set) -> str:
    """Parse answer letter from both JSON/Final-Answer and RCTS free-form outputs (e.g. 'A. ...')."""
    ans = extract_answer_letter(rpm, resp, valid)
    if ans:
        return ans
    txt = (resp or "").strip()
    if not txt:
        return ""
    for pat in (
        r"^\s*\*{0,2}\(?([A-F])\)?\*{0,2}(?:\s*[\.\):\-\n]|\s*$)",
        r"\bthe\s+(?:correct\s+)?answer\s+is\s*\(?([A-F])\)?\b",
        r"\boption\s*\(?([A-F])\)?\b",
    ):
        m = re.search(pat, txt, re.IGNORECASE)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
    return ""


def _extract_reason(rpm, raw: str, fallback_ans: str) -> str:
    d = rpm.extract_json_from_text(raw or "") or {}
    if isinstance(d, dict) and d.get("reason"):
        txt = str(d["reason"]).strip()
    else:
        txt = (raw or "").strip()
    txt = re.sub(r"\s+", " ", txt)[:320]
    return txt or f"The selected option is {fallback_ans}."


def call_vlm_mm_icl(
    rpm,
    q: Dict[str, Any],
    q_img_b64: str,
    hits: Sequence[Dict[str, Any]],
    model: str,
    valid: set,
    letters: str,
    temperature: float = 0.0,
    max_tokens: int = 240,
) -> Tuple[str, str]:
    """RCTS-faithful multi-turn multimodal ICL via Ollama /api/chat (RCTS-RAG-main/module/RAG/answer.py)."""
    sys_msg = (
        "You are a medical visual question answering expert. "
        "Each previous turn shows a reference medical image, its question, and its verified answer with reasoning. "
        "Compare the CURRENT image carefully against the reference images—they are DIFFERENT cases. "
        f'For the current question, ALWAYS start with "Final Answer: X" (where X is one of {letters}), '
        'then write "BECAUSE:" followed by a brief justification.'
    )
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for h in hits:
        try:
            h_img = load_image(rpm, h)
        except Exception:
            continue
        h_opts = h.get("options") or {}
        h_q = scrub_letters((h.get("question") or "")[:280], h_opts)
        # Letter-free neighbour options so option letters never leak across cases
        opt_vals = "; ".join(str(v)[:80] for v in h_opts.values() if v)
        user_txt = f"Question: {h_q}\nCandidate choices: {opt_vals}"
        asst_txt = f"{answer_text_of(h)}\nBECAUSE: {_compact_cot(h)}"
        msgs.append({"role": "user", "content": user_txt, "images": [h_img]})
        msgs.append({"role": "assistant", "content": asst_txt})

    q_opts = options_block(q["options"])
    msgs.append({
        "role": "user",
        "content": (
            f"Now answer THIS new medical image question.\n"
            f"Question: {q['question']}\n{q_opts}\n\n"
            f'Start your response with "Final Answer: X" (one of {letters}), followed by "BECAUSE:" and a brief justification.'
        ),
        "images": [q_img_b64],
    })

    url = f"{rpm.OLLAMA_HOST.rstrip('/')}/api/chat"
    last_txt = ""
    for attempt in range(3):
        try:
            resp = requests.post(
                url,
                json={
                    "model": model,
                    "messages": msgs,
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
                },
                timeout=240,
            )
            if resp.status_code == 200:
                last_txt = (resp.json().get("message") or {}).get("content") or ""
                ans = extract_mm_icl_letter(rpm, last_txt, valid)
                if ans:
                    return ans, last_txt[:800]
        except Exception as exc:
            print(f"    [chat retry {attempt+1}] {exc}", flush=True)
        time.sleep(2 * (attempt + 1))
    return "", last_txt[:800]


def cmd_run(args) -> None:
    import run_pmc_vqa as rpm

    ds = args.dataset
    chains_f = RELIABLE / f"chains_{ds}_pool_g6.jsonl"
    bank_dir = RELIABLE / f"bank_mm_{ds}_g6"
    clip_enc = ClipImageEncoder()
    txt_enc = MedCPTTextEncoder()
    if not (bank_dir / "index_image.faiss").exists():
        print(build_mm_bank(rpm, [chains_f], bank_dir, statuses=None, clip_enc=clip_enc, txt_enc=txt_enc), flush=True)
    ret = MultimodalRetriever(bank_dir, clip_enc=clip_enc, txt_enc=txt_enc)
    ce = CrossReranker(device=pick_device(1500))
    rm: Optional[PraReward] = None if args.no_pra else PraReward(device=args.rm_device or None)

    g6_rows = {r["uid"]: r for r in read_jsonl(OUT / f"g6_{ds}.jsonl")}
    out = OUT / f"mm_rcts_{ds}.jsonl"
    done = {r["uid"] for r in read_jsonl(out)}
    records = ret.records[: args.n] if args.n > 0 else ret.records
    todo_idx = [i for i, r in enumerate(records) if r["uid"] not in done]
    print(f"[{ds}] mm_rcts todo={len(todo_idx)}/{len(records)} pra={'off' if rm is None else rm.device}", flush=True)
    t0 = time.time()

    with out.open("a", encoding="utf-8") as f:
        for k_i, idx in enumerate(todo_idx, 1):
            rec = records[idx]
            q = {k: rec[k] for k in ("uid", "q_id", "dataset", "image_path", "question", "options", "gold", "answer_text")}
            img = load_image(rpm, q)
            opts_txt = options_block(q["options"])
            letters = allowed_letters(q["options"], q["gold"])
            valid = set(letters.split("|"))
            qt = question_only_text(q["question"], q["options"])

            # 1. RCTS multimodal RRF retrieval (LOO using precomputed vectors)
            hits = ret.search_vecs(
                ret.img_embs[idx],
                ret.txt_embs[idx],
                mode="rrf",
                top_k=args.top_k,
                cand_k=args.cand_k,
                rrf_k=60,
                exclude_qids={str(q["q_id"])},
                exclude_uids={str(q["uid"])},
            )
            if not hits:
                continue
            ce_scores = ce.score(qt, [f"{h.get('question','')}\nAnswer: {answer_text_of(h)}" for h in hits])
            for h, cs in zip(hits, ce_scores):
                h["ce"] = float(cs)

            prev = g6_rows.get(q["uid"], {})
            bare = prev.get("bare")
            bare_raw = ""
            if not bare:
                bare, bare_raw = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img, args.model, 0.0, 600, valid)

            ctx_mm = ctx_G(hits)
            # 2. MM_TXT_G: RRF retrieval, text-only conclusion-first
            mm_txt_g, _ = call_vlm(
                rpm,
                prompt_answer_with_cot(q["question"], opts_txt, ctx_mm, letters),
                img,
                args.model,
                0.0,
                600,
                valid,
            )

            # 3. MM_ICL: RCTS-original multi-turn multimodal ICL with neighbour images + BECAUSE CoT
            mm_icl, mm_icl_raw = call_vlm_mm_icl(rpm, q, img, hits, args.model, valid, letters, temperature=0.0, max_tokens=240)

            # 4. Easy-question self-consistency (2 extra bare samples at T=0.6)
            bare_samples = [bare]
            sample_raws: List[Tuple[str, str]] = []
            for _ in range(2):
                s, s_raw = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img, args.model, 0.6, 400, valid)
                s_use = s or bare
                bare_samples.append(s_use)
                sample_raws.append((s_use, s_raw))
            bare_agree = sum(1 for a in bare_samples if a == bare)

            # 5. PRA process reward (hat_r_qual):
            # Note: open-source qwen3-4b-pra-reward-v1.0 was trained with docs_mode=all_docs and
            # eval_search_labels=false (theta_dep=0 in official inference configs), so its second head
            # (hat_r_dep) collapses to ~1.0 everywhere. We instead use its well-calibrated hat_r_qual
            # head via single-forward step_reward():
            #   - pra_qual_bare: quality of bare reasoning WITHOUT external docs (low -> trigger retrieval)
            #   - pra_qual_mm  : quality of MM_ICL reasoning WITH retrieved docs (post-retrieval arbitration)
            pra_qual_bare, pra_qual_mm, pra_gain = None, None, None
            if rm is not None:
                bt = blind_text(rec.get("blind") or {}).replace("\n", "; ").strip()
                q_vis = f"{q['question']}\nImage observations: {bt}" if bt else q["question"]
                if not bare_raw:
                    matched = [rw for ans_s, rw in sample_raws if ans_s == bare and rw]
                    bare_raw = matched[0] if matched else (sample_raws[0][1] if sample_raws else "")
                bare_reason = _extract_reason(rpm, bare_raw, bare)
                step_bare = f"Step 1: {bare_reason} Therefore, the answer is ({bare})."
                pra_qual_bare = round(rm.step_reward(q_vis, q["options"], "", [], step_bare), 4)

                mm_ans_use = mm_icl or bare
                mm_reason = _extract_reason(rpm, mm_icl_raw, mm_ans_use)
                step_mm = f"Step 1: {mm_reason} Therefore, the answer is ({mm_ans_use})."
                pra_qual_mm = round(rm.step_reward(q_vis, q["options"], ctx_mm[:2400], [], step_mm), 4)
                pra_gain = round(pra_qual_mm - pra_qual_bare, 4)

            row = {
                "uid": q["uid"],
                "dataset": ds,
                "gold": q["gold"],
                "bare": bare,
                "bare_samples": bare_samples,
                "bare_agree": bare_agree,
                "TXT_A": prev.get("A", ""),
                "TXT_G": prev.get("G", ""),
                "TXT_E": prev.get("E", ""),
                "MM_TXT_G": mm_txt_g,
                "MM_ICL": mm_icl,
                "top_img_sim": round(hits[0]["img_sim"], 4),
                "top_txt_sim": round(hits[0]["txt_sim"], 4),
                "top_rrf": round(hits[0]["sim"], 5),
                "top_ce": round(max(ce_scores), 3) if ce_scores else None,
                "pra_qual": pra_qual_bare,
                "pra_qual_mm": pra_qual_mm,
                "pra_gain": pra_gain,
                "hit_uids": [h["uid"] for h in hits],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if k_i % 5 == 0:
                print(f"  [{ds}] {k_i}/{len(todo_idx)} elapsed={(time.time()-t0)/60:.1f}min", flush=True)


def _derive_gates(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        b = r["bare"]
        icl = r.get("MM_ICL") or b
        mtxt = r.get("MM_TXT_G") or b
        agree = int(r.get("bare_agree") or 1)
        q_bare = r.get("pra_qual")
        gain = r.get("pra_gain")
        isim = float(r.get("top_img_sim") or 0.0)
        # RCTS early-stop + null-weighted consensus over bare (x2) + 2 bare samples + MM_ICL + MM_TXT_G
        votes = collections.Counter()
        votes[b] += 2
        for s in (r.get("bare_samples") or [])[1:]:
            if s:
                votes[s] += 1
        votes[icl] += 2  # multimodal ICL vote
        votes[mtxt] += 1
        top_v = max(votes.values())
        leaders = [a for a, v in votes.items() if v == top_v]
        arb = b if b in leaders else sorted(leaders)[0]

        d = dict(r)
        d["GATE_EASY"] = b if agree >= 3 else icl
        d["GATE_EASY_TXT"] = b if agree >= 3 else mtxt
        d["GATE_PRA_Q50"] = icl if (q_bare is not None and q_bare < 0.50) else b
        d["GATE_PRA_Q80"] = icl if (q_bare is not None and q_bare < 0.80) else b
        d["GATE_PRA_ARB"] = icl if (gain is not None and gain > 0.05) else b
        d["GATE_EASY_PRA"] = icl if (agree < 3 and (q_bare is None or q_bare < 0.80)) else b
        d["GATE_EASY_ARB"] = icl if (agree < 3 and (gain is None or gain > 0.0)) else b
        d["GATE_EASY_IMG80"] = icl if (agree < 3 and isim >= 0.80) else b
        d["GATE_EASY_IMG85"] = icl if (agree < 3 and isim >= 0.85) else b
        d["GATE_FULL"] = icl if (agree < 3 and isim >= 0.80 and (q_bare is None or q_bare < 0.80)) else b
        d["RCTS_ARB"] = b if b == icl else arb
        out.append(d)
    return out


def cmd_report(args) -> None:
    lines = ["# RCTS-Faithful Multimodal Retrieval + ICL + Easy/PRA Gating Report", ""]
    summary: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    arms = [
        "TXT_G",
        "TXT_E",
        "MM_TXT_G",
        "MM_ICL",
        "GATE_EASY",
        "GATE_EASY_TXT",
        "GATE_PRA_Q50",
        "GATE_PRA_Q80",
        "GATE_PRA_ARB",
        "GATE_EASY_PRA",
        "GATE_EASY_ARB",
        "GATE_EASY_IMG80",
        "GATE_EASY_IMG85",
        "GATE_FULL",
        "RCTS_ARB",
    ]

    for ds in args.datasets:
        p = OUT / f"mm_rcts_{ds}.jsonl"
        if not p.exists():
            continue
        rows = _derive_gates(list({r["uid"]: r for r in read_jsonl(p)}.values()))
        if not rows:
            continue
        all_rows.extend(rows)
        bare_acc = sum(r["bare"] == r["gold"] for r in rows) / len(rows)
        easy_rate = sum(1 for r in rows if int(r.get("bare_agree") or 1) >= 3) / len(rows)
        easy_acc = (
            sum(r["bare"] == r["gold"] for r in rows if int(r.get("bare_agree") or 1) >= 3)
            / max(1, sum(1 for r in rows if int(r.get("bare_agree") or 1) >= 3))
        )
        hard_acc = (
            sum(r["bare"] == r["gold"] for r in rows if int(r.get("bare_agree") or 1) < 3)
            / max(1, sum(1 for r in rows if int(r.get("bare_agree") or 1) < 3))
        )
        qs = [r["pra_qual"] for r in rows if r.get("pra_qual") is not None]
        gs = [r["pra_gain"] for r in rows if r.get("pra_gain") is not None]
        pra_str = (
            f"pra_qual mean={sum(qs)/len(qs):.2f} (<0.8:{sum(x<0.8 for x in qs)/len(qs):.0%})"
            + (f" gain>0:{sum(x>0 for x in gs)/len(gs):.0%}" if gs else "")
            if qs else "pra=n/a"
        )

        lines.append(
            f"## {ds} (n={len(rows)}, bare={bare_acc:.3f} | easy(3/3)={easy_rate:.0%} acc={easy_acc:.2f}, hard(<3/3) acc={hard_acc:.2f} | {pra_str})"
        )
        ds_sum: Dict[str, Any] = {"n": len(rows), "bare": round(bare_acc, 4), "easy_rate": round(easy_rate, 3)}
        for arm in arms:
            if not any(r.get(arm) for r in rows):
                continue
            s = compare(rows, arm, "bare")
            ds_sum[arm] = s
            lines.append(
                f"- {arm:16s} vs bare: acc={s['acc_a']:.3f} delta={s['delta']:+.3f} "
                f"+{s['wins']}/-{s['losses']} p={s['p_mcnemar']} CI95={s['ci95']}"
            )
        lines.append("  Head-to-head:")
        for a, b in [("MM_TXT_G", "TXT_G"), ("MM_ICL", "TXT_G"), ("MM_ICL", "MM_TXT_G"), ("GATE_EASY", "MM_ICL"), ("GATE_FULL", "GATE_EASY")]:
            if any(r.get(a) for r in rows) and any(r.get(b) for r in rows):
                s = compare(rows, a, b)
                ds_sum[f"{a}_vs_{b}"] = s
                lines.append(f"  - {a} vs {b}: delta={s['delta']:+.3f} +{s['wins']}/-{s['losses']} p={s['p_mcnemar']}")
        lines.append("")
        summary[ds] = ds_sum

    if len(args.datasets) > 1 and all_rows:
        bare_acc = sum(r["bare"] == r["gold"] for r in all_rows) / len(all_rows)
        lines.append(f"## POOLED (n={len(all_rows)}, bare={bare_acc:.3f})")
        p_sum: Dict[str, Any] = {"n": len(all_rows), "bare": round(bare_acc, 4)}
        for arm in arms:
            if not any(r.get(arm) for r in all_rows):
                continue
            s = compare(all_rows, arm, "bare")
            p_sum[arm] = s
            lines.append(
                f"- {arm:16s} vs bare: acc={s['acc_a']:.3f} delta={s['delta']:+.3f} "
                f"+{s['wins']}/-{s['losses']} p={s['p_mcnemar']} CI95={s['ci95']}"
            )
        summary["POOLED"] = p_sum

    (OUT / "MM_RCTS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "MM_RCTS_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--model", default="qwen2.5vl:32b")
    r.add_argument("--top_k", type=int, default=3)
    r.add_argument("--cand_k", type=int, default=20)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--no_pra", action="store_true")
    r.add_argument("--rm_device", default="")

    rep = sub.add_parser("report")
    rep.add_argument("--datasets", nargs="+", default=["mmmu", "omnimedvqa", "pmcvqa", "medx"])

    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
