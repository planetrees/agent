#!/usr/bin/env python3
"""Unified 7-Dataset Multimodal RCTS + Easy/PRA/Visual-Confidence Gating Evaluation on the New FAISS Dual-Channel KB.

Evaluates all 7 medical VQA benchmarks against the leak-free CLIP ViT-L/14 + MedCPT dual-channel FAISS banks:
  1. mmmu        (99 MCQ)
  2. omnimedvqa  (100 MCQ)
  3. pmcvqa      (100 MCQ)
  4. medx        (99 MCQ)
  5. slake       (official English test: 1,061 = 355 closed + 706 open)
  6. vqarad      (official test: 451 = 251 closed + 200 open)
  7. medvqa_halt (official test: 900 MCQ with hallucination-rejection option)

Arms recorded per question:
  - bare         : deterministic T=0 bare VLM
  - SC3          : compute-matched Self-Consistency@3 (1x T=0 + 2x T=0.6)
  - MM_TXT       : dual-channel FAISS retrieval -> text-only reference context
  - MM_ICL       : RCTS-faithful multi-turn multimodal ICL (reference images + verified answers)
  - PRA scores   : pra_qual (bare), pra_qual_mm (MM_ICL), pra_qual_txt (MM_TXT), pra_gain, pra_gain_txt
  - Gates        : GATE_EASY, GATE_PRA_ARB, GATE_EASY_ARB, GATE_VIS_PRA (high visual sim override + PRA arb)

Commands:
  run     Run evaluation on one dataset (--dataset <ds> --bank_scope indomain|global --n 0).
  report  Generate KB_7DS_EVAL_REPORT.md and KB_7DS_EVAL_SUMMARY.json (including delta vs 4-dataset small-bank baseline).
"""

from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
from PIL import Image

BRIDGE = Path(__file__).resolve().parent
ZJ1 = BRIDGE.parent
KB_DIR = Path("/home/wtchen/ZJ/datasets/med_kb_unified")
FAISS_ROOT = KB_DIR / "faiss_banks"
OUT_DIR = BRIDGE / "results/proof/kb_7ds"

sys.path.insert(0, str(ZJ1))
sys.path.insert(0, str(BRIDGE))

from build_unified_kb_faiss import (  # noqa: E402
    ALL_7_DATASETS,
    FastDualRetriever,
    fast_encode_images,
    fast_encode_texts,
    load_eval_items_7ds,
)
from eval_mm_rcts import _extract_reason, extract_mm_icl_letter  # noqa: E402
from eval_slake_vqarad import (  # noqa: E402
    _extract_open_answer,
    call_open_vlm,
    majority_vote,
    norm_text,
    open_metrics,
    prompt_closed_txt_rag,
    prompt_open_bare,
    prompt_open_txt_rag,
)
from mm_retriever import ClipImageEncoder, MedCPTTextEncoder, pick_device  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from proof_experiments import boot_ci, exact_mcnemar  # noqa: E402
from rcts_variants import answer_text_of  # noqa: E402
from reward import PraReward  # noqa: E402
from run_full_rcts_answer_cot import (  # noqa: E402
    allowed_letters,
    call_vlm,
    prompt_bare,
    question_only_text,
)

# Question-Gated Visual Reranking (txt_img: MedCPT top-30 -> 0.5*txt + 0.5*CLIP_img)
# dominates rrf, txt_only, and img_only on ALL 7 medical VQA datasets in KB_7DS_RETRIEVAL_DIAG.md!
DEFAULT_RET_MODE = {
    "mmmu": "txt_img",
    "omnimedvqa": "txt_img",
    "pmcvqa": "txt_img",
    "medx": "txt_img",
    "medvqa_halt": "txt_img",
    "slake": "txt_img",
    "vqarad": "txt_img",
}


def load_b64_image(path_str: str, max_side: int = 1024) -> str:
    """Load any local image path as base64 JPEG/RGB (downscaled safely if huge)."""
    p = Path(path_str)
    with Image.open(p) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def call_mm_icl_kb(
    rpm,
    q: Dict[str, Any],
    q_img_b64: str,
    hits: Sequence[Dict[str, Any]],
    model: str,
    is_closed: bool,
    valid: set,
    letters: str,
    temperature: float = 0.0,
    max_tokens: int = 200,
) -> Tuple[str, str]:
    if is_closed:
        sys_msg = (
            "You are a medical visual question answering expert. Each previous turn shows a reference medical image, "
            "its question, and its verified answer. Compare the CURRENT image carefully against the reference images—"
            f'they are DIFFERENT cases. ALWAYS start with "Final Answer: X" (one of {letters}), then write '
            '"BECAUSE:" followed by one concise visual sentence.'
        )
    else:
        sys_msg = (
            "You are a medical visual question answering expert. Each previous turn shows a reference medical image, "
            "its question, and its verified concise answer. Compare the CURRENT image carefully against the reference "
            'images—they are DIFFERENT cases. ALWAYS start with "Final Answer: <short medical phrase>", then write '
            '"BECAUSE:" followed by one concise visual sentence.'
        )
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for h in hits:
        rec = h["record"]
        try:
            h_img = load_b64_image(rec["image_path"], max_side=448)
        except Exception:
            continue
        meta = rec.get("meta") or {}
        meta_s = ", ".join(f"{k}={v}" for k, v in meta.items() if v and k not in ("hf_split", "cab_split", "n_images"))
        extra = f" [{meta_s}]" if meta_s else ""
        msgs.append({"role": "user", "content": f"Question: {rec.get('question','')}{extra}", "images": [h_img]})
        msgs.append({"role": "assistant", "content": f"Final Answer: {answer_text_of(rec)}"})

    if is_closed:
        q_opts = options_block(q["options"])
        q_txt = (
            f"Now answer THIS new medical image question.\nQuestion: {q['question']}\n{q_opts}\n\n"
            f'Start with "Final Answer: X" (one of {letters}), followed by "BECAUSE:" and a concise visual justification.'
        )
    else:
        q_txt = (
            f"Now answer THIS new medical image question.\nQuestion: {q['question']}\n\n"
            'Start with "Final Answer: <short medical phrase>", followed by "BECAUSE:" and a concise visual justification.'
        )
    msgs.append({"role": "user", "content": q_txt, "images": [q_img_b64]})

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
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
                timeout=240,
            )
            if resp.status_code == 200:
                last_txt = (resp.json().get("message") or {}).get("content") or ""
                ans = extract_mm_icl_letter(rpm, last_txt, valid) if is_closed else _extract_open_answer(rpm, last_txt)
                if ans:
                    return ans, last_txt[:800]
        except Exception as exc:
            print(f"    [chat retry {attempt+1}] {exc}", flush=True)
        time.sleep(2 * (attempt + 1))
    return "", last_txt[:800]


def stratified_subset(items: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Deterministic stratified sampling by answer_type (closed vs open) if n > 0 and n < len(items)."""
    if n <= 0 or n >= len(items):
        return items
    by_t: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in items:
        by_t[r.get("answer_type", "mcq")].append(r)
    if len(by_t) == 1:
        step = len(items) / n
        return [items[int(i * step)] for i in range(n)]
    out: List[Dict[str, Any]] = []
    tot = len(items)
    for k in sorted(by_t.keys()):
        grp = by_t[k]
        nk = max(1, round(n * len(grp) / tot))
        step = len(grp) / nk
        out.extend(grp[int(i * step)] for i in range(min(nk, len(grp))))
    return out[:n]


def cmd_run(args: argparse.Namespace) -> None:
    import run_pmc_vqa as rpm  # noqa: E402

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = args.dataset
    scope = args.bank_scope
    ret_mode = DEFAULT_RET_MODE[ds] if args.ret_mode == "auto" else args.ret_mode
    bank_dir = FAISS_ROOT / ("bank_kb_global" if scope == "global" else f"bank_kb_{ds}")
    assert (bank_dir / "meta.json").exists(), f"FAISS bank not built yet: {bank_dir}"

    eval_sets = load_eval_items_7ds()
    items = stratified_subset(eval_sets[ds], args.n)
    out_f = OUT_DIR / f"kb7_{scope}_{ds}.jsonl"

    done_uids = set()
    if out_f.exists():
        for line in out_f.open("r", encoding="utf-8"):
            if line.strip():
                try:
                    done_uids.add(json.loads(line)["uid"])
                except Exception:
                    pass

    todo = [(i, r) for i, r in enumerate(items) if r["uid"] not in done_uids]
    if not todo:
        print(f"[{ds}|{scope}] already complete ({len(done_uids)}/{len(items)})", flush=True)
        return

    # Load exact paired bare / SC@3 / pra_qual from 4-dataset small-bank baseline if present
    # (gives strict paired comparison AND skips 3 redundant bare VLM calls per question!)
    paired_cache: Dict[str, Dict[str, Any]] = {}
    base_f = BRIDGE / "results/proof" / f"mm_rcts_{ds}.jsonl"
    if base_f.exists():
        for line in base_f.open("r", encoding="utf-8"):
            if line.strip():
                try:
                    pr_row = json.loads(line)
                    if pr_row.get("bare") and pr_row.get("bare_samples"):
                        paired_cache[pr_row["uid"]] = pr_row
                except Exception:
                    pass
        if paired_cache:
            print(f"[{ds}|{scope}] loaded {len(paired_cache)} paired bare/SC@3 baselines from {base_f.name}", flush=True)

    enc_dev = args.enc_device or pick_device(3000)
    clip_enc = ClipImageEncoder(device=enc_dev)
    txt_enc = MedCPTTextEncoder(device=enc_dev)
    ret = FastDualRetriever(bank_dir, load_npy=(scope != "global"))

    # Pre-encode only the todo queries (fast, GPU)
    todo_items = [r for _, r in todo]
    q_img_embs, _ = fast_encode_images(clip_enc, [r["image_path"] for r in todo_items], batch_size=64, label=f"q_{ds}")
    q_txt_embs = fast_encode_texts(
        txt_enc,
        [question_only_text(r["question"], r.get("options") or {}) for r in todo_items],
        batch_size=64,
        label=f"q_{ds}",
    )
    # Free encoder VRAM before loading PRA reward model
    del clip_enc, txt_enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rm = None
    if not args.no_pra:
        rm_dev = args.rm_device
        if rm_dev == "auto":
            rm_dev = pick_device(10000)
        print(f"[{ds}|{scope}] loading PRA reward model on {rm_dev}...", flush=True)
        rm = PraReward(device=rm_dev)

    print(
        f"[{ds}|{scope}] todo={len(todo)}/{len(items)} bank_n={ret.meta['n_docs']} ret_mode={ret_mode} "
        f"model={args.model} pra={'off' if rm is None else rm.device}",
        flush=True,
    )

    t0 = time.time()
    with out_f.open("a", encoding="utf-8") as fout:
        for k_idx, (_, q) in enumerate(todo):
            is_closed = q.get("answer_type", "mcq") in ("mcq", "closed")
            img_b64 = load_b64_image(q["image_path"])

            # 1. Dual-channel FAISS retrieval (leak-free bank + runtime uid guard)
            hits = ret.search_vecs(
                q_img_embs[k_idx],
                q_txt_embs[k_idx],
                mode=ret_mode,
                top_k=args.top_k,
                cand_k=40,
                rrf_k=60,
                exclude_uid=q["uid"],
            )
            if not hits:
                continue
            hit_recs = [h["record"] for h in hits]

            # 2. Bare T=0 + 2x T=0.6 samples (reuse exact paired baseline if available)
            cached = paired_cache.get(q["uid"])
            bare_raw = ""
            if is_closed:
                opts_txt = options_block(q["options"])
                letters = allowed_letters(q["options"], q["gold"])
                valid = set(letters.split("|"))
                if cached and cached.get("bare"):
                    bare = cached["bare"]
                    bare_samples = list(cached["bare_samples"])
                    bare_agree = int(cached.get("bare_agree") or sum(1 for a in bare_samples if a == bare))
                    sc3 = majority_vote(bare_samples, bare)
                else:
                    bare, bare_raw = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img_b64, args.model, 0.0, 260, valid)
                    bare_samples = [bare]
                    for _ in range(2):
                        s, _ = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img_b64, args.model, 0.6, 220, valid)
                        bare_samples.append(s or bare)
                    bare_agree = sum(1 for a in bare_samples if a == bare)
                    sc3 = majority_vote(bare_samples, bare)
            else:
                opts_txt, letters, valid = "", "", set()
                bare, bare_raw = call_open_vlm(rpm, prompt_open_bare(q["question"]), img_b64, args.model, 0.0, 180)
                bare_samples = [bare]
                for _ in range(2):
                    s, _ = call_open_vlm(rpm, prompt_open_bare(q["question"]), img_b64, args.model, 0.6, 160)
                    bare_samples.append(s or bare)
                bn = norm_text(bare)
                bare_agree = sum(1 for a in bare_samples if norm_text(a) == bn and bn != "")
                sc3 = majority_vote(bare_samples, bare)

            # 3. Multimodal retrieval arms: MM_TXT + MM_ICL
            if is_closed:
                mm_txt, mm_txt_raw = call_vlm(
                    rpm, prompt_closed_txt_rag(q["question"], opts_txt, hit_recs, letters), img_b64, args.model, 0.0, 260, valid
                )
            else:
                mm_txt, mm_txt_raw = call_open_vlm(rpm, prompt_open_txt_rag(q["question"], hit_recs), img_b64, args.model, 0.0, 180)

            mm_icl, mm_icl_raw = call_mm_icl_kb(
                rpm, q, img_b64, hits, args.model, is_closed, valid, letters, temperature=0.0, max_tokens=200
            )

            # 4. PRA quality arbitration (hat_r_qual before/after retrieval)
            pra_qual = pra_qual_mm = pra_qual_txt = None
            pra_gain = pra_gain_txt = None
            if rm is not None:
                q_opts = q["options"] if is_closed else {"A": bare or "N/A", "B": mm_icl or "N/A"}
                if cached and cached.get("pra_qual") is not None:
                    pra_qual = float(cached["pra_qual"])
                else:
                    bare_reason = _extract_reason(rpm, bare_raw, bare)
                    step_bare = f"Step 1: {bare_reason} Therefore, the answer is ({bare})."
                    pra_qual = round(rm.step_reward(q["question"], q_opts, "", [], step_bare), 4)

                ctx = "\n".join(
                    f"Case {i}: Q: {r.get('question','')} -> Verified Answer: {answer_text_of(r)}"
                    for i, r in enumerate(hit_recs, 1)
                )[:2000]

                mm_use = mm_icl or bare
                mm_reason = _extract_reason(rpm, mm_icl_raw, mm_use)
                step_mm = f"Step 1: {mm_reason} Therefore, the answer is ({mm_use})."
                pra_qual_mm = round(rm.step_reward(q["question"], q_opts, ctx, [], step_mm), 4)
                pra_gain = round(pra_qual_mm - pra_qual, 4)

                txt_use = mm_txt or bare
                txt_reason = _extract_reason(rpm, mm_txt_raw, txt_use)
                step_txt = f"Step 1: {txt_reason} Therefore, the answer is ({txt_use})."
                pra_qual_txt = round(rm.step_reward(q["question"], q_opts, ctx, [], step_txt), 4)
                pra_gain_txt = round(pra_qual_txt - pra_qual, 4)

            row = {
                "uid": q["uid"],
                "dataset": ds,
                "bank_scope": scope,
                "ret_mode": ret_mode,
                "answer_type": q.get("answer_type", "mcq"),
                "gold": q["gold"] if is_closed else q["answer_text"],
                "answer_text": q["answer_text"],
                "bare": bare,
                "bare_samples": bare_samples,
                "bare_agree": bare_agree,
                "SC3": sc3,
                "MM_TXT": mm_txt,
                "MM_ICL": mm_icl,
                "top_img_sim": round(hits[0]["img_sim"], 4),
                "top_txt_sim": round(hits[0]["txt_sim"], 4),
                "pra_qual": pra_qual,
                "pra_qual_mm": pra_qual_mm,
                "pra_qual_txt": pra_qual_txt,
                "pra_gain": pra_gain,
                "pra_gain_txt": pra_gain_txt,
                "hit_uids": [r["uid"] for r in hit_recs],
                "hit_datasets": [r.get("dataset", "") for r in hit_recs],
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if (k_idx + 1) % 10 == 0 or (k_idx + 1) == len(todo):
                elapsed = (time.time() - t0) / 60.0
                print(f"  [{ds}|{scope}] {k_idx+1}/{len(todo)} elapsed={elapsed:.1f}min", flush=True)


def _clean_open_pred(pred: str) -> str:
    s = (pred or "").strip()
    s = re.sub(r"\s*BECAUSE\s*:.*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\s*\((?:location|modality|content_type|q_lang|answer_type)=[^)]*\)", "", s, flags=re.IGNORECASE).strip()
    return s


def is_correct(pred: str, row: Dict[str, Any]) -> bool:
    if row.get("answer_type", "mcq") in ("mcq", "closed"):
        return (pred or "").strip().upper() == str(row["gold"]).strip().upper()
    return open_metrics(_clean_open_pred(pred), str(row["gold"]))["em"] > 0.5


def _fast_boot_ci(diffs: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def eval_arms(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    def _gate_vis_pra(r: Dict[str, Any], arm: str, gain_k: str, img_thr: float = 0.88) -> str:
        # High visual confidence override (fixes overconfident VLM errors on strong visual matches),
        # otherwise fall back to Easy + PRA arbitration for zero-harm protection.
        g = r.get(gain_k)
        g = 0.0 if g is None else float(g)
        if float(r.get("top_img_sim") or 0.0) >= img_thr and g >= -0.05:
            return r[arm] or r["bare"]
        if r.get("bare_agree", 0) >= 3:
            return r["bare"]
        return (r[arm] or r["bare"]) if g > 0.0 else r["bare"]

    arms = {
        "bare": lambda r: r["bare"],
        "SC@3": lambda r: r["SC3"],
        "MM_TXT": lambda r: r["MM_TXT"],
        "MM_ICL": lambda r: r["MM_ICL"],
        "GATE_EASY(ICL)": lambda r: r["bare"] if r.get("bare_agree", 0) >= 3 else (r["MM_ICL"] or r["bare"]),
        "GATE_EASY(TXT)": lambda r: r["bare"] if r.get("bare_agree", 0) >= 3 else (r["MM_TXT"] or r["bare"]),
        "GATE_PRA_ARB(ICL)": lambda r: (r["MM_ICL"] or r["bare"]) if (r.get("pra_gain") or 0.0) > 0.0 else r["bare"],
        "GATE_PRA_ARB(TXT)": lambda r: (r["MM_TXT"] or r["bare"]) if (r.get("pra_gain_txt") or 0.0) > 0.0 else r["bare"],
        "GATE_EASY_ARB(ICL)": lambda r: r["bare"] if r.get("bare_agree", 0) >= 3 else ((r["MM_ICL"] or r["bare"]) if (r.get("pra_gain") or 0.0) > 0.0 else r["bare"]),
        "GATE_VIS_PRA(TXT)": lambda r: _gate_vis_pra(r, "MM_TXT", "pra_gain_txt", 0.88),
        "GATE_VIS_PRA(ICL)": lambda r: _gate_vis_pra(r, "MM_ICL", "pra_gain", 0.88),
    }
    bare_ok = [1 if is_correct(r["bare"], r) else 0 for r in rows]
    n = len(rows)
    n_ok = sum(bare_ok)
    n_no = n - n_ok
    out: Dict[str, Dict[str, Any]] = {}
    for name, fn in arms.items():
        preds = [fn(r) for r in rows]
        ok = [1 if is_correct(p, r) else 0 for p, r in zip(preds, rows)]
        acc = sum(ok) / max(n, 1)
        b_acc = n_ok / max(n, 1)
        p_fix = sum(1 for b, o in zip(bare_ok, ok) if not b and o)
        m_brk = sum(1 for b, o in zip(bare_ok, ok) if b and not o)
        kr = sum(1 for b, o in zip(bare_ok, ok) if b and o) / max(n_ok, 1)
        fw = p_fix / max(n_no, 1)
        pval = exact_mcnemar(p_fix, m_brk) if name != "bare" else 1.0
        lo, hi = _fast_boot_ci([o - b for o, b in zip(ok, bare_ok)]) if name != "bare" else (0.0, 0.0)
        # Token F1 for open-ended subsets
        open_idx = [i for i, r in enumerate(rows) if r.get("answer_type") == "open"]
        f1 = float(np.mean([open_metrics(_clean_open_pred(preds[i]), rows[i]["gold"])["f1"] for i in open_idx])) if open_idx else None
        out[name] = {
            "acc": round(acc, 4),
            "delta": round(acc - b_acc, 4),
            "fix": p_fix,
            "brk": m_brk,
            "keep_right": round(kr, 4),
            "fix_wrong": round(fw, 4),
            "mcnemar_p": round(pval, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "open_f1": round(f1, 4) if f1 is not None else None,
        }
    return out


ARM_DESC: Dict[str, str] = {
    "bare": "裸答基线（无检索，T=0 单次直答）",
    "SC@3": "等算力自洽投票（无检索，1×T=0 + 2×T=0.6 多数投票）",
    "MM_TXT": "双通道检索→纯文本上下文（只喂参考题文与答案，不传参考图）",
    "MM_ICL": "双通道检索→多轮图文 ICL（逐轮喂参考图+题+答案，对齐 RCTS）",
    "GATE_EASY(ICL)": "简单题自洽门控 [ICL]（3次裸答全一致则保 bare，否则用 MM_ICL）",
    "GATE_EASY(TXT)": "简单题自洽门控 [TXT]（3次裸答全一致则保 bare，否则用 MM_TXT）",
    "GATE_PRA_ARB(ICL)": "PRA 过程奖励仲裁 [ICL]（检索后 Δr_qual > 0 才用 MM_ICL，否则保 bare）",
    "GATE_PRA_ARB(TXT)": "PRA 过程奖励仲裁 [TXT]（检索后 Δr_qual > 0 才用 MM_TXT，否则保 bare）",
    "GATE_EASY_ARB(ICL)": "Easy 拦截 + PRA 仲裁双保险 [ICL]（最保守零伤害策略）",
    "GATE_VIS_PRA(TXT)": "视觉强匹配覆写 + Easy/PRA 门控 [TXT]（top_img≥0.88且Δr≥-0.05直通，余走双保险）",
    "GATE_VIS_PRA(ICL)": "视觉强匹配覆写 + Easy/PRA 门控 [ICL]（top_img≥0.88且Δr≥-0.05直通，余走双保险）",
}

ARM_SHORT: Dict[str, str] = {
    "bare": "裸答基线",
    "SC@3": "3次自洽投票",
    "MM_TXT": "双通检+纯文参考",
    "MM_ICL": "双通检+多图ICL",
    "GATE_EASY(ICL)": "Easy门控(ICL)",
    "GATE_EASY(TXT)": "Easy门控(TXT)",
    "GATE_PRA_ARB(ICL)": "PRA仲裁(ICL)",
    "GATE_PRA_ARB(TXT)": "PRA仲裁(TXT)",
    "GATE_EASY_ARB(ICL)": "Easy+PRA双保险",
    "GATE_VIS_PRA(TXT)": "视觉覆写+PRA(TXT)",
    "GATE_VIS_PRA(ICL)": "视觉覆写+PRA(ICL)",
}

DS_META: Dict[str, Tuple[str, str]] = {
    "mmmu": ("MMMU-Med（高裸答综合医学多选）", "229"),
    "omnimedvqa": ("OmniMedVQA（多模态多部位医学影像选择）", "87,983"),
    "pmcvqa": ("PMC-VQA（PubMed 文献复杂影像选择）", "362,180"),
    "medx": ("MedXpertQA-MM（高难医学专家 10 选题）", "1,798"),
    "slake": ("SLAKE（英文放射影像 Closed+Open）", "4,767"),
    "vqarad": ("VQA-RAD（放射影像 Closed+Open）", "1,793"),
    "medvqa_halt": ("MedVQA-HALT（医学视觉幻觉拒答专项）", "495"),
}


def cmd_report(args: argparse.Namespace) -> None:
    scope = args.bank_scope
    summary: Dict[str, Any] = {"bank_scope": scope, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": {}}

    ds_rows: Dict[str, List[Dict[str, Any]]] = {}
    ds_res: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ds in ALL_7_DATASETS:
        p = OUT_DIR / f"kb7_{scope}_{ds}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]
        if not rows:
            continue
        ds_rows[ds] = rows
        ds_res[ds] = eval_arms(rows)
        summary["datasets"][ds] = {"n": len(rows), "all": ds_res[ds]}

    total_n = sum(len(v) for v in ds_rows.values())
    all_rows = [r for ds in ALL_7_DATASETS if ds in ds_rows for r in ds_rows[ds]]
    pooled_res = eval_arms(all_rows) if all_rows else {}

    lines = [
        f"# 新统一医学知识库（FAISS 双通道, scope=`{scope}`）全 7 数据集最终评测报告",
        "",
        f"> **更新时间**：{summary['updated_at']}  ",
        f"> **评测主干**：`qwen2.5vl:32b`（VLM）+ `qwen3-4b-pra-reward-v1.0`（PRA 过程奖励 `hat_r_qual`）+ CLIP ViT-L/14 & MedCPT 双通道 FAISS（`txt_img` 跨模态重排，Top-3）  ",
        f"> **当前累计评测总量**：**n = {total_n}**（涵盖 7 个医学 VQA 基准；检索范围 `scope={scope}` 表示使用各数据集严格无图/无题泄漏的域内训练集库）",
        "",
        "---",
        "",
        "## 一、简称与评测指标速查说明",
        "",
        "### 1.1 方法臂简称（括号 `(ICL)` 表示候选检索臂为多图 `MM_ICL`，`(TXT)` 表示纯文 `MM_TXT`）",
        "",
        "| 方法简称 | 简明中文含义 | 精确策略逻辑 |",
        "|---|---|---|",
    ]
    for k, desc in ARM_DESC.items():
        lines.append(f"| `{k}` | {ARM_SHORT[k]} | {desc} |")

    lines += [
        "",
        "### 1.2 指标列与任务子集简称",
        "",
        "| 简称 | 含义与计算方式 |",
        "|---|---|",
        "| **`Acc / EM`** | 选择题与是非题（`closed`）为标准准确率 Accuracy；开放短答题（`open`）为归一化精确/核心词匹配率 Exact Match（EM）。 |",
        "| **`Δ vs bare` / `Δ`** | 当前方法相对 `bare` 裸答基线的准确率净变化（例如 `+0.280` 即 `+28.0` 个百分点）。 |",
        "| **`+改对/-改错` / `+Fix/-Brk`** | 逐题配对转移：`+Fix` 为裸答错但本方法纠对的题数；`-Brk` 为裸答原本对但被改错的题数。 |",
        "| **`Keep-Right`（守对率 KR）** | 在 `bare` 本来答对的题目中仍保持答对的比例（越接近 `1.000` 越无负迁移/倒退）。 |",
        "| **`Fix-Wrong`（纠错率 FW）** | 在 `bare` 本来答错的题目中被成功救回的比例（`Fix / bare_wrong`）。 |",
        "| **`McNemar p`** | 配对二分类精确 McNemar 检验 p 值（`< 0.05` 为统计显著，`0.0000` 表示 `p < 0.00005`）。 |",
        "| **`95% CI`** | 对逐题配对差值做 2,000 次 Bootstrap 自助重采样得到的 95% 置信区间。 |",
        "| **`Token-F1`** | 仅开放题（`open`）报告：预测短语与标准答案在归一化词袋上的 F1 软匹配分。 |",
        "| **`closed` / `open`** | SLAKE 与 VQA-RAD 的两类题型：`closed` 为是非题（Yes/No 封装为 A/B），`open` 为无选项开放短答题。 |",
        "| **`Macro-7` / `Macro-6`** | 7 个数据集等权宏平均；`Macro-6` 为剔除全拒答专项库 `medvqa_halt` 后的 6 个常规医学 VQA 宏平均。 |",
        "",
        "---",
        "",
        f"## 二、全 7 数据集核心结果合并总表（累计 n={total_n}）",
        "",
    ]

    present_ds = [ds for ds in ALL_7_DATASETS if ds in ds_res]
    if present_ds:
        # Dataset summary header
        lines += [
            "| 方法简称（中文含义） | " + " | ".join(f"{ds}<br>(n={len(ds_rows[ds])})" for ds in present_ds) + " | Pooled<br>(n=" + str(total_n) + ") | Macro-7 | Macro-6<br>(去HALT) | 汇总 KR | 汇总 p |",
            "|---|" + "---:|" * (len(present_ds) + 5),
        ]
        bare_m7 = sum(ds_res[d]["bare"]["acc"] for d in present_ds) / len(present_ds)
        ds_no_halt = [d for d in present_ds if d != "medvqa_halt"]
        bare_m6 = sum(ds_res[d]["bare"]["acc"] for d in ds_no_halt) / max(len(ds_no_halt), 1)
        for arm in ARM_DESC.keys():
            vals = []
            for d in present_ds:
                m = ds_res[d][arm]
                if arm == "bare":
                    vals.append(f"**{m['acc']:.3f}**")
                else:
                    vals.append(f"{m['acc']:.3f} ({m['delta']*100:+.1f})")
            pm = pooled_res[arm]
            m7 = sum(ds_res[d][arm]["acc"] for d in present_ds) / len(present_ds)
            m6 = sum(ds_res[d][arm]["acc"] for d in ds_no_halt) / max(len(ds_no_halt), 1)
            p_s = f"**{pm['acc']:.3f}**" if arm == "bare" else f"**{pm['acc']:.3f}** ({pm['delta']*100:+.1f})"
            m7_s = f"**{m7:.3f}**" if arm == "bare" else f"{m7:.3f} ({(m7-bare_m7)*100:+.1f})"
            m6_s = f"**{m6:.3f}**" if arm == "bare" else f"{m6:.3f} ({(m6-bare_m6)*100:+.1f})"
            lines.append(
                f"| `{arm}`<br>_{ARM_SHORT[arm]}_ | " + " | ".join(vals) + f" | {p_s} | {m7_s} | {m6_s} | {pm['keep_right']:.3f} | {pm['mcnemar_p']:.4f} |"
            )
        lines.append("")

        # Paired 4-dataset comparison vs old small bank (n=399)
        four_ds = ["mmmu", "omnimedvqa", "pmcvqa", "medx"]
        if all(d in ds_rows for d in four_ds):
            p4_rows = [r for d in four_ds for r in ds_rows[d]]
            p4 = eval_arms(p4_rows)
            lines += [
                "---",
                "",
                "## 三、前 4 库严格配对升级对照（n=399：旧百条小库 RRF vs 新 45.9 万 FAISS 双通道 `txt_img`）",
                "",
                "| 版本（同一批 399 题配对） | `bare`<br>裸答基线 | `SC@3`<br>3次自洽 | `MM_TXT`<br>双通检+纯文 | `MM_ICL`<br>双通检+多图 | `GATE_PRA_ARB(ICL)`<br>PRA仲裁(ICL) | `GATE_VIS_PRA(ICL)`<br>视觉覆写+PRA(ICL) |",
                "|---|---:|---:|---:|---:|---:|---:|",
                "| 旧百条小库（LOO + RRF） | 0.466 | 0.466 (+0.0) | 0.497 (+3.1) | 0.494 (+2.8) | — | — |",
                (
                    f"| **新 FAISS 统一库（`txt_img`）** | **{p4['bare']['acc']:.3f}** | "
                    f"{p4['SC@3']['acc']:.3f} ({p4['SC@3']['delta']*100:+.1f}) | "
                    f"**{p4['MM_TXT']['acc']:.3f}** ({p4['MM_TXT']['delta']*100:+.1f}) | "
                    f"**{p4['MM_ICL']['acc']:.3f}** ({p4['MM_ICL']['delta']*100:+.1f}) | "
                    f"**{p4['GATE_PRA_ARB(ICL)']['acc']:.3f}** ({p4['GATE_PRA_ARB(ICL)']['delta']*100:+.1f}, KR={p4['GATE_PRA_ARB(ICL)']['keep_right']:.3f}) | "
                    f"**{p4['GATE_VIS_PRA(ICL)']['acc']:.3f}** ({p4['GATE_VIS_PRA(ICL)']['delta']*100:+.1f}, +{p4['GATE_VIS_PRA(ICL)']['fix']}/-{p4['GATE_VIS_PRA(ICL)']['brk']}, KR={p4['GATE_VIS_PRA(ICL)']['keep_right']:.3f}, p={p4['GATE_VIS_PRA(ICL)']['mcnemar_p']:.4f}) |"
                ),
                "",
            ]

    lines += [
        "---",
        "",
        "## 四、7 个数据集逐库详细评测表（含 Closed / Open 分题型明细）",
        "",
    ]

    for ds in present_ds:
        rows = ds_rows[ds]
        res = ds_res[ds]
        ds_title, bank_sz = DS_META.get(ds, (ds, "-"))
        lines += [
            f"### {ds} — {ds_title}（评测 n={len(rows)}，无泄漏域内库={bank_sz} 条）",
            "",
            "| 方法简称 | 简明含义 | Acc / EM | Δ vs bare | +改对/-改错 | Keep-Right | Fix-Wrong | McNemar p | 95% CI |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, m in res.items():
            lines.append(
                f"| `{name}` | {ARM_SHORT.get(name, '')} | **{m['acc']:.3f}** | {m['delta']:+.3f} | +{m['fix']}/-{m['brk']} | "
                f"{m['keep_right']:.3f} | {m['fix_wrong']:.3f} | {m['mcnemar_p']:.4f} | [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}] |"
            )
        lines.append("")

        # Split breakdown for SLAKE / VQA-RAD (Closed vs Open)
        for st in ("closed", "open"):
            sub = [r for r in rows if r.get("answer_type") == st]
            if sub:
                sres = eval_arms(sub)
                summary["datasets"][ds][st] = {"n": len(sub), "arms": sres}
                st_cn = "封闭式是非题 Yes/No" if st == "closed" else "开放式短答题 Open-ended"
                lines.append(f"#### {ds} — `{st}`（{st_cn}，n={len(sub)}）")
                lines.append("")
                hdr = "| 方法简称 | 简明含义 | Acc / EM | Δ | +Fix/-Brk | Keep-Right |" + (" Token-F1 |" if st == "open" else "")
                sep = "|---|---|---:|---:|---:|---:|" + ("---:|" if st == "open" else "")
                lines += [hdr, sep]
                for name, m in sres.items():
                    f1_s = f" {m['open_f1']:.3f} |" if (st == "open" and m["open_f1"] is not None) else ""
                    lines.append(
                        f"| `{name}` | {ARM_SHORT.get(name, '')} | **{m['acc']:.3f}** | {m['delta']:+.3f} | +{m['fix']}/-{m['brk']} | {m['keep_right']:.3f} |{f1_s}"
                    )
                lines.append("")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"KB_7DS_EVAL_SUMMARY_{scope}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path = OUT_DIR / f"KB_7DS_EVAL_REPORT_{scope}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"\nSaved -> {md_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--dataset", required=True, choices=ALL_7_DATASETS)
    pr.add_argument("--bank_scope", default="indomain", choices=["indomain", "global"])
    pr.add_argument("--ret_mode", default="auto", choices=["auto", "rrf", "txt_img", "img_only", "txt_only"])
    pr.add_argument("--top_k", type=int, default=3)
    pr.add_argument("--n", type=int, default=0, help="0 = full eval split; >0 = deterministic stratified subset")
    pr.add_argument("--model", default="qwen2.5vl:32b")
    pr.add_argument("--enc_device", default="")
    pr.add_argument("--rm_device", default="auto")
    pr.add_argument("--no_pra", action="store_true")

    prep = sub.add_parser("report")
    prep.add_argument("--bank_scope", default="indomain", choices=["indomain", "global"])

    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "report":
        cmd_report(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
