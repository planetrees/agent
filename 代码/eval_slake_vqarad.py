#!/usr/bin/env python3
"""Official Train->Test Multimodal RCTS + Easy/PRA Gating evaluation for SLAKE and VQA-RAD.

Supports both Closed (Yes/No) and Open-ended questions with zero train/test leakage:
  - Bank: official train split (SLAKE 4919, VQA-RAD 1793), indexed with CLIP ViT-L/14 + MedCPT RRF (k=60).
  - Eval: official test split (SLAKE 1061 = 355 closed + 706 open; VQA-RAD 451 = 251 closed + 200 open).
  - Arms:
      * bare         : deterministic T=0 bare VLM
      * SC@3         : compute-matched Self-Consistency@3 (1x T=0 + 2x T=0.6 bare majority vote)
      * MM_TXT       : RRF multimodal retrieval, text-only neighbour context (no neighbour images)
      * MM_ICL       : RCTS-faithful multi-turn multimodal ICL with neighbour images + answers
      * GATE_EASY    : Easy (bare_agree==3) -> bare, Hard -> MM_ICL
      * GATE_PRA_ARB : Post-retrieval PRA quality gain arbitration (pra_gain > 0.05 -> MM_ICL else bare)
      * GATE_EASY_ARB: Easy -> bare, Hard & pra_gain > 0 -> MM_ICL else bare
      * GATE_FULL    : Easy -> bare, Hard & top_img_sim >= 0.80 & pra_gain > 0 -> MM_ICL else bare
  - Metrics:
      * Closed : Accuracy, McNemar p, 95% bootstrap CI, Keep-Right / Fix-Wrong
      * Open   : Normalized Exact Match (EM), Token Recall, Token-F1, plus Keep-Right / Fix-Wrong on EM

Commands:
  build   Build CLIP+MedCPT dual FAISS banks from official train splits + run no-VLM retrieval diagnostics.
  run     Run test evaluation (--dataset slake|vqarad, --split_type all|closed|open, --n 0 for full).
  report  Generate SLAKE_VQARAD_REPORT.md and SLAKE_VQARAD_SUMMARY.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from chain_construct import load_image  # noqa: E402
from eval_mm_rcts import _extract_reason, extract_mm_icl_letter  # noqa: E402
from mm_retriever import (  # noqa: E402
    ClipImageEncoder,
    MedCPTTextEncoder,
    MultimodalRetriever,
    build_mm_bank,
    resolve_img_path,
)
from offline_collect_cot_bank import options_block  # noqa: E402
from online_rerank import read_jsonl  # noqa: E402
from proof_experiments import boot_ci, exact_mcnemar  # noqa: E402
from rcts_variants import answer_text_of  # noqa: E402
from reward import PraReward  # noqa: E402
from run_full_rcts_answer_cot import (  # noqa: E402
    allowed_letters,
    call_vlm,
    prompt_bare,
    question_only_text,
)

OUT = BRIDGE / "results/proof"
BANK_ROOT = BRIDGE / "results/mm_banks_official"

DATASET_DIR = {
    "slake": ROOT / "SLAKE",
    "vqarad": ROOT / "VQA-RAD",
}

_ARTICLES = {"a", "an", "the"}
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def norm_text(s: str) -> str:
    s = (s or "").lower().strip()
    s = s.translate(_PUNCT_TABLE)
    toks = [t for t in s.split() if t and t not in _ARTICLES]
    return " ".join(toks)


def open_metrics(pred: str, gold: str) -> Dict[str, float]:
    pn = norm_text(pred)
    gn = norm_text(gold)
    em = 1.0 if (pn and gn and (pn == gn or (len(gn) >= 3 and gn in pn.split()))) else 0.0
    if pn == gn and gn != "":
        em = 1.0
    pt = pn.split()
    gt = gn.split()
    if not pt or not gt:
        return {"em": em, "recall": 0.0, "f1": 0.0}
    common = collections.Counter(pt) & collections.Counter(gt)
    overlap = sum(common.values())
    if overlap == 0:
        return {"em": em, "recall": 0.0, "f1": 0.0}
    prec = overlap / len(pt)
    rec = overlap / len(gt)
    f1 = 2 * prec * rec / (prec + rec)
    return {"em": em, "recall": rec, "f1": f1}


def majority_vote(samples: Sequence[str], default: str) -> str:
    norm_map: Dict[str, str] = {}
    cnt: collections.Counter[str] = collections.Counter()
    for s in samples:
        k = norm_text(s)
        if not k:
            continue
        norm_map.setdefault(k, s)
        cnt[k] += 1
    if not cnt:
        return default
    top_v = max(cnt.values())
    leaders = [k for k, v in cnt.items() if v == top_v]
    dk = norm_text(default)
    if dk in leaders:
        return default
    return norm_map[sorted(leaders)[0]]


def _extract_open_answer(rpm, raw: str) -> str:
    def _strip_tail(s: str) -> str:
        s = re.sub(r"\s*BECAUSE\s*:.*$", "", s or "", flags=re.IGNORECASE).strip()
        s = re.sub(r"\s*\((?:location|modality|content_type|q_lang|answer_type)=[^)]*\)", "", s, flags=re.IGNORECASE).strip()
        return s.strip('"\' ')

    d = rpm.extract_json_from_text(raw or "") or {}
    if isinstance(d, dict) and d.get("answer"):
        return _strip_tail(str(d["answer"]))
    txt = (raw or "").strip()
    m = re.search(r"final\s+answer\s*[:\-]\s*([^\n\.]+)", txt, re.IGNORECASE)
    if m:
        return _strip_tail(m.group(1))
    first = txt.splitlines()[0].strip() if txt else ""
    first = re.sub(r"^(?:answer|response)\s*[:\-]\s*", "", first, flags=re.IGNORECASE).strip()
    return _strip_tail(first)[:120]


def prompt_open_bare(question: str) -> str:
    return (
        "You are a medical visual question answering expert. Examine the medical image carefully and "
        "answer the question concisely with the shortest accurate medical phrase (e.g., an organ, modality, "
        "finding, location, or count).\n"
        'Output STRICT JSON only: {"answer": "<short answer>", "reason": "<one concise visual sentence>"}\n\n'
        f"[Question]\n{question}\n"
    )


def prompt_open_txt_rag(question: str, hits: Sequence[Dict[str, Any]]) -> str:
    refs = []
    for i, h in enumerate(hits, 1):
        refs.append(f"Case {i}: Q: {h.get('question','')} -> Verified Answer: {answer_text_of(h)}")
    ctx = "\n".join(refs)
    return (
        "You are a medical visual question answering expert. Below are verified answers from similar "
        "reference cases (DIFFERENT images). Use them only as domain reference while basing your decision "
        "primarily on the CURRENT image.\n"
        'Output STRICT JSON only: {"answer": "<short answer>", "reason": "<one concise visual sentence>"}\n\n'
        f"[Reference Cases]\n{ctx}\n\n[Current Question]\n{question}\n"
    )


def prompt_closed_txt_rag(question: str, opts_txt: str, hits: Sequence[Dict[str, Any]], letters: str) -> str:
    refs = []
    for i, h in enumerate(hits, 1):
        refs.append(f"Case {i}: Q: {h.get('question','')} -> Verified Answer: {answer_text_of(h)}")
    ctx = "\n".join(refs)
    return (
        "You are a medical visual question answering expert. Below are verified answers from similar "
        "reference cases (DIFFERENT images). Compare carefully with the CURRENT image.\n"
        f'Output STRICT JSON only: {{"answer": "{letters}", "reason": "<one concise visual sentence>"}}\n\n'
        f"[Reference Cases]\n{ctx}\n\n[Current Question]\n{question}\n\n[Options]\n{opts_txt}\n"
    )


def call_open_vlm(rpm, prompt: str, img_b64: str, model: str, temperature: float = 0.0, max_tokens: int = 240) -> Tuple[str, str]:
    raw = rpm.call_ollama(prompt, model=model, temperature=temperature, max_tokens=max_tokens, images=[img_b64])
    return _extract_open_answer(rpm, raw or ""), (raw or "")[:800]


def call_mm_icl_unified(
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
        try:
            h_img = load_image(rpm, h)
        except Exception:
            continue
        meta = h.get("meta") or {}
        meta_s = ", ".join(f"{k}={v}" for k, v in meta.items() if v)
        extra = f" ({meta_s})" if meta_s else ""
        msgs.append({"role": "user", "content": f"Question: {h.get('question','')}", "images": [h_img]})
        msgs.append({"role": "assistant", "content": f"Final Answer: {answer_text_of(h)}{extra}"})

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
                    "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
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


def cmd_build(args) -> None:
    import run_pmc_vqa as rpm

    dev = args.device or None
    clip_enc = ClipImageEncoder(device=dev)
    txt_enc = MedCPTTextEncoder(device=dev)
    print(f"[build] CLIP={clip_enc.device} MedCPT={txt_enc.device}", flush=True)

    lines = ["# SLAKE & VQA-RAD Official Train->Test Multimodal Retrieval Diagnostic", ""]
    diag_summary: Dict[str, Any] = {}

    for ds in args.datasets:
        d_dir = DATASET_DIR[ds]
        tr_f = d_dir / f"{ds}_train.jsonl"
        te_f = d_dir / f"{ds}_test.jsonl"
        bank_dir = BANK_ROOT / f"bank_mm_{ds}_train"

        if (bank_dir / "index_image.faiss").exists() and (bank_dir / "meta.json").exists():
            info = json.loads((bank_dir / "meta.json").read_text(encoding="utf-8"))
            print(f"[{ds}] reuse existing bank: n_docs={info.get('n_docs')}", flush=True)
        else:
            info = build_mm_bank(rpm, [tr_f], bank_dir, statuses=None, clip_enc=clip_enc, txt_enc=txt_enc)
            print(f"[{ds}] built bank: {info}", flush=True)

        # No-VLM retrieval diagnostic: test queries -> train bank (zero leakage)
        ret = MultimodalRetriever(bank_dir, clip_enc=clip_enc, txt_enc=txt_enc)
        te_rows = read_jsonl(te_f)
        te_imgs = [resolve_img_path(rpm, r) for r in te_rows]
        te_txts = [question_only_text(r.get("question") or "", r.get("options") or {}) for r in te_rows]
        t0 = time.time()
        q_img_embs = clip_enc.encode_paths(te_imgs, batch_size=32)
        q_txt_embs = txt_enc.encode_texts(te_txts, batch_size=32)
        np.save(bank_dir / "test_image_embs.npy", q_img_embs)
        np.save(bank_dir / "test_text_embs.npy", q_txt_embs)
        print(f"[{ds}] encoded {len(te_rows)} test queries in {time.time()-t0:.1f}s", flush=True)

        train_n = int(info.get("n_docs", len(ret.records)))
        ds_res: Dict[str, Any] = {"train_n": train_n, "test_n": len(te_rows), "modes": {}}
        lines.append(f"## {ds} (train_bank={train_n}, test={len(te_rows)})")
        for mode in ("text", "image", "rrf"):
            img_sims, txt_sims = [], []
            top1_ok, top3_ok = 0, 0
            c_top1 = c_n = o_top1 = o_n = 0
            for i, rec in enumerate(te_rows):
                hits = ret.search_vecs(q_img_embs[i], q_txt_embs[i], mode=mode, top_k=3, cand_k=20, rrf_k=60)
                if not hits:
                    continue
                img_sims.append(hits[0]["img_sim"])
                txt_sims.append(hits[0]["txt_sim"])
                g = norm_text(rec.get("answer_text") or "")
                h_ans = [norm_text(answer_text_of(h)) for h in hits]
                t1 = int(bool(g) and h_ans[0] == g)
                t3 = int(bool(g) and g in h_ans)
                top1_ok += t1
                top3_ok += t3
                if rec.get("answer_type") == "closed":
                    c_n += 1
                    c_top1 += t1
                else:
                    o_n += 1
                    o_top1 += t1
            m_stat = {
                "top1_img_sim": round(float(np.mean(img_sims)), 4),
                "top1_txt_sim": round(float(np.mean(txt_sims)), 4),
                "top1_same_ans": round(top1_ok / max(1, len(te_rows)), 4),
                "top3_has_ans": round(top3_ok / max(1, len(te_rows)), 4),
                "closed_top1_same_ans": round(c_top1 / max(1, c_n), 4),
                "open_top1_same_ans": round(o_top1 / max(1, o_n), 4),
            }
            ds_res["modes"][mode] = m_stat
            lines.append(
                f"- {mode:6s}: img_sim={m_stat['top1_img_sim']:.3f} txt_sim={m_stat['top1_txt_sim']:.3f} | "
                f"top1_same={m_stat['top1_same_ans']:.3f} (closed={m_stat['closed_top1_same_ans']:.3f}, "
                f"open={m_stat['open_top1_same_ans']:.3f}) | top3_has={m_stat['top3_has_ans']:.3f}"
            )
        lines.append("")
        diag_summary[ds] = ds_res

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SLAKE_VQARAD_RETRIEVAL_DIAG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "SLAKE_VQARAD_RETRIEVAL_DIAG.json").write_text(json.dumps(diag_summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def cmd_run(args) -> None:
    import run_pmc_vqa as rpm

    ds = args.dataset
    d_dir = DATASET_DIR[ds]
    te_f = d_dir / f"{ds}_test.jsonl"
    bank_dir = BANK_ROOT / f"bank_mm_{ds}_train"
    if not (bank_dir / "index_image.faiss").exists():
        raise FileNotFoundError(f"Bank not built yet: {bank_dir}. Run `build` first.")

    ret = MultimodalRetriever(bank_dir, clip_enc=None, txt_enc=None)
    q_img_embs = np.load(bank_dir / "test_image_embs.npy")
    q_txt_embs = np.load(bank_dir / "test_text_embs.npy")
    rm: Optional[PraReward] = None if args.no_pra else PraReward(device=args.rm_device or None)

    te_rows = read_jsonl(te_f)
    indices = list(range(len(te_rows)))
    if args.split_type != "all":
        indices = [i for i in indices if te_rows[i].get("answer_type") == args.split_type]
    if args.n > 0:
        indices = indices[: args.n]

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"mm_rcts_{ds}_test.jsonl"
    done = {r["uid"] for r in read_jsonl(out)}
    todo = [i for i in indices if te_rows[i]["uid"] not in done]
    print(
        f"[{ds}] test eval todo={len(todo)}/{len(indices)} split_type={args.split_type} "
        f"fast_easy={args.fast_easy} pra={'off' if rm is None else rm.device}",
        flush=True,
    )
    t0 = time.time()

    with out.open("a", encoding="utf-8") as f:
        for k_i, idx in enumerate(todo, 1):
            q = te_rows[idx]
            is_closed = q.get("answer_type") == "closed"
            img = load_image(rpm, q)

            # 1. Question-gated visual reranking (default) or RRF/text from official TRAIN bank
            #    Fixes 'same-image different-question' pollution in multi-Q-per-image datasets (SLAKE/VQA-RAD)
            if args.ret_mode == "txt_img":
                t_sims = ret.txt_embs @ q_txt_embs[idx]
                i_sims = ret.img_embs @ q_img_embs[idx]
                cand_k = min(30, len(ret.records))
                cand_idx = np.argpartition(-t_sims, cand_k - 1)[:cand_k]
                comb = 0.5 * t_sims[cand_idx] + 0.5 * i_sims[cand_idx]
                order = cand_idx[np.argsort(-comb)]
                cand_hits = []
                for j in order:
                    rec_h = dict(ret.records[int(j)])
                    rec_h["txt_sim"] = float(t_sims[int(j)])
                    rec_h["img_sim"] = float(i_sims[int(j)])
                    rec_h["sim"] = float(0.5 * t_sims[int(j)] + 0.5 * i_sims[int(j)])
                    cand_hits.append(rec_h)
            else:
                cand_hits = ret.search_vecs(q_img_embs[idx], q_txt_embs[idx], mode=args.ret_mode, top_k=12, cand_k=30, rrf_k=60)
            same_type = [h for h in cand_hits if h.get("answer_type") == q.get("answer_type")]
            hits = (same_type[: args.top_k] if len(same_type) >= args.top_k else cand_hits[: args.top_k])
            if not hits:
                continue

            # 2. Bare + 2x T=0.6 samples (for Easy gate & SC@3 compute-matched baseline)
            if is_closed:
                opts_txt = options_block(q["options"])
                letters = allowed_letters(q["options"], q["gold"])
                valid = set(letters.split("|"))
                bare, bare_raw = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img, args.model, 0.0, 260, valid)
                bare_samples = [bare]
                for _ in range(2):
                    s, _ = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img, args.model, 0.6, 220, valid)
                    bare_samples.append(s or bare)
                bare_agree = sum(1 for a in bare_samples if a == bare)
                sc3 = majority_vote(bare_samples, bare)
            else:
                opts_txt, letters, valid = "", "", set()
                bare, bare_raw = call_open_vlm(rpm, prompt_open_bare(q["question"]), img, args.model, 0.0, 180)
                bare_samples = [bare]
                for _ in range(2):
                    s, _ = call_open_vlm(rpm, prompt_open_bare(q["question"]), img, args.model, 0.6, 160)
                    bare_samples.append(s or bare)
                bare_norm = norm_text(bare)
                bare_agree = sum(1 for a in bare_samples if norm_text(a) == bare_norm and bare_norm != "")
                sc3 = majority_vote(bare_samples, bare)

            skip_retrieval = bool(args.fast_easy and bare_agree >= 3)

            # 3. Multimodal retrieval arms (skipped on Easy if --fast_easy)
            if skip_retrieval:
                mm_txt, mm_icl, mm_icl_raw = bare, bare, bare_raw
            else:
                if is_closed:
                    mm_txt, _ = call_vlm(
                        rpm, prompt_closed_txt_rag(q["question"], opts_txt, hits, letters), img, args.model, 0.0, 260, valid
                    )
                else:
                    mm_txt, _ = call_open_vlm(rpm, prompt_open_txt_rag(q["question"], hits), img, args.model, 0.0, 180)
                mm_icl, mm_icl_raw = call_mm_icl_unified(
                    rpm, q, img, hits, args.model, is_closed, valid, letters, temperature=0.0, max_tokens=180
                )

            # 4. PRA process reward (hat_r_qual) before/after retrieval
            pra_qual_bare, pra_qual_mm, pra_gain = None, None, None
            if rm is not None and not skip_retrieval:
                q_opts = q["options"] if is_closed else {"A": bare or "N/A", "B": mm_icl or "N/A"}
                bare_reason = _extract_reason(rpm, bare_raw, bare)
                step_bare = f"Step 1: {bare_reason} Therefore, the answer is ({bare})."
                pra_qual_bare = round(rm.step_reward(q["question"], q_opts, "", [], step_bare), 4)

                ctx_mm = "\n".join(f"Case {i}: Q: {h.get('question','')} -> Answer: {answer_text_of(h)}" for i, h in enumerate(hits, 1))
                mm_use = mm_icl or bare
                mm_reason = _extract_reason(rpm, mm_icl_raw, mm_use)
                step_mm = f"Step 1: {mm_reason} Therefore, the answer is ({mm_use})."
                pra_qual_mm = round(rm.step_reward(q["question"], q_opts, ctx_mm[:2000], [], step_mm), 4)
                pra_gain = round(pra_qual_mm - pra_qual_bare, 4)

            row = {
                "uid": q["uid"],
                "dataset": ds,
                "answer_type": q["answer_type"],
                "gold": q["gold"] if is_closed else q["answer_text"],
                "answer_text": q["answer_text"],
                "bare": bare,
                "bare_samples": bare_samples,
                "bare_agree": bare_agree,
                "SC3": sc3,
                "MM_TXT": mm_txt,
                "MM_ICL": mm_icl,
                "skipped_easy": skip_retrieval,
                "top_img_sim": round(hits[0]["img_sim"], 4),
                "top_txt_sim": round(hits[0]["txt_sim"], 4),
                "top_rrf": round(hits[0]["sim"], 5),
                "pra_qual": pra_qual_bare,
                "pra_qual_mm": pra_qual_mm,
                "pra_gain": pra_gain,
                "hit_uids": [h["uid"] for h in hits],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if k_i % 10 == 0 or k_i == len(todo):
                print(f"  [{ds}] {k_i}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}min", flush=True)


def _derive_gates(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        b = r["bare"]
        icl = r.get("MM_ICL") or b
        mtxt = r.get("MM_TXT") or b
        agree = int(r.get("bare_agree") or 1)
        gain = r.get("pra_gain")
        isim = float(r.get("top_img_sim") or 0.0)
        d = dict(r)
        d["GATE_EASY"] = b if agree >= 3 else icl
        d["GATE_EASY_TXT"] = b if agree >= 3 else mtxt
        d["GATE_PRA_ARB"] = icl if (gain is not None and gain > 0.05) else b
        d["GATE_EASY_ARB"] = icl if (agree < 3 and (gain is None or gain > 0.0)) else b
        d["GATE_EASY_IMG80"] = icl if (agree < 3 and isim >= 0.80) else b
        d["GATE_FULL"] = icl if (agree < 3 and isim >= 0.80 and (gain is None or gain > 0.0)) else b
        out.append(d)
    return out


def _score_row(r: Dict[str, Any], arm: str) -> Tuple[int, float, float]:
    pred = str(r.get(arm) or "")
    if r.get("answer_type") == "closed":
        ok = int(pred == str(r.get("gold") or ""))
        return ok, float(ok), float(ok)
    m = open_metrics(pred, str(r.get("answer_text") or r.get("gold") or ""))
    return int(m["em"] >= 0.5), m["recall"], m["f1"]


def _summarize_subset(rows: List[Dict[str, Any]], arms: Sequence[str], label: str) -> Tuple[List[str], Dict[str, Any]]:
    lines: List[str] = []
    if not rows:
        return lines, {}
    n = len(rows)
    bare_ok = [_score_row(r, "bare")[0] for r in rows]
    bare_f1 = [(_score_row(r, "bare")[2]) for r in rows]
    bare_acc = sum(bare_ok) / n
    easy_r = sum(1 for r in rows if int(r.get("bare_agree") or 1) >= 3) / n
    lines.append(f"### {label} (n={n}, bare_acc={bare_acc:.3f}, bare_f1={sum(bare_f1)/n:.3f}, easy={easy_r:.0%})")
    res: Dict[str, Any] = {"n": n, "bare_acc": round(bare_acc, 4), "bare_f1": round(sum(bare_f1) / n, 4), "easy_rate": round(easy_r, 3)}
    for arm in arms:
        scores = [_score_row(r, arm) for r in rows]
        a_ok = [s[0] for s in scores]
        a_rec = sum(s[1] for s in scores) / n
        a_f1 = sum(s[2] for s in scores) / n
        wins = sum(1 for a, b in zip(a_ok, bare_ok) if a == 1 and b == 0)
        losses = sum(1 for a, b in zip(a_ok, bare_ok) if a == 0 and b == 1)
        keep_r = sum(1 for a, b in zip(a_ok, bare_ok) if b == 1 and a == 1) / max(1, sum(bare_ok))
        fix_w = wins / max(1, n - sum(bare_ok))
        acc = sum(a_ok) / n
        delta = acc - bare_acc
        p = exact_mcnemar(wins, losses)
        lo, hi = boot_ci([a - b for a, b in zip(a_ok, bare_ok)])
        res[arm] = {
            "acc": round(acc, 4),
            "delta": round(delta, 4),
            "f1": round(a_f1, 4),
            "recall": round(a_rec, 4),
            "wins": wins,
            "losses": losses,
            "keep_right": round(keep_r, 4),
            "fix_wrong": round(fix_w, 4),
            "p_mcnemar": round(p, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
        lines.append(
            f"- {arm:15s}: acc={acc:.3f} ({delta:+.3f}) F1={a_f1:.3f} +{wins}/-{losses} "
            f"KR={keep_r:.2f} FW={fix_w:.2f} p={p:.4f} CI95=[{lo:.3f},{hi:.3f}]"
        )
    lines.append("")
    return lines, res


def cmd_report(args) -> None:
    arms = ["SC3", "MM_TXT", "MM_ICL", "GATE_EASY", "GATE_EASY_TXT", "GATE_PRA_ARB", "GATE_EASY_ARB", "GATE_EASY_IMG80", "GATE_FULL"]
    lines = ["# SLAKE & VQA-RAD Official Train->Test Multimodal RCTS + Easy/PRA Report", ""]
    summary: Dict[str, Any] = {}
    for ds in args.datasets:
        p = OUT / f"mm_rcts_{ds}_test.jsonl"
        if not p.exists():
            continue
        rows = _derive_gates(list({r["uid"]: r for r in read_jsonl(p)}.values()))
        if not rows:
            continue
        lines.append(f"## {ds.upper()} (total n={len(rows)})")
        ds_sum: Dict[str, Any] = {}
        for sub_name, sub_rows in [
            ("ALL", rows),
            ("CLOSED (Yes/No)", [r for r in rows if r.get("answer_type") == "closed"]),
            ("OPEN-ENDED", [r for r in rows if r.get("answer_type") == "open"]),
        ]:
            sub_lines, sub_res = _summarize_subset(sub_rows, arms, sub_name)
            lines.extend(sub_lines)
            if sub_res:
                ds_sum[sub_name] = sub_res
        summary[ds] = ds_sum

    (OUT / "SLAKE_VQARAD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "SLAKE_VQARAD_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--datasets", nargs="+", default=["slake", "vqarad"])
    b.add_argument("--device", default="cpu")

    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True, choices=["slake", "vqarad"])
    r.add_argument("--model", default="qwen2.5vl:32b")
    r.add_argument("--split_type", default="all", choices=["all", "closed", "open"])
    r.add_argument("--ret_mode", default="txt_img", choices=["txt_img", "rrf", "text", "image"])
    r.add_argument("--top_k", type=int, default=3)
    r.add_argument("--n", type=int, default=0, help="0 = full official test split")
    r.add_argument("--fast_easy", action="store_true", help="Skip MM_TXT/MM_ICL/PRA when bare_agree==3")
    r.add_argument("--no_pra", action="store_true")
    r.add_argument("--rm_device", default="cpu")

    rep = sub.add_parser("report")
    rep.add_argument("--datasets", nargs="+", default=["slake", "vqarad"])

    args = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
