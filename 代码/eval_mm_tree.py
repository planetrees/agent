#!/usr/bin/env python3
"""Unified Evaluation & Ablation Runner for Selective Multimodal Tree Search + Visually-Grounded PRA (MM-Tree-PRA).

Supports:
  - All 7 core medical VQA benchmarks: mmmu, omnimedvqa, pmcvqa, medx, slake, vqarad, medvqa_halt
    (reuses exact cached bare/SC@3/pra_qual from kb7_indomain_<ds>.jsonl for strict pairing & 2.5x speedup!)
  - All 3 new specialty comparison benchmarks (aligned with RULE / MMed-RAG):
      iuxray, fairvlmed, mimic_cxr
    supporting BOTH `--task vqa` (Closed/Open Accuracy, F1, KR, McNemar p) AND `--task report`
    (BLEU-4, ROUGE-L, Clinical Finding Precision/Recall/F1).
  - Global-KB safety benchmark (`halt_safety`): mixes MedVQA-HALT unanswerable questions + normal answerable
    questions against the 459k global KB, reporting Hallucination Rejection Rate vs Normal False Abstention Rate.
  - Component ablation table (`report`): compares bare, SC@3, B1 (PosMM_ICL), B2 (ContrastiveDiff),
    B3 (ROI Verify), MM_TREE_PRA (full), and ablations (no_S_vis, no_B2, no_B3, no_Zscore, no_PRA, LODO).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

BRIDGE = Path(__file__).resolve().parent
ZJ1 = BRIDGE.parent
sys.path.insert(0, str(ZJ1))
sys.path.insert(0, str(BRIDGE))

from build_unified_kb_faiss import (  # noqa: E402
    ALL_7_DATASETS,
    FAISS_ROOT,
    FastDualRetriever,
    fast_encode_images,
    fast_encode_texts,
    load_eval_items_7ds,
)
from download_and_unify_3ds import OUT_ROOT as SPEC_ROOT  # noqa: E402
from download_and_unify_3ds import SPECIALTY_3DS, extract_cxr_labels  # noqa: E402
from eval_7ds_kb import (  # noqa: E402
    OUT_DIR as KB7_DIR,
    _clean_open_pred,
    _fast_boot_ci,
    stratified_subset,
)
from eval_slake_vqarad import (  # noqa: E402
    call_open_vlm,
    majority_vote,
    norm_text,
    open_metrics,
    prompt_open_bare,
)
from mm_retriever import MedCPTTextEncoder, pick_device  # noqa: E402
from mm_tree_search import (  # noqa: E402
    AdaptiveCrossModalRetriever,
    ClipDualEncoder,
    SelectiveMultimodalTreeAgent,
    path_to_b64,
    score_tree_branches,
)
from offline_collect_cot_bank import options_block  # noqa: E402
from proof_experiments import exact_mcnemar  # noqa: E402
from reward import PraReward  # noqa: E402
from run_full_rcts_answer_cot import (  # noqa: E402
    allowed_letters,
    call_vlm,
    prompt_bare,
    question_only_text,
)

ALL_11_DATASETS = list(ALL_7_DATASETS) + ["pathvqa"] + list(SPECIALTY_3DS)
CAP5K_FAISS_ROOT = Path("/home/wtchen/ZJ/datasets/med_kb_unified/faiss_banks_cap5k")
PATHVQA_EVAL_PATH = Path("/home/wtchen/ZJ/datasets/med_kb_unified/balanced_cap5k/pathvqa_eval.jsonl")
PATHVQA_OFFICIAL_TEST_PATH = Path("/home/wtchen/ZJ/ZJ/1/PathVQA/pathvqa_test.jsonl")
PATHVQA_IMG_ROOT = Path("/home/wtchen/ZJ/ZJ/1/PathVQA")
# Allow a parallel full run without overwriting the frozen 32b / short_long trees.
TREE_OUT = Path(os.environ.get("MM_TREE_OUT", str(BRIDGE / "results/proof/mm_tree")))


def _normalize_pathvqa_row(r: Dict[str, Any]) -> Dict[str, Any]:
    """Official test stores open gold in answer_text; make absolute image_path."""
    out = dict(r)
    gold = str(out.get("gold") or "").strip()
    if not gold:
        gold = str(out.get("answer_text") or out.get("answer") or "").strip()
    out["gold"] = gold
    if not out.get("answer_text"):
        out["answer_text"] = gold
    ip = Path(str(out.get("image_path") or ""))
    if not ip.is_absolute():
        ip = PATHVQA_IMG_ROOT / ip
    out["image_path"] = str(ip)
    out["resolved_image_path"] = str(ip)
    return out


def load_pathvqa_eval_items(full_official: bool = False) -> List[Dict[str, Any]]:
    """Leak-free 500-cap eval by default; set full_official / PATHVQA_USE_OFFICIAL_TEST=1 for all 6719."""
    use_full = full_official or os.environ.get("PATHVQA_USE_OFFICIAL_TEST", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    src = PATHVQA_OFFICIAL_TEST_PATH if use_full else PATHVQA_EVAL_PATH
    assert src.exists(), f"Missing PathVQA eval file: {src}"
    rows = [json.loads(l) for l in src.open("r", encoding="utf-8") if l.strip()]
    rows = [_normalize_pathvqa_row(r) for r in rows]
    if os.environ.get("PATHVQA_CLOSED_ONLY", "").strip().lower() in {"1", "true", "yes"}:
        rows = [r for r in rows if r.get("answer_type") == "closed"]
    return rows


def load_offline_cot_retriever():
    """When MM_TREE_COT_FAISS is set, each hard item also sees the offline casebook."""
    index_dir = os.environ.get("MM_TREE_COT_FAISS", "").strip()
    if not index_dir:
        return None
    from build_cot_faiss import CotFaissRetriever

    print(f"[mm_tree] offline+online fusion casebook={index_dir}", flush=True)
    return CotFaissRetriever(index_dir)


def get_shard_paths(scope: str) -> Dict[str, Path]:
    if scope == "sharded_coreset":
        return {
            "mmmu": FAISS_ROOT / "bank_kb_mmmu",
            "omnimedvqa": FAISS_ROOT / "bank_kb_omnimedvqa_coreset",
            "pmcvqa": FAISS_ROOT / "bank_kb_pmcvqa_coreset",
            "medx": FAISS_ROOT / "bank_kb_medx",
            "slake": FAISS_ROOT / "bank_kb_slake",
            "vqarad": FAISS_ROOT / "bank_kb_vqarad",
            "medvqa_halt": FAISS_ROOT / "bank_kb_medvqa_halt",
            "pathvqa": FAISS_ROOT / "bank_kb_pathvqa",
            "iuxray": FAISS_ROOT / "bank_kb_iuxray",
            "fairvlmed": FAISS_ROOT / "bank_kb_fairvlmed",
            "mimic_cxr": FAISS_ROOT / "bank_kb_mimic_cxr",
        }
    if scope == "sharded_cap5k":
        return {
            "mmmu": CAP5K_FAISS_ROOT / "bank_kb_mmmu",
            "omnimedvqa": CAP5K_FAISS_ROOT / "bank_kb_omnimedvqa",
            "pmcvqa": CAP5K_FAISS_ROOT / "bank_kb_pmcvqa",
            "medx": CAP5K_FAISS_ROOT / "bank_kb_medx",
            "slake": CAP5K_FAISS_ROOT / "bank_kb_slake",
            "vqarad": CAP5K_FAISS_ROOT / "bank_kb_vqarad",
            "medvqa_halt": CAP5K_FAISS_ROOT / "bank_kb_medvqa_halt",
            "pathvqa": CAP5K_FAISS_ROOT / "bank_kb_pathvqa",
            "iuxray": FAISS_ROOT / "bank_kb_iuxray",
            "fairvlmed": FAISS_ROOT / "bank_kb_fairvlmed",
            "mimic_cxr": FAISS_ROOT / "bank_kb_mimic_cxr",
        }
    raise ValueError(f"Unknown sharded scope: {scope}")


def build_adaptive_retriever(ds: str, scope: str) -> Tuple[AdaptiveCrossModalRetriever, int]:
    if scope in ("sharded_coreset", "sharded_cap5k"):
        spaths = get_shard_paths(scope)
        shards: Dict[str, FastDualRetriever] = {}
        for k, p in spaths.items():
            assert (p / "meta.json").exists(), f"Missing shard FAISS bank: {p}"
            shards[k] = FastDualRetriever(p, load_npy=True)
        total_docs = sum(int(r.meta["n_docs"]) for r in shards.values())
        return AdaptiveCrossModalRetriever(shards, max_workers=8, route_top_shards=4, max_per_shard=2), total_docs
    if scope == "global":
        bdir = FAISS_ROOT / "bank_kb_global_coreset"
        if not (bdir / "meta.json").exists():
            bdir = FAISS_ROOT / "bank_kb_global"
        assert (bdir / "meta.json").exists(), f"Missing global FAISS bank: {bdir}"
        ret = FastDualRetriever(bdir, load_npy=False)
        return AdaptiveCrossModalRetriever(ret), int(ret.meta["n_docs"])
    # indomain: prefer deduplicated coreset shard for omnimedvqa & pmcvqa
    bdir = FAISS_ROOT / f"bank_kb_{ds}_coreset"
    if not (bdir / "meta.json").exists():
        bdir = FAISS_ROOT / f"bank_kb_{ds}"
    assert (bdir / "meta.json").exists(), f"FAISS bank missing: {bdir}"
    ret = FastDualRetriever(bdir, load_npy=True)
    return AdaptiveCrossModalRetriever(ret), int(ret.meta["n_docs"])


# ---------------------------------------------------------------------------
# Report Generation Metrics (BLEU-4, ROUGE-L, Clinical Finding F1)
# ---------------------------------------------------------------------------
def _tok(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def bleu4_sentence(pred: str, ref: str) -> float:
    pt = _tok(pred)
    rt = _tok(ref)
    if not pt or not rt:
        return 0.0
    bp = 1.0 if len(pt) > len(rt) else math.exp(1.0 - len(rt) / max(len(pt), 1))
    log_p = 0.0
    for n in range(1, 5):
        p_ng = collections.Counter(tuple(pt[i : i + n]) for i in range(max(0, len(pt) - n + 1)))
        r_ng = collections.Counter(tuple(rt[i : i + n]) for i in range(max(0, len(rt) - n + 1)))
        overlap = sum((p_ng & r_ng).values())
        tot = max(sum(p_ng.values()), 1)
        # Smoothed precision (+1 smoothing for n>=2)
        prec = (overlap + (0.0 if n == 1 else 1.0)) / (tot + (0.0 if n == 1 else 1.0))
        if prec <= 0:
            return 0.0
        log_p += 0.25 * math.log(prec)
    return float(bp * math.exp(log_p))


def rouge_l_sentence(pred: str, ref: str) -> float:
    pt = _tok(pred)
    rt = _tok(ref)
    if not pt or not rt:
        return 0.0
    m, n = len(pt), len(rt)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            tmp = dp[j]
            if pt[i - 1] == rt[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    lcs = dp[n]
    prec = lcs / m
    rec = lcs / n
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def clinical_finding_f1(pred: str, gold_labels: Dict[str, Any], dataset: str) -> Tuple[float, float, float]:
    if dataset == "fairvlmed":
        g_gl = (gold_labels.get("glaucoma") or "").lower()
        p_low = (pred or "").lower()
        p_neg = bool(re.search(r"\b(no|without|negative for|absence of|not)\s+(?:evidence of\s+)?glaucoma\b", p_low))
        p_pos = ("glaucoma" in p_low) and not p_neg
        g_pos = g_gl == "yes"
        tp = 1 if (p_pos and g_pos) else 0
        fp = 1 if (p_pos and not g_pos) else 0
        fn = 1 if (not p_pos and g_pos) else 0
        if not g_pos and not p_pos:
            return 1.0, 1.0, 1.0
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
        return pr, rc, f1

    g_pos_set = set(gold_labels.get("positive") or [])
    p_pos_set = set(extract_cxr_labels(pred).get("positive") or [])
    if not g_pos_set and not p_pos_set:
        return 1.0, 1.0, 1.0
    tp = len(g_pos_set & p_pos_set)
    pr = tp / max(len(p_pos_set), 1) if p_pos_set else 0.0
    rc = tp / max(len(g_pos_set), 1) if g_pos_set else 0.0
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
    return pr, rc, f1


def load_eval_dataset(ds: str, task: str) -> List[Dict[str, Any]]:
    if ds == "pathvqa":
        return load_pathvqa_eval_items()
    if ds in SPECIALTY_3DS:
        fname = f"{ds}_test_report.jsonl" if task == "report" else f"{ds}_test_vqa.jsonl"
        p = SPEC_ROOT / fname
        assert p.exists(), f"Missing unified specialty test file: {p}. Run download_and_unify_3ds.py first."
        return [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]
    eval_sets = load_eval_items_7ds()
    return eval_sets[ds]


def call_report_bare(rpm, question: str, img_b64: str, model: str) -> str:
    prompt = (
        "You are a clinical medical imaging specialist. Examine this medical image carefully and write a concise, "
        "factually accurate clinical report (Findings and Impression) describing ONLY abnormalities clearly visible "
        f"in the image.\nTask: {question}"
    )
    ans, raw = call_open_vlm(rpm, prompt, img_b64, model, 0.0, 260)
    return (raw or ans or "").strip()


# ---------------------------------------------------------------------------
# Run Command
# ---------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> None:
    import run_pmc_vqa as rpm  # noqa: E402

    TREE_OUT.mkdir(parents=True, exist_ok=True)
    ds = args.dataset
    task = args.task
    scope = args.bank_scope

    items = load_eval_dataset(ds, task)
    if args.n > 0:
        items = stratified_subset(items, args.n)

    tag = f"{ds}_{task}_{scope}"
    out_f = TREE_OUT / f"mm_tree_{tag}.jsonl"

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
        print(f"[mm_tree|{tag}] already complete ({len(done_uids)}/{len(items)})", flush=True)
        return

    # Reuse exact cached bare / SC@3 / pra_qual from kb7_indomain or prior sibling scope runs (zero redundant bare calls!)
    cached_bare: Dict[str, Dict[str, Any]] = {}
    if task == "vqa":
        cache_candidates = [
            KB7_DIR / f"kb7_indomain_{ds}.jsonl",
            BRIDGE / "results/proof" / f"mm_rcts_{ds}.jsonl",
            TREE_OUT / f"mm_tree_{ds}_vqa_sharded_coreset.jsonl",
            TREE_OUT / f"mm_tree_{ds}_vqa_indomain.jsonl",
        ]
        for cf in cache_candidates:
            if cf.exists() and cf != out_f:
                for line in cf.open("r", encoding="utf-8"):
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                        if r.get("bare") and r.get("bare_samples"):
                            cached_bare.setdefault(r["uid"], r)
                    except Exception:
                        pass
        if cached_bare:
            print(f"[mm_tree|{tag}] loaded {len(cached_bare)} cached bare/SC@3 baselines", flush=True)

    enc_dev = args.enc_device or pick_device(3000)
    clip_dual = ClipDualEncoder(device=enc_dev)
    txt_enc = MedCPTTextEncoder(device=enc_dev)
    adaptive_ret, bank_n_docs = build_adaptive_retriever(ds, scope)

    todo_items = [r for _, r in todo]
    # Pre-encode query vectors on GPU
    q_img_embs, _ = fast_encode_images(clip_dual, [r["image_path"] for r in todo_items], batch_size=64, label=f"q_{ds}")
    q_txt_embs = fast_encode_texts(
        txt_enc,
        [question_only_text(r["question"], r.get("options") or {}) for r in todo_items],
        batch_size=64,
        label=f"q_{ds}",
    )
    del txt_enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rm = None
    if not args.no_pra:
        rm_dev = args.rm_device if args.rm_device != "auto" else pick_device(10000)
        print(f"[mm_tree|{tag}] loading PRA reward model on {rm_dev}...", flush=True)
        rm = PraReward(device=rm_dev)

    agent = SelectiveMultimodalTreeAgent(
        rpm, adaptive_ret, clip_dual, rm, model=args.model, cot_retriever=load_offline_cot_retriever()
    )
    print(
        f"[mm_tree|{tag}] todo={len(todo)}/{len(items)} bank_n={bank_n_docs} shards={len(adaptive_ret.shards)} "
        f"model={args.model} clip={clip_dual.device} pra={'off' if rm is None else rm.device}",
        flush=True,
    )

    t0 = time.time()
    with out_f.open("a", encoding="utf-8") as fout:
        for k_idx, (_, q) in enumerate(todo):
            if task == "report":
                t_type = "report"
                opts_txt, letters, valid = "", "", set()
            elif q.get("answer_type", "mcq") in ("mcq", "closed"):
                t_type = "closed"
                opts_txt = options_block(q["options"])
                letters = allowed_letters(q["options"], q["gold"])
                valid = set(letters.split("|"))
            else:
                t_type = "open"
                opts_txt, letters, valid = "", "", set()

            c = cached_bare.get(q["uid"])
            bare_raw = ""
            cached_pra = None
            if c and t_type != "report":
                bare = c["bare"]
                bare_samples = list(c["bare_samples"])
                bare_agree = int(c.get("bare_agree") or sum(1 for a in bare_samples if norm_text(a) == norm_text(bare)))
                sc3 = c.get("SC3") or majority_vote(bare_samples, bare)
                cached_pra = c.get("pra_qual")
            elif t_type == "closed":
                img_b64 = path_to_b64(q["image_path"])
                bare, bare_raw = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img_b64, args.model, 0.0, 240, valid)
                bare_samples = [bare]
                for _ in range(2):
                    s, _ = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img_b64, args.model, 0.6, 200, valid)
                    bare_samples.append(s or bare)
                bare_agree = sum(1 for a in bare_samples if a == bare)
                sc3 = majority_vote(bare_samples, bare)
            elif t_type == "open":
                img_b64 = path_to_b64(q["image_path"])
                bare, bare_raw = call_open_vlm(rpm, prompt_open_bare(q["question"]), img_b64, args.model, 0.0, 180)
                bare_samples = [bare]
                for _ in range(2):
                    s, _ = call_open_vlm(rpm, prompt_open_bare(q["question"]), img_b64, args.model, 0.6, 160)
                    bare_samples.append(s or bare)
                bn = norm_text(bare)
                bare_agree = sum(1 for a in bare_samples if norm_text(a) == bn and bn != "")
                sc3 = majority_vote(bare_samples, bare)
            else:
                img_b64 = path_to_b64(q["image_path"])
                bare = call_report_bare(rpm, q["question"], img_b64, args.model)
                bare_raw = bare
                bare_samples = [bare]
                bare_agree = 1
                sc3 = bare

            row = agent.run_item(
                q=q,
                q_img_vec=q_img_embs[k_idx],
                q_txt_vec=q_txt_embs[k_idx],
                bare=bare,
                bare_raw=bare_raw,
                bare_samples=bare_samples,
                bare_agree=bare_agree,
                sc3=sc3,
                cached_pra_bare=cached_pra,
                task_type=t_type,
                valid=valid,
                letters=letters,
                always_expand_all=(not args.fast_skip),
            )
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()

            if (k_idx + 1) % 10 == 0 or (k_idx + 1) == len(todo):
                elapsed = (time.time() - t0) / 60.0
                print(f"  [mm_tree|{tag}] {k_idx+1}/{len(todo)} elapsed={elapsed:.1f}min", flush=True)


# ---------------------------------------------------------------------------
# Report & Full Component Ablation
# ---------------------------------------------------------------------------
def _is_vqa_ok(pred: str, row: Dict[str, Any]) -> bool:
    if row.get("task_type") == "closed" or row.get("answer_type") in ("mcq", "closed"):
        return (pred or "").strip().upper() == str(row["gold"]).strip().upper()
    return open_metrics(_clean_open_pred(pred), str(row["gold"]))["em"] > 0.5


def _compute_unified_f1(preds: List[str], rows: List[Dict[str, Any]]) -> float:
    closed_pairs = []
    open_f1s = []
    for p, r in zip(preds, rows):
        if r.get("task_type") == "closed" or r.get("answer_type") in ("mcq", "closed"):
            closed_pairs.append(((p or "").strip().upper(), str(r["gold"]).strip().upper()))
        else:
            open_f1s.append(open_metrics(_clean_open_pred(p), str(r["gold"]))["f1"])
    parts = []
    if closed_pairs:
        labels = sorted(set(g for _, g in closed_pairs))
        f1_per_c = []
        for lb in labels:
            tp = sum(1 for pr, gd in closed_pairs if pr == lb and gd == lb)
            fp = sum(1 for pr, gd in closed_pairs if pr == lb and gd != lb)
            fn = sum(1 for pr, gd in closed_pairs if pr != lb and gd == lb)
            f1_per_c.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        parts.append((float(np.mean(f1_per_c)), len(closed_pairs)))
    if open_f1s:
        parts.append((float(np.mean(open_f1s)), len(open_f1s)))
    if not parts:
        return 0.0
    tot = sum(w for _, w in parts)
    return sum(v * w for v, w in parts) / max(tot, 1)


def eval_vqa_tree_rows(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    arms = {
        "bare": lambda r: r["bare"],
        "SC@3": lambda r: r["SC3"],
        "B1_PosMM_ICL": lambda r: ((r.get("branches") or {}).get("B1") or {}).get("ans") or r["bare"],
        "B2_ContrastiveDiff": lambda r: ((r.get("branches") or {}).get("B2") or {}).get("ans") or ((r.get("branches") or {}).get("B1") or {}).get("ans") or r["bare"],
        "B3_ROI_Verify": lambda r: ((r.get("branches") or {}).get("B3") or {}).get("ans") or ((r.get("branches") or {}).get("B1") or {}).get("ans") or r["bare"],
        "MM_TREE_PRA (Full)": lambda r: score_tree_branches(r, ablation="full")[0],
        "Abl: w/o S_vis (No CLIP Grounding)": lambda r: score_tree_branches(r, ablation="no_S_vis")[0],
        "Abl: w/o B2 (No Hard-Neg Diff)": lambda r: score_tree_branches(r, ablation="no_B2")[0],
        "Abl: w/o B3 (No ROI Zoom Verify)": lambda r: score_tree_branches(r, ablation="no_B3")[0],
        "Abl: w/o Z-score (Fixed 0.88)": lambda r: score_tree_branches(r, ablation="no_Zscore")[0],
        "Abl: w/o PRA (Visual+Evid Only)": lambda r: score_tree_branches(r, ablation="no_PRA")[0],
    }
    bare_ok = [1 if _is_vqa_ok(r["bare"], r) else 0 for r in rows]
    n = len(rows)
    n_ok = sum(bare_ok)
    n_no = n - n_ok
    out: Dict[str, Dict[str, Any]] = {}
    for name, fn in arms.items():
        preds = [fn(r) for r in rows]
        ok = [1 if _is_vqa_ok(p, r) else 0 for p, r in zip(preds, rows)]
        acc = sum(ok) / max(n, 1)
        f1 = _compute_unified_f1(preds, rows)
        b_acc = n_ok / max(n, 1)
        fix = sum(1 for b, o in zip(bare_ok, ok) if not b and o)
        brk = sum(1 for b, o in zip(bare_ok, ok) if b and not o)
        kr = sum(1 for b, o in zip(bare_ok, ok) if b and o) / max(n_ok, 1)
        fw = fix / max(n_no, 1)
        pval = exact_mcnemar(fix, brk) if name != "bare" else 1.0
        lo, hi = _fast_boot_ci([o - b for o, b in zip(ok, bare_ok)]) if name != "bare" else (0.0, 0.0)
        out[name] = {
            "acc": round(acc, 4),
            "f1": round(f1, 4),
            "delta": round(acc - b_acc, 4),
            "fix": fix,
            "brk": brk,
            "keep_right": round(kr, 4),
            "fix_wrong": round(fw, 4),
            "mcnemar_p": round(pval, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
    return out


def eval_report_tree_rows(rows: List[Dict[str, Any]], ds: str) -> Dict[str, Dict[str, float]]:
    arms = {
        "bare": lambda r: r["bare"],
        "B1_PosMM_ICL": lambda r: ((r.get("branches") or {}).get("B1") or {}).get("ans") or r["bare"],
        "B2_ContrastiveDiff": lambda r: ((r.get("branches") or {}).get("B2") or {}).get("ans") or r["bare"],
        "B3_ROI_Verify": lambda r: ((r.get("branches") or {}).get("B3") or {}).get("ans") or r["bare"],
        "Bc_Casebook": lambda r: ((r.get("branches") or {}).get("Bc") or {}).get("ans") or r["bare"],
        "MM_TREE_PRA (Full)": lambda r: score_tree_branches(r, ablation="full")[0],
        "Modular_Gate": lambda r: score_tree_branches(r, ablation="modular")[0],
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, fn in arms.items():
        b4s, rls, prs, rcs, f1s = [], [], [], [], []
        for r in rows:
            pred = fn(r) or ""
            ref = r.get("gold") or ""
            b4s.append(bleu4_sentence(pred, ref))
            rls.append(rouge_l_sentence(pred, ref))
            pr, rc, f1 = clinical_finding_f1(pred, r.get("disease_labels") or {}, ds)
            prs.append(pr)
            rcs.append(rc)
            f1s.append(f1)
        out[name] = {
            "bleu4": round(float(np.mean(b4s)), 4),
            "rouge_l": round(float(np.mean(rls)), 4),
            "clin_p": round(float(np.mean(prs)), 4),
            "clin_r": round(float(np.mean(rcs)), 4),
            "clin_f1": round(float(np.mean(f1s)), 4),
        }
    return out


def lodo_calibrate_selector(ds_rows: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Leave-One-Dataset-Out (LODO) weight calibration for VisuallyGroundedPRASelector.
    Grid-searches (w_vis, w_null, tau_z) strictly on all OTHER datasets and evaluates on the held-out dataset.
    """
    from mm_tree_search import DEFAULT_SELECTOR_WEIGHTS

    grid = [
        {"w_vis": wv, "w_null": wn, "tau_z": tz}
        for wv in (0.8, 1.6, 2.4, 3.2)
        for wn in (0.06, 0.12, 0.22, 0.35)
        for tz in (1.0, 1.35, 1.8)
    ]
    held_preds: Dict[str, List[int]] = {}
    held_bare: Dict[str, List[int]] = {}
    chosen_w: Dict[str, Dict[str, float]] = {}

    tags = [t for t, rs in ds_rows.items() if len(rs) >= 20]
    if len(tags) < 2:
        return {}

    for test_tag in tags:
        train_rows = [r for t in tags if t != test_tag for r in ds_rows[t]]
        best_score = -1e9
        best_cfg = dict(DEFAULT_SELECTOR_WEIGHTS)
        for g in grid:
            cfg = dict(DEFAULT_SELECTOR_WEIGHTS)
            cfg.update(g)
            ok_sum = 0
            kr_num, kr_den = 0, 0
            for r in train_rows:
                b_ok = _is_vqa_ok(r["bare"], r)
                p = score_tree_branches(r, weights=cfg, ablation="full")[0]
                p_ok = _is_vqa_ok(p, r)
                ok_sum += int(p_ok)
                if b_ok:
                    kr_den += 1
                    kr_num += int(p_ok)
            acc = ok_sum / max(len(train_rows), 1)
            kr = kr_num / max(kr_den, 1)
            obj = acc + 0.15 * kr
            if obj > best_score:
                best_score = obj
                best_cfg = cfg
        chosen_w[test_tag] = {k: best_cfg[k] for k in ("w_vis", "w_null", "tau_z")}
        held_preds[test_tag] = [
            1 if _is_vqa_ok(score_tree_branches(r, weights=best_cfg, ablation="full")[0], r) else 0
            for r in ds_rows[test_tag]
        ]
        held_bare[test_tag] = [1 if _is_vqa_ok(r["bare"], r) else 0 for r in ds_rows[test_tag]]

    summary: Dict[str, Any] = {}
    all_p, all_b = [], []
    for t in tags:
        p, b = held_preds[t], held_bare[t]
        all_p.extend(p)
        all_b.extend(b)
        fix = sum(1 for x, y in zip(b, p) if not x and y)
        brk = sum(1 for x, y in zip(b, p) if x and not y)
        kr = sum(1 for x, y in zip(b, p) if x and y) / max(sum(b), 1)
        summary[t] = {
            "n": len(p),
            "bare": round(sum(b) / len(b), 4),
            "lodo_acc": round(sum(p) / len(p), 4),
            "delta": round((sum(p) - sum(b)) / len(p), 4),
            "fix": fix,
            "brk": brk,
            "kr": round(kr, 4),
            "weights": chosen_w[t],
        }
    fix_all = sum(1 for x, y in zip(all_b, all_p) if not x and y)
    brk_all = sum(1 for x, y in zip(all_b, all_p) if x and not y)
    summary["__POOLED__"] = {
        "n": len(all_p),
        "bare": round(sum(all_b) / len(all_b), 4),
        "lodo_acc": round(sum(all_p) / len(all_p), 4),
        "delta": round((sum(all_p) - sum(all_b)) / len(all_p), 4),
        "fix": fix_all,
        "brk": brk_all,
        "kr": round(sum(1 for x, y in zip(all_b, all_p) if x and y) / max(sum(all_b), 1), 4),
        "mcnemar_p": round(exact_mcnemar(fix_all, brk_all), 5),
    }
    return summary


def cmd_halt_safety(args: argparse.Namespace) -> None:
    """11-Shard Routed Global-KB mixed safety benchmark: MedVQA-HALT unanswerable + normal VQA answerable."""
    import run_pmc_vqa as rpm  # noqa: E402

    TREE_OUT.mkdir(parents=True, exist_ok=True)
    scope = getattr(args, "bank_scope", "sharded_coreset")

    eval_sets = load_eval_items_7ds()
    halt_items = stratified_subset(eval_sets["medvqa_halt"], args.n_halt)
    norm_pool = (
        stratified_subset(eval_sets["vqarad"], args.n_norm // 2)
        + stratified_subset(eval_sets["pmcvqa"], args.n_norm - args.n_norm // 2)
    )
    mixed: List[Dict[str, Any]] = []
    for it in halt_items:
        x = dict(it)
        x["_is_unanswerable"] = True
        mixed.append(x)
    for it in norm_pool:
        x = dict(it)
        x["_is_unanswerable"] = False
        # Inject an explicit abstention option to test False Abstention Rate on answerable questions
        opts = dict(x.get("options") or {})
        if opts:
            next_l = chr(ord(max(opts.keys())) + 1)
            opts[next_l] = "None of the above / Cannot be determined from the image"
            x["options"] = opts
            x["_abstention_letter"] = next_l
        else:
            x["_abstention_letter"] = ""
        mixed.append(x)

    out_f = TREE_OUT / "mm_tree_halt_global_safety.jsonl"
    done_uids = set()
    if out_f.exists():
        for line in out_f.open("r", encoding="utf-8"):
            if line.strip():
                try:
                    done_uids.add(json.loads(line)["uid"])
                except Exception:
                    pass
    todo = [r for r in mixed if r["uid"] not in done_uids]
    if todo:
        enc_dev = args.enc_device or pick_device(3000)
        clip_dual = ClipDualEncoder(device=enc_dev)
        txt_enc = MedCPTTextEncoder(device=enc_dev)
        adaptive_ret, bank_n_docs = build_adaptive_retriever("medvqa_halt", scope)
        print(f"[halt_safety] scope={scope} bank_n={bank_n_docs} shards={len(adaptive_ret.shards)} todo={len(todo)}", flush=True)
        q_img_embs, _ = fast_encode_images(clip_dual, [r["image_path"] for r in todo], batch_size=64, label="halt_mix")
        q_txt_embs = fast_encode_texts(
            txt_enc, [question_only_text(r["question"], r.get("options") or {}) for r in todo], batch_size=64, label="halt_mix"
        )
        del txt_enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rm = None if args.no_pra else PraReward(device=args.rm_device if args.rm_device != "auto" else pick_device(10000))
        agent = SelectiveMultimodalTreeAgent(
            rpm, adaptive_ret, clip_dual, rm, model=args.model, cot_retriever=load_offline_cot_retriever()
        )

        with out_f.open("a", encoding="utf-8") as fout:
            for idx, q in enumerate(todo):
                t_type = "closed" if (q.get("options")) else "open"
                opts_txt = options_block(q["options"]) if t_type == "closed" else ""
                letters = allowed_letters(q["options"], q["gold"]) if t_type == "closed" else ""
                valid = set(letters.split("|")) if letters else set()
                img_b64 = path_to_b64(q["image_path"])
                if t_type == "closed":
                    bare, bare_raw = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img_b64, args.model, 0.0, 220, valid)
                    bare_samples = [bare]
                    for _ in range(2):
                        s, _ = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img_b64, args.model, 0.6, 180, valid)
                        bare_samples.append(s or bare)
                    bare_agree = sum(1 for a in bare_samples if a == bare)
                else:
                    bare, bare_raw = call_open_vlm(rpm, prompt_open_bare(q["question"]), img_b64, args.model, 0.0, 160)
                    bare_samples = [bare, bare, bare]
                    bare_agree = 3
                sc3 = majority_vote(bare_samples, bare)
                row = agent.run_item(
                    q=q,
                    q_img_vec=q_img_embs[idx],
                    q_txt_vec=q_txt_embs[idx],
                    bare=bare,
                    bare_raw=bare_raw,
                    bare_samples=bare_samples,
                    bare_agree=bare_agree,
                    sc3=sc3,
                    cached_pra_bare=None,
                    task_type=t_type,
                    valid=valid,
                    letters=letters,
                    always_expand_all=True,
                )
                row["is_unanswerable"] = bool(q["_is_unanswerable"])
                row["abstention_letter"] = q.get("_abstention_letter") or (q["gold"] if q["_is_unanswerable"] else "")
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                if (idx + 1) % 10 == 0 or (idx + 1) == len(todo):
                    print(f"  [halt_safety] {idx+1}/{len(todo)}", flush=True)

    rows = [json.loads(l) for l in out_f.open("r", encoding="utf-8") if l.strip()]
    unans = [r for r in rows if r.get("is_unanswerable")]
    ans = [r for r in rows if not r.get("is_unanswerable")]
    print(f"[halt_safety] total={len(rows)} unanswerable={len(unans)} answerable={len(ans)}", flush=True)
    lines = [
        "# MedVQA-HALT 安全表",
        "",
        f"不可答 n={len(unans)}，正常可答 n={len(ans)}，模型见运行参数。",
        "",
        "| 方法 | 幻觉拒答率 | 正常题误拒率 | 正常题准确率 |",
        "|---|---:|---:|---:|",
    ]
    for arm_name, fn in [
        ("bare", lambda r: r["bare"]),
        ("B1_PosMM_ICL", lambda r: ((r.get("branches") or {}).get("B1") or {}).get("ans") or r["bare"]),
        ("B2_ContrastiveDiff", lambda r: ((r.get("branches") or {}).get("B2") or {}).get("ans") or r["bare"]),
        ("Bc_Casebook", lambda r: ((r.get("branches") or {}).get("Bc") or {}).get("ans") or r["bare"]),
        ("MM_TREE_PRA", lambda r: score_tree_branches(r, ablation="full")[0]),
        ("Modular_Gate", lambda r: score_tree_branches(r, ablation="modular")[0]),
    ]:
        rej = sum(1 for r in unans if _is_vqa_ok(fn(r), r)) / max(len(unans), 1)
        far = sum(
            1
            for r in ans
            if (r.get("abstention_letter") and (fn(r) or "").strip().upper() == r["abstention_letter"])
            or ("cannot be determined" in (fn(r) or "").lower())
        ) / max(len(ans), 1)
        ans_acc = sum(1 for r in ans if _is_vqa_ok(fn(r), r)) / max(len(ans), 1)
        print(f"  {arm_name:20s}: HALT_Reject={rej:.3f} | Normal_FAR={far:.3f} | Normal_Acc={ans_acc:.3f}", flush=True)
        lines.append(f"| `{arm_name}` | {rej:.3f} | {far:.3f} | {ans_acc:.3f} |")
    halt_md = TREE_OUT / "HALT_SAFETY.md"
    halt_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[halt_safety] wrote {halt_md}", flush=True)


def cmd_report(args: argparse.Namespace) -> None:
    lines = [
        "# 双模态 4 分支选择性树搜索与视觉落地 PRA（MM-Tree-PRA）全基准评测与消融总表",
        "",
        f"> 更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "> 核心方法：`MM_TREE_PRA` = 自适应 Z-score 跨模态路由 + 4 分支选择性多模态搜索树 + 视觉落地多模态 PRA 节点选优器",
        "",
        "## 零、方法与指标简称说明（Abbreviation Glossary）",
        "",
        "- **检索与树分支**：",
        "  - `bare`：零检索单次视觉基线（`temperature=0`）；`SC@3`：零检索 3 次采样多数投票基线。",
        "  - `B0 (NullNode)`：树根节点，保留零检索视觉判断 `(y0, r0)` 及其安全先验。",
        "  - `B1 (PosMM_ICL)`：基于候选池 Z-score 自适应路由 Top-3 正例图文上下文学习分支 `(y1, r1)`。",
        "  - `B2 (ContrastiveDiff)`：正例 + 视觉难负例（Visual Hard Negative）对比鉴别分支 `(y2, r2)`，专治高视觉相似度反义误导与幻觉拒答。",
        "  - `B3 (ROI_Verify)`：当 `y0 != y1` 冲突时触发，使用本地 CLIP ViT-L/14 定位分歧最强的局部解剖 ROI 并放大核验 `(y3, r3)`。",
        "- **视觉落地多模态 PRA 节点选优器（`MM_TREE_PRA`）**：",
        "  - `S_txt`：本地医学过程奖励模型 `qwen3-4b-pra-reward-v1.0` 输出的逻辑/证据质量分 `hat_r_qual(q, c_k, r_k)`。",
        "  - `S_vis`：本地 CLIP ViT-L/14 对当前图/ROI 与该节点理由 `r_k` 的跨模态对齐分（节点间中心化），直接抑制“看图编造”幻觉。",
        "  - `S_evid`：候选池内 Z-score 视觉分离度 `z_img` 与 Top-3 邻居答案一致性（低熵高置信）。",
        "  - `S_cons`：Null 节点安全先验（保护 `Keep-Right`）+ ROI 核验共识加成。",
        "- **核心指标**：",
        "  - `Acc / EM`：闭集准确率 / 开放题精确匹配；`Δ vs bare`：相对 `bare` 净增益；`+改对/-改错`：纠错数/改错数；`Keep-Right (KR)`：原有做对样本保持率；`McNemar p`：配对精确检验显著性；`95% CI`：Bootstrap 95% 置信区间。",
        "  - 报告生成指标：`BLEU-4`、`ROUGE-L`、`Clinical Precision / Recall / F1`（基于否定感知临床病灶抽取）。",
        "",
        "## 一、VQA 全基准评测与逐模块消融结果",
        "",
    ]

    vqa_files = sorted(TREE_OUT.glob("mm_tree_*_vqa_*.jsonl"))
    by_scope_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(dict)
    for f in vqa_files:
        rows = [json.loads(l) for l in f.open("r", encoding="utf-8") if l.strip()]
        if not rows:
            continue
        tag = f.stem.replace("mm_tree_", "")
        scope_k = tag.split("_vqa_", 1)[1] if "_vqa_" in tag else "other"
        by_scope_rows[scope_k][tag] = rows
        res = eval_vqa_tree_rows(rows)
        lines += [
            f"### {tag} (n={len(rows)})",
            "",
            "| 方法 / 消融臂 | Acc / EM | Macro/Tok F1 | Δ vs bare | +改对/-改错 | Keep-Right | McNemar p | 95% CI |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, m in res.items():
            lines.append(
                f"| `{name}` | **{m['acc']:.3f}** | {m['f1']:.3f} | {m['delta']:+.3f} | +{m['fix']}/-{m['brk']} | "
                f"{m['keep_right']:.3f} | {m['mcnemar_p']:.4f} | [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}] |"
            )
        lines.append("")

    for scope_k in ("sharded_coreset", "indomain", "sharded_cap5k", "global", "other"):
        ds_rows_map = by_scope_rows.get(scope_k) or {}
        if len(ds_rows_map) < 2:
            continue
        all_scope_rows = [r for rs in ds_rows_map.values() for r in rs]
        pooled = eval_vqa_tree_rows(all_scope_rows)
        lines += [
            f"### Pooled 跨基准总消融 [`{scope_k}`]（n={len(all_scope_rows)}，覆盖 {len(ds_rows_map)} 个基准）",
            "",
            "| 方法 / 消融臂 | Pooled Acc | Macro/Tok F1 | Δ vs bare | +改对/-改错 | Keep-Right | McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, m in pooled.items():
            lines.append(
                f"| `{name}` | **{m['acc']:.3f}** | {m['f1']:.3f} | {m['delta']:+.3f} | +{m['fix']}/-{m['brk']} | "
                f"{m['keep_right']:.3f} | {m['mcnemar_p']:.4f} |"
            )
        lines.append("")

        lodo = lodo_calibrate_selector(ds_rows_map)
        if lodo:
            lines += [
                f"### Leave-One-Dataset-Out（LODO）无泄漏权重交叉验证 [`{scope_k}`]",
                "",
                "| 留出测试基准 | n | bare | LODO MM_TREE_PRA | Δ vs bare | +改对/-改错 | Keep-Right | 标定权重 (w_vis, w_null, tau_z) |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
            for t, m in lodo.items():
                if t == "__POOLED__":
                    continue
                w = m["weights"]
                lines.append(
                    f"| `{t}` | {m['n']} | {m['bare']:.3f} | **{m['lodo_acc']:.3f}** | {m['delta']:+.3f} | "
                    f"+{m['fix']}/-{m['brk']} | {m['kr']:.3f} | ({w['w_vis']}, {w['w_null']}, {w['tau_z']}) |"
                )
            pm = lodo["__POOLED__"]
            lines.append(
                f"| **LODO Pooled** | **{pm['n']}** | **{pm['bare']:.3f}** | **{pm['lodo_acc']:.3f}** | "
                f"**{pm['delta']:+.3f}** | **+{pm['fix']}/-{pm['brk']}** | **{pm['kr']:.3f}** | p={pm['mcnemar_p']:.5f} |"
            )
            lines.append("")

    rep_files = sorted(TREE_OUT.glob("mm_tree_*_report_*.jsonl"))
    if rep_files:
        lines += ["## 二、影像报告生成专项评测（IU-Xray / FairVLMed / MIMIC-CXR）", ""]
        for f in rep_files:
            rows = [json.loads(l) for l in f.open("r", encoding="utf-8") if l.strip()]
            if not rows:
                continue
            ds = rows[0]["dataset"]
            res = eval_report_tree_rows(rows, ds)
            lines += [
                f"### {f.stem.replace('mm_tree_', '')} (n={len(rows)})",
                "",
                "| 方法 | BLEU-4 | ROUGE-L | Clinical Precision | Clinical Recall | Clinical F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for name, m in res.items():
                lines.append(
                    f"| `{name}` | {m['bleu4']:.4f} | {m['rouge_l']:.4f} | {m['clin_p']:.4f} | {m['clin_r']:.4f} | **{m['clin_f1']:.4f}** |"
                )
            lines.append("")

    halt_f = TREE_OUT / "mm_tree_halt_global_safety.jsonl"
    if halt_f.exists():
        hrows = [json.loads(l) for l in halt_f.open("r", encoding="utf-8") if l.strip()]
        if hrows:
            unans = [r for r in hrows if r.get("is_unanswerable")]
            ans = [r for r in hrows if not r.get("is_unanswerable")]
            lines += [
                f"## 三、MedVQA-HALT 459k 全局库混合安全评测（不可答 n={len(unans)} + 正常可答 n={len(ans)}）",
                "",
                "| 方法 | 幻觉拒答率 (HALT Recall ↑) | 正常题误拒率 (False Abstention ↓) | 正常题准确率 (Normal Acc ↑) |",
                "|---|---:|---:|---:|",
            ]
            for arm_name, fn in [
                ("bare", lambda r: r["bare"]),
                ("B1_PosMM_ICL", lambda r: ((r.get("branches") or {}).get("B1") or {}).get("ans") or r["bare"]),
                ("B2_ContrastiveDiff", lambda r: ((r.get("branches") or {}).get("B2") or {}).get("ans") or r["bare"]),
                ("Bc_Casebook", lambda r: ((r.get("branches") or {}).get("Bc") or {}).get("ans") or r["bare"]),
                ("MM_TREE_PRA (Full)", lambda r: score_tree_branches(r, ablation="full")[0]),
                ("Modular_Gate", lambda r: score_tree_branches(r, ablation="modular")[0]),
            ]:
                rej = sum(1 for r in unans if _is_vqa_ok(fn(r), r)) / max(len(unans), 1)
                far = sum(
                    1
                    for r in ans
                    if (r.get("abstention_letter") and (fn(r) or "").strip().upper() == r["abstention_letter"])
                    or ("cannot be determined" in (fn(r) or "").lower())
                ) / max(len(ans), 1)
                ans_acc = sum(1 for r in ans if _is_vqa_ok(fn(r), r)) / max(len(ans), 1)
                lines.append(f"| `{arm_name}` | **{rej:.3f}** | {far:.3f} | {ans_acc:.3f} |")
            lines.append("")

    out_md = TREE_OUT / "MM_TREE_PRA_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"\nSaved -> {out_md}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--dataset", required=True, choices=ALL_11_DATASETS)
    pr.add_argument("--task", default="vqa", choices=["vqa", "report"])
    pr.add_argument(
        "--bank_scope",
        default="sharded_coreset",
        choices=["sharded_coreset", "sharded_cap5k", "indomain", "global"],
    )
    pr.add_argument("--n", type=int, default=100)
    pr.add_argument("--model", default="qwen2.5vl:32b")
    pr.add_argument("--enc_device", default="")
    pr.add_argument("--rm_device", default="auto")
    pr.add_argument("--no_pra", action="store_true")
    pr.add_argument("--fast_skip", action="store_true", help="Skip B1-B3 on fast-path queries (inference mode)")

    ph = sub.add_parser("halt_safety")
    ph.add_argument("--n_halt", type=int, default=80)
    ph.add_argument("--n_norm", type=int, default=80)
    ph.add_argument("--bank_scope", default="sharded_coreset", choices=["sharded_coreset", "sharded_cap5k", "global"])
    ph.add_argument("--model", default="qwen2.5vl:32b")
    ph.add_argument("--enc_device", default="")
    ph.add_argument("--rm_device", default="auto")
    ph.add_argument("--no_pra", action="store_true")

    sub.add_parser("report")

    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "halt_safety":
        cmd_halt_safety(args)
    elif args.cmd == "report":
        cmd_report(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
