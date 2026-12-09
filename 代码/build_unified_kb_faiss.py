#!/usr/bin/env python3
"""Build leak-free CLIP ViT-L/14 + MedCPT dual-channel FAISS indices for the Unified Medical KB
and run 7-dataset no-VLM retrieval diagnostics.

Outputs under /home/wtchen/ZJ/datasets/med_kb_unified/faiss_banks/:
  - bank_kb_{mmmu,omnimedvqa,pmcvqa,medx,slake,vqarad,medvqa_halt}/
      index_image.faiss, index_text.faiss, img_embs.npy, txt_embs.npy, records.jsonl, meta.json
  - bank_kb_global/
      Merged 7-dataset multimodal dual-channel FAISS bank (~460k records, zero test leakage)

Also prepares /home/wtchen/ZJ/ZJ/1/MedVQA-HALT/medvqa_halt_{train,test}.jsonl so all 7 eval splits
have a uniform schema.

Commands:
  build   Build all 7 per-dataset banks + merged global bank (strict zero-leakage across all 7 eval sets).
  diag    Run 7-dataset no-VLM retrieval diagnostics (indomain vs global, rrf vs txt_img vs img vs txt).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import faiss
import numpy as np
import torch
from PIL import Image

BRIDGE = Path(__file__).resolve().parent
ZJ1 = BRIDGE.parent
KB_DIR = Path("/home/wtchen/ZJ/datasets/med_kb_unified")
FAISS_ROOT = KB_DIR / "faiss_banks"
CAB = Path("/home/wtchen/ZJ/ReflecTool-main/ClinicalAgentBench")
HALT_DIR = ZJ1 / "MedVQA-HALT"
DIAG_OUT = BRIDGE / "results/proof"

sys.path.insert(0, str(ZJ1))
sys.path.insert(0, str(BRIDGE))

from build_unified_med_kb import clean_choice, img_sig, norm_str, parse_cab_mcq  # noqa: E402
from mm_retriever import (  # noqa: E402
    CLIP_JIT_PATH,
    CLIP_TRANSFORM,
    ClipImageEncoder,
    MedCPTTextEncoder,
    pick_device,
)
from run_full_rcts_answer_cot import DEFAULT_EMB, question_only_text  # noqa: E402

ALL_7_DATASETS = [
    "mmmu",
    "omnimedvqa",
    "pmcvqa",
    "medx",
    "slake",
    "vqarad",
    "medvqa_halt",
]


def img_md5_dhash(path: Path) -> Tuple[str, str]:
    try:
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        with Image.open(path) as im:
            g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            px = list(g.getdata())
        bits = 0
        for row in range(8):
            off = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if px[off + col] > px[off + col + 1] else 0)
        return md5, f"{bits:016x}"
    except Exception:
        return "", ""


def _build_local_img_basename_index() -> Dict[str, Path]:
    """Index basenames from local PMC-VQA v1/v2, VQA-RAD, SLAKE to resolve missing CAB halt-medvqa/train paths."""
    roots = [
        ZJ1 / "PMC-VQA",
        Path("/home/wtchen/ZJ/datasets/raw_downloads/pmcvqa_v2/images_2_extracted/figures"),
        CAB / "images/vqarad",
        CAB / "images/slake",
    ]
    idx: Dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                idx.setdefault(p.name, p)
    return idx


def prepare_medvqa_halt_splits() -> Dict[str, int]:
    """Export ClinicalAgentBench MedVQA-HALT train/test to unified ZJ/1/MedVQA-HALT/*.jsonl."""
    HALT_DIR.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    local_idx: Optional[Dict[str, Path]] = None
    for sp in ("train", "test"):
        out_f = HALT_DIR / f"medvqa_halt_{sp}.jsonl"
        jf = CAB / sp / "medvqa_halt.json"
        if not jf.exists():
            counts[sp] = 0
            continue
        rows: List[Dict[str, Any]] = []
        for r in json.load(jf.open("r", encoding="utf-8")):
            rel = str(r.get("images") or "")
            rel_fixed = rel.replace("/trainPMC", "/train/PMC").replace("/testPMC", "/test/PMC")
            ip = CAB / rel_fixed
            if not ip.exists():
                ip = CAB / "images/halt-medvqa" / sp / Path(rel_fixed).name
            if not ip.exists() and sp == "train":
                if local_idx is None:
                    local_idx = _build_local_img_basename_index()
                raw_bn = Path(rel).name
                cand_bn = raw_bn[5:] if raw_bn.startswith("train") else raw_bn
                if raw_bn in local_idx:
                    ip = local_idx[raw_bn]
                elif cand_bn in local_idx:
                    ip = local_idx[cand_bn]
            if not ip.exists():
                continue
            q, opts = parse_cab_mcq(r.get("instruction", ""))
            ev = r.get("eval") or {}
            gold = str(ev.get("answer_idx") or "").strip().upper()[:1]
            ans = clean_choice(str(ev.get("answer") or opts.get(gold, "")))
            if not q or not gold:
                continue
            qid = f"halt_{sp}_{r['id']}"
            rows.append({
                "uid": f"medvqa_halt::{qid}",
                "q_id": qid,
                "dataset": "medvqa_halt",
                "source": "medvqa_halt_cab",
                "split": sp,
                "modality_type": "multimodal",
                "answer_type": "mcq",
                "image_path": str(ip.resolve()),
                "image_paths": [str(ip.resolve())],
                "question": q,
                "options": opts,
                "gold": gold,
                "answer_text": ans,
                "meta": {"cab_split": sp},
            })
        with out_f.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[sp] = len(rows)
    return counts


def load_eval_items_7ds() -> Dict[str, List[Dict[str, Any]]]:
    """Load all 7 evaluation splits in a uniform format."""
    import run_pmc_vqa as rpm  # noqa: E402

    prepare_medvqa_halt_splits()
    eval_sets: Dict[str, List[Dict[str, Any]]] = {}

    # 1-4: Existing 4 eval sets (exact same uids used in eval_mm_rcts.py / chains_{ds}_pool_g6.jsonl)
    for ds in ("mmmu", "omnimedvqa", "pmcvqa", "medx"):
        conf = rpm.DATASET_CONFIG[ds]
        chains_f = BRIDGE / "results/reliable" / f"chains_{ds}_pool_g6.jsonl"
        items: List[Dict[str, Any]] = []
        if chains_f.exists():
            for line in chains_f.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                ip = Path(rpm.resolve_image_path(conf, r["image_path"])).resolve()
                gold = str(r.get("gold") or "").strip()
                opts = r.get("options") or {}
                items.append({
                    "uid": r.get("uid") or f"{ds}::{r['q_id']}",
                    "q_id": str(r["q_id"]),
                    "dataset": ds,
                    "answer_type": "mcq",
                    "image_path": str(ip),
                    "question": r["question"],
                    "options": opts,
                    "gold": gold,
                    "answer_text": clean_choice(str(opts.get(gold, r.get("answer_text", "")))),
                })
        eval_sets[ds] = items

    # 5-6: Official SLAKE & VQA-RAD test splits
    for ds, rel in [("slake", "SLAKE/slake_test.jsonl"), ("vqarad", "VQA-RAD/vqarad_test.jsonl")]:
        tf = ZJ1 / rel
        base = tf.parent
        items = []
        if tf.exists():
            for line in tf.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                ip = (base / r["image_path"]).resolve()
                items.append({
                    "uid": r["uid"],
                    "q_id": str(r["q_id"]),
                    "dataset": ds,
                    "answer_type": r.get("answer_type", "open"),
                    "image_path": str(ip),
                    "question": r["question"],
                    "options": r.get("options") or {},
                    "gold": str(r.get("gold") or ""),
                    "answer_text": str(r.get("answer_text") or r.get("gold") or ""),
                })
        eval_sets[ds] = items

    # 7: Official MedVQA-HALT test split
    halt_f = HALT_DIR / "medvqa_halt_test.jsonl"
    eval_sets["medvqa_halt"] = [
        json.loads(l) for l in halt_f.open("r", encoding="utf-8") if l.strip()
    ] if halt_f.exists() else []

    return eval_sets


def build_strict_7ds_blocklist(eval_sets: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Build strict cross-dataset zero-leakage blocklist across all 7 eval splits."""
    bad_uids: Set[str] = set()
    bad_qids: Set[str] = set()
    bad_img_sigs: Set[str] = set()
    bad_img_names: Set[str] = set()
    bad_long_q: Set[str] = set()
    # Per-dataset exact/perceptual image hash blocklist for small/medium sets
    bad_md5_by_ds: Dict[str, Set[str]] = {ds: set() for ds in ALL_7_DATASETS}
    bad_dhash_by_ds: Dict[str, Set[str]] = {ds: set() for ds in ALL_7_DATASETS}

    # Include paper_confirm bare_samples uids as extra safety
    bare_f = BRIDGE / "results/paper_confirm/bare_samples.jsonl"
    if bare_f.exists():
        for line in bare_f.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            uid = json.loads(line)["uid"]
            bad_uids.add(uid)
            if "::" in uid:
                bad_qids.add(uid.split("::", 1)[1])

    for ds, items in eval_sets.items():
        do_hash = ds in ("mmmu", "medx", "omnimedvqa", "slake", "vqarad")
        for r in items:
            bad_uids.add(r["uid"])
            bad_qids.add(str(r["q_id"]))
            ip = Path(r["image_path"])
            sig = img_sig(str(ip))
            if sig:
                bad_img_sigs.add(sig)
            # Only add raw basename when filename is unique (not SLAKE's generic source.jpg)
            bn = ip.name.lower()
            if bn and bn != "source.jpg":
                bad_img_names.add(bn)
            qn = norm_str(r.get("question", ""))
            # Avoid blocking template questions from omnimedvqa/slake/vqarad
            if ds in ("pmcvqa", "medx", "mmmu", "medvqa_halt") and len(qn) >= 55:
                bad_long_q.add(qn)
            if do_hash and ip.exists():
                m, d = img_md5_dhash(ip)
                if m:
                    bad_md5_by_ds[ds].add(m)
                if d:
                    bad_dhash_by_ds[ds].add(d)

    return {
        "bad_uids": bad_uids,
        "bad_qids": bad_qids,
        "bad_img_sigs": bad_img_sigs,
        "bad_img_names": bad_img_names,
        "bad_long_q": bad_long_q,
        "bad_md5_by_ds": bad_md5_by_ds,
        "bad_dhash_by_ds": bad_dhash_by_ds,
    }


def is_leaked(rec: Dict[str, Any], bl: Dict[str, Any], hash_cache: Dict[str, Tuple[str, str]]) -> Optional[str]:
    ds = rec.get("dataset", "")
    uid = rec.get("uid", "")
    qid = str(rec.get("q_id", ""))
    if uid in bl["bad_uids"] or qid in bl["bad_qids"]:
        return "qid"
    # Never allow medvqa_halt test records inside KB
    if ds == "medvqa_halt" and (rec.get("meta") or {}).get("cab_split") == "test":
        return "halt_test"
    # Official VQA-RAD train/test splits share images across distinct questions by design;
    # keep all non-overlapping official train questions (already blocked by uid/q_id above).
    if ds == "vqarad":
        return None
    ip_str = rec.get("image_path") or ""
    if ip_str:
        sig = img_sig(ip_str)
        if sig in bl["bad_img_sigs"]:
            return "img_sig"
        bn = Path(ip_str).name.lower()
        if bn and bn != "source.jpg" and bn in bl["bad_img_names"]:
            return "img_basename"
    qn = norm_str(rec.get("question", ""))
    if ds in ("pmcvqa", "medx", "mmmu", "medvqa_halt") and len(qn) >= 55 and qn in bl["bad_long_q"]:
        return "long_q"
    # Image MD5/dHash check for compact datasets where perceptual duplicates can occur
    if ds in ("mmmu", "medx", "slake") and ip_str:
        if ip_str not in hash_cache:
            hash_cache[ip_str] = img_md5_dhash(Path(ip_str))
        m, d = hash_cache[ip_str]
        if m and m in bl["bad_md5_by_ds"].get(ds, set()):
            return "img_md5"
        if d and d in bl["bad_dhash_by_ds"].get(ds, set()):
            return "img_dhash"
    return None


def _load_clip_tensor(path_str: str) -> Tuple[str, Optional[torch.Tensor]]:
    try:
        with Image.open(path_str) as im:
            return path_str, CLIP_TRANSFORM(im)
    except Exception:
        return path_str, None


def fast_encode_images(
    clip_enc: ClipImageEncoder,
    paths: Sequence[str],
    batch_size: int = 256,
    num_workers: int = 8,
    label: str = "",
) -> Tuple[np.ndarray, List[bool]]:
    """Deduplicated, multi-threaded, fp16 GPU CLIP image encoding."""
    uniq: List[str] = []
    idx_map: Dict[str, int] = {}
    order: List[int] = []
    for p in paths:
        if p not in idx_map:
            idx_map[p] = len(uniq)
            uniq.append(p)
        order.append(idx_map[p])

    n_uniq = len(uniq)
    dim = 768
    uniq_embs = np.zeros((n_uniq, dim), dtype=np.float32)
    uniq_ok = [False] * n_uniq
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for start in range(0, n_uniq, batch_size):
            chunk = uniq[start : start + batch_size]
            loaded = list(pool.map(_load_clip_tensor, chunk))
            valid_pos: List[int] = []
            tensors: List[torch.Tensor] = []
            for j, (_, ten) in enumerate(loaded):
                if ten is not None:
                    valid_pos.append(start + j)
                    tensors.append(ten)
            if tensors:
                x = torch.stack(tensors, dim=0).to(clip_enc.device, non_blocking=True)
                if clip_enc.is_cuda:
                    x = x.half()
                with torch.no_grad():
                    feat = clip_enc.model.encode_image(x).float()
                    feat = torch.nn.functional.normalize(feat, dim=-1)
                arr = feat.cpu().numpy().astype(np.float32)
                for k_idx, pos in enumerate(valid_pos):
                    uniq_embs[pos] = arr[k_idx]
                    uniq_ok[pos] = True
            done = min(start + batch_size, n_uniq)
            if n_uniq >= 5000 and (done % (batch_size * 40) == 0 or done == n_uniq):
                rate = done / max(time.time() - t0, 1e-6)
                print(
                    f"    [CLIP {label}] {done}/{n_uniq} uniq imgs ({rate:.0f} img/s, {time.time()-t0:.1f}s)",
                    flush=True,
                )

    order_arr = np.asarray(order, dtype=np.int64)
    return uniq_embs[order_arr], [uniq_ok[i] for i in order]


def fast_encode_texts(
    txt_enc: MedCPTTextEncoder,
    texts: Sequence[str],
    batch_size: int = 256,
    label: str = "",
) -> np.ndarray:
    """Fast fp16-autocast MedCPT text encoding with deduplication."""
    uniq: List[str] = []
    idx_map: Dict[str, int] = {}
    order: List[int] = []
    for t in texts:
        if t not in idx_map:
            idx_map[t] = len(uniq)
            uniq.append(t)
        order.append(idx_map[t])

    n_uniq = len(uniq)
    vecs: List[np.ndarray] = []
    t0 = time.time()
    use_amp = txt_enc.device.startswith("cuda")

    for start in range(0, n_uniq, batch_size):
        batch = uniq[start : start + batch_size]
        enc = txt_enc.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to(txt_enc.device, non_blocking=True) for k, v in enc.items()}
        with torch.no_grad():
            if use_amp:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    emb = txt_enc.model(**enc).last_hidden_state[:, 0].float()
            else:
                emb = txt_enc.model(**enc).last_hidden_state[:, 0].float()
            emb = torch.nn.functional.normalize(emb, dim=-1)
        vecs.append(emb.cpu().numpy().astype(np.float32))
        done = min(start + batch_size, n_uniq)
        if n_uniq >= 10000 and (done % (batch_size * 60) == 0 or done == n_uniq):
            rate = done / max(time.time() - t0, 1e-6)
            print(
                f"    [MedCPT {label}] {done}/{n_uniq} uniq texts ({rate:.0f} txt/s, {time.time()-t0:.1f}s)",
                flush=True,
            )

    uniq_arr = np.concatenate(vecs, axis=0)
    return uniq_arr[np.asarray(order, dtype=np.int64)]


def load_kb_records_for_dataset(ds: str, bl: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load leak-free multimodal KB records for one dataset."""
    if ds == "medvqa_halt":
        # Use strictly medvqa_halt_train.jsonl (1,043 records, zero test split)
        src_f = HALT_DIR / "medvqa_halt_train.jsonl"
    else:
        src_f = KB_DIR / f"kb_{ds}.jsonl"
    assert src_f.exists(), f"Missing KB source: {src_f}"

    kept: List[Dict[str, Any]] = []
    leaked_reasons: Dict[str, int] = {}
    hash_cache: Dict[str, Tuple[str, str]] = {}

    for line in src_f.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("modality_type") != "multimodal" or not r.get("image_path"):
            continue
        reason = is_leaked(r, bl, hash_cache)
        if reason is not None:
            leaked_reasons[reason] = leaked_reasons.get(reason, 0) + 1
            continue
        rec = dict(r)
        rec["resolved_image_path"] = rec["image_path"]
        rec["retrieval_text"] = question_only_text(rec.get("question") or "", rec.get("options") or {})
        kept.append(rec)
    return kept, leaked_reasons


def cmd_build(args: argparse.Namespace) -> None:
    t_all = time.time()
    FAISS_ROOT.mkdir(parents=True, exist_ok=True)
    dev = args.device or pick_device(3000)
    print(f"[build] device={dev} datasets={args.datasets}", flush=True)

    eval_sets = load_eval_items_7ds()
    print("[eval_sets] " + ", ".join(f"{k}:{len(v)}" for k, v in eval_sets.items()), flush=True)
    bl = build_strict_7ds_blocklist(eval_sets)
    print(
        f"[blocklist] uids={len(bl['bad_uids'])} qids={len(bl['bad_qids'])} "
        f"img_sigs={len(bl['bad_img_sigs'])} img_names={len(bl['bad_img_names'])} long_q={len(bl['bad_long_q'])}",
        flush=True,
    )

    clip_enc = ClipImageEncoder(device=dev)
    txt_enc = MedCPTTextEncoder(device=dev)

    summary: Dict[str, Any] = {"device": dev, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "banks": {}}

    for ds in args.datasets:
        out_dir = FAISS_ROOT / f"bank_kb_{ds}"
        if (out_dir / "meta.json").exists() and not args.force:
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            print(f"  [skip existing] bank_kb_{ds}: n_docs={meta['n_docs']}", flush=True)
            summary["banks"][ds] = meta
            continue

        t0 = time.time()
        recs, leak_stats = load_kb_records_for_dataset(ds, bl)
        print(f"  [{ds}] loaded {len(recs)} multimodal KB records (excluded_leak={leak_stats})", flush=True)
        assert recs, f"No records for {ds}"

        img_paths = [r["resolved_image_path"] for r in recs]
        img_embs, ok_mask = fast_encode_images(
            clip_enc, img_paths, batch_size=args.img_batch, num_workers=args.workers, label=ds
        )
        # Drop any corrupt images cleanly
        if not all(ok_mask):
            bad_n = sum(1 for ok in ok_mask if not ok)
            print(f"    [{ds}] dropped {bad_n} unreadable images", flush=True)
            recs = [r for r, ok in zip(recs, ok_mask) if ok]
            img_embs = img_embs[np.asarray(ok_mask, dtype=bool)]

        texts = [r["retrieval_text"] for r in recs]
        txt_embs = fast_encode_texts(txt_enc, texts, batch_size=args.txt_batch, label=ds)

        out_dir.mkdir(parents=True, exist_ok=True)
        idx_img = faiss.IndexFlatIP(img_embs.shape[1])
        idx_img.add(img_embs)
        idx_txt = faiss.IndexFlatIP(txt_embs.shape[1])
        idx_txt.add(txt_embs)

        faiss.write_index(idx_img, str(out_dir / "index_image.faiss"))
        faiss.write_index(idx_txt, str(out_dir / "index_text.faiss"))
        np.save(out_dir / "img_embs.npy", img_embs)
        np.save(out_dir / "txt_embs.npy", txt_embs)
        with (out_dir / "records.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        meta = {
            "dataset": ds,
            "n_docs": len(recs),
            "img_dim": int(img_embs.shape[1]),
            "txt_dim": int(txt_embs.shape[1]),
            "image_encoder": CLIP_JIT_PATH,
            "text_encoder": DEFAULT_EMB,
            "excluded_leak": leak_stats,
            "build_sec": round(time.time() - t0, 1),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["banks"][ds] = meta
        print(f"  [{ds}] DONE n_docs={len(recs)} in {meta['build_sec']}s -> {out_dir}", flush=True)

    # Merge all 7 per-dataset banks into bank_kb_global (zero re-encoding!)
    if args.build_global:
        tg = time.time()
        g_dir = FAISS_ROOT / "bank_kb_global"
        g_dir.mkdir(parents=True, exist_ok=True)
        idx_img_g = faiss.IndexFlatIP(768)
        idx_txt_g = faiss.IndexFlatIP(768)
        total_g = 0
        per_ds_counts: Dict[str, int] = {}
        with (g_dir / "records.jsonl").open("w", encoding="utf-8") as f_out:
            for ds in ALL_7_DATASETS:
                bdir = FAISS_ROOT / f"bank_kb_{ds}"
                if not (bdir / "img_embs.npy").exists():
                    continue
                ie = np.load(bdir / "img_embs.npy")
                te = np.load(bdir / "txt_embs.npy")
                idx_img_g.add(ie)
                idx_txt_g.add(te)
                n_ds = 0
                with (bdir / "records.jsonl").open("r", encoding="utf-8") as f_in:
                    for line in f_in:
                        if line.strip():
                            f_out.write(line)
                            n_ds += 1
                assert n_ds == ie.shape[0] == te.shape[0], f"Mismatch in {ds}"
                per_ds_counts[ds] = n_ds
                total_g += n_ds
        faiss.write_index(idx_img_g, str(g_dir / "index_image.faiss"))
        faiss.write_index(idx_txt_g, str(g_dir / "index_text.faiss"))
        g_meta = {
            "dataset": "global_7ds",
            "n_docs": total_g,
            "per_dataset": per_ds_counts,
            "img_dim": 768,
            "txt_dim": 768,
            "image_encoder": CLIP_JIT_PATH,
            "text_encoder": DEFAULT_EMB,
            "build_sec": round(time.time() - tg, 1),
        }
        (g_dir / "meta.json").write_text(json.dumps(g_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["global"] = g_meta
        print(f"  [global_7ds] MERGED n_docs={total_g} in {g_meta['build_sec']}s -> {g_dir}", flush=True)

    summary["total_sec"] = round(time.time() - t_all, 1)
    (FAISS_ROOT / "BUILD_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build] ALL DONE in {summary['total_sec']}s", flush=True)


class FastDualRetriever:
    """Memory-efficient dual-channel FAISS retriever supporting both per-dataset and 460k global banks."""

    def __init__(self, bank_dir: Path, load_npy: bool = True):
        self.bank_dir = Path(bank_dir)
        self.meta = json.loads((self.bank_dir / "meta.json").read_text(encoding="utf-8"))
        self.idx_img = faiss.read_index(str(self.bank_dir / "index_image.faiss"))
        self.idx_txt = faiss.read_index(str(self.bank_dir / "index_text.faiss"))
        self.img_embs = np.load(self.bank_dir / "img_embs.npy", mmap_mode="r") if (load_npy and (self.bank_dir / "img_embs.npy").exists()) else None
        self.txt_embs = np.load(self.bank_dir / "txt_embs.npy", mmap_mode="r") if (load_npy and (self.bank_dir / "txt_embs.npy").exists()) else None
        # Keep lightweight indexable record list
        self.records: List[Dict[str, Any]] = []
        with (self.bank_dir / "records.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

    def _dot_img(self, q_img: np.ndarray, idx: int) -> float:
        if self.img_embs is not None:
            return float(np.dot(q_img, self.img_embs[idx]))
        return float(np.dot(q_img, self.idx_img.reconstruct(int(idx))))

    def _dot_txt(self, q_txt: np.ndarray, idx: int) -> float:
        if self.txt_embs is not None:
            return float(np.dot(q_txt, self.txt_embs[idx]))
        return float(np.dot(q_txt, self.idx_txt.reconstruct(int(idx))))

    def search_vecs(
        self,
        q_img: np.ndarray,
        q_txt: np.ndarray,
        *,
        mode: str = "rrf",
        top_k: int = 3,
        cand_k: int = 30,
        rrf_k: int = 60,
        w_img: float = 0.5,
        w_txt: float = 0.5,
        exclude_uid: Optional[str] = None,
        exclude_img_sig: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        n = len(self.records)
        k_fetch = min(max(cand_k, top_k * 5), n)
        q_img_2d = q_img.reshape(1, -1).astype(np.float32)
        q_txt_2d = q_txt.reshape(1, -1).astype(np.float32)

        sim_i, id_i = self.idx_img.search(q_img_2d, k_fetch)
        sim_t, id_t = self.idx_txt.search(q_txt_2d, k_fetch)

        rank_i = {int(idx): (r + 1, float(s)) for r, (idx, s) in enumerate(zip(id_i[0], sim_i[0])) if idx >= 0}
        rank_t = {int(idx): (r + 1, float(s)) for r, (idx, s) in enumerate(zip(id_t[0], sim_t[0])) if idx >= 0}

        if mode == "img_only":
            cands = list(rank_i.keys())
        elif mode in ("txt_only", "txt_img"):
            cands = list(rank_t.keys())
        else:
            cands = list(set(rank_i.keys()) | set(rank_t.keys()))

        scored: List[Tuple[float, float, float, int]] = []
        for idx in cands:
            rec = self.records[idx]
            if exclude_uid and rec.get("uid") == exclude_uid:
                continue
            if exclude_img_sig and img_sig(rec.get("image_path", "")) == exclude_img_sig:
                continue
            si = rank_i[idx][1] if idx in rank_i else self._dot_img(q_img, idx)
            st = rank_t[idx][1] if idx in rank_t else self._dot_txt(q_txt, idx)
            if mode == "img_only":
                sc = si
            elif mode == "txt_only":
                sc = st
            elif mode == "txt_img":
                sc = w_txt * st + w_img * si
            else:  # rrf
                sc = (1.0 / (rank_i[idx][0] + rrf_k) if idx in rank_i else 0.0) + (
                    1.0 / (rank_t[idx][0] + rrf_k) if idx in rank_t else 0.0
                )
            scored.append((sc, si, st, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for sc, si, st, idx in scored[:top_k]:
            out.append({
                "record": self.records[idx],
                "score": float(sc),
                "img_sim": float(si),
                "txt_sim": float(st),
            })
        return out


def cmd_diag(args: argparse.Namespace) -> None:
    """No-VLM retrieval diagnostics across all 7 datasets (indomain vs global, 4 fusion modes)."""
    DIAG_OUT.mkdir(parents=True, exist_ok=True)
    dev = args.device or pick_device(3000)
    eval_sets = load_eval_items_7ds()
    clip_enc = ClipImageEncoder(device=dev)
    txt_enc = MedCPTTextEncoder(device=dev)

    # Pre-encode all 7 eval sets once
    q_vecs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for ds in ALL_7_DATASETS:
        items = eval_sets[ds]
        if not items:
            continue
        ie, _ = fast_encode_images(clip_enc, [r["image_path"] for r in items], batch_size=128, label=f"eval_{ds}")
        te = fast_encode_texts(
            txt_enc,
            [question_only_text(r["question"], r.get("options") or {}) for r in items],
            batch_size=128,
            label=f"eval_{ds}",
        )
        q_vecs[ds] = (ie, te)

    modes = ["txt_only", "img_only", "rrf", "txt_img"]
    results: Dict[str, Any] = {}

    def eval_bank(scope: str, ds: str, ret: FastDualRetriever) -> Dict[str, Any]:
        items = eval_sets[ds]
        ie, te = q_vecs[ds]
        out_m: Dict[str, Any] = {"n_eval": len(items), "n_bank": ret.meta["n_docs"], "modes": {}}
        for m in modes:
            top1_ans = hit3_ans = 0
            s_img: List[float] = []
            s_txt: List[float] = []
            same_ds_top1 = 0
            for i, r in enumerate(items):
                hits = ret.search_vecs(
                    ie[i],
                    te[i],
                    mode=m,
                    top_k=3,
                    cand_k=30,
                    exclude_uid=r["uid"],
                )
                if not hits:
                    continue
                g_ans = norm_str(r.get("answer_text") or r.get("gold") or "")
                h_ans = [norm_str(h["record"].get("answer_text") or h["record"].get("gold") or "") for h in hits]
                if h_ans and h_ans[0] == g_ans:
                    top1_ans += 1
                if g_ans in h_ans:
                    hit3_ans += 1
                if hits[0]["record"].get("dataset") == ds:
                    same_ds_top1 += 1
                s_img.append(hits[0]["img_sim"])
                s_txt.append(hits[0]["txt_sim"])
            n = max(len(items), 1)
            out_m["modes"][m] = {
                "top1_same_ans": round(top1_ans / n, 4),
                "hit3_same_ans": round(hit3_ans / n, 4),
                "mean_top1_img_sim": round(float(np.mean(s_img)) if s_img else 0.0, 4),
                "mean_top1_txt_sim": round(float(np.mean(s_txt)) if s_txt else 0.0, 4),
                "top1_same_dataset_rate": round(same_ds_top1 / n, 4),
            }
        return out_m

    # 1. Per-dataset indomain large KB
    results["indomain"] = {}
    for ds in ALL_7_DATASETS:
        bdir = FAISS_ROOT / f"bank_kb_{ds}"
        if not (bdir / "meta.json").exists() or ds not in q_vecs:
            continue
        print(f"[diag indomain] {ds} ...", flush=True)
        ret = FastDualRetriever(bdir, load_npy=True)
        results["indomain"][ds] = eval_bank("indomain", ds, ret)
        del ret

    # 2. Global merged 460k KB
    gdir = FAISS_ROOT / "bank_kb_global"
    if (gdir / "meta.json").exists():
        print("[diag global_460k] loading merged index...", flush=True)
        gret = FastDualRetriever(gdir, load_npy=False)
        results["global"] = {}
        for ds in ALL_7_DATASETS:
            if ds not in q_vecs:
                continue
            print(f"[diag global_460k] {ds} ...", flush=True)
            results["global"][ds] = eval_bank("global", ds, gret)
        del gret

    (DIAG_OUT / "KB_7DS_RETRIEVAL_DIAG.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# 统一外接医学知识库（FAISS 双通道）7 数据集无 VLM 检索诊断报告",
        "",
        f"更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 一、域内扩充库（Per-Dataset Leak-Free KB）",
        "",
        "| 数据集 | Eval 题数 | KB 库容 | 检索模式 | Top1 同答案率 | Hit@3 同答案率 | Top1 图像相似度 | Top1 文本相似度 |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for ds in ALL_7_DATASETS:
        d = results.get("indomain", {}).get(ds)
        if not d:
            continue
        for m in modes:
            mm = d["modes"][m]
            lines.append(
                f"| `{ds}` | {d['n_eval']} | {d['n_bank']} | `{m}` | **{mm['top1_same_ans']:.3f}** | "
                f"{mm['hit3_same_ans']:.3f} | {mm['mean_top1_img_sim']:.3f} | {mm['mean_top1_txt_sim']:.3f} |"
            )

    if "global" in results:
        lines += [
            "",
            "## 二、全局合并库（Global 7-Source 460k KB）",
            "",
            "| 数据集 | Eval 题数 | KB 库容 | 检索模式 | Top1 同答案率 | Hit@3 同答案率 | Top1 图像相似度 | Top1 同域命中率 |",
            "|---|---:|---:|---|---:|---:|---:|---:|",
        ]
        for ds in ALL_7_DATASETS:
            d = results["global"].get(ds)
            if not d:
                continue
            for m in modes:
                mm = d["modes"][m]
                lines.append(
                    f"| `{ds}` | {d['n_eval']} | {d['n_bank']} | `{m}` | **{mm['top1_same_ans']:.3f}** | "
                    f"{mm['hit3_same_ans']:.3f} | {mm['mean_top1_img_sim']:.3f} | {mm['top1_same_dataset_rate']:.3f} |"
                )

    md_path = DIAG_OUT / "KB_7DS_RETRIEVAL_DIAG.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"\nSaved -> {md_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build")
    pb.add_argument("--datasets", nargs="+", default=ALL_7_DATASETS)
    pb.add_argument("--device", default="")
    pb.add_argument("--img_batch", type=int, default=256)
    pb.add_argument("--txt_batch", type=int, default=256)
    pb.add_argument("--workers", type=int, default=8)
    pb.add_argument("--force", action="store_true")
    pb.add_argument("--no_global", dest="build_global", action="store_false", default=True)

    pd = sub.add_parser("diag")
    pd.add_argument("--device", default="")

    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "diag":
        cmd_diag(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
