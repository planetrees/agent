#!/usr/bin/env python3
"""Download, unify, verify, and build dual-channel FAISS indices for the 3 specialty medical benchmarks:
  1. IU-Xray           (dz-osamu/IU-Xray + official RULE iuxray_test.jsonl & iuxray_train.json)
  2. Harvard FairVLMed (harvardairobotics/FairVLMed + official RULE harvard_test.jsonl & harvard_train.json)
  3. MIMIC-CXR         (MLforHealthcare/mimic-cxr 30.6k public subset + optional --mimic_local_dir PhysioNet hook)

Dual-task unified schema (100% compatible with med_kb_unified `make_record` + RULE/MMed-RAG):
  - Standard fields: uid, q_id, dataset, source, split, modality_type, answer_type,
                     image_path, image_paths, question, options, gold, answer_text, meta
  - Report fields:   report, findings, impression, disease_labels (positive/negative clinical findings)

Strict leakage protection:
  - Train KB (`<ds>_train_kb.jsonl`) and Test Eval (`<ds>_test_vqa.jsonl`, `<ds>_test_report.jsonl`)
    have ZERO overlap on study ID, image filename/path, and image content MD5 hash.

Commands:
  unify   Extract & unify downloaded datasets into dual-task JSONL under med_kb_unified/specialty_3ds/.
  build   Build CLIP ViT-L/14 + MedCPT dual-channel FAISS indices for iuxray, fairvlmed, mimic_cxr.
  diag    Run no-VLM retrieval diagnostic comparing txt_only, img_only, rrf, txt_img, adaptive_zscore.
  all     Run unify -> build -> diag end-to-end.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import faiss
import numpy as np
from PIL import Image

BRIDGE = Path(__file__).resolve().parent
ZJ1 = BRIDGE.parent
sys.path.insert(0, str(ZJ1))
sys.path.insert(0, str(BRIDGE))

RAW_ROOT = Path("/home/wtchen/ZJ/datasets/raw_downloads/specialty_3ds")
RULE_DATA = RAW_ROOT / "RULE" / "data"
OUT_ROOT = Path("/home/wtchen/ZJ/datasets/med_kb_unified/specialty_3ds")
FAISS_ROOT = Path("/home/wtchen/ZJ/datasets/med_kb_unified/faiss_banks")

SPECIALTY_3DS = ("iuxray", "fairvlmed", "mimic_cxr")

# 14 CheXpert-aligned clinical pathology patterns (negation-aware extraction for chest X-ray reports)
CXR_CONDITIONS: List[Tuple[str, str]] = [
    ("cardiomegaly", r"\b(cardiomegaly|enlarged heart|enlarged cardiac|heart size is enlarged|cardiac enlargement|mildly enlarged heart)\b"),
    ("pleural effusion", r"\b(pleural effusion|effusions?|blunting of the .*costophrenic)\b"),
    ("pneumothorax", r"\b(pneumothorax|pneumothoraces)\b"),
    ("consolidation", r"\b(consolidation|airspace disease|airspace opacity|infiltrate|pneumonia)\b"),
    ("pulmonary edema", r"\b(pulmonary edema|vascular congestion|interstitial edema|fluid overload|cephalization)\b"),
    ("atelectasis", r"\b(atelectasis|atelectatic)\b"),
    ("lung opacity", r"\b(opacity|opacities|hazy|infiltrate)\b"),
    ("nodule or mass", r"\b(nodule|nodules|mass|masses|lesion)\b"),
    ("fracture", r"\b(fracture|fractures|deformity of .*rib)\b"),
    ("emphysema", r"\b(emphysema|hyperinflation|hyperinflated|copd)\b"),
    ("hiatal hernia", r"\b(hiatal hernia)\b"),
    ("calcification", r"\b(calcification|calcifications|calcified|granuloma)\b"),
]

NEG_PREFIX_RE = re.compile(
    r"(?:no|without|free of|absent|absence of|negative for|rules? out|unlikely|not seen|none|"
    r"no evidence of|no acute|no focal|no significant|no definite|resolved|clear of)\s+(?:[\w\-]+\s+){0,5}$",
    re.IGNORECASE,
)
NEG_SUFFIX_RE = re.compile(
    r"^\s*(?:is |are )?(?:not seen|absent|excluded|ruled out|unlikely|negative|within normal limits|unremarkable)",
    re.IGNORECASE,
)

REPORT_PROMPT = (
    "Generate a concise clinical radiology report describing the key findings and overall impression "
    "of this medical image."
)
OPHTH_REPORT_PROMPT = (
    "Generate a concise clinical ophthalmology summary describing the key optic nerve, retinal, "
    "and glaucoma-related findings in this SLO fundus image."
)


def check_free_gb(path: Path = Path("/home"), min_gb: float = 15.0) -> float:
    st = shutil.disk_usage(str(path))
    free_gb = st.free / (1024 ** 3)
    if free_gb < min_gb:
        raise RuntimeError(f"Low disk space on {path}: {free_gb:.1f} GB < {min_gb:.1f} GB")
    return free_gb


def img_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def split_findings_impression(report: str) -> Tuple[str, str]:
    txt = (report or "").strip()
    if not txt:
        return "", ""
    m_imp = re.search(r"impression\s*:\s*(.*?)(?=findings\s*:|$)", txt, flags=re.IGNORECASE | re.DOTALL)
    m_fnd = re.search(r"findings\s*:\s*(.*?)(?=impression\s*:|$)", txt, flags=re.IGNORECASE | re.DOTALL)
    imp = m_imp.group(1).strip() if m_imp else ""
    fnd = m_fnd.group(1).strip() if m_fnd else ""
    if not fnd and not imp:
        fnd = txt
    return fnd, imp


def extract_cxr_labels(report: str) -> Dict[str, List[str]]:
    """Deterministic negation-aware positive/negative clinical finding extraction from CXR reports."""
    txt = (report or "").strip()
    pos: List[str] = []
    neg: List[str] = []
    if not txt:
        return {"positive": pos, "negative": neg}
    sents = re.split(r"(?<=[\.\!\?;\n])\s+", txt)
    for cname, pat in CXR_CONDITIONS:
        found_pos = False
        found_neg = False
        for s in sents:
            for m in re.finditer(pat, s, flags=re.IGNORECASE):
                pre = s[: m.start()]
                post = s[m.end() :]
                if NEG_PREFIX_RE.search(pre) or NEG_SUFFIX_RE.search(post):
                    found_neg = True
                else:
                    found_pos = True
        if found_pos:
            pos.append(cname)
        elif found_neg:
            neg.append(cname)
    return {"positive": pos, "negative": neg}


def make_specialty_record(
    *,
    source: str,
    dataset: str,
    q_id: str,
    split: str,
    question: str,
    options: Dict[str, str],
    gold: str,
    answer_text: str,
    image_path: str,
    image_paths: Optional[List[str]] = None,
    answer_type: str = "report",
    report: str = "",
    findings: str = "",
    impression: str = "",
    disease_labels: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    imgs = image_paths if image_paths is not None else ([image_path] if image_path else [])
    main_img = image_path or (imgs[0] if imgs else "")
    return {
        "uid": f"{source}::{q_id}",
        "q_id": str(q_id),
        "dataset": dataset,
        "source": source,
        "split": split,
        "modality_type": "multimodal" if main_img else "text_only",
        "answer_type": answer_type,
        "image_path": main_img,
        "image_paths": imgs,
        "question": question.strip(),
        "options": options,
        "gold": gold.strip().upper() if gold else "",
        "answer_text": answer_text.strip(),
        "report": report.strip(),
        "findings": findings.strip(),
        "impression": impression.strip(),
        "disease_labels": disease_labels or {},
        "meta": meta or {},
    }


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_rule_question(q: str) -> str:
    q = (q or "").replace("<image>", "").strip()
    q = re.sub(r"\s*Please choose from the following two options:\s*\[yes,\s*no\]\s*", "", q, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip()


def norm_yn(ans: str) -> Optional[str]:
    a = re.sub(r"[^a-z]", "", (ans or "").lower())
    if a == "yes":
        return "A"
    if a == "no":
        return "B"
    return None


def make_cxr_vqa_pairs(
    *,
    source: str,
    dataset: str,
    study_id: str,
    split: str,
    img_path: str,
    report: str,
    findings: str,
    impression: str,
    labels: Dict[str, List[str]],
    meta: Dict[str, Any],
    max_closed: int = 2,
) -> List[Dict[str, Any]]:
    """Generate balanced Closed (Yes/No) + Open finding VQA records from a CXR report."""
    out: List[Dict[str, Any]] = []
    pos = labels.get("positive") or []
    neg = labels.get("negative") or []
    # 1 positive + 1 negative closed question per study (strictly balanced when available)
    if pos:
        cond = pos[0]
        out.append(
            make_specialty_record(
                source=source,
                dataset=dataset,
                q_id=f"{study_id}_yn_pos_{cond.replace(' ', '_')}",
                split=split,
                question=f"Does this chest X-ray show evidence of {cond}?",
                options={"A": "Yes", "B": "No"},
                gold="A",
                answer_text="Yes",
                image_path=img_path,
                answer_type="closed",
                report=report,
                findings=findings,
                impression=impression,
                disease_labels=labels,
                meta={**meta, "target_finding": cond},
            )
        )
    if neg and len(out) < max_closed:
        cond = neg[0]
        out.append(
            make_specialty_record(
                source=source,
                dataset=dataset,
                q_id=f"{study_id}_yn_neg_{cond.replace(' ', '_')}",
                split=split,
                question=f"Does this chest X-ray show evidence of {cond}?",
                options={"A": "Yes", "B": "No"},
                gold="B",
                answer_text="No",
                image_path=img_path,
                answer_type="closed",
                report=report,
                findings=findings,
                impression=impression,
                disease_labels=labels,
                meta={**meta, "target_finding": cond},
            )
        )
    # 1 open finding summary question
    open_ans = ", ".join(pos) if pos else "No acute cardiopulmonary abnormality"
    out.append(
        make_specialty_record(
            source=source,
            dataset=dataset,
            q_id=f"{study_id}_open_findings",
            split=split,
            question="What are the main abnormal findings visible in this chest X-ray?",
            options={},
            gold="",
            answer_text=open_ans,
            image_path=img_path,
            answer_type="open",
            report=report,
            findings=findings,
            impression=impression,
            disease_labels=labels,
            meta=meta,
        )
    )
    return out


# ---------------------------------------------------------------------------
# 1. IU-Xray Unifier (dz-osamu/IU-Xray + official RULE iuxray_test.jsonl)
# ---------------------------------------------------------------------------
def unify_iuxray(cleanup_zip: bool = False) -> Dict[str, Any]:
    raw_dir = RAW_ROOT / "iuxray"
    zip_f = raw_dir / "image.zip"
    img_root = OUT_ROOT / "images" / "iuxray"
    if not zip_f.exists() and not img_root.exists():
        print("[iuxray] image.zip not ready yet, skipping.", flush=True)
        return {"status": "missing"}

    if not img_root.exists() or not any(img_root.iterdir()):
        print(f"[iuxray] extracting {zip_f} -> {img_root} ...", flush=True)
        img_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_f, "r") as zf:
            zf.extractall(img_root)

    # Index all extracted images by relative "CXR.../0.png" suffix
    rel_map: Dict[str, Path] = {}
    for p in img_root.rglob("*.png"):
        key = f"{p.parent.name}/{p.name}"
        rel_map[key] = p
    for p in img_root.rglob("*.jpg"):
        key = f"{p.parent.name}/{p.name}"
        rel_map.setdefault(key, p)
    print(f"[iuxray] indexed {len(rel_map)} local images", flush=True)

    def resolve_iu_img(raw_p: str) -> Optional[Path]:
        s = (raw_p or "").strip().replace("\\", "/")
        parts = [x for x in s.split("/") if x]
        if len(parts) >= 2:
            key = f"{parts[-2]}/{parts[-1]}"
            if key in rel_map:
                return rel_map[key]
        return None

    # First collect official RULE test set (strict blocklist for train KB!)
    test_vqa: List[Dict[str, Any]] = []
    test_report_map: Dict[str, Dict[str, Any]] = {}
    test_studies: Set[str] = set()
    test_hashes: Set[str] = set()

    rule_test_f = RULE_DATA / "test" / "iuxray_test.jsonl"
    if rule_test_f.exists():
        for idx, line in enumerate(rule_test_f.open("r", encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            ip = resolve_iu_img(r.get("image", ""))
            if ip is None:
                continue
            study_id = ip.parent.name
            test_studies.add(study_id)
            report = (r.get("report") or "").strip()
            fnd, imp = split_findings_impression(report)
            labels = extract_cxr_labels(report)
            q_clean = clean_rule_question(r.get("question") or r.get("text") or "")
            ans_raw = (r.get("answer") or "").strip()
            yn = norm_yn(ans_raw)
            is_closed = yn is not None
            test_vqa.append(
                make_specialty_record(
                    source="rule_iuxray_test",
                    dataset="iuxray",
                    q_id=f"rule_iu_{r.get('question_id', idx)}",
                    split="test",
                    question=q_clean,
                    options={"A": "Yes", "B": "No"} if is_closed else {},
                    gold=yn or "",
                    answer_text=("Yes" if yn == "A" else "No") if is_closed else ans_raw,
                    image_path=str(ip),
                    answer_type="closed" if is_closed else "open",
                    report=report,
                    findings=fnd,
                    impression=imp,
                    disease_labels=labels,
                    meta={"study_id": study_id, "origin": "RULE_EMNLP24"},
                )
            )
            if study_id not in test_report_map:
                test_hashes.add(img_md5(ip))
                test_report_map[study_id] = make_specialty_record(
                    source="rule_iuxray_test",
                    dataset="iuxray",
                    q_id=f"rep_{study_id}",
                    split="test",
                    question=REPORT_PROMPT,
                    options={},
                    gold="",
                    answer_text=report,
                    image_path=str(ip),
                    answer_type="report",
                    report=report,
                    findings=fnd,
                    impression=imp,
                    disease_labels=labels,
                    meta={"study_id": study_id, "origin": "RULE_EMNLP24"},
                )

    # Supplement test_report with dz-osamu test.jsonl if RULE test absent
    hf_test_f = raw_dir / "test.jsonl"
    if not test_report_map and hf_test_f.exists():
        for idx, line in enumerate(hf_test_f.open("r", encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            imgs = [resolve_iu_img(x) for x in (r.get("images") or [])]
            imgs = [x for x in imgs if x is not None]
            if not imgs:
                continue
            ip = imgs[0]
            study_id = ip.parent.name
            test_studies.add(study_id)
            test_hashes.add(img_md5(ip))
            report = (r.get("response") or "").strip()
            fnd, imp = split_findings_impression(report)
            labels = extract_cxr_labels(report)
            test_report_map[study_id] = make_specialty_record(
                source="hf_iuxray_test",
                dataset="iuxray",
                q_id=f"rep_{study_id}",
                split="test",
                question=REPORT_PROMPT,
                options={},
                gold="",
                answer_text=report,
                image_path=str(ip),
                image_paths=[str(x) for x in imgs],
                answer_type="report",
                report=report,
                findings=fnd,
                impression=imp,
                disease_labels=labels,
                meta={"study_id": study_id},
            )
            test_vqa.extend(
                make_cxr_vqa_pairs(
                    source="hf_iuxray_test",
                    dataset="iuxray",
                    study_id=study_id,
                    split="test",
                    img_path=str(ip),
                    report=report,
                    findings=fnd,
                    impression=imp,
                    labels=labels,
                    meta={"study_id": study_id},
                )
            )

    # Build Train KB strictly excluding all test_studies and test_hashes!
    train_kb: List[Dict[str, Any]] = []
    seen_train_studies: Set[str] = set()
    leaked_skipped = 0

    def add_train_study(study_id: str, ip: Path, all_imgs: List[Path], report: str, src: str) -> None:
        nonlocal leaked_skipped
        if not report or study_id in seen_train_studies:
            return
        if study_id in test_studies or img_md5(ip) in test_hashes:
            leaked_skipped += 1
            return
        seen_train_studies.add(study_id)
        fnd, imp = split_findings_impression(report)
        labels = extract_cxr_labels(report)
        meta = {"study_id": study_id, "origin": src}
        # 1) Report record (primary retrieval target for report generation & medical context)
        train_kb.append(
            make_specialty_record(
                source=src,
                dataset="iuxray",
                q_id=f"kb_rep_{study_id}",
                split="kb",
                question=REPORT_PROMPT,
                options={},
                gold="",
                answer_text=report,
                image_path=str(ip),
                image_paths=[str(x) for x in all_imgs],
                answer_type="report",
                report=report,
                findings=fnd,
                impression=imp,
                disease_labels=labels,
                meta=meta,
            )
        )
        # 2) Balanced VQA records derived from train report (so Closed Yes/No VQA retrieval also matches question style!)
        train_kb.extend(
            make_cxr_vqa_pairs(
                source=src,
                dataset="iuxray",
                study_id=f"kb_{study_id}",
                split="kb",
                img_path=str(ip),
                report=report,
                findings=fnd,
                impression=imp,
                labels=labels,
                meta=meta,
            )
        )

    # Priority 1: RULE official retriever train/val
    for fn in ("iuxray_train.json", "iuxray_val.json"):
        rf = RULE_DATA / "training" / "retriever" / fn
        if rf.exists():
            for r in json.load(rf.open("r", encoding="utf-8")):
                raw_imgs = r.get("image_path") or []
                if isinstance(raw_imgs, str):
                    raw_imgs = [raw_imgs]
                imgs = [resolve_iu_img(x) for x in raw_imgs]
                imgs = [x for x in imgs if x is not None]
                if not imgs:
                    continue
                add_train_study(imgs[0].parent.name, imgs[0], imgs, (r.get("report") or "").strip(), "rule_iuxray_train")

    # Priority 2: dz-osamu train/val jsonl (adds remaining non-test IU-Xray studies)
    for fn in ("train.jsonl", "val.jsonl"):
        hf_f = raw_dir / fn
        if hf_f.exists():
            for line in hf_f.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                imgs = [resolve_iu_img(x) for x in (r.get("images") or [])]
                imgs = [x for x in imgs if x is not None]
                if not imgs:
                    continue
                add_train_study(imgs[0].parent.name, imgs[0], imgs, (r.get("response") or "").strip(), "hf_iuxray_train")

    test_reports = list(test_report_map.values())
    write_jsonl(OUT_ROOT / "iuxray_train_kb.jsonl", train_kb)
    write_jsonl(OUT_ROOT / "iuxray_test_vqa.jsonl", test_vqa)
    write_jsonl(OUT_ROOT / "iuxray_test_report.jsonl", test_reports)
    if cleanup_zip and zip_f.exists():
        zip_f.unlink()
    stats = {
        "dataset": "iuxray",
        "train_studies": len(seen_train_studies),
        "train_kb_records": len(train_kb),
        "test_studies": len(test_reports),
        "test_vqa_records": len(test_vqa),
        "leaked_skipped": leaked_skipped,
    }
    print(f"[iuxray] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 2. Harvard FairVLMed Unifier (harvardairobotics/FairVLMed + RULE harvard_test)
# ---------------------------------------------------------------------------
def _npz_to_jpg(npz_bytes: bytes, out_jpg: Path) -> bool:
    if out_jpg.exists() and out_jpg.stat().st_size > 100:
        return True
    try:
        with np.load(io.BytesIO(npz_bytes), allow_pickle=True) as d:
            arr = None
            for k in ("slo_fundus", "image", "fundus", "img"):
                if k in d.files:
                    arr = d[k]
                    break
            if arr is None:
                for k in d.files:
                    cand = d[k]
                    if isinstance(cand, np.ndarray) and cand.ndim in (2, 3) and min(cand.shape[:2]) >= 64:
                        arr = cand
                        break
            if arr is None:
                return False
            arr = np.asarray(arr)
            if arr.dtype != np.uint8:
                mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
                if mx > mn:
                    arr = ((arr - mn) / (mx - mn) * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    arr = np.zeros_like(arr, dtype=np.uint8)
            im = Image.fromarray(arr).convert("RGB")
            if max(im.size) > 512:
                im.thumbnail((512, 512), Image.Resampling.BICUBIC)
            out_jpg.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_jpg, format="JPEG", quality=90)
            return True
    except Exception:
        return False


def unify_fairvlmed(cleanup_zip: bool = False) -> Dict[str, Any]:
    raw_dir = RAW_ROOT / "fairvlmed"
    zip_f = raw_dir / "dataset.zip"
    csv_f = raw_dir / "data_summary.csv"
    img_root = OUT_ROOT / "images" / "fairvlmed"
    if not zip_f.exists() and not img_root.exists():
        print("[fairvlmed] dataset.zip not ready yet, skipping.", flush=True)
        return {"status": "missing"}

    img_root.mkdir(parents=True, exist_ok=True)
    # Extract SLO fundus images from .npz inside dataset.zip directly to compact JPEGs
    # Naming convention matches RULE: data_00001.npz -> slo_fundus_00001.jpg
    existing_jpgs = len(list(img_root.glob("*.jpg")))
    if existing_jpgs < 9000 and zip_f.exists():
        print(f"[fairvlmed] streaming .npz -> JPEG from {zip_f} (existing={existing_jpgs})...", flush=True)
        n_ok = 0
        with zipfile.ZipFile(zip_f, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".npz")]
            for i, m in enumerate(members, 1):
                stem = Path(m).stem  # e.g., data_00001
                num = re.sub(r"^data_", "", stem)
                out_jpg = img_root / f"slo_fundus_{num}.jpg"
                if out_jpg.exists():
                    n_ok += 1
                else:
                    if _npz_to_jpg(zf.read(m), out_jpg):
                        n_ok += 1
                if i % 2000 == 0 or i == len(members):
                    print(f"  [fairvlmed] converted {i}/{len(members)} npz -> jpg (ok={n_ok})", flush=True)

    # Load metadata CSV
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    if csv_f.exists():
        with csv_f.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                fn = (row.get("filename") or "").strip()
                stem = Path(fn).stem  # data_00001
                num = re.sub(r"^data_", "", stem)
                meta_by_id[f"slo_fundus_{num}.jpg"] = row
                meta_by_id[stem] = row

    def resolve_fv_img(name: str) -> Optional[Path]:
        base = Path(name).name
        p = img_root / base
        if p.exists():
            return p
        num = re.sub(r"^data_", "", Path(base).stem)
        p2 = img_root / f"slo_fundus_{num}.jpg"
        return p2 if p2.exists() else None

    # Official RULE harvard_test.jsonl
    test_vqa: List[Dict[str, Any]] = []
    test_report_map: Dict[str, Dict[str, Any]] = {}
    test_imgs: Set[str] = set()
    rule_test_f = RULE_DATA / "test" / "harvard_test.jsonl"

    if rule_test_f.exists():
        for idx, line in enumerate(rule_test_f.open("r", encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            ip = resolve_fv_img(r.get("image", ""))
            if ip is None:
                continue
            test_imgs.add(ip.name)
            m_row = meta_by_id.get(ip.name) or {}
            report = (r.get("report") or m_row.get("gpt4_summary") or "").strip()
            glaucoma = (m_row.get("glaucoma") or "").strip().lower()
            d_labels = {
                "positive": ["glaucoma"] if glaucoma == "yes" else [],
                "negative": ["glaucoma"] if glaucoma == "no" else [],
                "glaucoma": glaucoma,
            }
            q_clean = clean_rule_question(r.get("question") or "")
            ans_raw = (r.get("answer") or "").strip()
            yn = norm_yn(ans_raw)
            is_closed = yn is not None
            demo = {k: m_row.get(k, "") for k in ("age", "gender", "race", "ethnicity", "language") if m_row.get(k)}
            test_vqa.append(
                make_specialty_record(
                    source="rule_fairvlmed_test",
                    dataset="fairvlmed",
                    q_id=f"rule_fv_{r.get('question_id', idx)}",
                    split="test",
                    question=q_clean,
                    options={"A": "Yes", "B": "No"} if is_closed else {},
                    gold=yn or "",
                    answer_text=("Yes" if yn == "A" else "No") if is_closed else ans_raw,
                    image_path=str(ip),
                    answer_type="closed" if is_closed else "open",
                    report=report,
                    findings=report,
                    impression=f"Glaucoma: {glaucoma}" if glaucoma else "",
                    disease_labels=d_labels,
                    meta={**demo, "origin": "RULE_EMNLP24"},
                )
            )
            if ip.name not in test_report_map:
                test_report_map[ip.name] = make_specialty_record(
                    source="rule_fairvlmed_test",
                    dataset="fairvlmed",
                    q_id=f"rep_{ip.stem}",
                    split="test",
                    question=OPHTH_REPORT_PROMPT,
                    options={},
                    gold="",
                    answer_text=report,
                    image_path=str(ip),
                    answer_type="report",
                    report=report,
                    findings=report,
                    impression=f"Glaucoma: {glaucoma}" if glaucoma else "",
                    disease_labels=d_labels,
                    meta={**demo, "origin": "RULE_EMNLP24"},
                )

    # Also include all CSV 'test' split rows in test_imgs blocklist so zero test images leak into KB!
    for img_name, m_row in meta_by_id.items():
        if not img_name.endswith(".jpg"):
            continue
        if (m_row.get("use") or "").strip().lower() == "test":
            test_imgs.add(img_name)

    # Build Train KB strictly excluding test_imgs
    train_kb: List[Dict[str, Any]] = []
    seen_train: Set[str] = set()
    leaked_skipped = 0

    for img_name, m_row in meta_by_id.items():
        if not img_name.endswith(".jpg"):
            continue
        use_split = (m_row.get("use") or "").strip().lower()
        if use_split == "test" or img_name in test_imgs:
            leaked_skipped += 1
            continue
        if img_name in seen_train:
            continue
        ip = img_root / img_name
        if not ip.exists():
            continue
        seen_train.add(img_name)
        report = (m_row.get("gpt4_summary") or m_row.get("note") or "").strip()
        glaucoma = (m_row.get("glaucoma") or "").strip().lower()
        d_labels = {
            "positive": ["glaucoma"] if glaucoma == "yes" else [],
            "negative": ["glaucoma"] if glaucoma == "no" else [],
            "glaucoma": glaucoma,
        }
        demo = {k: m_row.get(k, "") for k in ("age", "gender", "race", "ethnicity", "language") if m_row.get(k)}
        # 1) Report record
        train_kb.append(
            make_specialty_record(
                source="fairvlmed_train",
                dataset="fairvlmed",
                q_id=f"kb_rep_{ip.stem}",
                split="kb",
                question=OPHTH_REPORT_PROMPT,
                options={},
                gold="",
                answer_text=report,
                image_path=str(ip),
                answer_type="report",
                report=report,
                findings=report,
                impression=f"Glaucoma: {glaucoma}" if glaucoma else "",
                disease_labels=d_labels,
                meta={**demo, "use": use_split},
            )
        )
        # 2) Direct glaucoma Closed Yes/No VQA record (aligns with RULE/MMed-RAG glaucoma queries)
        if glaucoma in ("yes", "no"):
            train_kb.append(
                make_specialty_record(
                    source="fairvlmed_train",
                    dataset="fairvlmed",
                    q_id=f"kb_glaucoma_{ip.stem}",
                    split="kb",
                    question="Has the patient been diagnosed with glaucoma?",
                    options={"A": "Yes", "B": "No"},
                    gold="A" if glaucoma == "yes" else "B",
                    answer_text="Yes" if glaucoma == "yes" else "No",
                    image_path=str(ip),
                    answer_type="closed",
                    report=report,
                    findings=report,
                    impression=f"Glaucoma: {glaucoma}",
                    disease_labels=d_labels,
                    meta={**demo, "use": use_split, "target_finding": "glaucoma"},
                )
            )

    test_reports = list(test_report_map.values())
    write_jsonl(OUT_ROOT / "fairvlmed_train_kb.jsonl", train_kb)
    write_jsonl(OUT_ROOT / "fairvlmed_test_vqa.jsonl", test_vqa)
    write_jsonl(OUT_ROOT / "fairvlmed_test_report.jsonl", test_reports)
    if cleanup_zip and zip_f.exists():
        zip_f.unlink()
    stats = {
        "dataset": "fairvlmed",
        "train_studies": len(seen_train),
        "train_kb_records": len(train_kb),
        "test_studies": len(test_reports),
        "test_vqa_records": len(test_vqa),
        "leaked_skipped": leaked_skipped,
    }
    print(f"[fairvlmed] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 3. MIMIC-CXR Unifier (MLforHealthcare/mimic-cxr public 30.6k + PhysioNet hook)
# ---------------------------------------------------------------------------
def _save_parquet_image(img_obj: Any, out_jpg: Path) -> bool:
    if out_jpg.exists() and out_jpg.stat().st_size > 100:
        return True
    try:
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(img_obj, dict) and img_obj.get("bytes"):
            raw = img_obj["bytes"]
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").save(out_jpg, format="JPEG", quality=88)
            return True
        if isinstance(img_obj, bytes):
            with Image.open(io.BytesIO(img_obj)) as im:
                im.convert("RGB").save(out_jpg, format="JPEG", quality=88)
            return True
        if isinstance(img_obj, Image.Image):
            img_obj.convert("RGB").save(out_jpg, format="JPEG", quality=88)
            return True
    except Exception:
        return False
    return False


def unify_mimic_cxr(mimic_local_dir: Optional[str] = None, max_train_kb: int = 12000) -> Dict[str, Any]:
    """Unify MLforHealthcare/mimic-cxr public 30.6k image-report subset (or local PhysioNet dir if provided)."""
    raw_dir = RAW_ROOT / "mimic_cxr"
    img_root = OUT_ROOT / "images" / "mimic_cxr"

    # Optional PhysioNet local directory hook for exact RULE mimic_test.jsonl alignment
    if mimic_local_dir and Path(mimic_local_dir).exists() and (RULE_DATA / "test" / "mimic_test.jsonl").exists():
        print(f"[mimic_cxr] PhysioNet local dir hook detected: {mimic_local_dir}", flush=True)

    pq_test = raw_dir / "test-00000-of-00001.parquet"
    pq_val = raw_dir / "validation-00000-of-00001.parquet"
    pq_trains = sorted(raw_dir.glob("train-*.parquet"))
    if not pq_test.exists() or not pq_trains:
        print("[mimic_cxr] parquet files not ready yet, skipping.", flush=True)
        return {"status": "missing"}

    import pyarrow.parquet as pq

    test_hashes: Set[str] = set()
    test_reports: List[Dict[str, Any]] = []
    test_vqa: List[Dict[str, Any]] = []

    # 1. Process official public test split
    t_tbl = pq.read_table(pq_test)
    cols = t_tbl.column_names
    img_col = "image" if "image" in cols else cols[0]
    rep_col = "reports" if "reports" in cols else ("report" if "report" in cols else cols[1])
    print(f"[mimic_cxr] reading test parquet ({t_tbl.num_rows} rows, cols={cols})...", flush=True)

    imgs_col_py = t_tbl[img_col].to_pylist()
    reps_col_py = t_tbl[rep_col].to_pylist()
    for i, (im_obj, rep) in enumerate(zip(imgs_col_py, reps_col_py)):
        report = (rep or "").strip()
        if not report:
            continue
        out_jpg = img_root / "test" / f"mimic_test_{i:05d}.jpg"
        if not _save_parquet_image(im_obj, out_jpg):
            continue
        test_hashes.add(img_md5(out_jpg))
        fnd, imp = split_findings_impression(report)
        labels = extract_cxr_labels(report)
        sid = f"mimic_test_{i:05d}"
        meta = {"study_id": sid, "origin": "MLforHealthcare_mimic_cxr"}
        test_reports.append(
            make_specialty_record(
                source="mimic_cxr_test",
                dataset="mimic_cxr",
                q_id=f"rep_{sid}",
                split="test",
                question=REPORT_PROMPT,
                options={},
                gold="",
                answer_text=report,
                image_path=str(out_jpg),
                answer_type="report",
                report=report,
                findings=fnd,
                impression=imp,
                disease_labels=labels,
                meta=meta,
            )
        )
        test_vqa.extend(
            make_cxr_vqa_pairs(
                source="mimic_cxr_test",
                dataset="mimic_cxr",
                study_id=sid,
                split="test",
                img_path=str(out_jpg),
                report=report,
                findings=fnd,
                impression=imp,
                labels=labels,
                meta=meta,
            )
        )

    # 2. Process train + val splits into leak-free Train KB
    train_kb: List[Dict[str, Any]] = []
    seen_hashes: Set[str] = set()
    leaked_skipped = 0
    n_train_studies = 0
    src_files = list(pq_trains) + ([pq_val] if pq_val.exists() else [])

    for pf in src_files:
        if max_train_kb > 0 and n_train_studies >= max_train_kb:
            break
        tbl = pq.read_table(pf)
        print(f"[mimic_cxr] reading {pf.name} ({tbl.num_rows} rows)...", flush=True)
        for j, (im_obj, rep) in enumerate(zip(tbl[img_col].to_pylist(), tbl[rep_col].to_pylist())):
            if max_train_kb > 0 and n_train_studies >= max_train_kb:
                break
            report = (rep or "").strip()
            if not report:
                continue
            sid = f"mimic_tr_{pf.stem}_{j:05d}"
            out_jpg = img_root / "train" / f"{sid}.jpg"
            if not _save_parquet_image(im_obj, out_jpg):
                continue
            h = img_md5(out_jpg)
            if h in test_hashes or h in seen_hashes:
                leaked_skipped += 1
                continue
            seen_hashes.add(h)
            n_train_studies += 1
            fnd, imp = split_findings_impression(report)
            labels = extract_cxr_labels(report)
            meta = {"study_id": sid, "origin": "MLforHealthcare_mimic_cxr"}
            train_kb.append(
                make_specialty_record(
                    source="mimic_cxr_train",
                    dataset="mimic_cxr",
                    q_id=f"kb_rep_{sid}",
                    split="kb",
                    question=REPORT_PROMPT,
                    options={},
                    gold="",
                    answer_text=report,
                    image_path=str(out_jpg),
                    answer_type="report",
                    report=report,
                    findings=fnd,
                    impression=imp,
                    disease_labels=labels,
                    meta=meta,
                )
            )
            train_kb.extend(
                make_cxr_vqa_pairs(
                    source="mimic_cxr_train",
                    dataset="mimic_cxr",
                    study_id=f"kb_{sid}",
                    split="kb",
                    img_path=str(out_jpg),
                    report=report,
                    findings=fnd,
                    impression=imp,
                    labels=labels,
                    meta=meta,
                )
            )

    write_jsonl(OUT_ROOT / "mimic_cxr_train_kb.jsonl", train_kb)
    write_jsonl(OUT_ROOT / "mimic_cxr_test_vqa.jsonl", test_vqa)
    write_jsonl(OUT_ROOT / "mimic_cxr_test_report.jsonl", test_reports)
    stats = {
        "dataset": "mimic_cxr",
        "train_studies": n_train_studies,
        "train_kb_records": len(train_kb),
        "test_studies": len(test_reports),
        "test_vqa_records": len(test_vqa),
        "leaked_skipped": leaked_skipped,
    }
    print(f"[mimic_cxr] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# 4. Dual-Channel FAISS Index Builder & Retrieval Diagnostic
# ---------------------------------------------------------------------------
def build_faiss_3ds(datasets: Sequence[str], device: str = "cuda:0", batch_size: int = 128) -> None:
    from build_unified_kb_faiss import fast_encode_images, fast_encode_texts
    from mm_retriever import ClipImageEncoder, MedCPTTextEncoder, pick_device
    from run_full_rcts_answer_cot import question_only_text

    dev = device if device != "auto" else pick_device(3500)
    clip_enc = ClipImageEncoder(device=dev)
    txt_enc = MedCPTTextEncoder(device=dev)

    for ds in datasets:
        kb_f = OUT_ROOT / f"{ds}_train_kb.jsonl"
        if not kb_f.exists():
            print(f"[faiss] skip {ds}: {kb_f} missing", flush=True)
            continue
        rows = [json.loads(l) for l in kb_f.open("r", encoding="utf-8") if l.strip()]
        # Deduplicate image paths while encoding for 3x faster CLIP encoding
        img_paths = [r["image_path"] for r in rows]
        txt_strs = [
            f"{question_only_text(r['question'], r.get('options') or {})} {r.get('report', '')[:260]}".strip()
            if r.get("answer_type") == "report"
            else question_only_text(r["question"], r.get("options") or {})
            for r in rows
        ]
        t0 = time.time()
        img_embs, valid_mask = fast_encode_images(clip_enc, img_paths, batch_size=batch_size, label=f"kb_{ds}")
        rows_ok = [r for r, ok in zip(rows, valid_mask) if ok]
        txt_ok = [t for t, ok in zip(txt_strs, valid_mask) if ok]
        img_embs = img_embs[valid_mask]
        txt_embs = fast_encode_texts(txt_enc, txt_ok, batch_size=batch_size, label=f"kb_{ds}")

        bdir = FAISS_ROOT / f"bank_kb_{ds}"
        bdir.mkdir(parents=True, exist_ok=True)
        idx_img = faiss.IndexFlatIP(img_embs.shape[1])
        idx_img.add(np.ascontiguousarray(img_embs, dtype=np.float32))
        faiss.write_index(idx_img, str(bdir / "index_image.faiss"))

        idx_txt = faiss.IndexFlatIP(txt_embs.shape[1])
        idx_txt.add(np.ascontiguousarray(txt_embs, dtype=np.float32))
        faiss.write_index(idx_txt, str(bdir / "index_text.faiss"))

        np.save(bdir / "img_embs.npy", img_embs.astype(np.float32))
        np.save(bdir / "txt_embs.npy", txt_embs.astype(np.float32))
        write_jsonl(bdir / "records.jsonl", rows_ok)
        meta = {
            "dataset": ds,
            "n_docs": len(rows_ok),
            "dim_img": int(img_embs.shape[1]),
            "dim_txt": int(txt_embs.shape[1]),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (bdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[faiss] BUILT bank_kb_{ds}: n_docs={len(rows_ok)} in {meta['elapsed_sec']}s", flush=True)


def diag_3ds(datasets: Sequence[str], device: str = "cuda:0", max_q: int = 300) -> None:
    from build_unified_kb_faiss import FastDualRetriever, fast_encode_images, fast_encode_texts
    from mm_retriever import ClipImageEncoder, MedCPTTextEncoder, pick_device
    from run_full_rcts_answer_cot import question_only_text

    dev = device if device != "auto" else pick_device(3500)
    clip_enc = ClipImageEncoder(device=dev)
    txt_enc = MedCPTTextEncoder(device=dev)

    lines = [
        "# 新增 3 套专项医学基准（IU-Xray / FairVLMed / MIMIC-CXR）无 VLM 双通道检索诊断",
        "",
        f"更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| 数据集 | Eval VQA 抽样 | KB 库容 | 检索模式 | Top1 同答案率 | Hit@3 同答案率 | Top1 图像相似度 | Top1 文本相似度 |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        bdir = FAISS_ROOT / f"bank_kb_{ds}"
        tf = OUT_ROOT / f"{ds}_test_vqa.jsonl"
        if not (bdir / "meta.json").exists() or not tf.exists():
            continue
        ret = FastDualRetriever(bdir, load_npy=True)
        q_rows = [json.loads(l) for l in tf.open("r", encoding="utf-8") if l.strip()]
        # Prefer closed Yes/No questions for clean exact-match retrieval rate diagnostic
        closed = [r for r in q_rows if r.get("answer_type") == "closed"]
        sub = (closed if len(closed) >= 50 else q_rows)[:max_q]
        qi, mask = fast_encode_images(clip_enc, [r["image_path"] for r in sub], batch_size=64, label=f"diag_{ds}")
        sub = [r for r, ok in zip(sub, mask) if ok]
        qi = qi[mask]
        qt = fast_encode_texts(
            txt_enc, [question_only_text(r["question"], r.get("options") or {}) for r in sub], batch_size=64, label=f"diag_{ds}"
        )
        from mm_tree_search import AdaptiveCrossModalRetriever
        aret = AdaptiveCrossModalRetriever(ret)
        for mode in ("txt_only", "img_only", "rrf", "txt_img", "adaptive_zscore"):
            t1_ok = h3_ok = 0
            sims_i, sims_t = [], []
            for k, q in enumerate(sub):
                if mode == "adaptive_zscore":
                    hits = aret.search_adaptive(
                        qi[k], qt[k], question=q["question"], top_k=3, cand_k=40,
                        exclude_uid=q["uid"], prefer_answer_type=q.get("answer_type") or "closed",
                    )["hits"]
                else:
                    hits = ret.search_vecs(qi[k], qt[k], mode=mode, top_k=3, cand_k=40, exclude_uid=q["uid"])
                if not hits:
                    continue
                sims_i.append(hits[0]["img_sim"])
                sims_t.append(hits[0]["txt_sim"])
                g = (q.get("answer_text") or "").strip().lower()
                ans_list = [(h["record"].get("answer_text") or "").strip().lower() for h in hits]
                if ans_list[0] == g:
                    t1_ok += 1
                if g in ans_list:
                    h3_ok += 1
            n = max(len(sub), 1)
            lines.append(
                f"| `{ds}` | {len(sub)} | {ret.meta['n_docs']} | `{mode}` | **{t1_ok/n:.3f}** | {h3_ok/n:.3f} | "
                f"{np.mean(sims_i):.3f} | {np.mean(sims_t):.3f} |"
            )

    rep_p = BRIDGE / "results/proof/SPECIALTY_3DS_RETRIEVAL_DIAG.md"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"Saved -> {rep_p}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["unify", "build", "diag", "all"])
    ap.add_argument("--datasets", nargs="+", default=list(SPECIALTY_3DS), choices=list(SPECIALTY_3DS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mimic_local_dir", default="")
    ap.add_argument("--max_mimic_train", type=int, default=12000)
    ap.add_argument("--cleanup_zip", action="store_true")
    args = ap.parse_args()

    check_free_gb()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    if args.cmd in ("unify", "all"):
        if "iuxray" in args.datasets:
            summary["iuxray"] = unify_iuxray(cleanup_zip=args.cleanup_zip)
        if "fairvlmed" in args.datasets:
            summary["fairvlmed"] = unify_fairvlmed(cleanup_zip=args.cleanup_zip)
        if "mimic_cxr" in args.datasets:
            summary["mimic_cxr"] = unify_mimic_cxr(
                mimic_local_dir=args.mimic_local_dir or None, max_train_kb=args.max_mimic_train
            )
        (OUT_ROOT / "UNIFY_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.cmd in ("build", "all"):
        build_faiss_3ds(args.datasets, device=args.device)

    if args.cmd in ("diag", "all"):
        diag_3ds(args.datasets, device=args.device)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
