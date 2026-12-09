#!/usr/bin/env python3
"""RCTS-faithful Multimodal (Image + Text) Dual-Channel FAISS Retriever.

Aligns directly with RCTS-RAG-main (tools/faiss_save.py & module/utils/compute_similarity.py):
  - Image index: OpenAI CLIP ViT-L/14 (/home/wtchen/WH/DPC_G4/clip/ViT-L-14.pt), L2-norm -> IndexFlatIP(768)
  - Text index:  MedCPT-Query-Encoder on question+options ONLY, L2-norm -> IndexFlatIP(768)
  - Fusion:      Reciprocal Rank Fusion (RRF, k=60) over image top-M and text top-M rankings:
                   rrf(d) = 1/(rank_img + 60) + 1/(rank_txt + 60)
                 Also computes exact img_sim and txt_sim for every candidate so downstream gates
                 (e.g., img_sim + CE) have both visual and textual similarity signals.

Commands:
  build   Build dual image+text FAISS indices from one or more trace/chain jsonl files.
  diag    Compare Text-only vs Image-only vs RRF (Image+Text) retrieval on 4 datasets (no VLM).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import faiss
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from online_rerank import read_jsonl  # noqa: E402
from rcts_variants import CrossReranker, answer_text_of  # noqa: E402
from run_full_rcts_answer_cot import DEFAULT_EMB, question_only_text  # noqa: E402

CLIP_JIT_PATH = "/home/wtchen/WH/DPC_G4/clip/ViT-L-14.pt"

# Exact OpenAI CLIP ViT-L/14 preprocessing (224x224 bicubic center crop + CLIP mean/std)
CLIP_TRANSFORM = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
])


def pick_device(min_free_mb: int = 2500) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    best_i, best_free = -1, -1
    for i in range(torch.cuda.device_count()):
        try:
            free_b, _ = torch.cuda.mem_get_info(i)
            free_mb = free_b // (1024 * 1024)
            if free_mb > best_free:
                best_free, best_i = free_mb, i
        except Exception:
            pass
    if best_i >= 0 and best_free >= min_free_mb:
        return f"cuda:{best_i}"
    return "cpu"


def resolve_img_path(rpm, rec: Dict[str, Any]) -> Path:
    ds = rec["dataset"]
    conf = rpm.DATASET_CONFIG[ds]
    return Path(rpm.resolve_image_path(conf, rec["image_path"]))


class ClipImageEncoder:
    """Offline OpenAI CLIP ViT-L/14 image encoder loaded directly from TorchScript JIT archive."""

    def __init__(self, jit_path: str = CLIP_JIT_PATH, device: Optional[str] = None):
        self.device = device or pick_device(2500)
        self.model = torch.jit.load(jit_path, map_location=self.device).eval()
        self.is_cuda = self.device.startswith("cuda")

    def encode_paths(self, paths: Sequence[Path], batch_size: int = 32) -> np.ndarray:
        uniq: List[Path] = []
        idx_map: Dict[str, int] = {}
        order: List[int] = []
        for p in paths:
            k = str(p)
            if k not in idx_map:
                idx_map[k] = len(uniq)
                uniq.append(p)
            order.append(idx_map[k])
        vecs: List[np.ndarray] = []
        for i in range(0, len(uniq), batch_size):
            batch_p = uniq[i : i + batch_size]
            tensors = []
            for p in batch_p:
                with Image.open(p) as im:
                    tensors.append(CLIP_TRANSFORM(im))
            x = torch.stack(tensors, dim=0).to(self.device)
            if self.is_cuda:
                x = x.half()
            with torch.no_grad():
                feat = self.model.encode_image(x).float()
                feat = torch.nn.functional.normalize(feat, dim=-1)
            vecs.append(feat.cpu().numpy().astype(np.float32))
        uniq_arr = np.concatenate(vecs, axis=0)
        return uniq_arr[np.asarray(order, dtype=np.int64)]


class MedCPTTextEncoder:
    def __init__(self, model_path: str = DEFAULT_EMB, device: Optional[str] = None):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or pick_device(1500)
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device).eval()

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        vecs: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                emb = self.model(**enc).last_hidden_state[:, 0].float()
                emb = torch.nn.functional.normalize(emb, dim=-1)
            vecs.append(emb.cpu().numpy().astype(np.float32))
        return np.concatenate(vecs, axis=0)


def build_mm_bank(
    rpm,
    trace_files: Sequence[Path],
    out_dir: Path,
    statuses: Optional[Sequence[str]] = None,
    clip_enc: Optional[ClipImageEncoder] = None,
    txt_enc: Optional[MedCPTTextEncoder] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: Set[str] = set()
    records: List[Dict[str, Any]] = []
    img_paths: List[Path] = []
    texts: List[str] = []

    for tf in trace_files:
        for r in read_jsonl(tf):
            uid = r.get("uid") or f"{r.get('dataset')}::{r.get('q_id')}"
            if uid in seen:
                continue
            if statuses and r.get("status") not in statuses:
                continue
            try:
                ip = resolve_img_path(rpm, r)
            except Exception as exc:
                print(f"  [skip img] {uid}: {exc}", flush=True)
                continue
            seen.add(uid)
            rec = dict(r)
            rec["uid"] = uid
            rec["resolved_image_path"] = str(ip)
            rec["retrieval_text"] = question_only_text(rec.get("question") or "", rec.get("options") or {})
            records.append(rec)
            img_paths.append(ip)
            texts.append(rec["retrieval_text"])

    assert records, f"no valid records from {trace_files}"
    t0 = time.time()
    clip_enc = clip_enc or ClipImageEncoder()
    txt_enc = txt_enc or MedCPTTextEncoder()

    img_embs = clip_enc.encode_paths(img_paths)
    txt_embs = txt_enc.encode_texts(texts)

    idx_img = faiss.IndexFlatIP(img_embs.shape[1])
    idx_img.add(img_embs)
    idx_txt = faiss.IndexFlatIP(txt_embs.shape[1])
    idx_txt.add(txt_embs)

    faiss.write_index(idx_img, str(out_dir / "index_image.faiss"))
    faiss.write_index(idx_txt, str(out_dir / "index_text.faiss"))
    np.save(out_dir / "img_embs.npy", img_embs)
    np.save(out_dir / "txt_embs.npy", txt_embs)
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "n_docs": len(records),
        "img_dim": int(img_embs.shape[1]),
        "txt_dim": int(txt_embs.shape[1]),
        "image_encoder": CLIP_JIT_PATH,
        "text_encoder": DEFAULT_EMB,
        "statuses": list(statuses) if statuses else "all",
        "sources": [str(p) for p in trace_files],
        "build_sec": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class MultimodalRetriever:
    """RCTS-faithful dual-channel (CLIP Image + MedCPT Text) retriever with RRF fusion."""

    def __init__(
        self,
        bank_dir: str | Path,
        clip_enc: Optional[ClipImageEncoder] = None,
        txt_enc: Optional[MedCPTTextEncoder] = None,
    ):
        self.bank_dir = Path(bank_dir)
        self.meta = json.loads((self.bank_dir / "meta.json").read_text(encoding="utf-8"))
        self.records = read_jsonl(self.bank_dir / "records.jsonl")
        self.idx_img = faiss.read_index(str(self.bank_dir / "index_image.faiss"))
        self.idx_txt = faiss.read_index(str(self.bank_dir / "index_text.faiss"))
        self.img_embs = np.load(self.bank_dir / "img_embs.npy")
        self.txt_embs = np.load(self.bank_dir / "txt_embs.npy")
        self._clip = clip_enc
        self._txt = txt_enc

    def _ensure_encoders(self) -> None:
        if self._clip is None:
            self._clip = ClipImageEncoder()
        if self._txt is None:
            self._txt = MedCPTTextEncoder()

    def search_vecs(
        self,
        q_img: np.ndarray,
        q_txt: np.ndarray,
        *,
        mode: str = "rrf",
        top_k: int = 3,
        cand_k: int = 20,
        rrf_k: int = 60,
        w_img: float = 1.0,
        w_txt: float = 1.0,
        exclude_qids: Optional[Set[str]] = None,
        exclude_uids: Optional[Set[str]] = None,
        statuses: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve candidates using mode in {'rrf', 'image', 'text', 'weighted_cos'}."""
        excl_q = exclude_qids or set()
        excl_u = exclude_uids or set()
        n = len(self.records)
        k_search = min(n, max(cand_k * 2, top_k * 4, 20))

        img_scores_all = (self.img_embs @ q_img.reshape(-1, 1)).reshape(-1)
        txt_scores_all = (self.txt_embs @ q_txt.reshape(-1, 1)).reshape(-1)

        _, img_order = self.idx_img.search(q_img.reshape(1, -1), k_search)
        _, txt_order = self.idx_txt.search(q_txt.reshape(1, -1), k_search)

        def allowed(idx: int) -> bool:
            if idx < 0 or idx >= n:
                return False
            r = self.records[idx]
            if str(r.get("q_id") or "") in excl_q or str(r.get("uid") or "") in excl_u:
                return False
            if statuses and r.get("status") not in statuses:
                return False
            return True

        img_list = [i for i in img_order[0].tolist() if allowed(i)][:cand_k]
        txt_list = [i for i in txt_order[0].tolist() if allowed(i)][:cand_k]

        if mode == "image":
            chosen = [(i, float(img_scores_all[i])) for i in img_list[:top_k]]
        elif mode == "text":
            chosen = [(i, float(txt_scores_all[i])) for i in txt_list[:top_k]]
        elif mode == "weighted_cos":
            pool = list(dict.fromkeys(img_list + txt_list))
            scored = [(i, float(w_img * img_scores_all[i] + w_txt * txt_scores_all[i])) for i in pool]
            scored.sort(key=lambda x: -x[1])
            chosen = scored[:top_k]
        else:  # RCTS exact Reciprocal Rank Fusion (compute_similarity.py)
            fused: Dict[int, float] = {}
            for rank, idx in enumerate(img_list):
                fused[idx] = fused.get(idx, 0.0) + w_img / (rank + rrf_k)
            for rank, idx in enumerate(txt_list):
                fused[idx] = fused.get(idx, 0.0) + w_txt / (rank + rrf_k)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
            chosen = ranked[:top_k]

        out: List[Dict[str, Any]] = []
        for idx, sc in chosen:
            rec = dict(self.records[idx])
            rec["sim"] = float(sc)
            rec["img_sim"] = float(img_scores_all[idx])
            rec["txt_sim"] = float(txt_scores_all[idx])
            out.append(rec)
        return out

    def search(
        self,
        rpm,
        q: Dict[str, Any],
        *,
        mode: str = "rrf",
        top_k: int = 3,
        cand_k: int = 20,
        rrf_k: int = 60,
        w_img: float = 1.0,
        w_txt: float = 1.0,
        statuses: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        self._ensure_encoders()
        ip = resolve_img_path(rpm, q)
        qt = question_only_text(q.get("question") or "", q.get("options") or {})
        qv_img = self._clip.encode_paths([ip])[0]
        qv_txt = self._txt.encode_texts([qt])[0]
        return self.search_vecs(
            qv_img,
            qv_txt,
            mode=mode,
            top_k=top_k,
            cand_k=cand_k,
            rrf_k=rrf_k,
            w_img=w_img,
            w_txt=w_txt,
            exclude_qids={str(q.get("q_id") or "")},
            exclude_uids={str(q.get("uid") or "")},
            statuses=statuses,
        )


def cmd_build(args) -> None:
    import run_pmc_vqa as rpm

    meta = build_mm_bank(
        rpm,
        [Path(p) for p in args.traces],
        Path(args.out_dir),
        statuses=args.statuses if args.statuses else None,
    )
    print(json.dumps(meta, indent=2), flush=True)


def cmd_diag(args) -> None:
    import run_pmc_vqa as rpm

    clip_enc = ClipImageEncoder()
    txt_enc = MedCPTTextEncoder()
    ce = CrossReranker(device=pick_device(1500))
    lines = ["# Multimodal (CLIP ViT-L/14 + MedCPT RRF) Retrieval Diagnostic", ""]
    summary: Dict[str, Any] = {}

    for ds in args.datasets:
        chains_f = BRIDGE / f"results/reliable/chains_{ds}_pool_g6.jsonl"
        bank_dir = BRIDGE / f"results/reliable/bank_mm_{ds}_g6"
        meta = build_mm_bank(rpm, [chains_f], bank_dir, statuses=None, clip_enc=clip_enc, txt_enc=txt_enc)
        ret = MultimodalRetriever(bank_dir, clip_enc=clip_enc, txt_enc=txt_enc)

        # Leave-one-out using precomputed embeddings directly (instant!)
        modes = ["text", "image", "rrf", "text_ce"]
        res = {m: {"img_sim": [], "txt_sim": [], "same_ans": [], "any_ans": []} for m in modes}
        mmmu_examples = []

        for idx, rec in enumerate(ret.records):
            qv_img = ret.img_embs[idx]
            qv_txt = ret.txt_embs[idx]
            excl_q = {str(rec["q_id"])}
            excl_u = {str(rec["uid"])}
            gold_txt = (rec.get("answer_text") or "").strip().lower()

            for m in ("text", "image", "rrf"):
                hits = ret.search_vecs(qv_img, qv_txt, mode=m, top_k=3, cand_k=20, exclude_qids=excl_q, exclude_uids=excl_u)
                if not hits:
                    continue
                res[m]["img_sim"].append(hits[0]["img_sim"])
                res[m]["txt_sim"].append(hits[0]["txt_sim"])
                h_ans = [answer_text_of(h).strip().lower() for h in hits]
                res[m]["same_ans"].append(int(bool(gold_txt) and h_ans[0] == gold_txt))
                res[m]["any_ans"].append(int(bool(gold_txt) and gold_txt in h_ans))

            # Compare vs old Text+CE top-3
            t_cands = ret.search_vecs(qv_img, qv_txt, mode="text", top_k=20, cand_k=20, exclude_qids=excl_q, exclude_uids=excl_u)
            ce_hits = ce.rerank(rec["retrieval_text"], t_cands, 3)
            if ce_hits:
                res["text_ce"]["img_sim"].append(ce_hits[0]["img_sim"])
                res["text_ce"]["txt_sim"].append(ce_hits[0]["txt_sim"])
                h_ans = [answer_text_of(h).strip().lower() for h in ce_hits]
                res["text_ce"]["same_ans"].append(int(bool(gold_txt) and h_ans[0] == gold_txt))
                res["text_ce"]["any_ans"].append(int(bool(gold_txt) and gold_txt in h_ans))

            # Track concrete examples where RRF changes top-1 vs text_ce
            if ds == "mmmu" and rec["uid"] in (
                "mmmu::validation_Basic_Medical_Science_11",
                "mmmu::validation_Clinical_Medicine_20",
                "mmmu::validation_Diagnostics_and_Laboratory_Medicine_19",
            ):
                rrf_h = ret.search_vecs(qv_img, qv_txt, mode="rrf", top_k=3, cand_k=20, exclude_qids=excl_q, exclude_uids=excl_u)
                img_h = ret.search_vecs(qv_img, qv_txt, mode="image", top_k=3, cand_k=20, exclude_qids=excl_q, exclude_uids=excl_u)
                mmmu_examples.append((rec, ce_hits[:2], rrf_h[:2], img_h[:2]))

        lines.append(f"## {ds} (n={meta['n_docs']}, CLIP={clip_enc.device})")
        ds_sum = {}
        for m in modes:
            d = res[m]
            ds_sum[m] = {
                "top1_img_sim": round(float(np.mean(d["img_sim"])), 3),
                "top1_txt_sim": round(float(np.mean(d["txt_sim"])), 3),
                "top1_same_ans": round(float(np.mean(d["same_ans"])), 3),
                "top3_has_ans": round(float(np.mean(d["any_ans"])), 3),
            }
            lines.append(
                f"- {m:8s}: top1 img_sim={ds_sum[m]['top1_img_sim']:.3f} | txt_sim={ds_sum[m]['top1_txt_sim']:.3f} "
                f"| top1_same_ans={ds_sum[m]['top1_same_ans']:.3f} | top3_has_ans={ds_sum[m]['top3_has_ans']:.3f}"
            )
        summary[ds] = ds_sum
        if mmmu_examples:
            lines.append("  MMMU failure-case neighbour comparison:")
            for rec, ce_h, rrf_h, img_h in mmmu_examples:
                lines.append(f"  - `{rec['uid']}` Q: `{rec['question'][:90]}` (gold: **{rec['answer_text']}**)")
                lines.append(f"    - text_ce: " + " ; ".join(f"{h['answer_text'][:30]}(img={h['img_sim']:.2f},txt={h['txt_sim']:.2f})" for h in ce_h))
                lines.append(f"    - RRF    : " + " ; ".join(f"{h['answer_text'][:30]}(img={h['img_sim']:.2f},txt={h['txt_sim']:.2f})" for h in rrf_h))
                lines.append(f"    - image  : " + " ; ".join(f"{h['answer_text'][:30]}(img={h['img_sim']:.2f},txt={h['txt_sim']:.2f})" for h in img_h))
        lines.append("")

    out_md = BRIDGE / "results/proof/MM_RETRIEVAL_DIAG.md"
    out_js = BRIDGE / "results/proof/MM_RETRIEVAL_DIAG.json"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    out_js.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--traces", nargs="+", required=True)
    b.add_argument("--out_dir", required=True)
    b.add_argument("--statuses", nargs="*", default=[])

    d = sub.add_parser("diag")
    d.add_argument("--datasets", nargs="+", default=["omnimedvqa", "pmcvqa", "medx", "mmmu"])

    args = ap.parse_args()
    {"build": cmd_build, "diag": cmd_diag}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
