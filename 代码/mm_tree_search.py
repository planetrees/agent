#!/usr/bin/env python3
"""Selective Multimodal Tree Search with Visually-Grounded PRA Node Selection (MM-Tree-PRA).

Implements the 4 core multimodal innovations in one unified, modular architecture:
  1. Adaptive Cross-Modal Routing & Candidate-Pool Z-score Normalization:
     - Computes within-pool Z-scores (z_img, z_txt) over the top-M dual candidate union, eliminating
       cross-modality CLIP similarity drift (e.g., VQA-RAD median 0.951 vs MedX median 0.842).
     - Computes query-adaptive routing weight alpha(I, q) in [0.25, 0.75] from visual/text sharpness
       margins and visual-cue indicators.
  2. Selective 4-Branch Multimodal Tree Expansion (O(1) fast path on confident low-override queries):
     - B0 (NullNode)        : Zero-retrieval bare VLM answer + visual reason (y0, r0).
     - B1 (PosMM_ICL)       : Adaptive top-K positive multimodal ICL (y1, r1).
     - B2 (ContrastiveDiff) : High-visual-sim positive + visual hard-negative pair forcing pixel-level
                              differential diagnosis (y2, r2).
     - B3 (VisualVerifyROI) : Conflict-triggered (y0 != y1) ROI zoom-in verification: localizes the
                              disputed finding patch via CLIP over multi-scale spatial crops and
                              re-evaluates VLM with [full_image, zoomed_roi_image] -> (y3, r3).
  3. Visually-Grounded Multimodal PRA Node Selector:
     - Scores each branch b_k = (y_k, r_k, c_k, I_view) by combining:
         S_txt  : PraReward hat_r_qual(q, c_k, r_k)  (medical reasoning quality & context support)
         S_vis  : CLIP(I_view, r_k) centered across branches  (penalizes visually ungrounded claims)
         S_evid : Candidate-pool visual Z-score z_img + neighbor answer consensus (1 - norm_entropy)
         S_cons : Null-node safety prior + ROI-verification consensus bonus
     - Supports both interpretable default weights and strictly leak-free Leave-One-Dataset-Out (LODO)
       calibration across datasets.
"""

from __future__ import annotations

import base64
import collections
from concurrent.futures import ThreadPoolExecutor
import io
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import requests
import torch
from PIL import Image

BRIDGE = Path(__file__).resolve().parent
ZJ1 = BRIDGE.parent
sys.path.insert(0, str(ZJ1))
sys.path.insert(0, str(BRIDGE))

from eval_mm_rcts import _extract_reason, extract_mm_icl_letter  # noqa: E402
from eval_slake_vqarad import _extract_open_answer, norm_text  # noqa: E402
from mm_retriever import CLIP_JIT_PATH, CLIP_TRANSFORM, pick_device  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from rcts_variants import answer_text_of  # noqa: E402

CLIP_TOK_DIR = Path("/home/wtchen/WH/DPC_G4/clip")

VISUAL_CUE_RE = re.compile(
    r"\b(left|right|upper|lower|lobe|side|where|location|modality|view|plane|slice|ct|mri|x-?ray|"
    r"radiograph|ultrasound|fundus|color|shape|size|enlarged|border|contour|arrow|shown|visible|image|"
    r"effusion|pneumothorax|cardiomegaly|opacity|nodule|mass|fracture|edema|atelectasis|glaucoma)\b",
    re.IGNORECASE,
)


def pil_to_b64(im: Image.Image, max_side: int = 1024, quality: int = 90) -> str:
    img = im.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def path_to_b64(path_str: str, max_side: int = 1024) -> str:
    with Image.open(path_str) as im:
        return pil_to_b64(im, max_side=max_side)


# ---------------------------------------------------------------------------
# 1. Offline OpenAI CLIP ViT-L/14 Dual Encoder (Image + Text Visual Grounding)
# ---------------------------------------------------------------------------
class ClipDualEncoder:
    """Offline CLIP ViT-L/14 image+text encoder using local TorchScript JIT + BPE tokenizer."""

    @staticmethod
    def _patch_jit_device(model: torch.jit.ScriptModule, device: str) -> None:
        dev = torch.device(device)
        dev_holder = torch.jit.trace(lambda: torch.ones([]).to(dev), example_inputs=[])
        dev_node = [n for n in dev_holder.graph.findAllNodes("prim::Constant") if "Device" in repr(n)][-1]
        graphs = []
        for g in [model] + list(model.modules()):
            try:
                graphs.append(g.graph)
            except Exception:
                pass
        for m in ("encode_image", "encode_text"):
            if hasattr(model, m):
                try:
                    graphs.append(getattr(model, m).graph)
                except Exception:
                    pass
        for gr in graphs:
            for n in gr.findAllNodes("prim::Constant"):
                if "Device" in repr(n):
                    n.copyAttributes(dev_node)

    def __init__(self, jit_path: str = CLIP_JIT_PATH, device: Optional[str] = None):
        self.device = device or pick_device(2500)
        self.model = torch.jit.load(jit_path, map_location=self.device).eval()
        self._patch_jit_device(self.model, self.device)
        self.is_cuda = self.device.startswith("cuda")
        if str(CLIP_TOK_DIR) not in sys.path:
            sys.path.insert(0, str(CLIP_TOK_DIR))
        _shimmed_ftfy = False
        if "ftfy" not in sys.modules:
            try:
                import ftfy  # noqa: F401
            except ImportError:
                import types
                _ftfy = types.ModuleType("ftfy")
                _ftfy.fix_text = lambda s: s
                sys.modules["ftfy"] = _ftfy
                _shimmed_ftfy = True
        from simple_tokenizer import SimpleTokenizer  # type: ignore
        if _shimmed_ftfy:
            sys.modules.pop("ftfy", None)

        self.tokenizer = SimpleTokenizer(bpe_path=str(CLIP_TOK_DIR / "bpe_simple_vocab_16e6.txt.gz"))
        self.sot = self.tokenizer.encoder["<|startoftext|>"]
        self.eot = self.tokenizer.encoder["<|endoftext|>"]

    def _tokenize(self, texts: Sequence[str], context_length: int = 77) -> torch.Tensor:
        out = torch.zeros((len(texts), context_length), dtype=torch.long)
        for i, t in enumerate(texts):
            toks = [self.sot] + self.tokenizer.encode((t or "").strip()) + [self.eot]
            if len(toks) > context_length:
                toks = toks[:context_length]
                toks[-1] = self.eot
            out[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
        return out

    @torch.no_grad()
    def encode_pil_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        tensors = [CLIP_TRANSFORM(im) for im in images]
        x = torch.stack(tensors, dim=0).to(self.device)
        if self.is_cuda:
            x = x.half()
        feat = self.model.encode_image(x).float()
        feat = torch.nn.functional.normalize(feat, dim=-1)
        return feat.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_images(self, paths: Sequence[str]) -> np.ndarray:
        imgs = []
        for p in paths:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        return self.encode_pil_images(imgs)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        toks = self._tokenize(texts).to(self.device)
        feat = self.model.encode_text(toks).float()
        feat = torch.nn.functional.normalize(feat, dim=-1)
        return feat.cpu().numpy().astype(np.float32)

    def image_text_sims(self, image: Any, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                iv = self.encode_pil_images([im.convert("RGB")])[0]
        else:
            iv = self.encode_pil_images([image])[0]
        tv = self.encode_texts(texts)
        return [float(x) for x in (tv @ iv)]


# ---------------------------------------------------------------------------
# 2. Sharded Adaptive Cross-Modal Retriever
#    (Multi-Shard Concurrent Recall + Per-Shard Z-Score + Source-Quota Fusion)
# ---------------------------------------------------------------------------
def _record_label_sig(rec: Dict[str, Any]) -> Optional[Tuple[str, ...]]:
    dl = rec.get("disease_labels")
    if not isinstance(dl, dict) or not dl:
        return None
    if "glaucoma" in dl and dl["glaucoma"] in ("yes", "no"):
        return (f"glaucoma:{dl['glaucoma']}",)
    pos = sorted(set(str(x).lower().strip() for x in (dl.get("positive") or []) if x))
    return tuple(pos) if pos else ("normal",)


class AdaptiveCrossModalRetriever:
    """Sharded Adaptive Cross-Modal Retriever supporting both single-bank and multi-shard routing.

    Pipeline (for multi-shard mode, `shards = {shard_name: FastDualRetriever}`):
      1. Multi-Shard Concurrent Recall: concurrently queries CLIP image + MedCPT text FAISS indices
         across all shards via ThreadPoolExecutor with strict cross-shard zero-leakage filtering.
      2. Per-Shard Z-score Normalization: computes within-shard Z-scores (z_img, z_txt) and
         shard-adaptive visual weight alpha_s(I, q) in [0.25, 0.75], eliminating both corpus-volume
         dominance (e.g. PMC-VQA 276k vs VQA-RAD 1.8k) and cross-modality CLIP baseline drift.
      3. Shard Routing & Source-Quota Reranking: ranks shards by scale-invariant routing affinity
         (top-3 dual similarity + sharpness margin), keeps top `route_top_shards`, and fuses candidates
         with per-source quota caps (`max_per_shard`) + adaptive high-confidence shard relaxation.
      4. Visual Hard Negative Mining: selects visually similar candidates with contrasting answers
         (or contrasting disease_labels for report generation) across/within routed shards.
    """

    def __init__(
        self,
        base_ret: Union[Any, Dict[str, Any]],
        max_workers: int = 8,
        route_top_shards: int = 4,
        max_per_shard: int = 2,
        route_temp: float = 0.25,
    ):
        if isinstance(base_ret, dict):
            self.shards: Dict[str, Any] = dict(base_ret)
            self.ret = next(iter(self.shards.values())) if self.shards else None
        else:
            name = (getattr(base_ret, "meta", None) or {}).get("dataset") or "default"
            self.shards = {str(name): base_ret}
            self.ret = base_ret
        self.max_workers = max(1, min(int(max_workers), max(len(self.shards), 1)))
        self.route_top_shards = max(1, int(route_top_shards))
        self.max_per_shard = max(1, int(max_per_shard))
        self.route_temp = float(route_temp)
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.max_workers) if len(self.shards) > 1 else None
        )
        if len(self.shards) > 1:
            try:
                import faiss  # type: ignore

                # Prevent OpenMP nested-thread SIGBUS/thrashing when running concurrent FAISS searches
                faiss.omp_set_num_threads(1)
            except Exception:
                pass

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    @staticmethod
    def _zscore(arr: np.ndarray) -> np.ndarray:
        if arr.size <= 1:
            return np.zeros_like(arr, dtype=np.float32)
        mu = float(arr.mean())
        sd = float(arr.std())
        if sd < 1e-6:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - mu) / sd).astype(np.float32)

    @staticmethod
    def _is_leaked_rec(
        rec: Dict[str, Any],
        exclude_uid: Optional[str],
        exclude_img_path: Optional[str],
        exclude_img_md5: Optional[str],
    ) -> bool:
        if exclude_uid and rec.get("uid") == exclude_uid:
            return True
        if exclude_img_md5:
            rmd5 = (rec.get("meta") or {}).get("img_md5") or rec.get("img_md5")
            if rmd5 and rmd5 == exclude_img_md5:
                return True
        if exclude_img_path:
            rimg = rec.get("image_path") or ""
            if rimg and os.path.normpath(rimg) == exclude_img_path:
                return True
        return False

    def _recall_one_shard(
        self,
        shard_name: str,
        ret: Any,
        qi: np.ndarray,
        qt: np.ndarray,
        question: str,
        top_k: int,
        cand_k: int,
        exclude_uid: Optional[str],
        exclude_img_norm: Optional[str],
        exclude_img_md5: Optional[str],
        prefer_answer_type: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        ntotal = int(ret.idx_img.ntotal)
        if ntotal <= 0:
            return None
        k_q = min(max(cand_k, top_k * 4), ntotal)

        di_scores, di_idx = ret.idx_img.search(qi, k_q)
        dt_scores, dt_idx = ret.idx_txt.search(qt, k_q)

        cand_ids: List[int] = []
        seen: Set[int] = set()
        img_map: Dict[int, float] = {}
        txt_map: Dict[int, float] = {}

        for sc, idx in zip(dt_scores[0], dt_idx[0]):
            ii = int(idx)
            if ii < 0:
                continue
            txt_map[ii] = float(sc)
            if ii not in seen:
                seen.add(ii)
                cand_ids.append(ii)
        for sc, idx in zip(di_scores[0], di_idx[0]):
            ii = int(idx)
            if ii < 0:
                continue
            img_map[ii] = float(sc)
            if ii not in seen:
                seen.add(ii)
                cand_ids.append(ii)

        filtered: List[int] = []
        for ii in cand_ids:
            rec = ret.records[ii]
            if self._is_leaked_rec(rec, exclude_uid, exclude_img_norm, exclude_img_md5):
                continue
            filtered.append(ii)

        if prefer_answer_type:
            same_t = [ii for ii in filtered if ret.records[ii].get("answer_type") == prefer_answer_type]
            if len(same_t) >= max(top_k * 2, 4):
                filtered = same_t

        if not filtered:
            return None

        qiv = qi[0]
        qtv = qt[0]
        raw_img = np.array(
            [img_map[ii] if ii in img_map else ret._dot_img(qiv, ii) for ii in filtered],
            dtype=np.float32,
        )
        raw_txt = np.array(
            [txt_map[ii] if ii in txt_map else ret._dot_txt(qtv, ii) for ii in filtered],
            dtype=np.float32,
        )

        # Per-shard Z-score normalization
        z_img = self._zscore(raw_img)
        z_txt = self._zscore(raw_txt)

        # Shard-adaptive cross-modal routing weight alpha_s(I, q) in [0.25, 0.75]
        s_img_sorted = np.sort(raw_img)[::-1]
        s_txt_sorted = np.sort(raw_txt)[::-1]
        k10 = min(10, len(filtered) - 1)
        sharp_img = float(s_img_sorted[0] - s_img_sorted[k10]) if k10 > 0 else 0.0
        sharp_txt = float(s_txt_sorted[0] - s_txt_sorted[k10]) if k10 > 0 else 0.0
        vis_cue_bonus = 0.08 if VISUAL_CUE_RE.search(question or "") else -0.05
        alpha = 0.50 + 0.25 * math.tanh(6.0 * (sharp_img - sharp_txt)) + vis_cue_bonus
        alpha = float(max(0.25, min(0.75, alpha)))

        # Intra-shard Z-fused score + balanced dual raw alignment
        local_z = alpha * z_img + (1.0 - alpha) * z_txt
        raw_dual = 0.5 * raw_img + 0.5 * raw_txt
        local_score = local_z + 0.35 * (alpha * raw_img + (1.0 - alpha) * raw_txt)
        order = np.argsort(-local_score)

        # Shard-level routing affinity (scale-invariant: top-1 & top-3 balanced dual sim + sharpness margin)
        k3 = min(3, len(order))
        top3_pos = order[:k3]
        top1_dual = float(raw_dual[order[0]])
        top3_raw_dual = float(np.mean(raw_dual[top3_pos]))
        top3_raw_img = float(np.mean(raw_img[top3_pos]))
        top3_raw_txt = float(np.mean(raw_txt[top3_pos]))
        med_dual = float(np.median(raw_dual))
        dual_margin = float(top1_dual - med_dual)
        route_raw = 0.55 * top1_dual + 0.45 * top3_raw_dual + 0.20 * dual_margin

        # Keep top per-shard pool for cross-shard quota fusion & hard-negative mining
        keep_n = min(len(order), max(top_k * 5, 16))
        cands: List[Dict[str, Any]] = []
        for rank_s, pos in enumerate(order[:keep_n]):
            ii = filtered[int(pos)]
            cands.append(
                {
                    "shard": shard_name,
                    "shard_rank": rank_s,
                    "idx": ii,
                    "local_z": float(local_z[pos]),
                    "local_score": float(local_score[pos]),
                    "score": float(local_score[pos]),
                    "img_sim": float(raw_img[pos]),
                    "txt_sim": float(raw_txt[pos]),
                    "raw_dual": float(raw_dual[pos]),
                    "z_img": float(z_img[pos]),
                    "z_txt": float(z_txt[pos]),
                    "record": ret.records[ii],
                }
            )

        # Also preserve highest-visual-sim candidates in this shard for visual hard-negative mining
        vis_order = np.argsort(-raw_img)
        seen_cidx = {c["idx"] for c in cands}
        vis_extras: List[Dict[str, Any]] = []
        for pos in vis_order[: min(len(vis_order), 12)]:
            ii = filtered[int(pos)]
            if ii in seen_cidx:
                continue
            seen_cidx.add(ii)
            vis_extras.append(
                {
                    "shard": shard_name,
                    "shard_rank": 99,
                    "idx": ii,
                    "local_z": float(local_z[pos]),
                    "local_score": float(local_score[pos]),
                    "score": float(local_score[pos]),
                    "img_sim": float(raw_img[pos]),
                    "txt_sim": float(raw_txt[pos]),
                    "raw_dual": float(raw_dual[pos]),
                    "z_img": float(z_img[pos]),
                    "z_txt": float(z_txt[pos]),
                    "record": ret.records[ii],
                }
            )

        return {
            "shard": shard_name,
            "alpha": alpha,
            "sharp_img": sharp_img,
            "sharp_txt": sharp_txt,
            "route_raw": route_raw,
            "top3_raw_img": top3_raw_img,
            "top3_raw_txt": top3_raw_txt,
            "cands": cands,
            "vis_extras": vis_extras,
        }

    def search_adaptive(
        self,
        q_img_vec: np.ndarray,
        q_txt_vec: np.ndarray,
        question: str,
        top_k: int = 3,
        cand_k: int = 40,
        exclude_uid: Optional[str] = None,
        prefer_answer_type: Optional[str] = None,
        exclude_img_path: Optional[str] = None,
        exclude_img_md5: Optional[str] = None,
        max_per_shard: Optional[int] = None,
        route_top_shards: Optional[int] = None,
    ) -> Dict[str, Any]:
        qi = np.ascontiguousarray(q_img_vec.reshape(1, -1), dtype=np.float32)
        qt = np.ascontiguousarray(q_txt_vec.reshape(1, -1), dtype=np.float32)
        ex_img_norm = os.path.normpath(exclude_img_path) if exclude_img_path else None

        # Step 1: Concurrent per-shard recall + per-shard Z-score normalization
        shard_outs: List[Dict[str, Any]] = []
        if len(self.shards) == 1:
            sname, sret = next(iter(self.shards.items()))
            out = self._recall_one_shard(
                sname, sret, qi, qt, question, top_k, cand_k,
                exclude_uid, ex_img_norm, exclude_img_md5, prefer_answer_type,
            )
            if out is not None:
                shard_outs.append(out)
        else:
            assert self._pool is not None
            futs = [
                self._pool.submit(
                    self._recall_one_shard,
                    sname, sret, qi, qt, question, top_k, cand_k,
                    exclude_uid, ex_img_norm, exclude_img_md5, prefer_answer_type,
                )
                for sname, sret in self.shards.items()
            ]
            for f in futs:
                out = f.result()
                if out is not None:
                    shard_outs.append(out)

        if not shard_outs:
            return {
                "hits": [],
                "hard_negatives": [],
                "alpha": 0.5,
                "z_img_top1": 0.0,
                "z_txt_top1": 0.0,
                "top_img_sim": 0.0,
                "top_txt_sim": 0.0,
                "consensus": 0.0,
                "sharp_img": 0.0,
                "sharp_txt": 0.0,
                "shard_routing": {},
                "hit_shards": [],
            }

        # Step 2: Shard routing scores (normalized across shards, immune to shard corpus size)
        shard_outs.sort(key=lambda x: -x["route_raw"])
        r_vals = np.array([x["route_raw"] for x in shard_outs], dtype=np.float32)
        r_z = self._zscore(r_vals) if len(shard_outs) > 1 else np.zeros_like(r_vals)
        # Softmax routing probabilities over shards
        logits = (r_vals - float(r_vals.max())) / max(self.route_temp, 1e-3)
        exps = np.exp(np.clip(logits, -30.0, 0.0))
        probs = exps / max(float(exps.sum()), 1e-9)

        n_route = min(len(shard_outs), route_top_shards or self.route_top_shards)
        routed = shard_outs[:n_route]
        shard_routing = {
            shard_outs[i]["shard"]: {
                "route_raw": round(float(r_vals[i]), 4),
                "route_z": round(float(r_z[i]), 4),
                "prob": round(float(probs[i]), 4),
                "alpha": round(float(shard_outs[i]["alpha"]), 4),
            }
            for i in range(n_route)
        }

        # Step 3: Cross-shard fusion score + Source-Quota Reranking
        # Mitigate shard-density effect: clip per-shard local_z to [-2.0, 2.5] and gate it by
        # shard routing probability prob_s so sparse irrelevant shards cannot hijack dense shards.
        merged_cands: List[Dict[str, Any]] = []
        vis_pool: List[Dict[str, Any]] = []
        for idx_s, sout in enumerate(routed):
            rz_s = float(r_z[idx_s])
            prob_s = float(probs[idx_s])
            z_gate = 0.35 + 0.65 * prob_s
            for c in sout["cands"]:
                c_copy = dict(c)
                if len(shard_outs) > 1:
                    lz_clip = float(max(-2.0, min(2.5, c["local_z"])))
                    c_copy["score"] = float(0.32 * z_gate * lz_clip + 2.40 * c["raw_dual"] + 0.55 * rz_s)
                c_copy["shard_prob"] = round(prob_s, 4)
                merged_cands.append(c_copy)
                vis_pool.append(c_copy)
            for c in sout["vis_extras"]:
                c_copy = dict(c)
                c_copy["shard_prob"] = round(prob_s, 4)
                vis_pool.append(c_copy)

        merged_cands.sort(key=lambda c: -c["score"])

        # Adaptive source-quota cap:
        # - In multi-shard mode, cap each shard at `quota` (default 2) so diverse high-routing shards contribute.
        # - If the winning shard is overwhelmingly dominant (prob >= 0.85 or large raw margin >= 0.06 over #2),
        #   allow up to `top_k` from the winning shard to prevent forcing irrelevant cross-modality noise.
        quota = max_per_shard if max_per_shard is not None else self.max_per_shard
        if len(routed) == 1:
            eff_top_quota = top_k
        else:
            margin_12 = float(r_vals[0] - r_vals[1])
            eff_top_quota = top_k if (float(probs[0]) >= 0.85 or margin_12 >= 0.06) else min(quota, top_k)

        hits: List[Dict[str, Any]] = []
        shard_used: Dict[str, int] = collections.defaultdict(int)
        used_uids: Set[str] = set()
        top_shard_name = routed[0]["shard"]

        for c in merged_cands:
            uid = c["record"].get("uid", f"{c['shard']}::{c['idx']}")
            if uid in used_uids:
                continue
            s_cap = eff_top_quota if c["shard"] == top_shard_name else quota
            if shard_used[c["shard"]] >= s_cap:
                continue
            hits.append(c)
            shard_used[c["shard"]] += 1
            used_uids.add(uid)
            if len(hits) >= top_k:
                break

        # Fallback backfill if strict quota left fewer than top_k hits
        if len(hits) < top_k:
            for c in merged_cands:
                uid = c["record"].get("uid", f"{c['shard']}::{c['idx']}")
                if uid in used_uids:
                    continue
                hits.append(c)
                used_uids.add(uid)
                if len(hits) >= top_k:
                    break

        # Step 4: Visual Hard Negatives (answer-contrasting for VQA; disease-label-contrasting for report)
        is_report = (prefer_answer_type == "report")
        top1_rec = hits[0]["record"]
        top1_ans = norm_text(answer_text_of(top1_rec))
        top1_lbl = _record_label_sig(top1_rec) if is_report else None

        hard_negs: List[Dict[str, Any]] = []
        vis_pool.sort(key=lambda c: -(0.65 * c["img_sim"] + 0.35 * max(c["z_img"], -2.0) * 0.1))
        seen_neg_sigs: Set[Any] = {top1_lbl if (is_report and top1_lbl is not None) else top1_ans}
        seen_neg_uids: Set[str] = {hits[0]["record"].get("uid", "")}

        for c in vis_pool:
            rec = c["record"]
            uid = rec.get("uid", "")
            if uid in seen_neg_uids:
                continue
            if float(c["z_txt"]) < -1.0:
                continue
            if is_report and top1_lbl is not None:
                sig: Any = _record_label_sig(rec)
                if sig is None or sig in seen_neg_sigs:
                    continue
            else:
                sig = norm_text(answer_text_of(rec))
                if not sig or sig in seen_neg_sigs:
                    continue
            seen_neg_sigs.add(sig)
            seen_neg_uids.add(uid)
            hard_negs.append(c)
            if len(hard_negs) >= 2:
                break

        # Step 5: Neighbor Answer Consensus = 1 - normalized Shannon entropy in [0, 1]
        if is_report:
            sigs = [_record_label_sig(h["record"]) for h in hits if _record_label_sig(h["record"]) is not None]
            ans_counts = collections.Counter(sigs)
        else:
            ans_counts = collections.Counter(
                norm_text(answer_text_of(h["record"])) for h in hits if norm_text(answer_text_of(h["record"]))
            )
        tot = sum(ans_counts.values())
        if tot <= 1 or len(ans_counts) <= 1:
            consensus = 1.0 if tot >= 1 else 0.0
        else:
            ent = -sum((cnt / tot) * math.log(cnt / tot) for cnt in ans_counts.values())
            consensus = float(max(0.0, 1.0 - ent / math.log(max(len(hits), 2))))

        win_shard = routed[0]
        return {
            "hits": hits,
            "hard_negatives": hard_negs,
            "alpha": round(float(win_shard["alpha"]), 4),
            "z_img_top1": round(float(hits[0]["z_img"]), 4),
            "z_txt_top1": round(float(hits[0]["z_txt"]), 4),
            "top_img_sim": round(float(hits[0]["img_sim"]), 4),
            "top_txt_sim": round(float(hits[0]["txt_sim"]), 4),
            "consensus": round(consensus, 4),
            "sharp_img": round(float(win_shard["sharp_img"]), 4),
            "sharp_txt": round(float(win_shard["sharp_txt"]), 4),
            "shard_routing": shard_routing,
            "hit_shards": [h["shard"] for h in hits],
        }


# ---------------------------------------------------------------------------
# 3. Conflict-Triggered ROI Crop & Visual Verification (Branch 3)
# ---------------------------------------------------------------------------
def generate_spatial_crops(im: Image.Image) -> List[Tuple[str, Image.Image]]:
    """Generate 7 anatomical multi-scale spatial crops for CLIP-guided ROI localization."""
    img = im.convert("RGB")
    w, h = img.size
    crops = [
        ("center_zoom", img.crop((int(0.18 * w), int(0.18 * h), int(0.82 * w), int(0.82 * h)))),
        ("upper_left", img.crop((0, 0, int(0.58 * w), int(0.58 * h)))),
        ("upper_right", img.crop((int(0.42 * w), 0, w, int(0.58 * h)))),
        ("lower_left", img.crop((0, int(0.42 * h), int(0.58 * w), h))),
        ("lower_right", img.crop((int(0.42 * w), int(0.42 * h), w, h))),
        ("upper_half", img.crop((int(0.08 * w), 0, int(0.92 * w), int(0.58 * h)))),
        ("lower_half", img.crop((int(0.08 * w), int(0.42 * h), int(0.92 * w), h))),
    ]
    return crops


def localize_disputed_roi(
    clip_dual: ClipDualEncoder,
    im: Image.Image,
    question: str,
    reason_a: str,
    reason_b: str,
) -> Tuple[str, Image.Image, float]:
    """Use CLIP image-text alignment to pick the most informative zoomed ROI for disputed claims."""
    crops = generate_spatial_crops(im)
    crop_imgs = [c[1] for c in crops]
    # Query text focuses on the clinical question + divergent visual phrases
    query_text = f"medical image showing {question} {reason_a[:120]} {reason_b[:120]}"[:240]
    iv = clip_dual.encode_pil_images(crop_imgs)
    tv = clip_dual.encode_texts([query_text])[0]
    sims = iv @ tv
    best_i = int(np.argmax(sims))
    return crops[best_i][0], crops[best_i][1], float(sims[best_i])


# ---------------------------------------------------------------------------
# 4. VLM Branch Callers (Positive ICL, Contrastive Differential, ROI Verify)
# ---------------------------------------------------------------------------
def _ollama_chat(
    rpm,
    msgs: List[Dict[str, Any]],
    model: str,
    task_type: str,
    valid: set,
    temperature: float = 0.0,
    max_tokens: int = 240,
) -> Tuple[str, str]:
    url = f"{rpm.OLLAMA_HOST.rstrip('/')}/api/chat"
    last_txt = ""
    for _ in range(3):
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
                if task_type == "closed":
                    ans = extract_mm_icl_letter(rpm, last_txt, valid)
                elif task_type == "report":
                    ans = last_txt.strip()
                else:
                    ans = _extract_open_answer(rpm, last_txt)
                if ans:
                    return ans, last_txt[:1000]
        except Exception:
            pass
    return "", last_txt[:1000]


def call_branch_positive_icl(
    rpm,
    q: Dict[str, Any],
    q_img_b64: str,
    hits: Sequence[Dict[str, Any]],
    model: str,
    task_type: str,
    valid: set,
    letters: str,
) -> Tuple[str, str]:
    if task_type == "closed":
        sys_msg = (
            "You are a medical visual question answering expert. Each reference turn shows a retrieved medical image "
            "and its verified answer. Compare the CURRENT image pixel-by-pixel against the reference images—they are "
            f'DIFFERENT patients. ALWAYS start with "Final Answer: X" (one of {letters}), then write "BECAUSE:" '
            "followed by one concise visual sentence grounded strictly in what is visible in the current image."
        )
    elif task_type == "report":
        sys_msg = (
            "You are a board-certified clinical imaging specialist. Reference turns show retrieved similar cases and "
            "their verified clinical reports. Compare the CURRENT image carefully against the references and write a "
            "concise, factually grounded clinical report (Findings and Impression) ONLY describing abnormalities "
            "actually visible in the current image. Do NOT copy findings that are absent."
        )
    else:
        sys_msg = (
            "You are a medical visual question answering expert. Each reference turn shows a retrieved medical image "
            "and its verified concise answer. Compare the CURRENT image carefully against the reference images. "
            'ALWAYS start with "Final Answer: <concise 1-4 word answer matching reference style>" on line 1, '
            'then on line 2 write "BECAUSE:" followed by one concise visual sentence grounded in the current image.'
        )

    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for h in hits:
        rec = h["record"]
        try:
            h_img = path_to_b64(rec["image_path"], max_side=448)
        except Exception:
            continue
        ans_ref = rec.get("report") if (task_type == "report" and rec.get("report")) else answer_text_of(rec)
        msgs.append({"role": "user", "content": f"Reference Case Question: {rec.get('question', '')}", "images": [h_img]})
        prefix = "" if task_type == "report" else "Final Answer: "
        msgs.append({"role": "assistant", "content": f"{prefix}{ans_ref[:420]}"})

    if task_type == "closed":
        q_txt = (
            f"Now evaluate THIS new patient image.\nQuestion: {q['question']}\n{options_block(q['options'])}\n\n"
            f'Start with "Final Answer: X" (one of {letters}), then "BECAUSE:" and one visual sentence.'
        )
    elif task_type == "report":
        q_txt = f"Now write a concise, factually grounded clinical report for THIS new image.\nTask: {q['question']}"
    else:
        q_txt = (
            f"Now evaluate THIS new patient image.\nQuestion: {q['question']}\n\n"
            'Line 1: "Final Answer: <concise 1-4 word answer matching reference style>"\n'
            'Line 2: "BECAUSE: <one concise visual sentence>"'
        )
    msgs.append({"role": "user", "content": q_txt, "images": [q_img_b64]})
    return _ollama_chat(rpm, msgs, model, task_type, valid, temperature=0.0, max_tokens=280 if task_type == "report" else 200)


def format_offline_cot_block(pairs: Sequence[Tuple[Dict[str, Any], float]]) -> str:
    """Text from the offline answer-conditioned casebook (no neighbor pixels)."""
    parts: List[str] = []
    for i, (rec, sim) in enumerate(pairs, 1):
        rounds = rec.get("rounds") or []
        if rounds:
            cot = "\n".join(
                f"  [{r.get('role')}] {(r.get('text') or '')[:240]}" for r in rounds[:4]
            )
        else:
            cot = (rec.get("cot_text") or "")[:700]
        ans = rec.get("answer_text") or rec.get("answer") or ""
        parts.append(
            f"### Offline casebook {i} (sim={sim:.3f})\n"
            f"Question: {(rec.get('question') or '')[:220]}\n"
            f"Expert Reasoning:\n{cot}\n"
            f"Reference Answer: {ans}"
        )
    return "\n\n".join(parts)


def call_branch_online_plus_cot(
    rpm,
    q: Dict[str, Any],
    q_img_b64: str,
    hits: Sequence[Dict[str, Any]],
    cot_block: str,
    model: str,
    task_type: str,
    valid: set,
    letters: str,
) -> Tuple[str, str]:
    """Online neighbor films plus offline reasoning text in the same prompt."""
    y_sys = (
        "You are a medical visual question answering expert. "
        "Reference turns show OTHER patients' images and verified short answers — compare pixels, do not copy blindly. "
        "A text casebook of expert reasoning is also provided; use it only as a method for looking, then answer from the CURRENT image."
    )
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": y_sys}]
    for h in hits:
        rec = h["record"]
        try:
            h_img = path_to_b64(rec["image_path"], max_side=448)
        except Exception:
            continue
        ans_ref = rec.get("report") if (task_type == "report" and rec.get("report")) else answer_text_of(rec)
        msgs.append({"role": "user", "content": f"Reference Case Question: {rec.get('question', '')}", "images": [h_img]})
        prefix = "" if task_type == "report" else "Final Answer: "
        msgs.append({"role": "assistant", "content": f"{prefix}{str(ans_ref)[:420]}"})
    if task_type == "closed":
        q_txt = (
            f"Now evaluate THIS new patient image.\nQuestion: {q['question']}\n{options_block(q['options'])}\n\n"
            f"[OFFLINE CASEBOOK — how similar cases were read]\n{cot_block}\n\n"
            f'Start with "Final Answer: X" (one of {letters}), then "BECAUSE:" and one visual sentence about the CURRENT image.'
        )
    elif task_type == "report":
        q_txt = (
            f"Now write a concise, factually grounded clinical report for THIS new image.\nTask: {q['question']}\n\n"
            f"[OFFLINE CASEBOOK — how similar cases were reported]\n{cot_block}\n\n"
            "Write Findings and Impression; describe ONLY abnormalities visually confirmed in the CURRENT image."
        )
    else:
        q_txt = (
            f"Now evaluate THIS new patient image.\nQuestion: {q['question']}\n\n"
            f"[OFFLINE CASEBOOK — how similar cases were read]\n{cot_block}\n\n"
            'Line 1: "Final Answer: <concise answer>"\n'
            'Line 2: "BECAUSE: <one visual sentence about the CURRENT image>"'
        )
    msgs.append({"role": "user", "content": q_txt, "images": [q_img_b64]})
    return _ollama_chat(rpm, msgs, model, task_type, valid, temperature=0.0, max_tokens=240)


def call_branch_contrastive_diff(
    rpm,
    q: Dict[str, Any],
    q_img_b64: str,
    pos_hits: Sequence[Dict[str, Any]],
    hard_negs: Sequence[Dict[str, Any]],
    model: str,
    task_type: str,
    valid: set,
    letters: str,
) -> Tuple[str, str]:
    """Branch 2: Positive + Visual Hard-Negative Differential Diagnosis."""
    sys_msg = (
        "You are a senior medical diagnostician performing DIFFERENTIAL VISUAL DIAGNOSIS. "
        "You will see two contrasting reference cases with SIMILAR medical imaging appearance but DIFFERENT verified "
        "outcomes: [SUPPORTING CASE] and [CONTRASTING HARD-NEGATIVE CASE]. Carefully compare the CURRENT image's "
        "visual features against BOTH contrasting references before deciding which diagnosis fits—or if neither fits."
    )
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]

    selected: List[Tuple[str, Dict[str, Any]]] = []
    if pos_hits:
        selected.append(("SUPPORTING REFERENCE CASE", pos_hits[0]))
    if hard_negs:
        selected.append(("CONTRASTING HARD-NEGATIVE CASE", hard_negs[0]))
    if len(pos_hits) > 1 and len(selected) < 3:
        selected.append(("SECONDARY SUPPORTING CASE", pos_hits[1]))

    for tag, h in selected:
        rec = h["record"]
        try:
            h_img = path_to_b64(rec["image_path"], max_side=448)
        except Exception:
            continue
        ans_ref = rec.get("report") if (task_type == "report" and rec.get("report")) else answer_text_of(rec)
        msgs.append({"role": "user", "content": f"[{tag}] Question: {rec.get('question', '')}", "images": [h_img]})
        msgs.append({"role": "assistant", "content": f"Verified Ground Truth: {ans_ref[:380]}"})

    if task_type == "closed":
        q_txt = (
            f"Now compare THIS new patient image against both contrasting references.\n"
            f"Question: {q['question']}\n{options_block(q['options'])}\n\n"
            f'Start with "Final Answer: X" (one of {letters}), then "BECAUSE:" stating the decisive visual difference.'
        )
    elif task_type == "report":
        q_txt = (
            f"Compare THIS new image against the contrasting references. Report ONLY findings visually confirmed in THIS "
            f"image and explicitly avoid copying absent abnormalities.\nTask: {q['question']}"
        )
    else:
        q_txt = (
            f"Now compare THIS new patient image against both contrasting references.\nQuestion: {q['question']}\n\n"
            'Line 1: "Final Answer: <concise 1-4 word answer matching reference style>"\n'
            'Line 2: "BECAUSE: <decisive visual difference in one sentence>"'
        )
    msgs.append({"role": "user", "content": q_txt, "images": [q_img_b64]})
    return _ollama_chat(rpm, msgs, model, task_type, valid, temperature=0.0, max_tokens=280 if task_type == "report" else 200)


def call_branch_roi_verify(
    rpm,
    q: Dict[str, Any],
    q_img_b64: str,
    roi_b64: str,
    roi_name: str,
    hyp_a: Tuple[str, str],
    hyp_b: Tuple[str, str],
    model: str,
    task_type: str,
    valid: set,
    letters: str,
) -> Tuple[str, str]:
    """Branch 3: Falsifiable Visual Verification with Full Image + CLIP-Localized Zoomed ROI."""
    sys_msg = (
        "You are performing FALSIFIABLE VISUAL VERIFICATION on a disputed medical case. "
        "You are given TWO images of the SAME patient: (1) the full medical image, and (2) a zoomed-in ROI crop "
        f"({roi_name}) focused on the disputed anatomical region. Two candidate hypotheses disagree. Inspect the zoomed "
        "ROI carefully to confirm or falsify each hypothesis using direct visual evidence."
    )
    if task_type == "closed":
        fmt = f'Start with "Final Answer: X" (one of {letters}), then "BECAUSE:" describing what the zoomed ROI shows.'
        opt_s = f"\n{options_block(q['options'])}"
    elif task_type == "report":
        fmt = "Write the verified, concise clinical report (Findings and Impression) grounded strictly in the full image and zoomed ROI."
        opt_s = ""
    else:
        fmt = (
            'Line 1: "Final Answer: <concise 1-4 word answer matching Hypothesis A/B style>"\n'
            'Line 2: "BECAUSE: <what the zoomed ROI shows in one sentence>"'
        )
        opt_s = ""

    user_txt = (
        f"Question: {q['question']}{opt_s}\n\n"
        f"Hypothesis A (Zero-retrieval): {hyp_a[0]} — {hyp_a[1][:180]}\n"
        f"Hypothesis B (Retrieved-case): {hyp_b[0]} — {hyp_b[1][:180]}\n\n"
        f"Verify strictly from Image 1 (full view) and Image 2 (zoomed {roi_name} ROI). {fmt}"
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_txt, "images": [q_img_b64, roi_b64]},
    ]
    return _ollama_chat(rpm, msgs, model, task_type, valid, temperature=0.0, max_tokens=280 if task_type == "report" else 200)


# ---------------------------------------------------------------------------
# 5. Visually-Grounded Multimodal PRA Node Selector
# ---------------------------------------------------------------------------
DEFAULT_SELECTOR_WEIGHTS: Dict[str, float] = {    "w_txt": 1.00,       # PRA hat_r_qual(q, c_k, r_k)
    "w_vis": 2.20,       # CLIP(I_view, r_k) branch-centered visual grounding
    "w_evid": 0.14,      # Candidate-pool normalized z_img + neighbor consensus (non-null branches)
    "w_null": 0.12,      # Null-node safety prior (protects high-bare datasets / Keep-Right)
    "w_roi_agree": 0.18, # Confirmation bonus when ROI verification agrees with a branch
    "tau_z": 1.35,       # Fast pre-gate Z-score threshold for strong visual override
}


def score_tree_branches(
    row: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
    ablation: str = "full",
    easy_neighbor_gate: Optional[bool] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Deterministic, inspectable node selection over recorded tree branches (supports exact ablations).

    Ablation modes:
      - full       : Complete 4-branch Selective Multimodal Tree + Visually-Grounded PRA Selector
      - scheme_c   : Scheme C online arbitration (PRA + RCTS self-consistency + heuristic; low-consensus stop-loss)
      - short_long : Short-ICL (B1) vs Long-arbiter (Full) gate — prefer B1 when contrast/long path adds little
      - no_S_vis   : Remove CLIP image-reason visual grounding (w_vis = 0)
      - no_B2      : Remove Contrastive Hard-Negative branch (B2)
      - no_B3      : Remove ROI Zoom-in Visual Verification branch (B3)
      - no_Zscore  : Replace candidate-pool Z-score override with legacy fixed top_img >= 0.88
      - no_PRA     : Remove PRA text process reward (w_txt = 0, visual+evidence only)
      - no_fast    : Disable fast pre-gate (always run selector across all expanded branches)
    """
    w = dict(DEFAULT_SELECTOR_WEIGHTS)
    if weights:
        w.update(weights)

    if ablation == "no_S_vis":
        w["w_vis"] = 0.0
    elif ablation == "no_PRA":
        w["w_txt"] = 0.0

    bare = row.get("bare", "")
    bare_agree = int(row.get("bare_agree", 0))
    z_img = float(row.get("z_img_top1", 0.0))
    top_img = float(row.get("top_img_sim", 0.0))
    consensus = float(row.get("ret_consensus", 0.5))

    # Fast pre-gate: high bare self-consistency AND no strong normalized visual override
    # scheme_c: also require non-trivial retrieval consensus before overriding Easy
    # modular: self-consistency alone is NOT evidence of correctness (a confidently wrong model
    #          repeats itself). We additionally require the retrieved neighbors to agree with bare,
    #          otherwise the case is contested and the tree must actually be read.
    if ablation != "no_fast":
        if ablation == "no_Zscore":
            strong_vis = top_img >= 0.88
        elif ablation == "scheme_c":
            strong_vis = z_img >= w["tau_z"] and consensus >= 0.65
        else:
            strong_vis = z_img >= w["tau_z"] and consensus >= 0.65
        allow_easy = bare_agree >= 3 and not strong_vis
        # Neighbor check applies ONLY to the fused gate (`modular` / its online sub-call `no_Bc`).
        # `full` and friends must stay byte-identical to the frozen 32B main table, so they keep
        # the old easy rule; `modular_no_neigh` reproduces that old rule under the fusion path.
        if easy_neighbor_gate is None:
            apply_neigh = ablation in ("modular", "no_Bc")
        else:
            apply_neigh = bool(easy_neighbor_gate)
        if allow_easy and apply_neigh:
            # Plain norm_text on purpose: a lenient plural-stripping comparator was tried and it
            # LOWERED pooled accuracy (0.5554 vs 0.5582), because it made near-duplicate reads look
            # like agreement. Keep the honest, stricter comparison.
            neigh = [
                norm_text(((row.get("branches") or {}).get(k) or {}).get("ans", ""))
                for k in ("B1", "B2")
            ]
            neigh = [n for n in neigh if n]
            if neigh:
                maj = collections.Counter(neigh).most_common(1)[0][0]
                if maj != norm_text(bare):
                    allow_easy = False
        if allow_easy:
            return bare, "B0_fast", {"B0": 1.0}

    branches: Dict[str, Dict[str, Any]] = row.get("branches") or {}
    active_keys = ["B0", "B1"]
    if ablation != "no_B2" and "B2" in branches and branches["B2"].get("ans"):
        active_keys.append("B2")
    if ablation != "no_B3" and "B3" in branches and branches["B3"].get("ans"):
        active_keys.append("B3")
    # Bc: online neighbor images + offline casebook text, recorded only when that fusion ran
    if ablation != "no_Bc" and "Bc" in branches and branches["Bc"].get("ans"):
        active_keys.append("Bc")

    # Center CLIP visual grounding scores across active branches so relative visual faithfulness drives selection
    vis_vals = [float(branches[k].get("clip_vis", 0.0)) for k in active_keys if k in branches]
    vis_mean = float(np.mean(vis_vals)) if vis_vals else 0.0

    if ablation == "scheme_c":
        from scheme_c_rewards import pick_scheme_c

        return pick_scheme_c(row, active_keys, vis_mean, weights=weights)

    # Check ROI verification answer (if active)
    b3_ans_norm = ""
    if "B3" in active_keys and "B3" in branches:
        b3_ans_norm = norm_text(branches["B3"].get("ans", ""))

    # Normalized evidence strength in [-1, 1]
    evid_raw = (top_img - 0.85) * 4.0 if ablation == "no_Zscore" else math.tanh(0.6 * (z_img - 0.5))
    evid_score = 0.65 * evid_raw + 0.35 * (2.0 * consensus - 1.0)

    scores: Dict[str, float] = {}
    for k in active_keys:
        b = branches.get(k) or {}
        ans = b.get("ans", "")
        if not ans:
            continue
        s_txt = float(b.get("pra_qual", 0.5))
        s_vis = float(b.get("clip_vis", vis_mean)) - vis_mean
        s_evid = 0.0 if k == "B0" else evid_score
        # Branch safety & consensus prior
        s_cons = 0.0
        if k == "B0":
            s_cons += w["w_null"] * (1.2 if bare_agree >= 3 else 0.6)
        if b3_ans_norm and k != "B3" and norm_text(ans) == b3_ans_norm:
            s_cons += w["w_roi_agree"]
        if k == "B3" and ablation not in ("modular", "no_Bc", "modular_no_neigh"):
            # Frozen-style arms keep the legacy self-bonus so the 32B main table reproduces exactly.
            b0n = norm_text((branches.get("B0") or {}).get("ans", ""))
            b1n = norm_text((branches.get("B1") or {}).get("ans", ""))
            if b3_ans_norm in (b0n, b1n):
                s_cons += 0.5 * w["w_roi_agree"]
        # Fused arms: B3 gets NO self-bonus. Crediting it twice for one agreement (once to the
        # branch it echoes, once to itself) let a zoom-in repeat the bare guess and win by default.

        scores[k] = round(w["w_txt"] * s_txt + w["w_vis"] * s_vis + w["w_evid"] * s_evid + s_cons, 5)

    if not scores:
        return bare, "B0_fallback", {}

    best_k = max(scores.keys(), key=lambda k: scores[k])
    full_ans = branches[best_k]["ans"]
    if ablation == "short_long":
        from gate_short_long import pick_short_long

        return pick_short_long(row, full_ans=full_ans, norm_text=norm_text)
    if ablation == "modular":
        # Fused gate: a simple, defensible rule that beat the weighted branch scorer.
        # B1/B2/Bc all read the SAME retrieved films, so unanimous disagreement with bare is
        # strong evidence the bare read is wrong. Anything short of unanimity keeps bare —
        # self-consistency alone is not evidence of correctness.
        cands = [
            str(((branches.get(k) or {}).get("ans")) or "")
            for k in ("B1", "B2", "Bc")
        ]
        cands = [c for c in cands if c]
        bare_n = norm_text(bare)
        if len(cands) >= 2 and all(norm_text(c) == norm_text(cands[0]) for c in cands):
            if norm_text(cands[0]) != bare_n:
                return cands[0], "Bvote", {"votes": float(len(cands)), "gate": 1.0}
            return bare, "Bvote_confirm", {"votes": float(len(cands)), "keep_bare": 1.0}
        return bare, "B0_guard", {"votes": float(len({norm_text(c) for c in cands})), "keep_bare": 1.0}

    if ablation in ("modular_pra", "modular_no_neigh"):
        # Weighted PRA+evidence scorer (the earlier fused design), kept for the ablation table.
        ans_on, br_on, sc_on = score_tree_branches(
            row, weights=weights, ablation="no_Bc",
            easy_neighbor_gate=(ablation == "modular_pra"),
        )
        if br_on in ("B0_fast", "B0_fallback") or not (branches.get("Bc") or {}).get("ans"):
            sc_on["gate"] = 0.0
            return ans_on, br_on, sc_on
        # If online evidence never moved us off bare, the book alone must not either:
        # a case atlas cannot outvote the film. Only contested items may be upgraded.
        if br_on == "B0":
            sc_on["gate"] = 0.0
            return ans_on, br_on, sc_on
        bc = branches["Bc"]
        host = branches.get(br_on) or {}
        pra_gain = float(bc.get("pra_qual") or 0) - float(host.get("pra_qual") or 0)
        vis_drop = float(host.get("clip_vis") or 0) - float(bc.get("clip_vis") or 0)
        sc_on["pra_gain"] = round(pra_gain, 4)
        sc_on["vis_drop"] = round(vis_drop, 4)
        # Adopt only on a clear reasoning gain that keeps the read visually grounded.
        if pra_gain >= 0.05 and vis_drop <= 0.02:
            sc_on["gate"] = 1.0
            return bc["ans"], "Bc", sc_on
        sc_on["gate"] = 0.0
        return ans_on, br_on, sc_on
    return full_ans, best_k, scores


# ---------------------------------------------------------------------------
# 6. End-to-End Orchestrator for a Single Query
# ---------------------------------------------------------------------------
_BOILERPLATE_RE = re.compile(
    r"^(?:final\s*answer\s*:\s*[^\n.]*[.\n]?\s*)?(?:because\s*:\s*)?",
    re.IGNORECASE,
)


def _expand_answer_clinical(ans: str, options: Dict[str, str], question: str, task_type: str) -> str:
    a = (ans or "").strip()
    if task_type == "closed" and options:
        mapped = options.get(a.upper()) or options.get(a) or a
        m_low = mapped.strip().lower()
        if m_low in ("yes", "no"):
            q_clean = (question or "").strip().rstrip("?")
            return f"{'Presence of' if m_low == 'yes' else 'Absence of'} finding ({mapped}): {q_clean}"
        return mapped.strip()
    return a


def _visual_grounding_text(ans: str, reason: str, options: Dict[str, str], question: str, task_type: str) -> str:
    """Clean, boilerplate-free clinical text for fair CLIP ViT-L/14 visual grounding (77-token budget)."""
    ans_exp = _expand_answer_clinical(ans, options, question, task_type)
    r_clean = _BOILERPLATE_RE.sub("", (reason or "").strip()).strip()
    if not r_clean or r_clean.lower().startswith("direct visual assessment supports"):
        if task_type == "open":
            q_clean = (question or "").strip().rstrip("?")
            return f"Medical image showing {ans_exp}. {q_clean}"[:220]
        return f"Medical image showing {ans_exp}"[:220]
    return f"{ans_exp}. {r_clean}"[:220]


class SelectiveMultimodalTreeAgent:
    """Runs Adaptive Retrieval + 4-Branch Tree Expansion + Visually-Grounded PRA Scoring for 1 query."""

    def __init__(
        self,
        rpm,
        adaptive_ret: AdaptiveCrossModalRetriever,
        clip_dual: ClipDualEncoder,
        pra_rm,
        model: str = "qwen2.5vl:32b",
        cot_retriever=None,
    ):
        self.rpm = rpm
        self.ret = adaptive_ret
        self.clip = clip_dual
        self.rm = pra_rm
        self.model = model
        self.cot_retriever = cot_retriever

    def _offline_cot_hits(self, q: Dict[str, Any], top_k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        opts = q.get("options") or {}
        opt_s = " ".join(f"{k}. {v}" for k, v in opts.items())
        query = f"Q: {q.get('question') or ''} {opt_s}"[:500]
        exclude = {str(q.get("q_id") or ""), str(q.get("uid") or "")}
        uid = str(q.get("uid") or "")
        if "::" in uid:
            exclude.add(uid.split("::", 1)[1])
        raw = self.cot_retriever.search(query, top_k=top_k * 4, exclude_qids=exclude)
        picked: List[Tuple[Dict[str, Any], float]] = []
        seen: Set[str] = set()
        for rec, sim in raw:
            key = str(rec.get("uid") or rec.get("q_id") or "")
            if not key or key in seen:
                continue
            if rec.get("dataset") and q.get("dataset") and rec.get("dataset") != q.get("dataset"):
                continue
            seen.add(key)
            picked.append((rec, float(sim)))
            if len(picked) >= top_k:
                break
        if len(picked) < top_k:
            for rec, sim in raw:
                key = str(rec.get("uid") or rec.get("q_id") or "")
                if key in seen:
                    continue
                seen.add(key)
                picked.append((rec, float(sim)))
                if len(picked) >= top_k:
                    break
        return picked

    def _pra_score(self, q_text: str, q_opts: Dict[str, str], ctx: str, ans: str, reason: str) -> float:
        if self.rm is None:
            return 0.5
        step = f"Step 1: {reason[:420]} Therefore, the answer is ({ans[:160]})."
        return round(float(self.rm.step_reward(q_text, q_opts, ctx, [], step)), 4)

    def run_item(
        self,
        q: Dict[str, Any],
        q_img_vec: np.ndarray,
        q_txt_vec: np.ndarray,
        bare: str,
        bare_raw: str,
        bare_samples: List[str],
        bare_agree: int,
        sc3: str,
        cached_pra_bare: Optional[float] = None,
        task_type: str = "closed",
        valid: Optional[set] = None,
        letters: str = "",
        always_expand_all: bool = True,
    ) -> Dict[str, Any]:
        """Run all branches (recording full telemetry so ablations can be evaluated cleanly without re-running VLM)."""
        valid = valid or set()
        with Image.open(q["image_path"]) as im_raw:
            full_im = im_raw.convert("RGB").copy()
        q_img_b64 = pil_to_b64(full_im, max_side=1024)

        prefer_t = "report" if task_type == "report" else (q.get("answer_type") if q.get("answer_type") in ("closed", "open") else None)
        ret_info = self.ret.search_adaptive(
            q_img_vec,
            q_txt_vec,
            q["question"],
            top_k=3,
            cand_k=40,
            exclude_uid=q["uid"],
            prefer_answer_type=prefer_t,
            exclude_img_path=q.get("image_path"),
            exclude_img_md5=(q.get("meta") or {}).get("img_md5"),
        )
        hits = ret_info["hits"]
        hard_negs = ret_info["hard_negatives"]
        hit_recs = [h["record"] for h in hits]
        neg_recs = [h["record"] for h in hard_negs]

        q_opts_pra = q.get("options") or {"A": bare[:100] or "N/A", "B": "Alternative"}
        ctx_pos = "\n".join(
            f"Case {i}: Q: {r.get('question', '')} -> Verified: {(r.get('report') if task_type == 'report' and r.get('report') else answer_text_of(r))[:260]}"
            for i, r in enumerate(hit_recs, 1)
        )[:2000]
        ctx_diff = ctx_pos + (
            "\nContrasting Case: "
            + f"Q: {neg_recs[0].get('question', '')} -> Verified: {answer_text_of(neg_recs[0])[:200]}"
            if neg_recs
            else ""
        )

        q_opts_raw = q.get("options") or {}
        # Branch 0: NullNode (bare)
        b0_ans_exp = _expand_answer_clinical(bare, q_opts_raw, q["question"], task_type)
        r0 = _extract_reason(self.rpm, bare_raw, bare) if bare_raw else f"Direct visual assessment of the image indicates {b0_ans_exp}."
        pra0 = float(cached_pra_bare) if cached_pra_bare is not None else self._pra_score(q["question"], q_opts_pra, "", bare, r0)
        vis0 = self.clip.image_text_sims(full_im, [_visual_grounding_text(bare, r0, q_opts_raw, q["question"], task_type)])[0]

        branches: Dict[str, Dict[str, Any]] = {
            "B0": {
                "ans": bare,
                "reason": r0[:350],
                "pra_qual": round(pra0, 4),
                "clip_vis": round(vis0, 4),
            }
        }

        # Decide whether to expand (when always_expand_all=False, skips VLM calls on fast-path queries!)
        strong_vis = ret_info["z_img_top1"] >= DEFAULT_SELECTOR_WEIGHTS["tau_z"] and ret_info["consensus"] >= 0.65
        need_expand = always_expand_all or (bare_agree < 3) or strong_vis

        if need_expand and hits:
            # Branch 1: Adaptive Positive Multimodal ICL
            y1, raw1 = call_branch_positive_icl(self.rpm, q, q_img_b64, hits, self.model, task_type, valid, letters)
            r1 = _extract_reason(self.rpm, raw1, y1 or bare)
            y1_use = y1 or bare
            pra1 = self._pra_score(q["question"], q_opts_pra, ctx_pos, y1_use, r1)
            vis1 = self.clip.image_text_sims(full_im, [_visual_grounding_text(y1_use, r1, q_opts_raw, q["question"], task_type)])[0]
            branches["B1"] = {
                "ans": y1_use,
                "reason": r1[:350],
                "pra_qual": round(pra1, 4),
                "clip_vis": round(vis1, 4),
            }

            # ---- Provable early exit ------------------------------------------------
            # The unanimity gate adopts a neighbour answer only when B1, B2 AND Bc all agree
            # on something different from bare. If B1 already equals bare, no such coalition
            # can exist, so B2/Bc/B3 cannot change the verdict. Skipping them is therefore
            # logically equivalent, not an approximation.
            # Checked on 897 fully-branched rows: B1==B0 => final answer == bare in 529/529.
            early_exit = (
                os.environ.get("MM_TREE_EARLY_EXIT", "0") == "1"
                and self.cot_retriever is not None
                and bool(norm_text(y1_use))
                and norm_text(y1_use) == norm_text(bare)
            )

            # Branch c: same online films, plus offline casebook reasoning in the prompt.
            # Report tasks opt in via MM_TREE_REPORT_BC=1 so the default report arm stays online-only.
            report_bc = task_type != "report" or os.environ.get("MM_TREE_REPORT_BC", "0") == "1"
            if not early_exit and self.cot_retriever is not None and report_bc:
                cot_pairs = self._offline_cot_hits(q, top_k=3)
                cot_block = format_offline_cot_block(cot_pairs)
                if cot_block:
                    yc, rawc = call_branch_online_plus_cot(
                        self.rpm, q, q_img_b64, hits, cot_block, self.model, task_type, valid, letters
                    )
                    rc = _extract_reason(self.rpm, rawc, yc or y1_use)
                    yc_use = yc or y1_use
                    prac = self._pra_score(q["question"], q_opts_pra, ctx_pos + "\n" + cot_block[:800], yc_use, rc)
                    visc = self.clip.image_text_sims(
                        full_im, [_visual_grounding_text(yc_use, rc, q_opts_raw, q["question"], task_type)]
                    )[0]
                    branches["Bc"] = {
                        "ans": yc_use,
                        "reason": rc[:350],
                        "pra_qual": round(prac, 4),
                        "clip_vis": round(visc, 4),
                        "cot_uids": [rec.get("uid") for rec, _ in cot_pairs],
                    }

            # Branch 2: Contrastive Positive + Visual Hard-Negative Differential Diagnosis
            if not early_exit and hard_negs:
                y2, raw2 = call_branch_contrastive_diff(
                    self.rpm, q, q_img_b64, hits, hard_negs, self.model, task_type, valid, letters
                )
                r2 = _extract_reason(self.rpm, raw2, y2 or y1_use)
                y2_use = y2 or y1_use
                pra2 = self._pra_score(q["question"], q_opts_pra, ctx_diff, y2_use, r2)
                vis2 = self.clip.image_text_sims(full_im, [_visual_grounding_text(y2_use, r2, q_opts_raw, q["question"], task_type)])[0]
                branches["B2"] = {
                    "ans": y2_use,
                    "reason": r2[:350],
                    "pra_qual": round(pra2, 4),
                    "clip_vis": round(vis2, 4),
                    "hard_neg_uid": neg_recs[0]["uid"],
                }

            # Branch 3: Conflict-Triggered ROI Zoom-In Visual Verification (only when B0 != B1)
            b0_n = norm_text(bare)
            b1_n = norm_text(y1_use)
            is_conflict = (b0_n != b1_n) if task_type != "report" else True
            if not early_exit and is_conflict:
                roi_name, roi_im, roi_sim = localize_disputed_roi(self.clip, full_im, q["question"], r0, r1)
                roi_b64 = pil_to_b64(roi_im, max_side=512)
                y3, raw3 = call_branch_roi_verify(
                    self.rpm,
                    q,
                    q_img_b64,
                    roi_b64,
                    roi_name,
                    (bare, r0),
                    (y1_use, r1),
                    self.model,
                    task_type,
                    valid,
                    letters,
                )
                r3 = _extract_reason(self.rpm, raw3, y3 or y1_use)
                y3_use = y3 or y1_use
                pra3 = self._pra_score(q["question"], q_opts_pra, ctx_pos, y3_use, r3)
                # Ground B3's reason against the zoomed ROI view (where visual evidence is clearest) + full view
                vis3_txt = _visual_grounding_text(y3_use, r3, q_opts_raw, q["question"], task_type)
                vis3_roi = self.clip.image_text_sims(roi_im, [vis3_txt])[0]
                vis3_full = self.clip.image_text_sims(full_im, [vis3_txt])[0]
                branches["B3"] = {
                    "ans": y3_use,
                    "reason": r3[:350],
                    "pra_qual": round(pra3, 4),
                    "clip_vis": round(0.5 * vis3_full + 0.5 * vis3_roi, 4),
                    "roi_name": roi_name,
                    "roi_loc_sim": round(roi_sim, 4),
                }

        row: Dict[str, Any] = {
            "uid": q["uid"],
            "dataset": q["dataset"],
            "task_type": task_type,
            "answer_type": q.get("answer_type", task_type),
            "gold": q["gold"] if task_type == "closed" else (q.get("report") if task_type == "report" else q["answer_text"]),
            "answer_text": q.get("answer_text", ""),
            "disease_labels": q.get("disease_labels") or {},
            "bare": bare,
            "bare_samples": bare_samples,
            "bare_agree": bare_agree,
            "SC3": sc3,
            "alpha": ret_info["alpha"],
            "top_img_sim": ret_info["top_img_sim"],
            "top_txt_sim": ret_info["top_txt_sim"],
            "z_img_top1": ret_info["z_img_top1"],
            "z_txt_top1": ret_info["z_txt_top1"],
            "ret_consensus": ret_info["consensus"],
            "hit_uids": [r["uid"] for r in hit_recs],
            "hit_shards": ret_info.get("hit_shards", []),
            "shard_routing": ret_info.get("shard_routing", {}),
            "hard_neg_uids": [r["uid"] for r in neg_recs],
            "branches": branches,
        }
        gate_mode = "modular" if self.cot_retriever is not None else "full"
        sel_ans, sel_branch, sel_scores = score_tree_branches(row, ablation=gate_mode)
        row["MM_TREE_PRA"] = sel_ans
        row["selected_branch"] = sel_branch
        row["branch_scores"] = sel_scores
        row["gate_mode"] = gate_mode
        if sel_branch == "B0_fast":
            row["gate_reason"] = "easy_stop"
        elif sel_branch == "Bc":
            row["gate_reason"] = "offline_upgrade"
        elif sel_branch in ("B1", "B2", "B3"):
            row["gate_reason"] = "online_only"
        else:
            row["gate_reason"] = "keep_bare"
        return row
