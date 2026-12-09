#!/usr/bin/env python3
"""Build FAISS index over cot_bank.jsonl (MedCPT local, offline-friendly)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

BRIDGE = Path(__file__).resolve().parent


def embed_texts(texts: List[str], model_name: str, batch_size: int = 32) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            emb = out.last_hidden_state[:, 0].float()
            emb = torch.nn.functional.normalize(emb, dim=-1)
        vecs.append(emb.cpu().numpy().astype(np.float32))
        print(f"  embed {min(i+batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(vecs, axis=0)


class CotFaissRetriever:
    def __init__(self, index_dir: str | Path):
        import faiss

        self.index_dir = Path(index_dir)
        self.meta = json.loads((self.index_dir / "meta.json").read_text())
        self.records: List[Dict[str, Any]] = []
        with (self.index_dir / "records.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        self.index = faiss.read_index(str(self.index_dir / "index.faiss"))
        # lazy model
        self._model = None
        self._tok = None

    def _ensure_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        name = self.meta["model_name"]
        self._tok = AutoTokenizer.from_pretrained(name)
        self._model = AutoModel.from_pretrained(name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = self._model.to(device).eval()
        self._device = device

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
        exclude_qids: set | None = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        import torch

        self._ensure_model()
        exclude_qids = exclude_qids or set()
        enc = self._tok([query], return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc)
            q = out.last_hidden_state[:, 0].float()
            q = torch.nn.functional.normalize(q, dim=-1).cpu().numpy().astype(np.float32)
        k = min(len(self.records), max(top_k * 5, top_k))
        scores, idxs = self.index.search(q, k)
        hits = []
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
            if idx < 0:
                continue
            rec = self.records[idx]
            if float(rec.get("score") or 0) < min_score:
                continue
            if str(rec.get("q_id") or "") in exclude_qids:
                continue
            hits.append((rec, float(score)))
            if len(hits) >= top_k:
                break
        return hits


def main() -> int:
    import faiss

    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(BRIDGE / "kb" / "cot_bank.jsonl"))
    ap.add_argument("--out_dir", default=str(BRIDGE / "kb" / "cot_faiss"))
    ap.add_argument("--model", default="/home/wtchen/ZJ/models/MedCPT-Query-Encoder")
    ap.add_argument("--smoke_query", default="What do the black arrows indicate in the electron microscopy image?")
    ap.add_argument("--top_k", type=int, default=3)
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.bank).read_text().splitlines() if l.strip()]
    if not records:
        raise SystemExit(f"empty bank: {args.bank}")
    texts = [r.get("retrieval_text") or r.get("question") or "" for r in records]
    print(f"indexing n={len(records)} with {args.model}")
    embs = embed_texts(texts, args.model)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    (out / "records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    meta = {
        "n": len(records),
        "dim": int(embs.shape[1]),
        "model_name": args.model,
        "bank": args.bank,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    retr = CotFaissRetriever(out)
    hits = retr.search(args.smoke_query, top_k=args.top_k)
    smoke = [
        {
            "sim": round(s, 4),
            "doc_id": r.get("doc_id"),
            "score": r.get("score"),
            "answer": r.get("answer"),
            "question": (r.get("question") or "")[:120],
        }
        for r, s in hits
    ]
    (out / "smoke_retrieve.json").write_text(
        json.dumps({"query": args.smoke_query, "hits": smoke}, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"meta": meta, "smoke": smoke}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
