#!/usr/bin/env python3
"""Mechanism variants for RCTS CoT retrieval (used by smoke + paper confirm runs).

- letter-free reference formatting (no option letters from the reference case)
- MedCPT cross-encoder reranking of retrieval candidates
- self-consistency arbitration (original answer stays unless RAG wins the vote)
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

CE_PATH = "/home/wtchen/ZJ/models/MedCPT-Cross-Encoder"

_LETTER_REF = re.compile(r"(?:[Oo]ption|[Cc]hoice|[Aa]nswer)s?\s*\(?\s*([A-F])\s*\)?(?![A-Za-z])")
_PAREN_LETTER = re.compile(r"\(([A-F])\)")


def scrub_letters(text: str, options: Dict[str, str]) -> str:
    """Replace references like 'option B' by the option text of the reference case."""

    def rep(m: "re.Match[str]") -> str:
        t = (options or {}).get(m.group(1), "")
        return f'"{t[:70]}"' if t else "the correct choice"

    def rep_paren(m: "re.Match[str]") -> str:
        t = (options or {}).get(m.group(1), "")
        return f'("{t[:50]}")' if t else ""

    text = _LETTER_REF.sub(rep, text or "")
    return _PAREN_LETTER.sub(rep_paren, text)


def answer_text_of(h: Dict[str, Any]) -> str:
    t = str(h.get("answer_text") or "").strip()
    if t:
        return t
    return str((h.get("options") or {}).get(str(h.get("answer") or ""), "")).strip()


def format_cot_context_letterfree(hits: Sequence[Dict[str, Any]]) -> str:
    """Reference cases without option letters or a letter-valued reference answer."""
    parts = []
    for i, h in enumerate(hits, 1):
        opts = h.get("options") or {}
        cot_lines = "\n".join(
            f"  [{r.get('role')}] {scrub_letters((r.get('text') or '')[:320], opts)}"
            for r in (h.get("rounds") or [])
        )
        parts.append(
            f"### Reference Case {i} (sim={h.get('sim', 0.0):.3f})\n"
            f"Question: {scrub_letters((h.get('question') or '')[:240], opts)}\n"
            f"Expert Reasoning:\n{cot_lines}\n"
            f"Reference Conclusion: {answer_text_of(h)}"
        )
    return "\n\n".join(parts)


def ce_doc_text(h: Dict[str, Any]) -> str:
    """Document text the cross-encoder judges: knowledge content, not formatting."""
    rounds = h.get("rounds") or []
    snippet = ""
    for r in rounds:
        if r.get("role") in ("clinical", "global"):
            snippet = (r.get("text") or "")[:300]
            break
    if not snippet and rounds:
        snippet = (rounds[0].get("text") or "")[:300]
    return f"{h.get('question') or ''}\nAnswer: {answer_text_of(h)}\n{snippet}".strip()


class CrossReranker:
    """MedCPT cross-encoder: score(query, article) -> logit."""

    def __init__(self, path: str = CE_PATH, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def score(self, query: str, docs: Sequence[str], batch_size: int = 16) -> List[float]:
        out: List[float] = []
        for i in range(0, len(docs), batch_size):
            chunk = list(docs[i : i + batch_size])
            enc = self.tok(
                [query] * len(chunk),
                chunk,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self.torch.no_grad():
                logits = self.model(**enc).logits.squeeze(-1)
            out.extend(float(x) for x in logits.reshape(-1).cpu().tolist())
        return out

    def rerank(
        self, query: str, hits: Sequence[Dict[str, Any]], top_k: int
    ) -> List[Dict[str, Any]]:
        if not hits:
            return []
        scores = self.score(query, [ce_doc_text(h) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda x: -x[1])
        return [{**h, "ce": float(s)} for h, s in ranked[:top_k]]


def vote_final(
    bare: str, rag: str, samples: Sequence[str]
) -> Tuple[str, str]:
    """Self-consistency arbitration.

    Votes: greedy bare, sampled bare answers, and the RAG answer.
    The original (greedy bare) answer is kept unless RAG strictly out-votes it.
    """
    votes = Counter()
    if bare:
        votes[bare] += 1
    for s in samples:
        if s:
            votes[s] += 1
    if rag:
        votes[rag] += 1
    if not rag or rag == bare:
        return bare or rag, "agree_or_no_rag"
    if votes[rag] > votes[bare]:
        return rag, "rag_wins_vote"
    return bare, "keep_original"
