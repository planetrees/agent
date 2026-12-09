#!/usr/bin/env python3
"""Scheme C rewards: RCTS self-consistency + heuristic + PRA fusion helpers.

Used by:
  - offline bank export (index_text = question+options only)
  - online score_tree_branches(ablation='scheme_c')
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Optional, Tuple

from offline_collect_cot_bank import options_block


def index_text_question_only(question: str, options: Optional[Dict[str, str]] = None) -> str:
    """RCTS question_vdb_construct: embed Question(+Options), NEVER answer/CoT."""
    opts = options_block(options or {})
    if opts:
        return f"Q: {question}\n{opts}".strip()
    return f"Q: {question}".strip()


def display_cot_text(doc: Dict[str, Any], max_chars: int = 600) -> str:
    """Online prompt payload (may include rationale; not used for FAISS embedding)."""
    rounds = doc.get("rounds") or []
    if rounds:
        parts = []
        for r in rounds:
            role = r.get("role") or "cot"
            rnd = r.get("round") or 1
            text = (r.get("text") or "")[:400]
            parts.append(f"[{role} r{rnd}] {text}")
        body = "\n".join(parts)
    else:
        body = (doc.get("cot_text") or doc.get("retrieval_text") or "")[:max_chars]
    ans = doc.get("answer") or doc.get("gold") or ""
    return f"{body}\n→ answer={ans}".strip()


def self_consistency_reward(
    bare_agree: int,
    branch_answers: Dict[str, str],
    candidate_key: str,
) -> float:
    """R_sc ∈ [0, 1]: endpoint agreement among expanded branches + bare SC prior."""
    norms = [str(v).strip().lower() for v in branch_answers.values() if str(v).strip()]
    if not norms:
        return 0.0
    counts = Counter(norms)
    maj, maj_n = counts.most_common(1)[0]
    cand = str(branch_answers.get(candidate_key) or "").strip().lower()
    agree_frac = maj_n / max(1, len(norms))
    cand_bonus = 0.35 if cand and cand == maj else 0.0
    bare_prior = 0.15 * min(1.0, max(0, bare_agree) / 3.0)
    return max(0.0, min(1.0, 0.50 * agree_frac + cand_bonus + bare_prior))


def heuristic_reward(
    z_img: float,
    ret_consensus: float,
    top_img_sim: float,
    is_null: bool,
) -> float:
    """R_heur ∈ approx [-1, 1]: MCTS-HR style retrieval heuristics."""
    if is_null:
        # Null node: reward abstaining when retrieval looks weak
        weak = 1.0 if (ret_consensus < 0.25 or z_img < 0.4) else 0.0
        return 0.55 * weak + 0.15 * min(1.0, max(0.0, 1.0 - top_img_sim))
    evid = math.tanh(0.6 * (float(z_img) - 0.5))
    cons = 2.0 * float(ret_consensus) - 1.0
    sim = math.tanh(4.0 * (float(top_img_sim) - 0.85))
    return 0.45 * evid + 0.40 * cons + 0.15 * sim


def scheme_c_branch_score(
    *,
    pra_qual: float,
    clip_vis_centered: float,
    bare_agree: int,
    branch_answers: Dict[str, str],
    candidate_key: str,
    z_img: float,
    ret_consensus: float,
    top_img_sim: float,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Fused online score for one tree branch under Scheme C."""
    w = {
        "w_pra": 1.00,
        "w_vis": 1.60,
        "w_sc": 0.55,
        "w_heur": 0.45,
        "w_null": 0.20,
        "consensus_floor": 0.20,
    }
    if weights:
        w.update(weights)

    is_null = candidate_key == "B0"
    r_sc = self_consistency_reward(bare_agree, branch_answers, candidate_key)
    r_heur = heuristic_reward(z_img, ret_consensus, top_img_sim, is_null=is_null)

    score = (
        w["w_pra"] * float(pra_qual)
        + w["w_vis"] * float(clip_vis_centered)
        + w["w_sc"] * r_sc
        + w["w_heur"] * r_heur
    )
    if is_null:
        score += w["w_null"] * (1.2 if bare_agree >= 3 else 0.6)

    # Hard stop-loss: weak retrieval consensus → discourage non-null picks
    if (not is_null) and float(ret_consensus) < float(w["consensus_floor"]):
        score -= 0.85

    return float(score)


def pick_scheme_c(
    row: Dict[str, Any],
    active_keys: list,
    vis_mean: float,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[str, str, Dict[str, float]]:
    """Select branch under Scheme C; returns (answer, key, scores)."""
    branches: Dict[str, Dict[str, Any]] = row.get("branches") or {}
    bare = row.get("bare", "")
    bare_agree = int(row.get("bare_agree", 0))
    z_img = float(row.get("z_img_top1", 0.0))
    top_img = float(row.get("top_img_sim", 0.0))
    consensus = float(row.get("ret_consensus", 0.0))

    branch_answers = {
        k: str((branches.get(k) or {}).get("ans") or "")
        for k in active_keys
        if (branches.get(k) or {}).get("ans")
    }
    scores: Dict[str, float] = {}
    for k in active_keys:
        b = branches.get(k) or {}
        ans = b.get("ans") or ""
        if not ans:
            continue
        s_vis = float(b.get("clip_vis", vis_mean)) - vis_mean
        scores[k] = round(
            scheme_c_branch_score(
                pra_qual=float(b.get("pra_qual", 0.5)),
                clip_vis_centered=s_vis,
                bare_agree=bare_agree,
                branch_answers=branch_answers,
                candidate_key=k,
                z_img=z_img,
                ret_consensus=consensus,
                top_img_sim=top_img,
                weights=weights,
            ),
            5,
        )
    if not scores:
        return bare, "B0_fallback", {}
    best_k = max(scores.keys(), key=lambda k: scores[k])
    return branches[best_k]["ans"], best_k, scores
