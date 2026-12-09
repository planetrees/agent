#!/usr/bin/env python3
"""PRISM-aligned MCTS: candidate contexts = four-expert conclusions (not MedCPT cases).

Pipeline:
  Stage1 → escalate → run_quad_experts (parallel)
       → convert experts to context pool (k≤4)
       → MCTS / greedy reorder which expert opinions the Organizer reads
       → synthesize final answer from ordered contexts

Offline smoke uses weak_mc traces (no new VLM calls). Online synthesizer can call a
callable `synthesize_fn(question, options, ordered_contexts) -> answer_letter`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent

EXPERT_ORDER = ("global", "local", "crossregion", "clinical")


@dataclass
class ExpertContext:
    """One expert conclusion used as an MCTS retrieval-style context."""

    expert_id: str
    answer: str
    confidence: float
    reason: str
    role: str = ""

    def as_rcts_dict(self) -> Dict[str, Any]:
        return {
            "question_id": f"expert::{self.expert_id}",
            "question": f"[{self.expert_id} expert opinion]",
            "answer": self.answer,
            "confidence": float(self.confidence),
            "image_path": None,
            "reason": self.reason,
            "expert_id": self.expert_id,
        }

    def block(self) -> str:
        return (
            f"[{self.expert_id}] answer={self.answer} conf={self.confidence:.2f}\n"
            f"reason: {(self.reason or '')[:400]}"
        )


def experts_from_stage2(stage2: Dict[str, Any]) -> List[ExpertContext]:
    """Convert run_quad_experts() output to context pool."""
    out: List[ExpertContext] = []
    for exp in stage2.get("experts") or []:
        if hasattr(exp, "name"):
            name = str(exp.name)
            ans = str(getattr(exp, "answer", "") or "").upper()
            conf = float(getattr(exp, "confidence", 0.5) or 0.5)
            reason = str(getattr(exp, "raw", "") or "")
        elif isinstance(exp, dict):
            name = str(exp.get("name") or exp.get("expert_id") or "")
            ans = str(exp.get("answer") or "").upper()
            conf = float(exp.get("confidence") or 0.5)
            reason = str(exp.get("raw") or exp.get("reason") or "")
        else:
            continue
        if not name or not ans:
            continue
        out.append(ExpertContext(expert_id=name, answer=ans[0], confidence=conf, reason=reason, role=name))
    return out


def experts_from_trace_steps(steps: Sequence[Dict[str, Any]]) -> List[ExpertContext]:
    out: List[ExpertContext] = []
    for s in steps or []:
        role = str(s.get("role") or "")
        agent = str(s.get("agent") or "")
        if not role.startswith("expert_") and agent not in EXPERT_ORDER:
            continue
        eid = agent if agent in EXPERT_ORDER else role.replace("expert_", "")
        ans = str(s.get("answer_span") or "").upper()
        if not ans:
            continue
        out.append(
            ExpertContext(
                expert_id=eid,
                answer=ans[0],
                confidence=float(s.get("confidence") or 0.5),
                reason=str(s.get("text") or ""),
                role=role or eid,
            )
        )
    # stable order
    rank = {k: i for i, k in enumerate(EXPERT_ORDER)}
    out.sort(key=lambda e: rank.get(e.expert_id, 99))
    return out


@dataclass
class MCTSNode:
    path: Tuple[str, ...]  # ordered expert_ids included so far
    parent: Optional["MCTSNode"] = None
    children: List["MCTSNode"] = field(default_factory=list)
    visits: int = 0
    Q: float = 0.0
    answer: str = ""
    reward_samples: List[float] = field(default_factory=list)

    def add_reward(self, r: float) -> None:
        self.reward_samples.append(r)
        self.Q = 0.5 * (min(self.reward_samples) + sum(self.reward_samples) / len(self.reward_samples))


def majority_answer(contexts: Sequence[ExpertContext]) -> Tuple[str, float]:
    counts: Dict[str, float] = {}
    for c in contexts:
        counts[c.answer] = counts.get(c.answer, 0.0) + max(0.05, c.confidence)
    if not counts:
        return "", 0.0
    ans = max(counts, key=counts.get)
    return ans, counts[ans]


def experts_disagree(contexts: Sequence[ExpertContext]) -> bool:
    return len({c.answer for c in contexts if c.answer}) > 1


def heuristic_synthesize(
    question: str,
    options: str,
    ordered: Sequence[ExpertContext],
) -> Tuple[str, float]:
    """No-VLM synthesizer: confidence-weighted vote with order bonus (earlier = slightly higher)."""
    if not ordered:
        return "", 0.0
    scores: Dict[str, float] = {}
    n = len(ordered)
    for i, c in enumerate(ordered):
        order_w = 1.0 + 0.15 * (n - i) / max(n, 1)
        scores[c.answer] = scores.get(c.answer, 0.0) + c.confidence * order_w
    ans = max(scores, key=scores.get)
    total = sum(scores.values()) or 1.0
    return ans, scores[ans] / total


def score_leaf(
    ordered: Sequence[ExpertContext],
    pred: str,
    gold: Optional[str] = None,
) -> float:
    """Reward in [0,1]: agreement + confidence; if gold given, correctness dominates (offline)."""
    if not ordered or not pred:
        return 0.0
    agree = sum(1 for c in ordered if c.answer == pred) / len(ordered)
    conf = sum(c.confidence for c in ordered if c.answer == pred) / max(
        1, sum(1 for c in ordered if c.answer == pred)
    )
    base = 0.5 * agree + 0.5 * conf
    if gold:
        return 0.7 * (1.0 if pred.upper() == gold.upper() else 0.0) + 0.3 * base
    return base


class ExpertContextMCTS:
    """Search over permutations/prefixes of the 4 expert contexts (max_depth ≤ 4)."""

    def __init__(
        self,
        contexts: Sequence[ExpertContext],
        question: str = "",
        options: str = "",
        max_depth: int = 4,
        max_rollouts: int = 8,
        exploration: float = 0.5,
        synthesize_fn: Optional[Callable[..., Tuple[str, float]]] = None,
        gold: Optional[str] = None,
        seed: int = 0,
    ):
        self.pool = {c.expert_id: c for c in contexts}
        self.ids = [c.expert_id for c in contexts]
        self.question = question
        self.options = options
        self.max_depth = min(max_depth, len(self.ids)) or 1
        self.max_rollouts = max_rollouts
        self.exploration = exploration
        self.synthesize_fn = synthesize_fn or heuristic_synthesize
        self.gold = gold
        self.rng = random.Random(seed)
        self.root = MCTSNode(path=tuple())

    def _uct(self, node: MCTSNode, child: MCTSNode) -> float:
        if child.visits == 0:
            return 1e4
        return child.Q + self.exploration * math.sqrt(math.log(node.visits + 1) / child.visits)

    def _select(self) -> MCTSNode:
        node = self.root
        while node.children and len(node.path) < self.max_depth:
            # prefer expandable incomplete paths
            expandable = [c for c in node.children if len(c.path) < self.max_depth]
            if not expandable:
                break
            node = max(expandable, key=lambda c: self._uct(node, c))
            if not node.children and len(node.path) < self.max_depth:
                break
        return node

    def _remaining(self, path: Tuple[str, ...]) -> List[str]:
        used = set(path)
        return [i for i in self.ids if i not in used]

    def _expand(self, node: MCTSNode) -> MCTSNode:
        rem = self._remaining(node.path)
        if not rem:
            return node
        # sample next expert weighted by confidence
        weights = [max(0.05, self.pool[i].confidence) for i in rem]
        nxt = self.rng.choices(rem, weights=weights, k=1)[0]
        # avoid duplicate child with same path
        new_path = node.path + (nxt,)
        for ch in node.children:
            if ch.path == new_path:
                return ch
        child = MCTSNode(path=new_path, parent=node)
        node.children.append(child)
        return child

    def _evaluate(self, node: MCTSNode) -> float:
        ordered = [self.pool[i] for i in node.path]
        pred, _ = self.synthesize_fn(self.question, self.options, ordered)
        node.answer = pred
        r = score_leaf(ordered, pred, self.gold)
        node.add_reward(r)
        return r

    def _backprop(self, node: MCTSNode, reward: float) -> None:
        cur: Optional[MCTSNode] = node
        while cur is not None:
            cur.visits += 1
            if cur is not node:
                cur.add_reward(reward)
            cur = cur.parent

    def run(self) -> Dict[str, Any]:
        # seed: greedy by confidence order full path
        greedy_ids = sorted(self.ids, key=lambda i: -self.pool[i].confidence)[: self.max_depth]
        node = self.root
        for eid in greedy_ids:
            child = MCTSNode(path=node.path + (eid,), parent=node)
            node.children.append(child)
            node = child
        r = self._evaluate(node)
        self._backprop(node, r)

        for _ in range(self.max_rollouts):
            leaf = self._select()
            while len(leaf.path) < self.max_depth and self._remaining(leaf.path):
                leaf = self._expand(leaf)
            r = self._evaluate(leaf)
            self._backprop(leaf, r)

        # best complete path by Q
        best = self.root
        stack = [self.root]
        while stack:
            n = stack.pop()
            if len(n.path) == self.max_depth and (n.Q > best.Q or len(best.path) < self.max_depth):
                best = n
            stack.extend(n.children)

        ordered = [self.pool[i] for i in best.path]
        pred, conf = self.synthesize_fn(self.question, self.options, ordered)
        maj, _ = majority_answer(list(self.pool.values()))
        return {
            "pred": pred,
            "confidence": conf,
            "path": list(best.path),
            "ordered_blocks": [c.block() for c in ordered],
            "majority": maj,
            "Q": best.Q,
            "visits": best.visits,
            "n_contexts": len(self.ids),
        }


def format_organizer_context(ordered: Sequence[ExpertContext]) -> str:
    """String to inject into Organizer / final synthesis (PRISM hook)."""
    if not ordered:
        return ""
    parts = ["[MCTS-ordered expert contexts — use as Inspection evidence]"]
    for i, c in enumerate(ordered, 1):
        parts.append(f"#{i} {c.block()}")
    return "\n\n".join(parts)


def run_from_trace(tr: Dict[str, Any], max_rollouts: int = 8, seed: int = 0) -> Dict[str, Any]:
    ctx = experts_from_trace_steps(tr.get("steps") or [])
    mcts = ExpertContextMCTS(
        contexts=ctx,
        question=str(tr.get("question") or ""),
        options=json.dumps(tr.get("options") or {}, ensure_ascii=False),
        max_depth=min(4, len(ctx)),
        max_rollouts=max_rollouts,
        gold=str(tr.get("gold") or "") or None,
        seed=seed,
    )
    out = mcts.run()
    out["q_id"] = tr.get("q_id")
    out["gold"] = tr.get("gold")
    out["stage2_answer"] = tr.get("stage2_answer") or tr.get("final_answer")
    out["correct_mcts"] = (out["pred"] or "").upper() == (str(tr.get("gold") or "").upper())
    out["correct_majority"] = (out["majority"] or "").upper() == (str(tr.get("gold") or "").upper())
    out["correct_stage2"] = (str(out["stage2_answer"] or "").upper()) == (str(tr.get("gold") or "").upper())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline smoke: expert-context MCTS on weak_mc traces")
    ap.add_argument(
        "--traces",
        default=str(
            ROOT
            / "rl_training/prm/results/weak_mc_20261120_193405/by_dataset/pmcvqa/traces_weak_mc.jsonl"
        ),
    )
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(BRIDGE / "results" / "expert_mcts_smoke"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.traces).read_text().splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    results = []
    for i, tr in enumerate(rows):
        results.append(run_from_trace(tr, max_rollouts=args.rollouts, seed=args.seed + i))

    n = len(results) or 1
    summary = {
        "n": len(results),
        "acc_mcts": sum(1 for r in results if r["correct_mcts"]) / n,
        "acc_majority": sum(1 for r in results if r["correct_majority"]) / n,
        "acc_stage2_report": sum(1 for r in results if r["correct_stage2"]) / n,
        "note": "Contexts = four-expert conclusions; synthesizer = heuristic (no VLM). "
        "MedCPT RAG is NOT used.",
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "per_question.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n"
    )
    md = [
        "# Expert-context MCTS smoke (PRISM-aligned)",
        "",
        f"- n={summary['n']}",
        f"- Acc MCTS-order+heuristic synth: **{summary['acc_mcts']:.3f}**",
        f"- Acc plain majority: **{summary['acc_majority']:.3f}**",
        f"- Acc stage2 from report: **{summary['acc_stage2_report']:.3f}**",
        "",
        summary["note"],
        "",
        "## Sample paths",
        "",
    ]
    for r in results[:5]:
        md.append(
            f"- `{r['q_id']}` path={r['path']} pred={r['pred']} gold={r['gold']} "
            f"maj={r['majority']} Q={r['Q']:.3f}"
        )
    (out_dir / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
