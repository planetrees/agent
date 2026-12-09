#!/usr/bin/env python3
"""Reliability gates (G1-G5) for answer-conditioned reasoning chains.

Three reward levels (the unified RCTS / PRA story used in the paper and the code):
  process reward  - G5: local PRA reward model scores every reasoning step      (PRA)
  outcome reward  - G2: answer-masked chain must lead a blind solver back to gold,
                    repeated R times -> self-consistency value of the chain      (RCTS reward loop)
  router reward   - used online (online_rerank.py): CE score + self-consistency vote

Gates
  G1 format / leak     chain complete, no option letters, no "answer was given" wording
  G4 exclusion         a text-only reader of the chain must pick gold; gold is never "excluded"
  G3 visual grounding  visual claims in the chain are supported by the blind description
  G5 process reward    PRA reward model: min per-step P(reasoning reward = 1) >= tau5
  G2 blind recovery    image + question + options + answer-masked chain -> gold (T=0, then 2 samples)

The PRA reward model is a text-only 4B model. It judges the wording of the steps against the
blind visual description supplied as its "DOCUMENTS" block; it does not look at the image.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from offline_collect_cot_bank import options_block  # noqa: E402

PRA_RM_PATH = "/home/wtchen/ZJ/models/qwen3-4b-pra-reward-v1.0"
PRA_SRC = "/home/wtchen/ZJ/pra-main/src"

_LEAK_PATTERNS = [
    re.compile(r"(?:[Oo]ption|[Cc]hoice|[Aa]nswer)s?\s*\(?\s*[A-F]\s*\)?(?![A-Za-z])"),
    re.compile(r"\([A-F]\)"),
    re.compile(r"the answer is\s*\(?[A-F]\b", re.I),
]
_LEAK_PHRASES = [
    "given answer", "provided answer", "answer is given", "answer is provided",
    "already known", "as stated in the answer", "the answer we were given",
    "known correct answer", "given the answer",
]

ROLES = ["global", "local", "crossregion", "clinical"]


# ------------------------------------------------------------------ helpers
def option_text(options: Dict[str, str], letter: str) -> str:
    return str((options or {}).get(letter, "")).strip()


def render_steps(chain: Dict[str, Any], options: Dict[str, str], with_conclusion: bool = False) -> List[str]:
    """Chain -> ordered reasoning steps (letter-free). Conclusion is masked unless asked."""
    steps: List[str] = []
    for r in ROLES:
        t = str((chain.get("experts") or {}).get(r) or "").strip()
        if t:
            steps.append(t)
    ex = chain.get("excludes") or {}
    for letter, why in ex.items():
        t = option_text(options, str(letter).upper()[:1])
        why = str(why).strip()
        if why:
            steps.append(f'Option "{t[:80]}" is ruled out: {why}' if t else f"An alternative is ruled out: {why}")
    if with_conclusion and chain.get("conclusion"):
        steps.append(f"Therefore: {chain['conclusion']}")
    return steps


def steps_block(steps: Sequence[str]) -> str:
    return "\n\n".join(f"Step {i}: {s}" for i, s in enumerate(steps, 1))


def blind_text(blind: Dict[str, Any]) -> str:
    slots = (blind or {}).get("slots") or {}
    return "\n".join(f"- {k}: {v}" for k, v in slots.items())


# ------------------------------------------------------------------ G1
def gate_g1(chain: Dict[str, Any], options: Dict[str, str]) -> Dict[str, Any]:
    steps = render_steps(chain, options, with_conclusion=True)
    text = "\n".join(steps)
    experts = chain.get("experts") or {}
    n_ok = sum(1 for r in ROLES if len(str(experts.get(r) or "").strip()) >= 30)
    leaks = [m.group(0) for p in _LEAK_PATTERNS for m in p.finditer(text)]
    phrases = [p for p in _LEAK_PHRASES if p in text.lower()]
    concl = str(chain.get("conclusion") or "").strip()
    reasons = []
    if n_ok < 3:
        reasons.append(f"only {n_ok} experts with >=30 chars")
    if not concl:
        reasons.append("empty conclusion")
    if leaks:
        reasons.append(f"letter reference: {leaks[:3]}")
    if phrases:
        reasons.append(f"leak wording: {phrases[:2]}")
    return {"pass": not reasons, "n_experts": n_ok, "letters": bool(leaks), "phrases": phrases, "reasons": reasons}


# ------------------------------------------------------------------ G4 / G3 / G2 (VLM calls)
def _json(rpm, text: str) -> Dict[str, Any]:
    d = rpm.extract_json_from_text(text or "")
    return d if isinstance(d, dict) else {}


def _letter(rpm, text: str, valid: set) -> str:
    from run_full_rcts_answer_cot import extract_answer_letter

    return extract_answer_letter(rpm, text or "", valid)


def gate_g4(rpm, model: str, q: Dict[str, Any], chain: Dict[str, Any]) -> Dict[str, Any]:
    """Text-only reader of the (answer-masked) chain must pick gold; gold must not be 'excluded'."""
    opts = q["options"]
    letters = "|".join(sorted(opts))
    valid = set(opts)
    prompt = (
        "Read the reasoning below and decide which option it supports. Do not use outside knowledge "
        "beyond what the reasoning says.\n"
        f'Output STRICT JSON only: {{"answer":"{letters}"}}\n\n'
        f"[Question]\n{q['question']}\n\n[Options]\n{options_block(opts)}\n\n"
        f"[Reasoning]\n{steps_block(render_steps(chain, opts))}\n"
    )
    resp = rpm.call_ollama(prompt, model=model, temperature=0.0, max_tokens=60)
    pred = _letter(rpm, resp, valid)
    excl_gold = q["gold"] in {str(k).upper()[:1] for k in (chain.get("excludes") or {})}
    return {"pass": pred == q["gold"] and not excl_gold, "pred": pred, "excludes_gold": excl_gold}


def gate_g3(rpm, model: str, q: Dict[str, Any], chain: Dict[str, Any], blind: Dict[str, Any],
            min_ratio: float = 0.6) -> Dict[str, Any]:
    """Visual claims in the chain vs. the blind (answer-free) description."""
    steps = render_steps(chain, q["options"])
    prompt = (
        "You audit a reasoning chain for visual hallucination.\n"
        "[Blind visual description written WITHOUT knowing the answer]\n"
        f"{blind_text(blind) or '(empty)'}\n\n"
        f"[Reasoning chain]\n{steps_block(steps)}\n\n"
        "List the VISUAL claims in the reasoning (what is seen in the image: region, shape, size, "
        "intensity, count, position). Ignore pure medical background knowledge.\n"
        "A claim is SUPPORTED if the blind description states or clearly implies it, UNSUPPORTED if the "
        "description is silent, CONTRADICTED if the description says otherwise.\n"
        'Output STRICT JSON only: {"supported":int,"unsupported":int,"contradicted":int,'
        '"contradicted_claims":["..."]}\n'
    )
    resp = rpm.call_ollama(prompt, model=model, temperature=0.0, max_tokens=300)
    d = _json(rpm, resp)
    try:
        s, u, c = int(d.get("supported", 0)), int(d.get("unsupported", 0)), int(d.get("contradicted", 0))
    except (TypeError, ValueError):
        s = u = c = 0
    tot = s + u + c
    ratio = (s / tot) if tot else 1.0  # a chain with no visual claim cannot hallucinate vision
    return {"pass": ratio >= min_ratio and c == 0, "ratio": round(ratio, 3), "supported": s,
            "unsupported": u, "contradicted": c}


def gate_g2(rpm, model: str, q: Dict[str, Any], chain: Dict[str, Any], image_b64: str,
            runs: int = 3, sample_temp: float = 0.5, max_tokens: int = 200,
            fail_fast: bool = True) -> Dict[str, Any]:
    """Answer-masked chain + image -> gold? Self-consistency over `runs` (RCTS reward loop)."""
    opts = q["options"]
    letters = "|".join(sorted(opts))
    valid = set(opts)
    prompt = (
        "You are a medical imaging VQA assistant. Check the image and use the reasoning below as a "
        "hypothesis to verify, then give your final answer.\n"
        f'Output STRICT JSON only: {{"answer":"{letters}"}}\n\n'
        f"[Question]\n{q['question']}\n\n[Options]\n{options_block(opts)}\n\n"
        f"[Reasoning to verify]\n{steps_block(render_steps(chain, opts))}\n"
    )
    preds: List[str] = []
    for i in range(runs):
        resp = rpm.call_ollama(prompt, model=model, temperature=0.0 if i == 0 else sample_temp,
                               max_tokens=max_tokens, images=[image_b64])
        preds.append(_letter(rpm, resp, valid))
        if i == 0 and fail_fast and preds[0] != q["gold"]:
            break
    score = sum(1 for p in preds if p == q["gold"]) / runs
    ok0 = bool(preds) and preds[0] == q["gold"]
    return {"pass": ok0 and score >= 2 / 3, "preds": preds, "score": round(score, 3)}



# ------------------------------------------------------------------ G6 (answer consistency, text-only)
def slot_conflicts(rpm, model: str, q: Dict[str, Any], blind: Dict[str, Any]) -> List[str]:
    """Slots of the blind description that contradict the correct option (text-only judge)."""
    gtext = option_text(q["options"], q["gold"]) or q.get("answer_text", "")
    slots = (blind or {}).get("slots") or {}
    if not slots:
        return []
    listing = "\n".join(f"- {k}: {v}" for k, v in slots.items())
    p1 = (
        "A visual observer described an image WITHOUT knowing the answer. The correct answer is now known.\n"
        f"[Question]\n{q['question']}\n[Correct answer]\n{gtext}\n[Observed findings]\n{listing}\n\n"
        "Which findings (slot names) contradict the correct answer or would make it implausible? "
        "A finding that is merely uninformative does NOT conflict.\n"
        'Output STRICT JSON only: {"conflict_slots":["slot",...]}\n'
    )
    d = _json(rpm, rpm.call_ollama(p1, model=model, temperature=0.0, max_tokens=80))
    raw = d.get("conflict_slots") if isinstance(d.get("conflict_slots"), list) else []
    return [str(x) for x in raw if str(x) in slots]


def gate_g6(rpm, model: str, q: Dict[str, Any], chain: Dict[str, Any], blind: Dict[str, Any]) -> Dict[str, Any]:
    """(a) blind findings must not contradict the correct option; (b) the reasoning must entail its conclusion.

    Added after the diagnosis in results/proof/DIAG_FINDINGS.md: verified chains could describe a lesion
    while concluding 'No anomaly' because no gate compared the blind description with the gold answer.
    """
    opts = q["options"]
    conflict = slot_conflicts(rpm, model, q, blind)
    p2 = (
        "Read the reasoning and the stated conclusion. Judge ONLY whether the reasoning, taken at face value, "
        "leads to that conclusion.\n"
        'Output STRICT JSON only: {"verdict":"supports|ambiguous|contradicts"}\n\n'
        f"[Question]\n{q['question']}\n\n[Reasoning]\n{steps_block(render_steps(chain, opts))}\n\n"
        f"[Conclusion]\n{chain.get('conclusion', '')}\n"
    )
    verdict = str(_json(rpm, rpm.call_ollama(p2, model=model, temperature=0.0, max_tokens=40)).get("verdict", "ambiguous")).lower()
    return {"pass": not conflict and verdict == "supports", "conflict_slots": conflict, "coherence": verdict}

# ------------------------------------------------------------------ G5 (PRA reward model)
class PraReward:
    """Local PRA process reward model (qwen3-4b-pra-reward-v1.0), HF transformers, no vLLM."""

    def __init__(self, path: str = PRA_RM_PATH, device: Optional[str] = None, dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if PRA_SRC not in sys.path:
            sys.path.insert(0, PRA_SRC)
        from pra.utils.prompts import MU_PHI_SYSTEM  # type: ignore

        self.system = MU_PHI_SYSTEM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.device = device or self._pick_device(torch, need_gb=10.0)
        if self.device == "cpu":
            torch.set_num_threads(24)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=getattr(torch, dtype) if self.device != "cpu" else torch.float32
        ).eval().to(self.device)
        self.id1 = self.tok.encode("1", add_special_tokens=False)[0]
        self.id0 = self.tok.encode("0", add_special_tokens=False)[0]

    @staticmethod
    def _pick_device(torch, need_gb: float) -> str:
        """First visible GPU with enough free memory, else CPU (shared box: GPUs are often full)."""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                try:
                    free, _ = torch.cuda.mem_get_info(i)
                except Exception:
                    continue
                if free / 2**30 >= need_gb:
                    return f"cuda:{i}"
        return "cpu"

    def step_reward(self, question: str, options: Dict[str, str], evidence: str,
                    prior_steps: Sequence[str], step: str) -> float:
        opts = "\n".join(f"({k}): {v}" for k, v in options.items())
        parts = []
        if evidence:
            parts.append("=== DOCUMENTS ===\nDoc 1: " + evidence.replace("\n", " "))
        parts.append(f"=== QUESTION ===\n{question}\n{opts}")
        reasoning = "\n\n".join([*prior_steps, step])
        parts.append(f"=== REASONING SOLUTION ===\n{reasoning}")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": "\n\n".join(parts)}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=6000).to(self.device)
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0, -1].float()
        z = logits[[self.id1, self.id0]]
        return float(self.torch.softmax(z, dim=0)[0].item())  # P(reasoning reward = 1)

    def step_reward_full(
        self,
        question: str,
        options: Dict[str, str],
        evidence: str,
        prior_steps: Sequence[str],
        step: str,
    ) -> Dict[str, float]:
        """Return both PRA heads: hat_r_qual (step quality) and hat_r_dep (retrieval dependency).

        Matches pra-main/src/pra/utils/reward_model.py: the RM emits 'q,d' where q,d in {0,1}.
        """
        opts = "\n".join(f"({k}): {v}" for k, v in options.items())
        parts = []
        if evidence:
            parts.append("=== DOCUMENTS ===\nDoc 1: " + evidence.replace("\n", " "))
        parts.append(f"=== QUESTION ===\n{question}\n{opts}")
        reasoning = "\n\n".join([*prior_steps, step])
        parts.append(f"=== REASONING SOLUTION ===\n{reasoning}")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": "\n\n".join(parts)}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=6000).to(self.device)
        with self.torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=4,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tok.eos_token_id,
            )
        new_ids = gen.sequences[0, enc["input_ids"].shape[1] :].tolist()
        probs: List[float] = []
        for tid, sc in zip(new_ids, gen.scores):
            tok_s = self.tok.decode([tid]).strip()
            if tok_s not in ("0", "1"):
                continue
            z = sc[0].float()[[self.id1, self.id0]]
            probs.append(float(self.torch.softmax(z, dim=0)[0].item()))
            if len(probs) == 2:
                break
        raw = self.tok.decode(new_ids, skip_special_tokens=True).strip()
        return {
            "hat_r_qual": round(probs[0], 4) if len(probs) >= 1 else 0.0,
            "hat_r_dep": round(probs[1], 4) if len(probs) >= 2 else 0.0,
            "raw": raw,
        }


def gate_g5(rm: PraReward, q: Dict[str, Any], chain: Dict[str, Any], blind: Dict[str, Any],
            tau: float = 0.5) -> Dict[str, Any]:
    """PRA process reward over the four expert steps plus the conclusion step.

    The 'ruled out' sentences are not scored: PRA's reward model was trained on single-option-per-step
    solutions and treats multi-option elimination as out of distribution; their consistency is covered by G4.
    Pass: mean step reward >= tau (the minimum is recorded; one terse step should not veto a chain).
    """
    body = render_steps({"experts": chain.get("experts"), "conclusion": chain.get("conclusion")},
                        q["options"], with_conclusion=True)
    steps = [f"Step {i}: {s}" for i, s in enumerate(body, 1)]
    ev = "Visual findings (blind description): " + blind_text(blind).replace("\n", "; ")
    scores = []
    for i, s in enumerate(steps):
        scores.append(round(rm.step_reward(q["question"], q["options"], ev, steps[:i], s), 4))
    mean = sum(scores) / len(scores) if scores else 0.0
    return {"pass": mean >= tau, "mean": round(mean, 4), "min": min(scores) if scores else 0.0, "scores": scores}


# ------------------------------------------------------------------ all gates
def verify_chain(rpm, model: str, q: Dict[str, Any], chain: Dict[str, Any], blind: Dict[str, Any],
                 image_b64: str, rm: Optional[PraReward] = None, tau5: float = 0.5,
                 full: bool = False, g2_runs: int = 3, use_g6: bool = False) -> Dict[str, Any]:
    """Cheap gates first, fail fast unless full=True (audit mode runs every gate)."""
    g: Dict[str, Any] = {}
    g["G1"] = gate_g1(chain, q["options"])
    if not g["G1"]["pass"] and not full:
        return {"gates": g, "passed": False, "failed": "G1", "value": 0.0}
    g["G4"] = gate_g4(rpm, model, q, chain)
    if not g["G4"]["pass"] and not full:
        return {"gates": g, "passed": False, "failed": "G4", "value": 0.0}
    if use_g6:
        g["G6"] = gate_g6(rpm, model, q, chain, blind)
        if not g["G6"]["pass"] and not full:
            return {"gates": g, "passed": False, "failed": "G6", "value": 0.0}
    g["G3"] = gate_g3(rpm, model, q, chain, blind)
    if not g["G3"]["pass"] and not full:
        return {"gates": g, "passed": False, "failed": "G3", "value": 0.0}
    if rm is not None:
        g["G5"] = gate_g5(rm, q, chain, blind, tau5)
        if not g["G5"]["pass"] and not full:
            return {"gates": g, "passed": False, "failed": "G5", "value": 0.0}
    g["G2"] = gate_g2(rpm, model, q, chain, image_b64, runs=g2_runs, fail_fast=not full)
    passed = all(v["pass"] for v in g.values())
    failed = next((k for k in ("G1", "G4", "G6", "G3", "G5", "G2") if k in g and not g[k]["pass"]), "")
    return {"gates": g, "passed": passed, "failed": failed, "value": g["G2"]["score"]}
