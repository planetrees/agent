#!/usr/bin/env python3
"""Proof that reliable reasoning chains help VQA (E1 audit, E2 dose-response, E3 controls).

All queries are TRAINING-POOL questions (disjoint from the 4x99 eval set), leave-one-out: a query's
own chain is excluded from retrieval. Retrieval = MedCPT query-encoder FAISS (20) -> Cross-Encoder
rerank (3). Conditions (same 3 neighbours unless stated, 32B, T=0, letter-free formatting):
  bare  original answer (cached from the utility run when available)
  A     reliable chains (blind slots + 4 role steps + exclusion + conclusion)
  B     legacy chains of the same neighbours (old answer-conditioned text, no verification)
  C     random reliable chains (relevance control)
  D     A with the conclusion replaced by a wrong option's text (does the model copy the label?)
  E     question + conclusion only, no reasoning (is the reasoning contributing beyond the label?)
  F     blind slots + conclusion, no reasoning steps
Commands: run | report | audit
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BRIDGE = Path(__file__).resolve().parent
ROOT = BRIDGE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BRIDGE))

from build_cot_faiss import CotFaissRetriever  # noqa: E402
from chain_construct import load_image  # noqa: E402
from offline_collect_cot_bank import options_block  # noqa: E402
from online_rerank import build_reliable_bank, read_jsonl  # noqa: E402
from rcts_variants import CrossReranker, answer_text_of, format_cot_context_letterfree, scrub_letters  # noqa: E402
from run_full_rcts_answer_cot import (  # noqa: E402
    allowed_letters,
    call_vlm,
    prompt_answer_with_cot,
    prompt_bare,
    question_only_text,
)
from smoke_failure_mechanism import candidates  # noqa: E402

RELIABLE = BRIDGE / "results/reliable"
OUT = BRIDGE / "results/proof"
ALL_STATUS = ("verified", "repaired", "knowledge_only")
CONDS = ["A", "B", "C", "D", "E", "F"]
STATUS_RANK = {"verified": 0, "repaired": 1, "knowledge_only": 2}


def ctx_answer_only(hits: List[Dict[str, Any]]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        o = h.get("options") or {}
        parts.append(f"### Reference Case {i}\nQuestion: {scrub_letters((h.get('question') or '')[:240], o)}\n"
                     f"Reference Conclusion: {answer_text_of(h)}")
    return "\n\n".join(parts)


def ctx_slots_only(hits: List[Dict[str, Any]]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        o = h.get("options") or {}
        slots = ((h.get("blind") or {}).get("slots") or {})
        sl = "; ".join(f"{k}: {v}" for k, v in slots.items())
        parts.append(f"### Reference Case {i}\nQuestion: {scrub_letters((h.get('question') or '')[:240], o)}\n"
                     f"Observed findings: {sl}\nReference Conclusion: {answer_text_of(h)}")
    return "\n\n".join(parts)


def ctx_conclusion_plus(hits: List[Dict[str, Any]], mode: str) -> str:
    """G: conclusion + the clinical (decisive) step; H: conclusion + the exclusion step."""
    parts = []
    for i, h in enumerate(hits, 1):
        o = h.get("options") or {}
        rounds = h.get("rounds") or []
        want = "clinical" if mode == "G" else "exclude"
        txt = next((r.get("text", "") for r in rounds if r.get("role") == want), "")
        parts.append(f"### Reference Case {i}\nQuestion: {scrub_letters((h.get('question') or '')[:240], o)}\n"
                     f"Key reasoning: {scrub_letters(txt[:320], o)}\nReference Conclusion: {answer_text_of(h)}")
    return "\n\n".join(parts)


def wrong_conclusion(h: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    opts = h.get("options") or {}
    gold = str(h.get("gold") or h.get("answer") or "")
    cands = [v for k, v in opts.items() if k != gold and str(v).strip()]
    if not cands:
        return h
    return {**h, "answer_text": rng.choice(cands)}


def bank_dir_for(ds: str) -> Path:
    return RELIABLE / f"bank_pilot_{ds}"


def cmd_run(args) -> None:
    import run_pmc_vqa as rpm

    ds = args.dataset
    chains = read_jsonl(RELIABLE / f"chains_{ds}_pool.jsonl")
    chains = [c for c in chains if c.get("status") in ALL_STATUS][: args.n]
    legacy = {r["uid"]: r for r in read_jsonl(BRIDGE / f"results/pool/traces_{ds}.jsonl")}
    bd = bank_dir_for(ds)
    tr_file = RELIABLE / f"chains_{ds}_pool.jsonl"
    if not (bd / "faiss_path").exists() or args.rebuild_bank:
        print(build_reliable_bank([tr_file], bd, ALL_STATUS), flush=True)
    retriever = CotFaissRetriever(bd / "faiss_path")
    reranker = CrossReranker()
    util = {r["uid"]: r for r in read_jsonl(BRIDGE / f"results/pool/bank_pool_v1/utility_queries_{ds}.jsonl")}
    good_pool = [c for c in chains if c["status"] in ("verified", "repaired")]
    out = OUT / (f"cond_extra_{ds}.jsonl" if args.extra else f"cond_{ds}.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["uid"] for r in read_jsonl(out)}
    todo = [c for c in chains if c["uid"] not in done]
    print(f"[{ds}] queries={len(chains)} todo={len(todo)} good_bank={len(good_pool)}", flush=True)
    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            q = {k: c[k] for k in ("uid", "q_id", "dataset", "image_path", "question", "options", "gold", "answer_text")}
            rng = random.Random(hash(q["uid"]) & 0xFFFF)
            try:
                img = load_image(rpm, q)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {q['uid']}: {exc}", flush=True)
                continue
            opts_txt = options_block(q["options"])
            letters = allowed_letters(q["options"], q["gold"])
            valid = set(letters.split("|"))

            def ask(block: str) -> str:
                a, _ = call_vlm(rpm, prompt_answer_with_cot(q["question"], opts_txt, block, letters), img,
                                args.model, 0.0, 600, valid)
                return a

            if q["uid"] in util:
                bare = util[q["uid"]]["bare"]
            else:
                bare, _ = call_vlm(rpm, prompt_bare(q["question"], opts_txt, letters), img, args.model, 0.0, 600, valid)
            pool = candidates(retriever, q, args.cand_k)
            hits = reranker.rerank(question_only_text(q["question"], q["options"]), pool, args.top_k)
            if not hits:
                continue
            hits_legacy = [{**legacy[h["uid"]], "sim": h["sim"]} for h in hits if h["uid"] in legacy]
            hit_ids = {h["uid"] for h in hits} | {q["uid"]}
            others = [g for g in good_pool if g["uid"] not in hit_ids]
            rnd = [{**g, "sim": 0.0} for g in rng.sample(others, min(args.top_k, len(others)))]
            if args.extra:
                row = {"uid": q["uid"], "dataset": ds, "gold": q["gold"], "bare": bare,
                       "hit_uids": [h["uid"] for h in hits], "hit_ce": [round(h["ce"], 3) for h in hits],
                       "G": ask(ctx_conclusion_plus(hits, "G")), "H": ask(ctx_conclusion_plus(hits, "H"))}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue
            row = {
                "uid": q["uid"], "dataset": ds, "gold": q["gold"], "bare": bare,
                "hit_uids": [h["uid"] for h in hits], "hit_status": [h.get("status") for h in hits],
                "hit_ce": [round(h["ce"], 3) for h in hits], "own_status": c["status"],
                "A": ask(format_cot_context_letterfree(hits)),
                "B": ask(format_cot_context_letterfree(hits_legacy)) if hits_legacy else "",
                "C": ask(format_cot_context_letterfree(rnd)) if rnd else "",
                "D": ask(format_cot_context_letterfree([wrong_conclusion(h, rng) for h in hits])),
                "E": ask(ctx_answer_only(hits)),
                "F": ask(ctx_slots_only(hits)),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 5 == 0:
                print(f"  {i}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}min", flush=True)


# ------------------------------------------------------------------ statistics
def exact_mcnemar(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(diffs: List[int], iters: int = 10000, seed: int = 0) -> List[float]:
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return [round(ms[int(0.025 * iters)], 4), round(ms[int(0.975 * iters)], 4)]


def compare(rows: List[Dict[str, Any]], a: str, b: str) -> Dict[str, Any]:
    sub = [r for r in rows if r.get(a) and (b == "bare" or r.get(b))]
    d = [int(r[a] == r["gold"]) - int(r[b] == r["gold"]) for r in sub]
    w, l = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
    return {"n": len(sub), "acc_a": round(sum(1 for r in sub if r[a] == r["gold"]) / max(1, len(sub)), 4),
            "acc_b": round(sum(1 for r in sub if r[b] == r["gold"]) / max(1, len(sub)), 4),
            "wins": w, "losses": l, "delta": round(sum(d) / max(1, len(d)), 4),
            "p_mcnemar": round(exact_mcnemar(w, l), 4), "ci95": boot_ci(d)}


def cmd_report(args) -> None:
    rows: List[Dict[str, Any]] = []
    per_ds: Dict[str, List[Dict[str, Any]]] = {}
    for ds in args.datasets:
        seen, r = set(), []
        for x in read_jsonl(OUT / f"cond_{ds}.jsonl"):  # a query may be logged twice if two runs overlapped
            if x["uid"] not in seen:
                seen.add(x["uid"])
                r.append(x)
        per_ds[ds] = r
        rows += r
    lines = ["# Proof experiments: reliable chains vs controls (training-pool leave-one-out, 32B)", ""]
    summary: Dict[str, Any] = {}
    groups = {**per_ds, "POOLED": rows}
    lines.append("## E3 controls (paired vs bare; delta = accuracy change)")
    lines.append("")
    for name, sub in groups.items():
        if not sub:
            continue
        lines.append(f"### {name} (n={len(sub)}, bare acc={sum(1 for r in sub if r['bare']==r['gold'])/len(sub):.3f})")
        summary[name] = {}
        for cnd in CONDS:
            s = compare(sub, cnd, "bare")
            summary[name][f"{cnd}_vs_bare"] = s
            lines.append(f"- {cnd}: acc={s['acc_a']:.3f} delta={s['delta']:+.3f} wins/losses=+{s['wins']}/-{s['losses']} "
                         f"p={s['p_mcnemar']} CI95={s['ci95']}")
        for a, b in (("A", "C"), ("A", "B"), ("A", "E"), ("A", "D"), ("A", "F")):
            s = compare(sub, a, b)
            summary[name][f"{a}_vs_{b}"] = s
            lines.append(f"- {a} vs {b}: delta={s['delta']:+.3f} wins/losses=+{s['wins']}/-{s['losses']} p={s['p_mcnemar']}")
        lines.append("")
    # extra diagnostics G/H joined to the main rows
    extra: Dict[str, Dict[str, Any]] = {}
    for ds in args.datasets:
        for x in read_jsonl(OUT / f"cond_extra_{ds}.jsonl"):
            extra[x["uid"]] = x
    if extra:
        lines.append("## Extra diagnostics (G = conclusion + decisive clinical step, H = conclusion + exclusion step)")
        lines.append("")
        for name, sub in groups.items():
            joined = [{**r, "G": extra[r["uid"]]["G"], "H": extra[r["uid"]]["H"]} for r in sub if r["uid"] in extra]
            if not joined:
                continue
            for cnd in ("G", "H"):
                s_ = compare(joined, cnd, "bare")
                se = compare(joined, cnd, "E")
                summary.setdefault(name, {})[f"{cnd}_vs_bare"] = s_
                lines.append(f"- {name} {cnd}: n={s_['n']} acc={s_['acc_a']:.3f} delta vs bare={s_['delta']:+.3f} "
                             f"(p={s_['p_mcnemar']}); vs E: delta={se['delta']:+.3f} (+{se['wins']}/-{se['losses']}, p={se['p_mcnemar']})")
        lines.append("")
    # E2: dose-response on reliability of the retrieved chains and on retrieval relevance
    lines.append("## E2 dose-response (A minus bare)")
    lines.append("")
    def dose(sub, key, buckets):
        out = []
        for lab, f in buckets:
            b = [r for r in sub if f(r)]
            if not b:
                continue
            d = [int(r["A"] == r["gold"]) - int(r["bare"] == r["gold"]) for r in b]
            out.append((lab, len(b), sum(d) / len(d)))
        return out
    for name, sub in groups.items():
        if not sub:
            continue
        lines.append(f"### {name}")
        rel = dose(sub, "status", [
            ("all neighbours verified/repaired", lambda r: all(s in ("verified", "repaired") for s in r["hit_status"])),
            ("some neighbour knowledge_only", lambda r: any(s == "knowledge_only" for s in r["hit_status"])),
        ])
        ces = sorted(r["hit_ce"][0] for r in sub)
        t1, t2 = ces[len(ces) // 3], ces[2 * len(ces) // 3]
        relv = dose(sub, "ce", [
            (f"top CE low (<{t1:.1f})", lambda r: r["hit_ce"][0] < t1),
            (f"top CE mid", lambda r: t1 <= r["hit_ce"][0] < t2),
            (f"top CE high (>={t2:.1f})", lambda r: r["hit_ce"][0] >= t2),
        ])
        for lab, n, dl in rel + relv:
            lines.append(f"- {lab}: n={n}, delta={dl:+.3f}")
        summary[name]["dose"] = {lab: {"n": n, "delta": dl} for lab, n, dl in rel + relv}
        lines.append("")
    # E4 criteria
    pooled = summary.get("POOLED", {})
    a, c, d = pooled.get("A_vs_bare", {}), pooled.get("C_vs_bare", {}), pooled.get("D_vs_bare", {})
    ac = pooled.get("A_vs_C", {})
    crit = {
        "A_significantly_above_bare": bool(a) and a["delta"] > 0 and a["p_mcnemar"] < 0.05,
        "random_chain_not_above_bare": bool(c) and (c["delta"] <= 0 or c["p_mcnemar"] >= 0.05),
        "wrong_conclusion_not_above_bare": bool(d) and (d["delta"] <= 0 or d["p_mcnemar"] >= 0.05),
        "A_above_random": bool(ac) and ac["delta"] > 0,
    }
    crit["E4_pass"] = all(crit.values())
    lines += ["## E4 criteria (pooled)", ""] + [f"- {k}: {v}" for k, v in crit.items()]
    summary["E4"] = crit
    (OUT / "PROOF_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "PROOF_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines))


# ------------------------------------------------------------------ E1 audit of legacy chains
def cmd_audit(args) -> None:
    import run_pmc_vqa as rpm
    from reward import ROLES, PraReward, verify_chain

    ds = args.dataset
    recs = {r["uid"]: r for r in read_jsonl(RELIABLE / f"chains_{ds}_pool.jsonl")}
    legacy = [r for r in read_jsonl(BRIDGE / f"results/pool/traces_{ds}.jsonl") if r["uid"] in recs][: args.n]
    out = OUT / f"audit_{ds}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["uid"] for r in read_jsonl(out)}
    rm = None if args.no_pra else PraReward()
    print(f"[audit {ds}] legacy chains={len(legacy)} todo={len([r for r in legacy if r['uid'] not in done])}", flush=True)
    with out.open("a", encoding="utf-8") as f:
        for r in legacy:
            if r["uid"] in done:
                continue
            q = {k: r[k] for k in ("uid", "q_id", "dataset", "image_path", "question", "options", "gold", "answer_text")}
            experts = {rd["role"]: rd["text"] for rd in r["rounds"]}
            chain = {"experts": {k: experts.get(k, "") for k in ROLES}, "excludes": {},
                     "conclusion": q.get("answer_text") or ""}
            # legacy chain texts are shown as written (letters included), so G1 measures the old format
            blind = recs[r["uid"]].get("blind") or {"slots": {}}
            try:
                img = load_image(rpm, q)
            except Exception:  # noqa: BLE001
                continue
            res = verify_chain(rpm, args.model, q, chain, blind, img, rm, full=True)
            f.write(json.dumps({"uid": r["uid"], "dataset": ds, "passed": res["passed"], "failed": res["failed"],
                                "gates": {k: {kk: vv for kk, vv in v.items() if kk != "scores"}
                                          for k, v in res["gates"].items()}}, ensure_ascii=False) + "\n")
            f.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "audit"])
    ap.add_argument("--dataset", default="omnimedvqa")
    ap.add_argument("--datasets", nargs="*", default=["omnimedvqa", "pmcvqa"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="qwen2.5vl:32b")
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--cand_k", type=int, default=20)
    ap.add_argument("--rebuild_bank", action="store_true")
    ap.add_argument("--no_pra", action="store_true")
    ap.add_argument("--extra", action="store_true", help="extra diagnostic conditions G/H")
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "audit": cmd_audit}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
