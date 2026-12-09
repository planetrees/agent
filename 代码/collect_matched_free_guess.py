#!/usr/bin/env python3
"""Free-guess CoTs on the same questions as the answer-conditioned 72B casebook.

Samples up to --per_dataset traces from kb/scheme_c_72b (eval uids excluded),
re-reads each film with no gold in the prompt, then builds two equal-sized
question-only FAISS indexes:

  faiss_free          free-guess reasoning
  faiss_conditioned   the original answer-conditioned path for those same uids
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BRIDGE = Path(__file__).resolve().parent
sys.path.insert(0, str(BRIDGE.parent))
sys.path.insert(0, str(BRIDGE))

from build_free_guess_cot_bank import collect_free_guess, export_free_bank  # noqa: E402
from build_scheme_c_cot_bank import build_faiss, done_keys, load_eval_exclude_uids  # noqa: E402

COND_TRACES = BRIDGE / "kb" / "scheme_c_72b" / "answer_cot_traces.jsonl"
COND_BANK = BRIDGE / "kb" / "scheme_c_72b" / "cot_bank.jsonl"
DEFAULT_EMB = "/home/wtchen/ZJ/models/MedCPT-Query-Encoder"


def pick_traces(datasets: list[str], per: int, exclude: set[str]) -> list[dict]:
    picked: list[dict] = []
    counts = {d: 0 for d in datasets}
    with COND_TRACES.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ds = str(rec.get("dataset") or "")
            if ds not in counts or counts[ds] >= per:
                continue
            uid = str(rec.get("uid") or "")
            qid = str(rec.get("q_id") or "")
            if uid in exclude or qid in exclude:
                continue
            counts[ds] += 1
            picked.append(rec)
    print(f"[match] picked { {d: counts[d] for d in datasets} }", flush=True)
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--datasets", default="medx,slake,omnimedvqa")
    ap.add_argument("--per_dataset", type=int, default=80)
    ap.add_argument("--model", default="qwen2.5vl:72b")
    ap.add_argument("--emb_device", default="8")
    args = ap.parse_args()

    import run_pmc_vqa as rpm

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traces_path = out / "free_guess_traces.jsonl"
    free_bank = out / "cot_bank_free.jsonl"
    cond_bank = out / "cot_bank_conditioned.jsonl"
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    exclude = load_eval_exclude_uids()
    pool = pick_traces(datasets, args.per_dataset, exclude)
    done = done_keys(traces_path)

    n_new = 0
    with traces_path.open("a", encoding="utf-8") as fout:
        for i, q in enumerate(pool, 1):
            uid = str(q.get("uid") or "")
            if uid in done or str(q.get("q_id") or "") in done:
                continue
            print(f"[{i}/{len(pool)}] {q.get('dataset')} {uid}", flush=True)
            tr = collect_free_guess(rpm, q, model=args.model, temperature=0.3, max_tokens=1800)
            if not tr:
                continue
            fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
            fout.flush()
            n_new += 1
            print(f"  saved maj={tr['majority']} gold={tr.get('gold')} +{n_new}", flush=True)

    meta = export_free_bank(traces_path, free_bank, min_conf=0.0)
    print("[free bank]", json.dumps(meta), flush=True)

    free_uids = set()
    with free_bank.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                free_uids.add(json.loads(line).get("uid"))
    n_cond = 0
    with cond_bank.open("w", encoding="utf-8") as fout, COND_BANK.open(encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("doc_type") == "path" and rec.get("uid") in free_uids:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_cond += 1
    print(f"[conditioned bank] path docs={n_cond} matched uids={len(free_uids)}", flush=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.emb_device)
    print("[faiss] free", json.dumps(build_faiss(free_bank, out / "faiss_free", DEFAULT_EMB)), flush=True)
    print("[faiss] conditioned", json.dumps(build_faiss(cond_bank, out / "faiss_conditioned", DEFAULT_EMB)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
