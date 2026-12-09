#!/usr/bin/env bash
# PathVQA official test, closed Yes/No only (3362).
# Same 72B unanimity-gate setup as the main table. Does not touch mm_tree_72b or the 32B tree.
set -uo pipefail

BRIDGE="/home/wtchen/ZJ/ZJ/1/rcts_bridge"
OUT="${BRIDGE}/results/proof/mm_tree_72b_pathvqa_closed"
LOG="${OUT}/run.log"
mkdir -p "$OUT"

export OLLAMA_API_BASE="http://127.0.0.1:11435"
export MM_TREE_OUT="$OUT"
export MM_TREE_COT_FAISS="${BRIDGE}/kb/scheme_c_72b/faiss_path"
export MM_TREE_EARLY_EXIT=1
export PATHVQA_USE_OFFICIAL_TEST=1
export PATHVQA_CLOSED_ONLY=1

python3 - << 'PY'
import json
from pathlib import Path
official = Path("/home/wtchen/ZJ/ZJ/1/PathVQA/pathvqa_test.jsonl")
img_root = Path("/home/wtchen/ZJ/ZJ/1/PathVQA")
closed = set()
missing = 0
for line in official.open():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("answer_type") != "closed":
        continue
    closed.add(r["uid"])
    ip = img_root / r["image_path"]
    if not ip.exists():
        missing += 1
        if missing <= 3:
            print(f"missing image {ip}")
if missing:
    raise SystemExit(f"official closed images missing: {missing}")
src = Path("/home/wtchen/ZJ/ZJ/1/rcts_bridge/results/proof/mm_tree_72b/mm_tree_pathvqa_vqa_sharded_coreset.jsonl")
dst = Path("/home/wtchen/ZJ/ZJ/1/rcts_bridge/results/proof/mm_tree_72b_pathvqa_closed/mm_tree_pathvqa_vqa_sharded_coreset.jsonl")
if dst.exists() and dst.stat().st_size > 0:
    print(f"keep existing {dst} lines={sum(1 for _ in dst.open())}")
else:
    rows = []
    for line in src.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("uid") in closed and r.get("answer_type") == "closed" and r.get("bare"):
            rows.append(r)
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"seeded {len(rows)} prior 72B closed rows; official closed={len(closed)}")
PY

echo "[$(date '+%F %T')] PathVQA official closed start" | tee -a "$LOG"
python3 "${BRIDGE}/eval_mm_tree.py" run \
  --dataset pathvqa --task vqa --bank_scope sharded_coreset --n 0 \
  --model qwen2.5vl:72b \
  --enc_device cuda:8 --rm_device cuda:7 >>"$LOG" 2>&1
echo "[$(date '+%F %T')] run exit=$?" | tee -a "$LOG"
python3 "${BRIDGE}/eval_mm_tree.py" report >>"$LOG" 2>&1 || true
echo "[$(date '+%F %T')] PathVQA official closed finished" | tee -a "$LOG"
