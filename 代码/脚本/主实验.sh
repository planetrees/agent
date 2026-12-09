#!/usr/bin/env bash
# Wave-1 only: main VQA table + report generation. Skips Wave3 (in-domain upper bound)
# and Wave4 (VQA-RAD 451) — those are appendix extras that cost ~22h and are not needed
# for the main claim. Resumes from whatever is already on disk.
#
# MM_TREE_EARLY_EXIT=1 skips B2/Bc/B3 when B1 already equals bare: provably equivalent
# under the unanimity gate (verified 546/546 on recorded rows), saves ~40% of calls.
set -uo pipefail

SCRIPT="/home/wtchen/ZJ/ZJ/1/rcts_bridge/eval_mm_tree.py"
BASE="/home/wtchen/ZJ/ZJ/1/rcts_bridge/results/proof/mm_tree_72b"
LOG="${BASE}/run_wave1.log"
mkdir -p "$BASE"

export OLLAMA_API_BASE="http://127.0.0.1:11435"
export MM_TREE_OUT="$BASE"
export MM_TREE_COT_FAISS="/home/wtchen/ZJ/ZJ/1/rcts_bridge/kb/scheme_c_72b/faiss_path"
export MM_TREE_EARLY_EXIT="${MM_TREE_EARLY_EXIT:-1}"

MODEL="${MODEL:-qwen2.5vl:72b}"
ENC_DEV="${ENC_DEV:-cuda:4}"
RM_DEV="${RM_DEV:-cuda:8}"

run_one() {
  local ds="$1" task="$2" n="$3"
  echo "[$(date '+%F %T')] === START ${ds} ${task} n=${n} ===" | tee -a "$LOG"
  python3 "$SCRIPT" run --dataset "$ds" --task "$task" --bank_scope sharded_coreset --n "$n" \
    --model "$MODEL" --enc_device "$ENC_DEV" --rm_device "$RM_DEV" 2>&1 | tee -a "$LOG"
  echo "[$(date '+%F %T')] === DONE  ${ds} ${task} ===" | tee -a "$LOG"
}

echo "[$(date '+%F %T')] Wave1-only run started (early_exit=${MM_TREE_EARLY_EXIT})" | tee -a "$LOG"

# Remaining VQA (completed ones exit immediately via done_uids)
run_one iuxray     vqa 150
run_one fairvlmed  vqa 150
run_one mimic_cxr  vqa 150

# Report generation (needed for the MR-RAG-aligned specialty table)
run_one iuxray     report 60
run_one fairvlmed  report 60
run_one mimic_cxr  report 60

echo "[$(date '+%F %T')] Wave1-only run finished" | tee -a "$LOG"
