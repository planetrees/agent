#!/usr/bin/env bash
# Serial 72B side experiments. One ollama holds qwen2.5vl:72b, so these must not overlap.
#   1. MedCorp text vs stored B1 films, plus films+textbook, on MedX / OmniMedVQA / SLAKE
#   2. HALT safety, 80 unanswerable + 80 answerable, casebook on, early-exit off
#   3. Free-guess vs answer-conditioned CoT on the same 80 questions per dataset
set -uo pipefail

BRIDGE="/home/wtchen/ZJ/ZJ/1/rcts_bridge"
BASE72="${BRIDGE}/results/proof/mm_tree_72b"
SIDE="${BRIDGE}/results/proof/side_three"
LOG="${SIDE}/run.log"
mkdir -p "$SIDE"

export OLLAMA_API_BASE="http://127.0.0.1:11435"
export MM_TREE_COT_FAISS="${BRIDGE}/kb/scheme_c_72b/faiss_path"
export MM_TREE_EARLY_EXIT=0
MODEL="qwen2.5vl:72b"

echo "[$(date '+%F %T')] side-three start" | tee -a "$LOG"

echo "[$(date '+%F %T')] === MedCorp ===" | tee -a "$LOG"
for ds in medx omnimedvqa slake; do
  echo "[$(date '+%F %T')] medcorp ${ds}" | tee -a "$LOG"
  python3 "${BRIDGE}/eval_medcorp_ablation.py" \
    --dataset "$ds" \
    --mm_tree_jsonl "${BASE72}/mm_tree_${ds}_vqa_sharded_coreset.jsonl" \
    --out_dir "${SIDE}/medcorp/${ds}" \
    --top_k 3 \
    --model "$MODEL" >>"$LOG" 2>&1
  echo "[$(date '+%F %T')] medcorp ${ds} exit=$?" | tee -a "$LOG"
done

echo "[$(date '+%F %T')] === HALT ===" | tee -a "$LOG"
MM_TREE_OUT="$BASE72" python3 "${BRIDGE}/eval_mm_tree.py" halt_safety \
  --n_halt 80 --n_norm 80 \
  --bank_scope sharded_coreset \
  --model "$MODEL" \
  --enc_device cuda:8 \
  --rm_device cuda:7 >>"$LOG" 2>&1
echo "[$(date '+%F %T')] halt exit=$?" | tee -a "$LOG"

echo "[$(date '+%F %T')] === free-guess collect ===" | tee -a "$LOG"
python3 "${BRIDGE}/collect_matched_free_guess.py" \
  --out_dir "${BRIDGE}/kb/free_guess_cot_72b" \
  --datasets medx,slake,omnimedvqa \
  --per_dataset 80 \
  --model "$MODEL" \
  --emb_device 8 >>"$LOG" 2>&1
echo "[$(date '+%F %T')] free-guess collect exit=$?" | tee -a "$LOG"

echo "[$(date '+%F %T')] === free vs conditioned eval ===" | tee -a "$LOG"
for kind in free conditioned; do
  for ds in medx omnimedvqa slake; do
    echo "[$(date '+%F %T')] cot ${kind} ${ds}" | tee -a "$LOG"
    python3 "${BRIDGE}/eval_scheme_c_cot_rag.py" \
      --dataset "$ds" \
      --mm_tree_jsonl "${BASE72}/mm_tree_${ds}_vqa_sharded_coreset.jsonl" \
      --faiss_dir "${BRIDGE}/kb/free_guess_cot_72b/faiss_${kind}" \
      --out_dir "${SIDE}/free_vs_cond/${kind}/${ds}" \
      --same_dataset_retrieval \
      --model "$MODEL" >>"$LOG" 2>&1
    echo "[$(date '+%F %T')] cot ${kind} ${ds} exit=$?" | tee -a "$LOG"
  done
done

echo "[$(date '+%F %T')] side-three finished" | tee -a "$LOG"
