#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python}"
cd "$ROOT"
if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run.sh train|eval llama2_7b|llama2_13b|llama3_8b [gpu] [--w_bits 4 --a_bits 4 --k_bits 4 --v_bits 4]" >&2
  exit 2
fi
ACTION=$1
KEY=$2
shift 2
export CUDA_VISIBLE_DEVICES=0
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
  export CUDA_VISIBLE_DEVICES=$1
  shift
fi
if [[ $ACTION == train && $# -gt 0 ]]; then
  echo "Bit settings apply to eval only" >&2
  exit 2
fi

W=4 A=4 K=4 V=4
if [[ $# == 1 && $1 == w* ]]; then
  case "$1" in
    w4a4kv4) ;;
    w4a4kv16) K=16 V=16 ;;
    w4a8kv16) A=8 K=16 V=16 ;;
    *) echo "Unknown precision: $1" >&2; exit 2 ;;
  esac
  shift
fi
while (( $# )); do
  [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
  case "$1" in
    --w_bits) W=$2 ;;
    --a_bits) A=$2 ;;
    --k_bits) K=$2 ;;
    --v_bits) V=$2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift 2
done
case "$W:$A:$K:$V" in
  4:4:4:4|4:4:16:16|4:8:16:16) BITS="w${W}a${A}kv${K}" ;;
  *) echo "Supported precisions: W4A4KV4, W4A4KV16, W4A8KV16" >&2; exit 2 ;;
esac
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-${HF_HOME}/modules}"
export DATASETS_DISABLE_LOCK="${DATASETS_DISABLE_LOCK:-1}"
export DARTQUANT_MMLU_DATASET_PATH="${DARTQUANT_MMLU_DATASET_PATH:-lukaemon/mmlu}"
export PYTHONPATH="${ROOT}/fake_quant:${ROOT}/calibrater${PYTHONPATH:+:${PYTHONPATH}}"

case "$KEY" in
  llama2_7b)
    MODEL=meta-llama/Llama-2-7b-hf
    V_LAMBDA=0.001 RANK=512 AQ=0.10 ROT=0 PPL_BATCH=1 LM_BATCH=8 ;;
  llama2_13b)
    MODEL=meta-llama/Llama-2-13b-hf
    V_LAMBDA=0.01 RANK=256 AQ=0.05 ROT=0 PPL_BATCH=1 LM_BATCH=2 ;;
  llama3_8b)
    MODEL=meta-llama/Meta-Llama-3-8B
    V_LAMBDA=0.10 RANK=256 AQ=0.03 ROT=0.001 PPL_BATCH=4 LM_BATCH=8 ;;
  *) echo "Unknown model: $KEY" >&2; exit 2 ;;
esac
R2_LOSS=(--loss_type aq)
if [[ $KEY == llama3_8b ]]; then
  R2_LOSS=(--loss_type gqa_aq --gqa_balance_lambda 0.03 --tail_tau 0.95 --tail_lambda 0.0)
fi

LOG_DIR="$ROOT/logs/$KEY"
DATA_ROOT="$ROOT/runs/$KEY"
TRAIN_ROOT="$DATA_ROOT/train_data/wikitext2_128samples/${MODEL##*/}"
ROT_ROOT="$DATA_ROOT/trained_rotation/wikitext2_128samples/${MODEL##*/}"
R1="$ROT_ROOT/r1/r1/r1.pt"
R2="$ROT_ROOT/r2/r2/r2.pt"
R4_DATA="$DATA_ROOT/r4_cache"
BASIS="$DATA_ROOT/basis"
R4="$DATA_ROOT/r4.pt"
mkdir -p "$LOG_DIR" "$DATA_ROOT" "$(dirname "$R1")" "$(dirname "$R2")"

stage() {
  local name=$1
  shift
  if [[ -f "$DATA_ROOT/$name.done" ]]; then
    echo "Skipping completed stage: $name"
    return
  fi
  echo "[$(date -Is)] $name"
  "$PYTHON" -u "$@" 2>&1 | tee "$LOG_DIR/$name.log"
  touch "$DATA_ROOT/$name.done"
}

if [[ $ACTION == train ]]; then
  stage cache_r1_r2 "calibrater/get_train_data.py" \
    --model "${MODEL}" --calib_dataset wikitext2 --nsamples 128 --seqlen 2048 \
    --seed 0 --r_path "${DATA_ROOT}/train_data"

  stage train_r1 "calibrater/train_R1_householder.py" \
    --model "${MODEL}" --calib_dataset wikitext2 --nsamples 128 --calib_sample 128 \
    --data_root "${DATA_ROOT}" --save_root "${DATA_ROOT}/trained_rotation" \
    --ep 20 --bsz 64 --mom 0.9 --optim adam --train_subset_size 0.1 \
    --accumulation_steps 1 --num_workers 8 --prefetch_factor 3 --lr 0.01 \
    --loss_type v_output_aware_quant_pref --global_loss_weight 1.0 \
    --pref_aq_lambda 1.0 --pref_scale_lambda 0.0 --pref_zero_lambda 0.0 \
    --pref_range_lambda 0.0 --pref_round_lambda 0.0 --v_lambda "$V_LAMBDA" \
    --v_tokens_per_sample 128 --v_max_q_samples_per_batch 16 \
    --base_mode hadamard --k 4 --init_type near_identity --near_identity_eps 0.001 \
    --eps 1e-6 --group_size -1 --aq_bits 4 --aq_asym --aq_clip_ratio 0.9 --seed 0 \
    --save_file_name r1

  stage train_r2 "calibrater/r2_base_qr.py" \
    --model "${MODEL}" --calib_dataset wikitext2 --nsamples 128 --calib_sample 128 \
    --r2_train_data_path "${TRAIN_ROOT}/r2_train" \
    --save_root "${DATA_ROOT}/trained_rotation" --save_file_name r2 \
    --ep 20 --bsz 64 --accumulation_steps 1 --lr 0.01 --mom 0.9 --optim adam \
    "${R2_LOSS[@]}" --param_type householder --base_mode hadamard --householder_k 4 \
    --init_type near_identity --near_identity_eps 0.001 --group_size 128 --aq_bits 4 \
    --aq_asym --aq_clip_ratio 0.9 --seed 0

  stage cache_r4 "calibrater/collect_r4_regenerated_w4a4_data.py" \
    --model "${MODEL}" --calib_dataset wikitext2 --nsamples 128 \
    --tokens_per_sample 128 --seqlen 2048 --a_clip_ratio 0.9 --seed 0 \
    --r1_path "${R1}" --r2_path "${R2}" --output_dir "${R4_DATA}"

  stage basis "calibrater/build_adaptive_pd_output_basis.py" \
    --model "${MODEL}" --calib_dataset wikitext2 --nsamples 128 \
    --r1_path "${R1}" --r2_path "${R2}" --energy_tau 0.90 \
    --rank_min 64 --rank_max "$RANK" --fixed_rank 0 \
    --save_dtype float16 --output_dir "${BASIS}"

  stage train_r4 "calibrater/train_adaptive_pd_output_householder.py" \
    --data_path "${R4_DATA}" --basis_path "${BASIS}" --save_path "${R4}" \
    --k 4 --ep 20 --bsz 4 --accumulation_steps 1 --lr 0.003 \
    --near_identity_eps 0.001 --bits 4 --group_size -1 --asym --clip_ratio 0.9 \
    --aq_lambda "$AQ" --output_lambda 1.0 --rotation_lambda "$ROT" \
    --seed 0
  exit 0
fi
[[ $ACTION == eval ]] || { echo "Choose train or eval" >&2; exit 2; }
for file in "$R1" "$R2" "$R4"; do
  [[ -s "$file" ]] || { echo "Missing $file; run train first" >&2; exit 1; }
done
case "${R4_BACKEND-fused}" in
  fused) evaluation=evaluate ;;
  eager) evaluation=evaluate_eager ;;
  *) echo "R4_BACKEND must be fused or eager" >&2; exit 2 ;;
esac
if [[ $BITS != w4a4kv4 ]]; then
  evaluation="${evaluation}_${BITS}"
fi
stage "$evaluation" "fake_quant/main_for_test.py" \
  --model "${MODEL}" --seed 0 --fuse_norm --use_r1 --r1_path "${R1}" \
  --use_r2 offline --r2_path "${R2}" --use_r3 --use_r4 --use_adaptive_r4 --adaptive_r4_path "${R4}" \
  --rotate_mode hadamard --w_groupsize 128 --w_clip --no-w_ft \
  --nsamples 128 --cal_dataset wikitext2 --percdamp 0.1 \
  --w_bits "$W" --a_bits "$A" --k_bits "$K" --v_bits "$V" \
  --a_groupsize -1 --a_clip_ratio 0.9 --k_groupsize 128 --v_groupsize 128 \
  --a_asym --k_asym --v_asym --o_per_head --distribute \
  --ppl_eval --ppl_eval_batch_size "$PPL_BATCH" --ppl_eval_dataset wikitext2 ptb c4 \
  --lm_eval --lm_eval_batch_size "$LM_BATCH" \
  --tasks piqa hellaswag arc_easy arc_challenge winogrande lambada_openai social_iqa openbookqa mmlu \
  --save_name "${KEY}_${BITS}_${R4_BACKEND-fused}"

"$PYTHON" scripts/check_results.py "$LOG_DIR/$evaluation.log" "$KEY" "$BITS" | tee "$LOG_DIR/comparison${evaluation#evaluate}.txt"
