#!/usr/bin/env bash
#SBATCH --job-name=lfm3-eval-v1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"
EVAL_DIR="${GPU_OUTPUT_DIR}/eval_v1"
V1_GGUF_CACHE="/scratch/hf-cache/v1_gguf"
DATASET_N="${DATASET_N:--1}"
RUN_HF="${RUN_HF:-1}"
CONFIGS="${CONFIGS:-}"
CONSTRAINED_QUANTS="${CONSTRAINED_QUANTS:-Q4_K_M}"

mkdir -p "${EVAL_DIR}" "${V1_GGUF_CACHE}"

# Restore cross-job resume state if staged via --dataset
if [[ -n "${GPU_DATASET_DIR:-}" && -d "${GPU_DATASET_DIR}/resume_state" ]]; then
  echo "Restoring v1 resume state from ${GPU_DATASET_DIR}/resume_state..."
  rsync -a "${GPU_DATASET_DIR}/resume_state/" "${EVAL_DIR}/"
elif [[ -n "${GPU_DATASET_DIR:-}" && -d "${GPU_DATASET_DIR}/eval_v1" ]]; then
  echo "Restoring v1 resume state from ${GPU_DATASET_DIR}/eval_v1..."
  rsync -a "${GPU_DATASET_DIR}/eval_v1/" "${EVAL_DIR}/"
elif [[ -n "${GPU_DATASET_DIR:-}" && -d "${GPU_DATASET_DIR}/predictions" ]]; then
  echo "Restoring v1 resume state from ${GPU_DATASET_DIR}..."
  rsync -a "${GPU_DATASET_DIR}/" "${EVAL_DIR}/"
fi

# Download pinned v1.0 GGUFs once into /scratch/hf-cache/v1_gguf
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="akrett/LFM3-1.7B-extraction-GGUF",
    revision="ac0e1af355fe0a3ebb3b0643fd5fab18f2240f11",
    allow_patterns=["*.gguf"],
    local_dir="/scratch/hf-cache/v1_gguf",
)
PY

if [[ "${RUN_HF}" == "1" ]]; then
  apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/eval_hf.py" \
    --model-id "akrett/LFM3-1.7B-extraction" \
    --revision "a26500406a4eaabc2e0f373a1e55fc83a42708a4" \
    --config-id "v1-HF-BF16" \
    --output-dir "${EVAL_DIR}" \
    --splits test test_unseen \
    --dataset-n "${DATASET_N}" \
    --resume
fi

EXTRA_ARGS=()
if [[ "$DATASET_N" == -1 ]]; then
  EXTRA_ARGS+=(--require-complete)
  CONFIGS="${CONFIGS:-F16,Q8_0,Q4_K_M,Q4_K_M+schema}"
fi
if [[ -n "${CONFIGS}" ]]; then
  EXTRA_ARGS+=(--configs "${CONFIGS}")
fi

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/verify_extraction.py" \
  --gguf-dir "${V1_GGUF_CACHE}" \
  --output-dir "${EVAL_DIR}" \
  --llama-server /scratch/tools/llama.cpp/build/bin/llama-server \
  --smoke \
  --splits test test_unseen \
  --dataset-n "${DATASET_N}" \
  --constrained-quants "${CONSTRAINED_QUANTS}" \
  --resume --retry-failed \
  "${EXTRA_ARGS[@]}"

(cd "$EVAL_DIR" && sha256sum predictions/*.jsonl manifest*.json summary.json > scores.sha256)
