#!/usr/bin/env bash
#SBATCH --job-name=lfm3-preflight
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"
TMP_MERGED="/tmp/preflight_merged_${SLURM_JOB_ID}"
TMP_GGUF="/tmp/preflight_gguf_${SLURM_JOB_ID}"
trap 'rm -rf "${TMP_MERGED}" "${TMP_GGUF}"' EXIT

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/train_sft.py" \
  --preflight \
  --output-dir "${GPU_OUTPUT_DIR}" \
  --preflight-merged-dir "${TMP_MERGED}"

# Verify end-to-end LFM3 GGUF conversion, imatrix, quantization, and llama-server smoke test.
mkdir -p "${TMP_GGUF}"
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  export LLAMA_TOOLS_DIR=/scratch/tools/llama.cpp
  export LLAMA_BIN_DIR=/scratch/tools/llama.cpp/build/bin
  export PYTHON_BIN='${PY}'
  bash '${PWD}/convert_and_quantize.sh' \
    --mode all \
    --model-dir '${TMP_MERGED}' \
    --gguf-dir '${TMP_GGUF}' \
    --calib-file '${GPU_OUTPUT_DIR}/calibration/imatrix_calibration.txt' \
    --std-quants Q4_K_M \
    --imatrix-quants Q4_K_M \
    --chunks 10
  '${PY}' '${PWD}/verify_extraction.py' \
    --gguf-dir '${TMP_GGUF}' \
    --output-dir '${GPU_OUTPUT_DIR}/preflight_gguf_smoke' \
    --smoke \
    --dataset-n 0 \
    --configs F16,Q4_K_M-std,Q4_K_M-imatrix
"

echo "Preflight job ${SLURM_JOB_ID} passed! Outputs in ${GPU_OUTPUT_DIR}"
