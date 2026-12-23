#!/usr/bin/env bash
#SBATCH --job-name=lfm3-quant-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"
STD_QUANTS="${STD_QUANTS:-Q8_0,Q4_K_M,Q3_K_M,Q2_K}"
IMATRIX_QUANTS="${IMATRIX_QUANTS:-Q6_K,Q5_K_M,Q4_K_M,IQ4_XS,Q3_K_M,IQ3_M,Q2_K}"
CHUNKS="${CHUNKS:-100}"

SRC_DIR="${GPU_DATASET_DIR:-}"
if [[ -z "${SRC_DIR}" && -n "${UPSTREAM_JOB_ID:-}" ]]; then
  : "${CTRL_TARGET:?Set CTRL_TARGET (e.g. user@slurm-ctrl)}"
  : "${SLURM_SSH_KEY:?Set SLURM_SSH_KEY (path to SSH private key)}"
  SLURM_KNOWN_HOSTS="${SLURM_KNOWN_HOSTS:-${HOME}/.ssh/known_hosts}"
  SSH_CMD="ssh -i ${SLURM_SSH_KEY} -o UserKnownHostsFile=${SLURM_KNOWN_HOSTS} -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15"
  SRC_DIR="${PWD}/upstream_${UPSTREAM_JOB_ID}"
  mkdir -p "${SRC_DIR}/gguf" "${SRC_DIR}/calibration"
  echo "Fetching F16 + calibration from ${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/..."
  rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/gguf/" "${SRC_DIR}/gguf/"
  rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/calibration/" "${SRC_DIR}/calibration/"
fi

[[ -n "${SRC_DIR}" && -d "${SRC_DIR}/gguf/f16" && -f "${SRC_DIR}/calibration/imatrix_calibration.txt" ]] || {
  echo "ERROR: Provide --dataset <name> or UPSTREAM_JOB_ID=<convert_job_id>!" >&2
  exit 1
}

(cd "$SRC_DIR/gguf" && sha256sum --check --quiet models.sha256)
(cd "$SRC_DIR/calibration" && sha256sum --check --quiet calibration.sha256)
mkdir -p "${GPU_OUTPUT_DIR}/gguf" "${GPU_OUTPUT_DIR}/calibration"
rsync -a "${SRC_DIR}/gguf/" "${GPU_OUTPUT_DIR}/gguf/"
rsync -a "${SRC_DIR}/calibration/" "${GPU_OUTPUT_DIR}/calibration/"

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  export LLAMA_TOOLS_DIR=/scratch/tools/llama.cpp
  export LLAMA_BIN_DIR=/scratch/tools/llama.cpp/build/bin
  export PYTHON_BIN='${PY}'
  bash '${PWD}/convert_and_quantize.sh' \
    --mode imatrix \
    --gguf-dir '${GPU_OUTPUT_DIR}/gguf' \
    --calib-file '${GPU_OUTPUT_DIR}/calibration/imatrix_calibration.txt' \
    --chunks '${CHUNKS}'
  bash '${PWD}/convert_and_quantize.sh' \
    --mode quantize \
    --gguf-dir '${GPU_OUTPUT_DIR}/gguf' \
    --std-quants '${STD_QUANTS}' \
    --imatrix-quants '${IMATRIX_QUANTS}'
"

(cd "$GPU_OUTPUT_DIR/gguf" && find . -type f -name "*.gguf" -print0 | sort -z | xargs -0 sha256sum > models.sha256.tmp && mv models.sha256.tmp models.sha256)
