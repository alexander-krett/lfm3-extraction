#!/usr/bin/env bash
#SBATCH --job-name=lfm3-convert-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"

SRC_DIR="${GPU_DATASET_DIR:-}"
if [[ -z "${SRC_DIR}" && -n "${UPSTREAM_JOB_ID:-}" ]]; then
  : "${CTRL_TARGET:?Set CTRL_TARGET (e.g. user@slurm-ctrl)}"
  : "${SLURM_SSH_KEY:?Set SLURM_SSH_KEY (path to SSH private key)}"
  SLURM_KNOWN_HOSTS="${SLURM_KNOWN_HOSTS:-${HOME}/.ssh/known_hosts}"
  SSH_CMD="ssh -i ${SLURM_SSH_KEY} -o UserKnownHostsFile=${SLURM_KNOWN_HOSTS} -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15"
  SRC_DIR="${PWD}/upstream_${UPSTREAM_JOB_ID}"
  mkdir -p "${SRC_DIR}/merged" "${SRC_DIR}/calibration" "${SRC_DIR}/splits"
  echo "Fetching train outputs from ${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/..."
  rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/merged/" "${SRC_DIR}/merged/"
  rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/calibration/" "${SRC_DIR}/calibration/"
  rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/splits/" "${SRC_DIR}/splits/" || true
  rsync -az -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/manifest.json" "${SRC_DIR}/manifest.json" || true
fi

[[ -n "${SRC_DIR}" && -d "${SRC_DIR}/merged" ]] || {
  echo "ERROR: Provide --dataset <name> or UPSTREAM_JOB_ID=<train_job_id>!" >&2
  exit 1
}

(cd "$SRC_DIR/merged" && sha256sum --check --quiet weights.sha256)
(cd "$SRC_DIR/calibration" && sha256sum --check --quiet calibration.sha256)
mkdir -p "${GPU_OUTPUT_DIR}/gguf" "${GPU_OUTPUT_DIR}/calibration"
rsync -a "${SRC_DIR}/calibration/" "${GPU_OUTPUT_DIR}/calibration/"
if [[ -d "${SRC_DIR}/splits" ]]; then
  mkdir -p "${GPU_OUTPUT_DIR}/splits"
  rsync -a "${SRC_DIR}/splits/" "${GPU_OUTPUT_DIR}/splits/"
fi
if [[ -f "${SRC_DIR}/manifest.json" ]]; then
  cp "${SRC_DIR}/manifest.json" "${GPU_OUTPUT_DIR}/train_manifest.json"
fi

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  export LLAMA_TOOLS_DIR=/scratch/tools/llama.cpp
  export LLAMA_BIN_DIR=/scratch/tools/llama.cpp/build/bin
  export PYTHON_BIN='${PY}'
  bash '${PWD}/convert_and_quantize.sh' \
    --mode convert \
    --model-dir '${SRC_DIR}/merged' \
    --gguf-dir '${GPU_OUTPUT_DIR}/gguf'
"

(cd "$GPU_OUTPUT_DIR/gguf" && find . -type f -name "*.gguf" -print0 | sort -z | xargs -0 sha256sum > models.sha256.tmp && mv models.sha256.tmp models.sha256)
