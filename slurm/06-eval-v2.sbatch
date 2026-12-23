#!/usr/bin/env bash
#SBATCH --job-name=lfm3-eval-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"
EVAL_DIR="${GPU_OUTPUT_DIR}/eval_v2"
DATASET_N="${DATASET_N:--1}"
CONFIGS="${CONFIGS:-}"
CONSTRAINED_QUANTS="${CONSTRAINED_QUANTS:-Q4_K_M-imatrix,IQ4_XS-imatrix,Q3_K_M-imatrix,IQ3_M-imatrix}"

SRC_DIR="${GPU_DATASET_DIR:-}"
if [[ -z "${SRC_DIR}" && -n "${UPSTREAM_JOB_ID:-}" ]]; then
  : "${CTRL_TARGET:?Set CTRL_TARGET (e.g. user@slurm-ctrl)}"
  : "${SLURM_SSH_KEY:?Set SLURM_SSH_KEY (path to SSH private key)}"
  SLURM_KNOWN_HOSTS="${SLURM_KNOWN_HOSTS:-${HOME}/.ssh/known_hosts}"
  SSH_CMD="ssh -i ${SLURM_SSH_KEY} -o UserKnownHostsFile=${SLURM_KNOWN_HOSTS} -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15"
  SRC_DIR="${PWD}/upstream_${UPSTREAM_JOB_ID}"
  mkdir -p "${SRC_DIR}/gguf"
  echo "Fetching quantized GGUFs from ${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/gguf/..."
  rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_JOB_ID}/gguf/" "${SRC_DIR}/gguf/"
fi

[[ -n "${SRC_DIR}" && -d "${SRC_DIR}/gguf" ]] || {
  echo "ERROR: Provide --dataset <name> or UPSTREAM_JOB_ID=<quant_job_id>!" >&2
  exit 1
}

(cd "$SRC_DIR/gguf" && sha256sum --check --quiet models.sha256)
mkdir -p "${EVAL_DIR}"
if [[ -d "${SRC_DIR}/resume_state" ]]; then
  echo "Restoring v2 resume state from ${SRC_DIR}/resume_state..."
  rsync -a "${SRC_DIR}/resume_state/" "${EVAL_DIR}/"
fi

EXTRA_ARGS=()
if [[ "$DATASET_N" == -1 ]]; then
  EXTRA_ARGS+=(--require-complete)
  CONFIGS="${CONFIGS:-F16,Q8_0,Q4_K_M-std,Q3_K_M-std,Q2_K-std,Q6_K-imatrix,Q5_K_M-imatrix,Q4_K_M-imatrix,IQ4_XS-imatrix,Q3_K_M-imatrix,IQ3_M-imatrix,Q2_K-imatrix,Q4_K_M-imatrix+schema,IQ4_XS-imatrix+schema,Q3_K_M-imatrix+schema,IQ3_M-imatrix+schema}"
fi
if [[ -n "${CONFIGS}" ]]; then
  EXTRA_ARGS+=(--configs "${CONFIGS}")
fi

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/verify_extraction.py" \
  --gguf-dir "${SRC_DIR}/gguf" \
  --output-dir "${EVAL_DIR}" \
  --llama-server /scratch/tools/llama.cpp/build/bin/llama-server \
  --smoke \
  --splits test test_unseen \
  --dataset-n "${DATASET_N}" \
  --constrained-quants "${CONSTRAINED_QUANTS}" \
  --resume --retry-failed \
  "${EXTRA_ARGS[@]}"

(cd "$EVAL_DIR" && sha256sum predictions/*.jsonl manifest*.json summary.json > scores.sha256)
