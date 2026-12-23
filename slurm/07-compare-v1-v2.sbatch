#!/usr/bin/env bash
#SBATCH --job-name=lfm3-compare
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"

[[ -n "${UPSTREAM_V1_JOB:-}" && -n "${UPSTREAM_V2_JOB:-}" ]] || {
  echo "ERROR: Set UPSTREAM_V1_JOB and UPSTREAM_V2_JOB!" >&2
  exit 1
}

: "${CTRL_TARGET:?Set CTRL_TARGET (e.g. user@slurm-ctrl)}"
: "${SLURM_SSH_KEY:?Set SLURM_SSH_KEY (path to SSH private key)}"
SLURM_KNOWN_HOSTS="${SLURM_KNOWN_HOSTS:-${HOME}/.ssh/known_hosts}"
SSH_CMD="ssh -i ${SLURM_SSH_KEY} -o UserKnownHostsFile=${SLURM_KNOWN_HOSTS} -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15"

HF_DIR="$PWD/hf_${UPSTREAM_TRAIN_JOB:?}"
V1_DIR="${PWD}/eval_v1_${UPSTREAM_V1_JOB}"
V2_DIR="${PWD}/eval_v2_${UPSTREAM_V2_JOB}"
mkdir -p "$HF_DIR" "${V1_DIR}" "${V2_DIR}" "${GPU_OUTPUT_DIR}/comparison_report"

rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_V1_JOB}/eval_v1/" "${V1_DIR}/"
rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_V2_JOB}/eval_v2/" "${V2_DIR}/"

rsync -az --partial -e "${SSH_CMD}" "${CTRL_TARGET}:/srv/slurm/outputs/${UPSTREAM_TRAIN_JOB}/metrics/" "$HF_DIR/"
for stage in "$HF_DIR" "$V1_DIR" "$V2_DIR"; do
  (cd "$stage" && sha256sum --check --quiet scores.sha256)
done

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/07-compare-results.py" \
  --v2-hf-dir "$HF_DIR" \
  --v1-dir "${V1_DIR}" \
  --v2-dir "${V2_DIR}" \
  --output-dir "${GPU_OUTPUT_DIR}/comparison_report"
