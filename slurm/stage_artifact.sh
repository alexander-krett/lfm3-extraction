#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: stage_artifact.sh --job-id <ID> --name <DATASET_NAME> [--include <subpath>...] \
         [--extra-job-id <ID2> --extra-include <subpath>...] [--overwrite]

Creates an immutable artifact bundle under /srv/slurm/datasets/<DATASET_NAME>/
from /srv/slurm/outputs/<ID>/ so downstream gpu-submit --dataset <DATASET_NAME>
jobs receive complete inputs (including cross-job resume state).
EOF
  exit 2
}

JOB_ID=""
NAME=""
OVERWRITE=0
INCLUDES=()
EXTRA_JOB_ID=""
EXTRA_INCLUDES=()

while (( $# > 0 )); do
  case "$1" in
    --job-id) JOB_ID="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --include)
      shift
      while (( $# > 0 )) && [[ "$1" != --* ]]; do
        INCLUDES+=("$1")
        shift
      done
      ;;
    --extra-job-id) EXTRA_JOB_ID="${2:?}"; shift 2 ;;
    --extra-include)
      shift
      while (( $# > 0 )) && [[ "$1" != --* ]]; do
        EXTRA_INCLUDES+=("$1")
        shift
      done
      ;;
    -h|--help) usage ;;
    *) echo "Unknown argument: $1" >&2; usage ;;
  esac
done

[[ -n "${JOB_ID}" && -n "${NAME}" ]] || usage

SRC_BASE="/srv/slurm/outputs/${JOB_ID}"
[[ -d "${SRC_BASE}" ]] || { echo "Output directory not found: ${SRC_BASE}" >&2; exit 1; }

DST_DIR="/srv/slurm/datasets/${NAME}"
if [[ -e "${DST_DIR}" ]]; then
  if (( OVERWRITE == 1 )); then
    rm -rf "${DST_DIR}"
  else
    echo "Refusing to overwrite existing immutable dataset dir: ${DST_DIR} (pass --overwrite or use a new --name)" >&2
    exit 1
  fi
fi

mkdir -p "${DST_DIR}"

copy_subpaths() {
  local base="$1"
  local dest="$2"
  shift 2
  local items=("$@")
  if (( ${#items[@]} == 0 )); then
    rsync -a "${base}/" "${dest}/"
    return
  fi
  for item in "${items[@]}"; do
    local src="${base}/${item}"
    if [[ ! -e "${src}" ]]; then
      echo "Missing expected artifact subpath: ${src}" >&2
      exit 1
    fi
    if [[ -d "${src}" ]]; then
      mkdir -p "${dest}/${item}"
      rsync -a "${src}/" "${dest}/${item}/"
    else
      mkdir -p "$(dirname "${dest}/${item}")"
      rsync -a "${src}" "${dest}/${item}"
    fi
  done
}

copy_subpaths "${SRC_BASE}" "${DST_DIR}" "${INCLUDES[@]}"

if [[ -n "${EXTRA_JOB_ID}" ]]; then
  EXTRA_BASE="/srv/slurm/outputs/${EXTRA_JOB_ID}"
  [[ -d "${EXTRA_BASE}" ]] || { echo "Extra output directory not found: ${EXTRA_BASE}" >&2; exit 1; }
  RESUME_DEST="${DST_DIR}/resume_state"
  mkdir -p "${RESUME_DEST}"
  # The evaluation scripts read predictions and manifests directly under resume_state.
  if [[ ${#EXTRA_INCLUDES[@]} == 1 && "${EXTRA_INCLUDES[0]:-}" =~ ^eval_v[12]$ ]]; then
    copy_subpaths "${EXTRA_BASE}/${EXTRA_INCLUDES[0]}" "${RESUME_DEST}"
  else
    copy_subpaths "${EXTRA_BASE}" "${RESUME_DEST}" "${EXTRA_INCLUDES[@]}"
  fi
fi

echo "Staged artifact bundle at ${DST_DIR}:"
ls -la "${DST_DIR}"
