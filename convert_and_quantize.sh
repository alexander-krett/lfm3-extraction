#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${ROOT_DIR}/LFM3-1.7B-extraction-merged"
GGUF_DIR="${ROOT_DIR}/gguf"
CALIB_FILE=""
IMATRIX_FILE=""
MODE="all"
STD_QUANTS="Q8_0,Q4_K_M,Q3_K_M,Q2_K"
IMATRIX_QUANTS="Q6_K,Q5_K_M,Q4_K_M,IQ4_XS,Q3_K_M,IQ3_M,Q2_K"
CTX_SIZE=4096
BATCH_SIZE=512
CHUNKS=100
NGL=99

usage() {
  cat <<'EOF'
Usage: convert_and_quantize.sh [options]

Options:
  --mode <all|convert|imatrix|quantize>   Pipeline stage to run (default: all)
  --model-dir <path>                      Merged Hugging Face model directory
  --gguf-dir <path>                       Output GGUF directory
  --calib-file <path>                     Stratified calibration text file for llama-imatrix
  --imatrix-file <path>                   Output/input imatrix.dat path (default: <gguf-dir>/imatrix.dat)
  --std-quants <csv>                      Uncalibrated control quants (default: Q8_0,Q4_K_M,Q3_K_M,Q2_K)
  --imatrix-quants <csv>                  Imatrix-calibrated quants (default: Q6_K,Q5_K_M,Q4_K_M,IQ4_XS,Q3_K_M,IQ3_M,Q2_K)
  --ctx-size <n>                          Context size for llama-imatrix (default: 4096)
  --chunks <n>                            Max chunks for llama-imatrix, 0=all (default: 100)
  --ngl <n>                               GPU layers for llama-imatrix (default: 99)
EOF
  exit 2
}

while (( $# > 0 )); do
  case "$1" in
    --mode) MODE="${2:?}"; shift 2 ;;
    --model-dir) MODEL_DIR="${2:?}"; shift 2 ;;
    --gguf-dir) GGUF_DIR="${2:?}"; shift 2 ;;
    --calib-file) CALIB_FILE="${2:?}"; shift 2 ;;
    --imatrix-file) IMATRIX_FILE="${2:?}"; shift 2 ;;
    --std-quants) STD_QUANTS="${2:?}"; shift 2 ;;
    --imatrix-quants) IMATRIX_QUANTS="${2:?}"; shift 2 ;;
    --ctx-size) CTX_SIZE="${2:?}"; shift 2 ;;
    --chunks) CHUNKS="${2:?}"; shift 2 ;;
    --ngl) NGL="${2:?}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "Unknown option: $1" >&2; usage ;;
  esac
done

IMATRIX_FILE="${IMATRIX_FILE:-${GGUF_DIR}/imatrix.dat}"

for quants in "${STD_QUANTS}" "${IMATRIX_QUANTS}"; do
  if [[ -n "$(tr ',' '\n' <<< "$quants" | sort | uniq -d)" ]]; then
    echo "Duplicate quantization destination: $quants" >&2
    exit 1
  fi
done

# Locate Python environment (Slurm /scratch venv -> local .venv -> system python3).
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  for cand in /scratch/envs/lfm3/bin/python "${ROOT_DIR}/.venv/bin/python" "$(command -v python3 || true)"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      PYTHON_BIN="${cand}"
      break
    fi
  done
fi
[[ -n "${PYTHON_BIN}" ]] || { echo "No usable python interpreter found." >&2; exit 1; }

# Locate llama.cpp converter & binaries (pinned /scratch/tools -> local tools -> PATH -> Homebrew).
TOOLS_DIR="${LLAMA_TOOLS_DIR:-}"
if [[ -z "${TOOLS_DIR}" ]]; then
  for cand in /scratch/tools/llama.cpp "${ROOT_DIR}/tools/llama.cpp"; do
    if [[ -f "${cand}/convert_hf_to_gguf.py" ]]; then
      TOOLS_DIR="${cand}"
      break
    fi
  done
fi

LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-}"
if [[ -z "${LLAMA_BIN_DIR}" ]]; then
  for cand in /scratch/tools/llama.cpp/build/bin /opt/homebrew/bin; do
    if [[ -x "${cand}/llama-quantize" ]]; then
      LLAMA_BIN_DIR="${cand}"
      break
    fi
  done
  if [[ -z "${LLAMA_BIN_DIR}" ]] && command -v llama-quantize >/dev/null 2>&1; then
    LLAMA_BIN_DIR="$(dirname "$(command -v llama-quantize)")"
  fi
fi

mkdir -p "${GGUF_DIR}/f16"
F16_GGUF="${GGUF_DIR}/f16/LFM3-1.7B-extraction-F16.gguf"

run_convert() {
  [[ -d "${MODEL_DIR}" ]] || { echo "Missing merged model directory: ${MODEL_DIR}" >&2; exit 1; }
  [[ -n "${TOOLS_DIR}" && -f "${TOOLS_DIR}/convert_hf_to_gguf.py" ]] || {
    echo "Missing convert_hf_to_gguf.py in ${TOOLS_DIR:-<none>}" >&2
    exit 1
  }
  if [[ ! -f "${F16_GGUF}" ]]; then
    echo "Converting HF checkpoint ${MODEL_DIR} -> ${F16_GGUF}..."
    PYTHONPATH="${TOOLS_DIR}/gguf-py:${PYTHONPATH:-}" "${PYTHON_BIN}" \
      "${TOOLS_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
      --outfile "${F16_GGUF}" \
      --outtype f16
  else
    echo "Reusing existing ${F16_GGUF}"
  fi
}

run_imatrix() {
  [[ -f "${F16_GGUF}" ]] || { echo "Missing F16 GGUF: ${F16_GGUF}" >&2; exit 1; }
  [[ -n "${CALIB_FILE}" && -f "${CALIB_FILE}" ]] || { echo "Missing calibration file: ${CALIB_FILE}" >&2; exit 1; }
  local imatrix_bin="${LLAMA_BIN_DIR}/llama-imatrix"
  [[ -x "${imatrix_bin}" ]] || { echo "Missing llama-imatrix binary at ${imatrix_bin}" >&2; exit 1; }

  local log_path="${GGUF_DIR}/imatrix.log"
  local args=(
    -m "${F16_GGUF}"
    -f "${CALIB_FILE}"
    -ngl "${NGL}"
    -c "${CTX_SIZE}"
    -b "${BATCH_SIZE}"
    -o "${IMATRIX_FILE}"
  )
  if (( CHUNKS > 0 )); then
    args+=(--chunks "${CHUNKS}")
  fi

  echo "Running llama-imatrix -> ${IMATRIX_FILE}..."
  "${imatrix_bin}" "${args[@]}" 2>&1 | tee "${log_path}"

  local calib_sha
  calib_sha="$(sha256sum "${CALIB_FILE}" | awk '{print $1}')"
  "${PYTHON_BIN}" - "${log_path}" "${IMATRIX_FILE}" "${CALIB_FILE}" "${calib_sha}" "${GGUF_DIR}/imatrix_report.json" <<'PY'
import json, re, sys
from pathlib import Path

log_text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
imatrix_path, calib_path, calib_sha, out_path = sys.argv[2:6]
chunks = re.findall(r"chunk\s+(\d+)\s*/\s*(\d+)", log_text, flags=re.IGNORECASE)
tokens = re.findall(r"(\d+)\s+tokens", log_text, flags=re.IGNORECASE)
report = {
    "imatrix_file": imatrix_path,
    "imatrix_bytes": Path(imatrix_path).stat().st_size if Path(imatrix_path).is_file() else 0,
    "calibration_file": calib_path,
    "calibration_sha256": calib_sha,
    "last_chunk_match": chunks[-1] if chunks else None,
    "token_mentions": tokens[-5:] if tokens else [],
}
Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
print("Saved imatrix report:", json.dumps(report))
PY
}

run_quantize() {
  [[ -f "${F16_GGUF}" ]] || { echo "Missing F16 GGUF: ${F16_GGUF}" >&2; exit 1; }
  local quant_bin="${LLAMA_BIN_DIR}/llama-quantize"
  [[ -x "${quant_bin}" ]] || { echo "Missing llama-quantize binary at ${quant_bin}" >&2; exit 1; }

  # Uncalibrated control quants
  if [[ -n "${STD_QUANTS}" ]]; then
    IFS=',' read -ra std_arr <<< "${STD_QUANTS}"
    for q in "${std_arr[@]}"; do
      q="${q// /}"
      [[ -n "${q}" ]] || continue
      local suffix="-std"
      if [[ "${q}" == "Q8_0" ]]; then
        suffix=""
      fi
      local out_dir="${GGUF_DIR}/std/${q}"
      local out_file="${out_dir}/LFM3-1.7B-extraction-${q}${suffix}.gguf"
      mkdir -p "${out_dir}"
      if [[ ! -f "${out_file}" ]]; then
        echo "Quantizing (std) F16 -> ${q} (${out_file})..."
        "${quant_bin}" "${F16_GGUF}" "${out_file}" "${q}"
      else
        echo "Reusing existing ${out_file}"
      fi
    done
  fi

  # Imatrix-calibrated quants
  if [[ -n "${IMATRIX_QUANTS}" ]]; then
    [[ -f "${IMATRIX_FILE}" ]] || { echo "Missing imatrix file: ${IMATRIX_FILE}" >&2; exit 1; }
    IFS=',' read -ra imat_arr <<< "${IMATRIX_QUANTS}"
    for q in "${imat_arr[@]}"; do
      q="${q// /}"
      [[ -n "${q}" ]] || continue
      local out_dir="${GGUF_DIR}/imatrix/${q}"
      local out_file="${out_dir}/LFM3-1.7B-extraction-${q}-imatrix.gguf"
      mkdir -p "${out_dir}"
      if [[ ! -f "${out_file}" ]]; then
        echo "Quantizing (imatrix) F16 -> ${q} (${out_file})..."
        "${quant_bin}" --imatrix "${IMATRIX_FILE}" "${F16_GGUF}" "${out_file}" "${q}"
      else
        echo "Reusing existing ${out_file}"
      fi
    done
  fi
}

case "${MODE}" in
  all)
    run_convert
    if [[ -n "${CALIB_FILE}" ]]; then
      run_imatrix
    fi
    run_quantize
    ;;
  convert)
    run_convert
    ;;
  imatrix)
    run_imatrix
    ;;
  quantize)
    run_quantize
    ;;
  *)
    echo "Invalid --mode: ${MODE}" >&2
    usage
    ;;
esac

echo "GGUF artifacts under ${GGUF_DIR}:"
find "${GGUF_DIR}" -name "*.gguf" | sort | xargs -r ls -lh
