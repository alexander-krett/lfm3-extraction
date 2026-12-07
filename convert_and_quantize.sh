#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${ROOT_DIR}/LFM3-1.7B-extraction-merged"
GGUF_DIR="${ROOT_DIR}/gguf"
TOOLS_DIR="${ROOT_DIR}/tools/llama.cpp"
LLAMA_TAG="v1.0.0"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing .venv python at ${PYTHON_BIN}. Run: uv sync --python 3.12" >&2
  exit 1
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Missing merged model directory: ${MODEL_DIR}" >&2
  exit 1
fi

mkdir -p "${GGUF_DIR}" "${TOOLS_DIR}"

if [[ ! -f "${TOOLS_DIR}/convert_hf_to_gguf.py" || ! -d "${TOOLS_DIR}/conversion" ]]; then
  echo "Fetching llama.cpp converter (tag ${LLAMA_TAG})..."
  TMP_TGZ="$(mktemp /tmp/llama-cpp-XXXXXX.tar.gz)"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/${LLAMA_TAG}.tar.gz" -o "${TMP_TGZ}"
  TOP_DIR="$(tar -tzf "${TMP_TGZ}" | head -n 1 | cut -d/ -f1)"
  tar -xzf "${TMP_TGZ}" -C "${TOOLS_DIR}" --strip-components=1 \
    "${TOP_DIR}/convert_hf_to_gguf.py" \
    "${TOP_DIR}/conversion" \
    "${TOP_DIR}/gguf-py"
  rm -f "${TMP_TGZ}"
fi

mkdir -p "${GGUF_DIR}/f16" "${GGUF_DIR}/Q8_0" "${GGUF_DIR}/Q4_K_M"

F16_GGUF="${GGUF_DIR}/f16/LFM3-1.7B-extraction-f16.gguf"
Q8_GGUF="${GGUF_DIR}/Q8_0/LFM3-1.7B-extraction-Q8_0.gguf"
Q4_GGUF="${GGUF_DIR}/Q4_K_M/LFM3-1.7B-extraction-Q4_K_M.gguf"

if [[ ! -f "${F16_GGUF}" ]]; then
  echo "Converting HuggingFace checkpoint to F16 GGUF..."
  PYTHONPATH="${TOOLS_DIR}/gguf-py:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    "${TOOLS_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
    --outfile "${F16_GGUF}" \
    --outtype f16
else
  echo "Reusing existing ${F16_GGUF}"
fi

if [[ ! -f "${Q4_GGUF}" ]]; then
  echo "Quantizing F16 -> Q4_K_M..."
  /opt/homebrew/bin/llama-quantize "${F16_GGUF}" "${Q4_GGUF}" Q4_K_M
else
  echo "Reusing existing ${Q4_GGUF}"
fi

if [[ ! -f "${Q8_GGUF}" ]]; then
  echo "Quantizing F16 -> Q8_0..."
  /opt/homebrew/bin/llama-quantize "${F16_GGUF}" "${Q8_GGUF}" Q8_0
else
  echo "Reusing existing ${Q8_GGUF}"
fi

echo "Done! Generated GGUF files:"
find "${GGUF_DIR}" -maxdepth 2 -name "*.gguf" -exec ls -lh {} +
