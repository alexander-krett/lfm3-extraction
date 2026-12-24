#!/usr/bin/env bash
#SBATCH --job-name=lfm3-llama-spec
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

LLAMA_DIR="/scratch/tools/llama.cpp-spec"
LLAMA_REF="${LLAMA_REF:-b13638}"
SIF="/scratch/containers/rocm-pytorch.sif"
VENV_DIR="/scratch/envs/lfm3"

mkdir -p /scratch/tools "${GPU_OUTPUT_DIR}"

echo "Building llama.cpp (${LLAMA_REF}) side-by-side at ${LLAMA_DIR} for gfx1201..."
if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  rm -rf "${LLAMA_DIR}"
  git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi
git -C "${LLAMA_DIR}" fetch --tags --force
git -C "${LLAMA_DIR}" checkout "${LLAMA_REF}"

{
  echo '### commit'
  git -C "${LLAMA_DIR}" rev-parse HEAD
  echo
} > "${GPU_OUTPUT_DIR}/llama_spec_probe.txt"

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  export PATH='${VENV_DIR}/bin:'\"\$PATH\"
  HIP_PATH=\"\$(hipconfig -p)\"
  ROCM_CMAKE_PATHS=\"\$(find /usr/local/lib/python3.12/dist-packages -maxdepth 3 -name cmake -type d | paste -sd ';' -)\"
  rm -rf '${LLAMA_DIR}/build/tools/ui'
  cmake -S '${LLAMA_DIR}' -B '${LLAMA_DIR}/build' -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=\"\${ROCM_CMAKE_PATHS};\${HIP_PATH}\" \
    -DGGML_HIP=ON \
    -DAMDGPU_TARGETS=gfx1201 \
    -DCMAKE_C_COMPILER=\"\${HIP_PATH}/llvm/bin/clang\" \
    -DCMAKE_CXX_COMPILER=\"\${HIP_PATH}/llvm/bin/clang++\" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF
  cmake --build '${LLAMA_DIR}/build' --target llama-server llama-bench llama-quantize llama-imatrix -j 12
  {
    echo '### llama-server --version'
    LD_LIBRARY_PATH='${LLAMA_DIR}/build/bin' '${LLAMA_DIR}/build/bin/llama-server' --version 2>&1 || true
    echo
    echo '### llama-server spec flags'
    LD_LIBRARY_PATH='${LLAMA_DIR}/build/bin' '${LLAMA_DIR}/build/bin/llama-server' --help 2>&1 | grep -iE 'spec-type|spec-draft-n-max|ngld' || true
    echo
    echo '### llama-bench --version'
    LD_LIBRARY_PATH='${LLAMA_DIR}/build/bin' '${LLAMA_DIR}/build/bin/llama-bench' --version 2>&1 || true
  } >> '${GPU_OUTPUT_DIR}/llama_spec_probe.txt'
  cat '${GPU_OUTPUT_DIR}/llama_spec_probe.txt'
  '${VENV_DIR}/bin/python' -m unittest discover -s '${PWD}/tests' -v
"

echo "Side-by-side llama.cpp-spec (${LLAMA_REF}) ready at ${LLAMA_DIR}/build/bin"
