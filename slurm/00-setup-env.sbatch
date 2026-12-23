#!/usr/bin/env bash
#SBATCH --job-name=lfm3-setup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -euo pipefail

VENV_DIR="/scratch/envs/lfm3"
LLAMA_DIR="/scratch/tools/llama.cpp"
LLAMA_COMMIT="b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
SIF="/scratch/containers/rocm-pytorch.sif"

echo "Setting up /scratch/envs/lfm3 on $(hostname)..."
mkdir -p /scratch/envs /scratch/tools "${GPU_OUTPUT_DIR}"

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  if [[ ! -x '${VENV_DIR}/bin/pip' ]]; then
    rm -rf '${VENV_DIR}'
    python3 -m venv --without-pip --system-site-packages '${VENV_DIR}'
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    '${VENV_DIR}/bin/python' /tmp/get-pip.py
    rm -f /tmp/get-pip.py
  fi
  '${VENV_DIR}/bin/pip' install -c '${PWD}/requirements-slurm.lock.txt' -r '${PWD}/requirements-slurm.txt'
  '${VENV_DIR}/bin/python' -c '
import torch, transformers, trl, peft, datasets, accelerate, jsonschema, scipy, gguf
print(\"torch:\", torch.__version__, \"hip:\", torch.version.hip)
assert torch.__version__ == \"2.15.0+rocm10.2.0\", f\"Container ROCm PyTorch overwritten: {torch.__version__}\"
assert torch.cuda.is_available(), \"GPU not visible under ROCm\"
assert torch.cuda.is_bf16_supported(including_emulation=False), \"bf16 not supported\"
print(\"Device:\", torch.cuda.get_device_name(0), \"bf16=True\")
print(\"transformers:\", transformers.__version__, \"trl:\", trl.__version__, \"peft:\", peft.__version__)
'
  '${VENV_DIR}/bin/python' -m unittest discover -s '${PWD}/tests' -v
  '${VENV_DIR}/bin/pip' freeze > '${GPU_OUTPUT_DIR}/requirements-slurm.lock.txt'
"

echo "Building llama.cpp (${LLAMA_COMMIT}) with HIP for gfx1201..."
if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  rm -rf "${LLAMA_DIR}"
  git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi
git -C "${LLAMA_DIR}" fetch --tags --force
git -C "${LLAMA_DIR}" checkout "${LLAMA_COMMIT}"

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
  cmake --build '${LLAMA_DIR}/build' --target llama-server llama-quantize llama-imatrix -j 12
  '${LLAMA_DIR}/build/bin/llama-server' --version
  '${LLAMA_DIR}/build/bin/llama-quantize' --help | head -n 5
  '${LLAMA_DIR}/build/bin/llama-imatrix' --help | head -n 5
"

echo "Setup complete! Lockfile saved to ${GPU_OUTPUT_DIR}/requirements-slurm.lock.txt"
