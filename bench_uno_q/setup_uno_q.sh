#!/usr/bin/env bash
set -euo pipefail

# Provision llama.cpp b13638 (Vulkan arm64 + optional CPU fallback) and LFM3-1.7B
# target + DFlash2 / DSpark drafter GGUFs under ~/github/lfm3-bench on Arduino UNO Q.
# Does not touch /var/lib/docker or ~/github/uno-cpu-bench.

ROOT="${BENCH_ROOT:-$HOME/github/lfm3-bench}"
BIN_DIR="$ROOT/bin"
MODELS_DIR="$ROOT/models"
RESULTS_DIR="$ROOT/results"

mkdir -p "$BIN_DIR" "$MODELS_DIR" "$RESULTS_DIR/raw"

download_and_verify() {
    local url="$1"
    local dest="$2"
    local expected_bytes="$3"

    if [ -f "$dest" ]; then
        local actual_bytes
        actual_bytes=$(stat -c '%s' "$dest")
        if [ "$actual_bytes" -eq "$expected_bytes" ]; then
            echo "[ok] $(basename "$dest") already present ($actual_bytes bytes)"
            return 0
        fi
        echo "[resume] $(basename "$dest") is $actual_bytes bytes, expected $expected_bytes"
    fi

    echo "[dl] $(basename "$dest") ..."
    curl -fL --retry 3 --retry-delay 2 -C - -o "$dest" "$url"

    local final_bytes
    final_bytes=$(stat -c '%s' "$dest")
    if [ "$final_bytes" -ne "$expected_bytes" ]; then
        echo "[error] $(basename "$dest") size mismatch: got $final_bytes, expected $expected_bytes" >&2
        exit 1
    fi
    echo "[ok] $(basename "$dest") verified ($final_bytes bytes)"
}

extract_tarball() {
    local tarball="$1"
    local out_dir="$2"
    local marker="$out_dir/llama-server"
    if [ -x "$marker" ]; then
        echo "[ok] $out_dir already extracted"
        return 0
    fi
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    tar -xzf "$tarball" -C "$out_dir"
    # Handle archives that contain a single top-level directory
    if [ ! -x "$marker" ]; then
        local found
        found=$(find "$out_dir" -maxdepth 2 -type f -name llama-server | head -n 1 || true)
        if [ -n "$found" ]; then
            local inner_dir
            inner_dir=$(dirname "$found")
            mv "$inner_dir"/* "$out_dir"/
            rmdir "$inner_dir" 2>/dev/null || true
        fi
    fi
    chmod +x "$out_dir"/llama-* 2>/dev/null || true
    echo "[ok] Extracted to $out_dir"
}

echo "=== 1. Disk check ==="
df -h / "$HOME"

echo "=== 2. Download llama.cpp b13638 ==="
VK_TGZ="$BIN_DIR/llama-b13638-bin-ubuntu-vulkan-arm64.tar.gz"
VK_DIR="$BIN_DIR/llama-b13638-vulkan"
download_and_verify \
    "https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-vulkan-arm64.tar.gz" \
    "$VK_TGZ" \
    24925654
extract_tarball "$VK_TGZ" "$VK_DIR"

CPU_TGZ="$BIN_DIR/llama-b13638-bin-ubuntu-arm64.tar.gz"
CPU_DIR="$BIN_DIR/llama-b13638-cpu"
download_and_verify \
    "https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-arm64.tar.gz" \
    "$CPU_TGZ" \
    20244285
extract_tarball "$CPU_TGZ" "$CPU_DIR"

echo "=== 3. Probe binaries and Vulkan device ==="
{
    echo "### date"
    date -u +"%Y-%m-%dT%H:%M:%SZ"
    echo
    echo "### cpu binary --version"
    LD_LIBRARY_PATH="$CPU_DIR" "$CPU_DIR/llama-server" --version 2>&1 || true
    echo
    echo "### cpu binary spec types"
    LD_LIBRARY_PATH="$CPU_DIR" "$CPU_DIR/llama-server" --help 2>&1 | grep -iE "spec-type|spec-draft-n-max|ngld" || true
    echo
    echo "### vulkan binary ldd missing check"
    LD_LIBRARY_PATH="$VK_DIR" ldd "$VK_DIR/llama-server" 2>&1 | grep "not found" || echo "none"
    echo
    echo "### vulkan binary --version"
    LD_LIBRARY_PATH="$VK_DIR" "$VK_DIR/llama-server" --version 2>&1 || true
    echo
    echo "### vulkan binary --list-devices (unfiltered)"
    LD_LIBRARY_PATH="$VK_DIR" "$VK_DIR/llama-server" --list-devices 2>&1 || true
    echo
    echo "### vulkan binary --list-devices (GGML_VK_VISIBLE_DEVICES=0)"
    GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$VK_DIR" "$VK_DIR/llama-server" --list-devices 2>&1 || true
} | tee "$RESULTS_DIR/probe.txt"

echo "=== 4. Download GGUF models ==="
download_and_verify \
    "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf" \
    "$MODELS_DIR/LFM3-1.7B-QAD-Q4_0.gguf" \
    1049615680

download_and_verify \
    "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/main/LFM3-1.7B-DFlash2-Q4_0.gguf" \
    "$MODELS_DIR/LFM3-1.7B-DFlash2-Q4_0.gguf" \
    231948000

download_and_verify \
    "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/main/LFM3-1.7B-DFlash2-Q8_0.gguf" \
    "$MODELS_DIR/LFM3-1.7B-DFlash2-Q8_0.gguf" \
    368525024

download_and_verify \
    "https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF/resolve/main/LFM3-1.7B-DSpark-Q4_0.gguf" \
    "$MODELS_DIR/LFM3-1.7B-DSpark-Q4_0.gguf" \
    192662304

download_and_verify \
    "https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF/resolve/main/LFM3-1.7B-DSpark-Q8_0.gguf" \
    "$MODELS_DIR/LFM3-1.7B-DSpark-Q8_0.gguf" \
    356502304

echo "=== 5. Final disk usage ==="
du -sh "$BIN_DIR" "$MODELS_DIR"
df -h / "$HOME"
echo "[done] Provisioning complete."
