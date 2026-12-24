# Arduino UNO Q LFM3-1.7B Benchmarks

Source-of-truth scripts and synced summary results kept in `bench_uno_q/`. Heavy binaries (`llama.cpp b13638`) and GGUF weights (~2.25 GiB) live only on `<user>@<uno-q-host>:~/github/lfm3-bench/`.

## Sync & Provision on Arduino UNO Q

```bash
scp bench_uno_q/setup_uno_q.sh bench_uno_q/run_bench.py bench_uno_q/run_ngram_bench.py bench_uno_q/ngram_prompts.json <user>@<uno-q-host>:~/github/lfm3-bench/
ssh <user>@<uno-q-host> 'chmod +x ~/github/lfm3-bench/setup_uno_q.sh && ~/github/lfm3-bench/setup_uno_q.sh'
```

## Experiments Run (base `LiquidAI/LFM3-1.7B-QAD-Q4_0.gguf`, `llama.cpp 1.2.0-dev b13638`)

1. **Vulkan smoke test (`run_bench.py --mode smoke`):** `Turnip Adreno 702` dropped prefill to `0.26–0.74 t/s` and hit `ggml_vulkan: device lost on Vulkan0` on both full GPU (`-ngl 99`) and draft-only (`-ngld 99`) modes. See [`results/smoke_summary.md`](results/smoke_summary.md).
2. **OpenCL / Hexagon probe (`llama-b13638-bin-linux-arm64-snapdragon.tar.gz`):** `RUSTICL_ENABLE=freedreno` exposed `FD702`, which `ggml_opencl` dropped as `unsupported GPU 'FD702'`; Hexagon failed to load `libcdsprpc.so`. See [`results/opencl_probe.txt`](results/opencl_probe.txt).
3. **DFlash2 vs DSpark CPU sweep (`run_bench.py --mode full --skip-gpu`):** `base_cpu` won at **4.52 t/s avg** (`4.80` prose, `4.24` JSON, `1971 MiB` RSS). Neural drafters scored **0.45×–0.48×** avg despite **75–84%** acceptance on JSON extraction, and raised peak RSS to `2425–2630 MiB`. See [`results/summary.md`](results/summary.md).
4. **Zero-cost n-gram sweep (`run_ngram_bench.py` + `ngram_prompts.json`):** Tested `ngram-simple` (`m=4`, `m=8`), `ngram-map-k` (`m=8`), and `ngram-cache` (`m=8`) on neutral prose plus real `LiquidAI/structured-extraction` `test_unseen` rows `1` (`sub_1`) and `9` (`sub_2`). `base_cpu` still won overall (**4.11 t/s avg** vs `2.81–3.35 t/s`), proving small-batch verify (`~176–218 ms` per rejected token) on Kryo-V2 nearly equals single-token decode (`220–261 ms/tok`). See [`results/ngram_summary.md`](results/ngram_summary.md).

## Re-run Commands

```bash
# DFlash2 / DSpark CPU sweep
ssh <user>@<uno-q-host> 'setsid -f python3 -u ~/github/lfm3-bench/run_bench.py --mode full --skip-gpu </dev/null >~/github/lfm3-bench/results/bench.log 2>&1'

# Zero-cost n-gram sweep
ssh <user>@<uno-q-host> 'setsid -f python3 -u ~/github/lfm3-bench/run_ngram_bench.py --req-timeout 300 </dev/null >~/github/lfm3-bench/results/ngram_bench.log 2>&1'
```

## Notes

- All GPU runs pin `GGML_VK_VISIBLE_DEVICES=0` so `ggml-vulkan` targets `Turnip Adreno (TM) 702` instead of `llvmpipe`.
- Nothing is written to `/` (`1.9 GiB` free) or `/var/lib/docker`.
