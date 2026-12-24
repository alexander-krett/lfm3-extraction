# LFM3-1.7B DFlash2 vs DSpark Benchmark Results (Arduino UNO Q)

- Target: `LFM3-1.7B-QAD-Q4_0.gguf` | `ctx=2048` | `threads=4` | `max_tokens=128` | `temp=0` (greedy) | `reasoning=off`
- Prompts: prose
- Vulkan binary: `/home/arduino/github/lfm3-bench/bin/llama-b13638-vulkan/llama-server` | CPU binary: `/home/arduino/github/lfm3-bench/bin/llama-b13638-cpu/llama-server`

| Config | Backend | Status | Decode t/s | vs `base_cpu` | vs `base_gpu` | Prompt t/s | Draft Acc | Peak RSS (MiB) | Exact Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `base_cpu` | `cpu` | ok | 4.84 | 1.00x | - | 13.95 | - | 1910 | prose:Y |
| `base_gpu` | `gpu` | failed | - | - | - | - | - | 416 | Prompt 'prose' failed: Remote end closed connectio |
| `dflash2_q4_dg` | `draft-gpu` | failed | - | - | - | - | - | 521 | Prompt 'prose' failed: HTTP Error 500: Internal Se |

## Per-Prompt Breakdown

| Config | Prompt | Decode t/s | Prompt t/s | Tokens | Draft Acc | Wall (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_cpu` | `prose` | 4.84 | 13.95 | 128 | - | 28.413 |
