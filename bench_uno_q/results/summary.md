# LFM3-1.7B DFlash2 vs DSpark Benchmark Results (Arduino UNO Q)

- Target: `LFM3-1.7B-QAD-Q4_0.gguf` | `ctx=2048` | `threads=4` | `max_tokens=128` | `temp=0` (greedy) | `reasoning=off`
- Prompts: prose, json
- Vulkan binary: `/home/arduino/github/lfm3-bench/bin/llama-b13638-vulkan/llama-server` | CPU binary: `/home/arduino/github/lfm3-bench/bin/llama-b13638-cpu/llama-server`

| Config | Backend | Status | Decode t/s | vs `base_cpu` | vs `base_gpu` | Prompt t/s | Draft Acc | Peak RSS (MiB) | Exact Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `base_cpu` | `cpu` | ok | 4.52 | 1.00x | - | 14.53 | - | 1971 | prose:Y, json:Y |
| `base_gpu` | `gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dflash2_q4_cpu` | `cpu` | ok | 2.02 | 0.45x | - | 14.09 | 181/1023 (17.7%) | 2472 | prose:Y, json:Y |
| `dflash2_q4_dg` | `draft-gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dflash2_q4_gpu` | `gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dflash2_q8_cpu` | `cpu` | ok | 2.12 | 0.47x | - | 13.96 | 182/1015 (17.9%) | 2604 | prose:Y, json:Y |
| `dflash2_q8_dg` | `draft-gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dflash2_q8_gpu` | `gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dspark_q4_cpu` | `cpu` | ok | 2.17 | 0.48x | - | 14.00 | 167/746 (22.4%) | 2425 | prose:Y, json:Y |
| `dspark_q4_dg` | `draft-gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dspark_q4_gpu` | `gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dspark_q8_cpu` | `cpu` | ok | 2.15 | 0.48x | - | 14.00 | 168/734 (22.9%) | 2630 | prose:Y, json:Y |
| `dspark_q8_dg` | `draft-gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |
| `dspark_q8_gpu` | `gpu` | skipped | - | - | - | - | - | - | GPU/Vulkan disabled or unavailable |

## Per-Prompt Breakdown

| Config | Prompt | Decode t/s | Prompt t/s | Tokens | Draft Acc | Wall (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_cpu` | `prose` | 4.8 | 14.53 | 128 | - | 30.276 |
| `base_cpu` | `json` | 4.24 | 14.53 | 128 | - | 63.028 |
| `dflash2_q4_cpu` | `prose` | 0.73 | 13.77 | 128 | 65/868 (7.5%) | 178.803 |
| `dflash2_q4_cpu` | `json` | 3.31 | 14.41 | 128 | 116/155 (74.8%) | 71.643 |
| `dflash2_q8_cpu` | `prose` | 0.7 | 13.63 | 128 | 65/867 (7.5%) | 185.168 |
| `dflash2_q8_cpu` | `json` | 3.54 | 14.3 | 128 | 117/148 (79.0%) | 69.446 |
| `dspark_q4_cpu` | `prose` | 0.92 | 13.76 | 128 | 55/612 (9.0%) | 142.615 |
| `dspark_q4_cpu` | `json` | 3.42 | 14.23 | 128 | 112/134 (83.6%) | 70.823 |
| `dspark_q8_cpu` | `prose` | 0.92 | 13.7 | 128 | 57/594 (9.6%) | 142.309 |
| `dspark_q8_cpu` | `json` | 3.38 | 14.31 | 128 | 111/140 (79.3%) | 71.117 |
