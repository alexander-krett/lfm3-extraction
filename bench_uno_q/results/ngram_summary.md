# LFM3-1.7B N-Gram Speculative Decoding Results (Arduino UNO Q)

- Target: `LFM3-1.7B-QAD-Q4_0.gguf` | `ctx=2048` | `threads=4` | `temp=0` (greedy) | `reasoning=off`
- Prompts: prose, sub_1, sub_2 (`sub_1`/`sub_2` from `LiquidAI/structured-extraction` `test_unseen`)

| Config | Spec Type | Status | Avg Decode t/s | vs `base_cpu` | Prompt t/s | Draft Acc | Peak RSS (MiB) | Exact Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `base_cpu` | `none` | ok | 4.11 | 1.00x | 14.13 | - | 1965 | prose:Y, sub_1:Y, sub_2:Y |
| `ngram_simple_m4` | `ngram-simple` | ok | 3.35 | 0.82x | 14.40 | 113/313 (36.1%) | 1987 | prose:Y, sub_1:Y, sub_2:Y |
| `ngram_simple_m8` | `ngram-simple` | ok | 2.90 | 0.71x | 14.45 | 124/544 (22.8%) | 1990 | prose:Y, sub_1:Y, sub_2:Y |
| `ngram_map_k_m8` | `ngram-map-k` | ok | 3.31 | 0.81x | 14.46 | 107/335 (31.9%) | 1993 | prose:Y, sub_1:Y, sub_2:Y |
| `ngram_cache_m8` | `ngram-cache` | ok | 2.81 | 0.68x | 14.53 | 175/588 (29.8%) | 1994 | prose:Y, sub_1:Y, sub_2:Y |

## Per-Prompt Breakdown

| Config | Prompt | Decode t/s | vs `base_cpu` | Prompt t/s | Tokens | Draft Acc | Mean Len | Valid JSON | Wall (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `base_cpu` | `prose` | 4.53 | 1.00x | 14.0 | 128 | - | - | - | 31.953 |
| `base_cpu` | `sub_1` | 3.97 | 1.00x | 14.23 | 162 | - | - | Y | 108.258 |
| `base_cpu` | `sub_2` | 3.83 | 1.00x | 14.16 | 192 | - | - | N | 105.561 |
| `ngram_simple_m4` | `prose` | 4.62 | 1.02x | 14.42 | 128 | 7/12 (58.3%) | - | - | 31.332 |
| `ngram_simple_m4` | `sub_1` | 2.64 | 0.66x | 14.54 | 162 | 38/132 (28.8%) | - | Y | 127.302 |
| `ngram_simple_m4` | `sub_2` | 2.8 | 0.73x | 14.24 | 192 | 68/169 (40.2%) | - | N | 123.599 |
| `ngram_simple_m8` | `prose` | 4.31 | 0.95x | 14.46 | 128 | 7/24 (29.2%) | - | - | 33.281 |
| `ngram_simple_m8` | `sub_1` | 2.08 | 0.52x | 14.65 | 162 | 39/248 (15.7%) | - | Y | 142.968 |
| `ngram_simple_m8` | `sub_2` | 2.32 | 0.61x | 14.25 | 192 | 78/272 (28.7%) | - | N | 137.537 |
| `ngram_map_k_m8` | `prose` | 4.31 | 0.95x | 14.45 | 128 | 7/24 (29.2%) | - | - | 33.278 |
| `ngram_map_k_m8` | `sub_1` | 2.29 | 0.58x | 14.65 | 162 | 41/206 (19.9%) | - | Y | 136.089 |
| `ngram_map_k_m8` | `sub_2` | 3.32 | 0.87x | 14.28 | 192 | 59/105 (56.2%) | - | N | 112.721 |
| `ngram_cache_m8` | `prose` | 4.0 | 0.88x | 14.57 | 128 | 7/40 (17.5%) | - | - | 35.579 |
| `ngram_cache_m8` | `sub_1` | 1.96 | 0.49x | 14.7 | 162 | 59/276 (21.4%) | - | Y | 147.537 |
| `ngram_cache_m8` | `sub_2` | 2.46 | 0.64x | 14.32 | 192 | 109/272 (40.1%) | - | N | 132.65 |
