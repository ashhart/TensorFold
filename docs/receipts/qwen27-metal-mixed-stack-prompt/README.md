# Qwen3.8-27B Metal: prompt rows of a mixed-width stack

Main `1c50036c8811be659bcf0893579fa8a887380ff1` against `581560f60a93e09b65d9c8c87ffaa79a7719ccc9`, 30 December 2026. Runs alternate base, head, head, base.
Drafter `z-lab/Qwen3.8-27B-DFlash2` at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. Zig 0.17.0, Xcode 27.2, `-Dcpu=apple_m1`.
M5 Max: 32 GPU cores, 36 GB, macOS 27.3.1. M5 Ultra: 80 GPU cores, 256 GB, macOS 27.2.1.
**Every token hash is equal on base and head.**

## One request, `perf_receipt.py run --draft --check-draft`

| Checkpoint | Mac | main | This PR | Change | Noise, base against base |
|---|---|---:|---:|---:|---:|
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 118.9 tok/s | 118.8 tok/s | -0.1 % | 0.08 % |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 68.5 tok/s | 68.4 tok/s | -0.1 % | 0.11 % |

## Time to the first token of a cold prompt, no drafter

| Checkpoint | Mac | Prompt tokens | main | This PR | Change |
|---|---|---:|---:|---:|---:|
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 2,048 | 3.19 s | 2.28 s | **-28.6 %** |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 8,192 | 12.59 s | 8.93 s | **-29.0 %** |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 2,048 | 8.26 s | 6.04 s | **-26.9 %** |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 8,192 | 33.13 s | 24.27 s | **-26.8 %** |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Ultra | 2,048 | 1.75 s | 1.17 s | **-33.1 %** |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Ultra | 8,192 | 6.91 s | 4.59 s | **-33.5 %** |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Max | 2,048 | 4.08 s | 2.65 s | **-35.1 %** |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Max | 8,192 | 16.47 s | 10.75 s | **-34.8 %** |

Revisions: `TensorFold/Qwen3.8-27B-oQ2` `086dcb02963aceb5bb170c37b0675868771cd358`, `Jundot/Qwen3.8-27B-oQ4e-mtp` `836759eefbef7ef588a5ffd44cc59a640808f944`.
