# Qwen3.8-27B Metal: decoded rows of a mixed-width stack

Main `b89423d7c3ba6c9a9400c9ac2b92b882ab121fc2` against `0f898eb34aef6fc89c67ec4a7dabe1226fb75e7b`, 29 December 2026.
Drafter `z-lab/Qwen3.8-27B-DFlash2` at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. Zig 0.17.0, Xcode 27.2.
M5 Max: 32 GPU cores, 36 GB, macOS 27.3.1, `--parallel 4 --context 8192`.
M5 Ultra: 80 GPU cores, 256 GB, macOS 27.2.1, `--parallel 8 --context 8192`.

| Receipt | Checkpoint | Mac | Main | Head | Change | Noise |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `perf-receipt.json` | `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 53.0 tok/s | 65.8 tok/s | +24.2 % | 0.24 % |
| `perf-receipt-m5-ultra.json` | `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 103.3 tok/s | 119.0 tok/s | +15.2 % | 0.33 % |
| `perf-receipt-oq4e-m5-max.json` | `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Max | 75.9 tok/s | 91.6 tok/s | +20.6 % | 0.06 % |
| `perf-receipt-oq4e-m5-ultra.json` | `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Ultra | 148.9 tok/s | 167.4 tok/s | +12.4 % | 0.09 % |

Revisions: oQ2 `086dcb02963aceb5bb170c37b0675868771cd358`, oQ4e `836759eefbef7ef588a5ffd44cc59a640808f944`.
All are `tools/perf_receipt.py run --draft --check-draft` and pass `verify` against this base and head.
