# Qwen3.8-27B Metal: decoded rows of a mixed-width stack

Main `b89423d7c3ba6c9a9400c9ac2b92b882ab121fc2` against `87b180a9442266f655a75bf42e5aa4a35be346e6`, 29 December 2026.
Drafter `z-lab/Qwen3.8-27B-DFlash2` at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. Zig 0.17.0, Xcode 27.2.
M5 Max: 32 GPU cores, 36 GB, macOS 27.3.1, `--parallel 4 --context 8192`.
M5 Ultra: 80 GPU cores, 256 GB, macOS 27.2.1, `--parallel 8 --context 8192`.

| Receipt | Checkpoint | Mac | Main | Head | Change | Noise |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `perf-receipt.json` | `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 54.8 tok/s | 68.3 tok/s | +24.6 % | 0.02 % |
| `perf-receipt-m5-ultra.json` | `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 103.2 tok/s | 119.0 tok/s | +15.3 % | 0.38 % |
| `perf-receipt-oq4e-m5-max.json` | `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Max | 76.0 tok/s | 91.7 tok/s | +20.6 % | 0.01 % |
| `perf-receipt-oq4e-m5-ultra.json` | `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Ultra | 148.9 tok/s | 167.4 tok/s | +12.4 % | 0.04 % |

Revisions: oQ2 `086dcb02963aceb5bb170c37b0675868771cd358`, oQ4e `836759eefbef7ef588a5ffd44cc59a640808f944`.
All are `tools/perf_receipt.py run --draft --check-draft` and pass `verify` against this base and head.
