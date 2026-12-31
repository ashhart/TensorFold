# Qwen4 Metal `default_cache_pipe` and `copyCols` Receipts

Measured on Apple M5 (`darwin/arm64`) with `tools/perf_receipt.py` comparing unmodified base
`a0921a78a4f6037434d1b3d78a4d8f4f26c30d09` against head
`5f3f4ac5617e565bfde6fcb9e8690ff31b91c9ad` (PR #12791, ABBA order `base,head,head,base`).

- Base binary SHA-256: `807da457fc20f4614583e3ffdc5fec09d31ff6354b24c76b651695c3751a50a0`
- Head binary SHA-256: `93e0436f621d64e7a9ac60bd35292fb9ab941c7ca1b8a250ab1b3de4693ddb44`
- Date: `2026-12-31`

## Summary

| Receipt | Checkpoint | Mode | Pack | Mean Base tok/s | Mean Head tok/s | Gain | Base Noise | Exactness SHA-256 | Receipt Hash |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `nonstaged-prefill-receipt.json` | `swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G@0303ab38a462` | `TF_Q4_ROWPAR_QKN=0` (`default_cache_pipe` + `copyCols`) | `wide-prefill-pack.json` | 112.713 | 116.709 | +3.54% | 1.07% | `bd16821e13a1dd3ea5e29709e66531d655c7f9e43d60d7794a7e9fe314436202` | `d081fd4e8bb0bbb3` |
| `default-prefill-receipt.json` | `swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G@0303ab38a462` | `TF_Q4_ROWPAR_QKN=1` (default staged, isolates `copyCols`) | `wide-prefill-pack.json` | 116.746 | 117.240 | +0.42% | 0.01% | `bd16821e13a1dd3ea5e29709e66531d655c7f9e43d60d7794a7e9fe314436202` | `0b99b66902f118ac` |
| `perf-receipt.json` | `swbiggart/Qwen4-35B-A3B-UTQ-2.0bpw-12G@0303ab38a462` | `TF_Q4_ROWPAR_QKN=1` (default) | `tools/receipt_prompts.json` | 118.999 | 120.297 | +1.09% | 0.81% | `4ff61316c03b4e8ec2af6c7c73965d12c6a50f56016662c4bef207a1a2015b22` | `4e933a87fe8b3179` |
| `mlx4-perf-receipt.json` | `mlx-community/Qwen4-35B-A3B-4bit@8f55c0174eea` | default | `tools/receipt_prompts.json` | 194.719 | 194.774 | +0.03% | 0.26% | `9f035c7135340da72343b4bd63bc32c1acc5225c02ead7872439a84188b59fbd` | `5c6f498e7077f44d` |

## Per-Prompt Cold Wide-Prefill TTFT (UTQ, `--context 16384 --parallel 1`)

### Non-staged path (`TF_Q4_ROWPAR_QKN=0`; also representative of `mrope`/VLM and traced runs)

| Prompt | Prompt tokens | Base TTFT | Head TTFT | Base pt/s | Head pt/s | Prefill Gain | Token Equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cold2k_greedy` | 1787 | 1.1267s | 0.8253s | 1586.0 | 2165.3 | +36.52% | yes |
| `cold4k_greedy` | 4998 | 3.3463s | 2.3758s | 1493.6 | 2103.7 | +40.85% | yes |
| `cold6k_greedy` | 6313 | 4.3064s | 2.9756s | 1466.0 | 2121.6 | +44.72% | yes |
| `cold2k_seeded` | 2029 | 1.3600s | 0.9485s | 1491.9 | 2139.2 | +43.38% | yes |

### Default staged path (`TF_Q4_ROWPAR_QKN=1`; isolates `copyCols`)

| Prompt | Prompt tokens | Base TTFT | Head TTFT | Base pt/s | Head pt/s | Prefill Gain | Token Equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cold2k_greedy` | 1787 | 0.8258s | 0.8251s | 2164.0 | 2165.8 | +0.08% | yes |
| `cold4k_greedy` | 4998 | 2.3553s | 2.3571s | 2122.0 | 2120.4 | -0.08% | yes |
| `cold6k_greedy` | 6313 | 2.9751s | 2.9754s | 2121.9 | 2121.7 | -0.01% | yes |
| `cold2k_seeded` | 2029 | 0.9471s | 0.9566s | 2142.3 | 2121.1 | -0.99% | yes |

`default_cache_pipe` brings non-staged (`TF_Q4_ROWPAR_QKN=0`) wide-prefill TTFT back to parity
with `stage_pipe` (`2.9756s` vs `2.9754s` at 6,313 prompt tokens), while `copyCols` remains
neutral and bit-exact on the default staged path.

## Verification

```sh
python3 tools/perf_receipt.py verify docs/receipts/qwen4-metal-copy2d-qsa-cache/nonstaged-prefill-receipt.json \
  --pack docs/receipts/qwen4-metal-copy2d-qsa-cache/wide-prefill-pack.json \
  --expect-base a0921a78a4f6037434d1b3d78a4d8f4f26c30d09 \
  --expect-head 5f3f4ac5617e565bfde6fcb9e8690ff31b91c9ad
python3 tools/perf_receipt.py verify docs/receipts/qwen4-metal-copy2d-qsa-cache/default-prefill-receipt.json \
  --pack docs/receipts/qwen4-metal-copy2d-qsa-cache/wide-prefill-pack.json \
  --expect-base a0921a78a4f6037434d1b3d78a4d8f4f26c30d09 \
  --expect-head 5f3f4ac5617e565bfde6fcb9e8690ff31b91c9ad --allow-no-speedup
python3 tools/perf_receipt.py verify docs/receipts/qwen4-metal-copy2d-qsa-cache/perf-receipt.json \
  --expect-base a0921a78a4f6037434d1b3d78a4d8f4f26c30d09 \
  --expect-head 5f3f4ac5617e565bfde6fcb9e8690ff31b91c9ad --allow-no-speedup
python3 tools/perf_receipt.py verify docs/receipts/qwen4-metal-copy2d-qsa-cache/mlx4-perf-receipt.json \
  --expect-base a0921a78a4f6037434d1b3d78a4d8f4f26c30d09 \
  --expect-head 5f3f4ac5617e565bfde6fcb9e8690ff31b91c9ad --allow-no-speedup
```
