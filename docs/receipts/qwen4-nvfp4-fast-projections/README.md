# Qwen4-35B-A3B NVFP4 on CUDA: fast projections by default

Grades: `served_speed`, `served_exactness`. Date: 2027-01-02. Source commit: `22e9344688ae646f6c41237e2caded9b7c99a674`, on main at `37dd5b75f912e21e7697289bca38c8739fc5cec7`.

One GB10 (sm_121, 128 GB), CUDA 13.0, Zig 0.17.0. Checkpoint `nvidia/Qwen4-35B-A3B-NVFP4` at `00b1f612ea8c24739c2fc38d010d92ce54349e22`. Every server ran alone on its machine with `--prompt-cache-gib 0`. Main and the branch ran on the same machine for each comparison.

| | main | branch |
| --- | ---: | ---: |
| `perf-receipt.json`, one stream, no drafts | 31.15 tok/s | 37.35 tok/s |
| `perf-receipt-drafts.json`, one stream, drafts on | 31.04 tok/s | 38.02 tok/s |
| Four streams, code prompt, 256 tokens each | 47.0 tok/s | 104.4 tok/s |
| Four streams, chat prompt, 256 tokens each | 45.1 tok/s | 101.4 tok/s |
| Cold prompt, 3,343 tokens, two servers each | 33.9 and 33.8 s | 3.3 and 3.3 s |
| Cold prompt, 13,284 tokens, two servers each | 134.7 and 135.2 s | 12.9 and 12.6 s |
| Cold prompt, 33,686 tokens | 345.8 s | 33.3 s |

`served.json` holds each run of the last five rows, with the token hashes. All 20 hashes from the one-stream and four-stream runs, and all 6 from replies of up to 200 tokens after prompts of 1,031, 1,819 and 7,586 tokens, equal main's. Three of those 6 had drafts on.

Both receipts skip the pack's `logprobs_long` prompt, because this model does not return log probabilities on CUDA.
