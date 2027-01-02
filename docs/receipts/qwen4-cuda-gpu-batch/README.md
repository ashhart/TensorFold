# Qwen4 CUDA text batching on SM120

| Field | Value |
| --- | --- |
| Date | 2027-01-01 |
| Base | `97417e000c96485221156f54f23547a89d0a0c00` |
| Head | `4702afd758bf1c595631ed1e8b83d53ad1dbd5e8` |
| Grade | served_exactness, served_speed |
| GPU | `rtx-pro-6000-blackwell-maxq` (SM120), driver 595.112.07 |
| Checkpoint | `swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1` |
| Base binary SHA-256 | `8961d3029ca911b7e67a756cc1dcc15675d07e945b1802634dd5922774935e14` |
| Head binary SHA-256 | `6a39fabf308464bf9b22811adca0aa88564be6d28f36d1eaec67c30b45a4918e` |
| Exactness SHA-256 (all receipts) | `0499868194dd9fd5a8af1f310382d2b62c27864a70d4edbe596d1efbce2bc809` |

## Served results

| Receipt | Stream limit | Context | Base tok/s | Head tok/s | Change | Base noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`perf-receipt.json`](perf-receipt.json) | 8 | 8192 | 316.564 | 331.794 | +4.811% | 0.139% |
| [`perf-receipt-c16.json`](perf-receipt-c16.json) | 16 | 8192 | 315.012 | 330.552 | +4.933% | 0.218% |
| [`decode-c1-rtx-pro-6000.json`](decode-c1-rtx-pro-6000.json) | 1 | 8192 | 197.089 | 197.276 | +0.095% | 0.102% |

Each row measures aggregate output tokens per wall-clock second across the fixed `tf-receipt-v1` pack.
Four prompts produced 448 tokens per arm with zero cached tokens. Both builds refused the unsupported `logprobs_long` request.
The concurrent rows therefore measure at most four active generations, even when the server admits more streams.
The four token hashes matched across all arms and configurations. Changing the seed changed the control output.

At both concurrent limits, the head beat the base in each mirrored pair and cleared the default speedup gate.
The single-stream change fell within base variation. That receipt uses `verify --allow-no-speedup` for the non-regression check.

## Reproduction

Build both revisions on Linux x86_64 with Zig 0.17.0 and NVCC 13.2.86 using
`zig build native -Doptimize=fast -Dsm=120 -Dnvcc="$NVCC"`.
The CUDA engine uses ReleaseFast. The build keeps the HTTP layer in ReleaseSafe.

For each row, start a fresh `tensorfold-native` server for each arm in base, head, head, base order.
Use `serve "$MODEL" --backend cuda --name q4 --parallel "$C" --context "$CTX" --prompt-cache-gib 0 --no-drafts --no-pull` on loopback.
Warm up once with `prose_greedy` before timing each arm.
Run `tools/perf_receipt.py record-group` once per arm with `--world-size 1 --rank-group rg0 --concurrency "$C"`,
the binary digest and both Git revisions. Use the `concurrent` workload for the speed measurements and `default` for one stream.
Combine the four records with `assemble` and verify each JSON separately.

## Earlier Wave 8.1 checks

The earlier qualification compared `01ac5230c8` with `fcd7613369`.
The three targeted CUDA contracts covered 12 shapes each, detected all three planted errors and reported no launch-limit problems.
Solo, serial and batched BF16 logits matched bit for bit at widths 2, 4, 8, 16 and 32.

An earlier development build lost the CUDA context at 32 streams after progressing through lower concurrency levels.
Fresh processes then ran two consecutive 32-stream waves each under unfiltered Compute Sanitizer memcheck and initcheck
with a 512-token context, 64 input tokens and 96 generated tokens per request.
Each tool reported zero errors and all 64 responses matched the reference hashes.
Those runs covered the same shape with a different sequence of prior requests.
A separate 300-wave soak matched all 9,600 reference outputs. No GPU Xids appeared in these three follow-up runs.
The cause of the earlier fault remains undetermined.
