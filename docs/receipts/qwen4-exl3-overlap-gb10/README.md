# Qwen4 CUDA EXL3 shared and routed experts

## Carry status

The supplied receipt is historical author evidence for the original main and measured commits named below. It does not measure this carry on a newer main. The unchanged payload is kept as `author-perf-receipt.json`; a current performance gate requires a new canonical receipt for the exact receiving base and measured code head. The reproduction commands below describe the original experiment and must use freshly recorded identities for a new measurement.

## What the receipt measures

On GB10 the shared gate and up projections have few blocks. Pairing them saves launches but showed no reliable end-to-end win on its own. With `TF_QWEN4_CUDA_EXL3_OVERLAP=1`, a second stream can also work on the routed slots while the first stream computes the shared expert. The stream rejoins before the mix. The flag defaults off.

The [historical ABBA receipt](author-perf-receipt.json) measures **both changes together** on one GB10 with 128 GB, Ubuntu 24.04 aarch64, CUDA 13.0 and Zig 0.17.0. Both arms use stock projections, automatic copied drafts, one lane at 1,048,576 context and zero prompt cache. The public checkpoint revision matches the runtime files in the measured cache by blob ID and size for the large weights and by file hash for the small assets. The weight bytes were not independently rehashed.

| Build | First | Second | Mean tok/s |
|---|---:|---:|---:|
| Main `97e033e6` | 24.633 | 25.477 | 25.055 |
| Overlap `a2305a6f` | 26.615 | 26.542 | 26.578 |

Gain **6.08%**, base variation **3.43%**. A preceding ABBA run with the same binaries measured 25.294 → 26.671 (+5.44%, 0.98% variation). Only documentation and the position of a test import changed between those runs. Three greedy prompts and one seeded prompt matched across builds. A different seed changed the output. Both builds refused logprobs.

## Reproduction

The measured servers were cross-compiled for aarch64 Linux from matching native CUDA build inputs. To build on device, check out each revision, run `zig build -Dgpu=spark -Dnvcc="$NVCC"`, and set `BASE_BIN` and `HEAD_BIN` to the two `zig-out/native/bin/tensorfold-native` paths. Point `MODEL` at the existing snapshot. The wrapper below only pins the loopback port. Main predates the overlap flag.

```sh
export TF_QWEN4_CUDA_EXL3=1 TF_QWEN4_CUDA_EXL3_OVERLAP=1 HF_HUB_OFFLINE=1
base=97e033e66693fc62a100efebfe5e7dde9813bc5d
head=a2305a6f3de642d9b272af272cd9a29091abc560
PYTHONPATH=tools python3 -c '
import perf_receipt, sys
perf_receipt._free_port = lambda: 8888
sys.exit(perf_receipt.main())' run \
  --base-bin "$BASE_BIN" --head-bin "$HEAD_BIN" --model "$MODEL" \
  --base-sha "$base" --head-sha "$head" --chip gb10 \
  --checkpoint-id aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw@ebf26df2c810d6ab4152787e0c1fdad787894739 \
  --claim 'Overlapping routed EXL3 experts with grouped shared projections improves Qwen4 CUDA decode with TF_QWEN4_CUDA_EXL3_OVERLAP=1, preserving greedy and seeded tokens.' \
  --draft --check-draft --serve-arg=--backend --serve-arg=cuda \
  --serve-arg=--context --serve-arg=1048576 --serve-arg=--parallel --serve-arg=1 \
  --serve-arg=--name --serve-arg=local-model --serve-arg=--no-update-check \
  --out measured.json
python3 tools/perf_receipt.py verify measured.json --expect-base "$base" --expect-head "$head"
```

## Concurrency and cache reuse

`bench_concurrent.py` with default retention, two lanes, the two built-in prompts, 128 tokens and two repetitions gave the following median rates. Each pair overlapped. All 12 requests per build matched the corresponding solo and serial token and output hashes across builds. The greedy solo requests accepted no copies, and the sampled ones accepted one per cell.

| Aggregate tok/s | Main | Overlap |
|---|---:|---:|
| Greedy, one request | 25.07 | 26.29 |
| Greedy, two | 41.89 | 43.74 |
| T=0.8, one | 24.93 | 26.12 |
| T=0.8, two | 41.50 | 43.16 |

On both builds, chat reused 32 of 42 prompt tokens on repeat and in two simultaneous requests. All four 64-token responses matched. The raw 2,571-token completion failed the reuse check on both builds with zero cached tokens and identical replies.

```sh
URL=http://127.0.0.1:8888
PYTHONPATH=tools python3 -c 'import bench_concurrent as b, json; print(json.dumps(b.PROMPTS))' >prompts.json
python3 tools/bench_concurrent.py "$URL" local-model --prompts prompts.json \
  --levels 1,2 --tokens 128 --reps 2 --temperatures 0,0.8 --alone --serial
```

In a separate cache-disabled check, `prose_seeded` matched serial when drafted solo and twice simultaneously. Each drafted reply accepted 4 of 15 proposals. Three 512-token completion requests were cut off after eight stream events. Each immediate 32-token retry matched the plain reference. An Nsight Systems trace of 128 input and 16 output tokens showed all 429 grouped shared rotations and 429 grouped linear launches overlapping work on the routed stream. No tracing was active for the speed measurements.

## Prompt timing and separate decode test

With one lane, zero prompt cache and 16 greedy output tokens, the branch was about 0.5% slower to first token in both length groups. The table shows both orders. For two lanes, both requests were in flight before either produced a token. Those columns show the slower arrival in each pair, not steady decode throughput.

| Cold TTFT | Main then branch | Branch then main | Two simultaneous, main → branch |
|---|---:|---:|---:|
| 2,048 | 10.613 → 10.679 s | 10.668 → 10.627 s | 21.394 → 21.414 s |
| 8,192 | 43.119 → 43.288 s | 43.445 → 43.188 s | 86.796 → 87.004 s |

The input repeats the token IDs `[8029, 13053, 20956, 9197, 198]` to length. For two requests the second starts one token later in that sequence. Use `bench_concurrent.together` with completion requests, seed 1234, temperature 0 and 16 generated tokens. Every request reported zero cached tokens. Both token and output digests matched for each fixture.

On the reverse pass, after the two cold prompts, `python3 tools/bench_openai.py "$URL" local-model --tokens 128 --reps 2 --temperatures 0,0.8` measured the following median decode rates. All eight pairs matched by output hash and token hash prefix with corresponding seeds 1234 and 1235.

| tok/s | Fibonacci | GPU chat |
|---|---:|---:|
| Greedy | 24.98 → 26.15 | 24.97 → 26.16 |
| T=0.8 | 24.91 → 25.45 | 24.88 → 25.51 |

Compute Sanitizer memcheck reported zero errors with a filter of `kns=tf_exl3_group` and a 100-launch limit, using 16 input and 16 generated tokens. This was a targeted check of the grouped kernels.

## Isolating the flag

With the same branch binary on both sides, toggling only `TF_QWEN4_CUDA_EXL3_OVERLAP` gave **25.53 → 26.47 tok/s** (+3.69%). These are supplemental measurements. Each of four fresh servers ran a warm-up, two passes over the receipt prompts and a plain greedy control. The order was off, on, on, off. The aggregate rates were 25.496 / 25.475, 26.498 / 26.457, 26.474 / 26.451 and 25.584 / 25.558. Corresponding hashes matched throughout.
