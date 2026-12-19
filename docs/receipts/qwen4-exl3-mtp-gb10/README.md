# Qwen4 EXL3 split MTP head on CUDA

## Carry status

The supplied receipt is historical author evidence from PR #7813 measuring the original base commit (`0abae97dbf7ef0e958ec9d5d0bed41a36557f219`) and code commit (`379f3f6fc274c9e83e2b0b23d1dc7b7300430d0b`). It does not measure this rebased carry on a newer `main` or the trailing lean-factoring commit (`cuda_packed_copy.zig`). The unchanged payload is preserved verbatim as `author-perf-receipt.json`; a current performance gate requires a fresh canonical `perf-receipt.json` generated for the exact receiving base and measured code head.

## Current GB10 checks

The [historical decode receipt](author-perf-receipt.json) compares `0abae97dbf7ef0e958ec9d5d0bed41a36557f219` with `379f3f6fc274c9e83e2b0b23d1dc7b7300430d0b` on one GB10 using EXL3 5.05 bpw (revision `b1c8344a`), stock projections, automatic drafts and one stream. Both builds used Zig 0.17.0 and CUDA 13.0.88. Context capacity was 1,048,576 with prompt caching disabled.

| Revision | First run | Second run | Mean tok/s |
|---|---:|---:|---:|
| Base | 25.662 | 25.600 | 25.631 |
| Head | 38.874 | 37.935 | 38.404 |

The mirrored ABBA run measured **+49.84%** with 0.24% variation between base runs. Token and output hashes matched for the three greedy prompts and the seeded prompt. Changing the seed changed the reply. Serial and drafted tokens matched. Both arms declined logprobs.

Main reported copied drafts only. The branch reported MTP and copies. Before the host loader accepted the FP16 hidden norm, the split head fell back to copies with `Qwen4VectorStorage`. The mixed BF16/FP16 fixture reproduces this failure.

Multirow projections use the shared CUDA column kernel after validating the span. Older images retain the pitched-copy fallback. Both paths keep main’s phase-based scratch allocation. Tracing retains intermediate buffers through the end of the pass.

A [cold prompt check](cold.json) used the first N IDs of repeated `[8029, 13053, 20956, 9197, 198]`, seed 1234, temperature zero and 16 output tokens. Both arms reported zero cached tokens and matching token and text hashes. Each timing below is one observation.

| Input tokens | Base TTFT (s) | Head TTFT (s) |
|---:|---:|---:|
| 2,048 | 9.520 | 9.782 |
| 8,192 | 38.719 | 39.814 |

Cold time to first token increased by 2.8% at both lengths.

Run `python3 tools/perf_receipt.py verify docs/receipts/qwen4-exl3-mtp-gb10/author-perf-receipt.json` to check the historical receipt. To reproduce the decode run, build the two revisions above with `zig build -Dgpu=spark -Dnvcc="$(command -v nvcc)"`. Use the public checkpoint in the receipt and the native binaries as `BASE_BIN` and `HEAD_BIN`.

```sh
unset TF_QWEN4_FAST_PROJ
export TF_QWEN4_CUDA_EXL3=1 HF_HUB_OFFLINE=1
base=0abae97dbf7ef0e958ec9d5d0bed41a36557f219
head=379f3f6fc274c9e83e2b0b23d1dc7b7300430d0b
PYTHONPATH=tools python3 -c '
import socket, sys, perf_receipt
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", 8888))
perf_receipt._free_port = lambda: 8888
sys.exit(perf_receipt.main())' run \
  --base-bin "$BASE_BIN" --head-bin "$HEAD_BIN" --model "$MODEL" \
  --base-sha "$base" --head-sha "$head" --chip gb10 \
  --served-model Qwen4-35B-A3B-EXL3-5.05bpw \
  --checkpoint-id aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw@b1c8344a05564718abe9651296f5f94c9dcec5fe \
  --claim 'Compare Qwen4 EXL3 split MTP on GB10 in default mode against the same setting on main.' \
  --draft --check-draft --serve-arg=--backend --serve-arg=cuda \
  --serve-arg=--context --serve-arg=1048576 --serve-arg=--parallel --serve-arg=1 \
  --serve-arg=--name --serve-arg=Qwen4-35B-A3B-EXL3-5.05bpw --serve-arg=--no-update-check \
  --out measured.json
python3 tools/perf_receipt.py verify measured.json --expect-base "$base" --expect-head "$head"
```

The [previous comparison](https://github.com/aakaash9/TensorFold/tree/2def31166b2a4193bda0fdfa6d3ad400cf3d6f96/docs/receipts/qwen4-exl3-mtp-gb10) used the same checkpoint and an earlier main.

## Earlier qualification

The remaining panels and comparison script describe the earlier revisions below.

The base expects a fused expert stack and falls back to copied drafts. The branch also accepts separate FP16 gate, up and down projections. On CUDA, prompt-only passes keep the MTP cache and skip unused outputs. Untraced multirow EXL3 packs and MTP cache writes use pitched device copies. Both builds use the same 5.05 bpw checkpoint and default draft depth.

| Setting | Value |
| --- | --- |
| Base | `97e033e66693fc62a100efebfe5e7dde9813bc5d` |
| Tested head | `f4eaf5e7c98aebaedc35bee93f1dbb54781a1a0c` |
| Checkpoint | `aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw@ebf26df2c810d6ab4152787e0c1fdad787894739` |
| Platform | GB10, 128 GB, Ubuntu 24.04 aarch64, Zig 0.17.0, CUDA 13.0 |
| Server | One stream, 1,048,576 context, prompt cache disabled for the speed receipt |

## Original results

The [original ABBA run](https://github.com/aakaash9/TensorFold/blob/ab76ed15956c59be713630468d88c9055749a954/docs/receipts/qwen4-exl3-mtp-gb10/perf-receipt.json) measured **25.355 → 38.790 tok/s** (+52.99%, 0.21% baseline variation). Individual rates were 25.328, 38.763, 38.817 and 25.382. All three greedy prompts and one seeded prompt matched token and output hashes. The plain-vs-drafted check and changed-seed control passed. Both builds declined logprobs.

Cold time to first token decreased at every tested length. One request per cell, zero cached tokens and 16 greedy output tokens, with identical token and output hashes.

| Prompt tokens | Base | Head |
| ---: | ---: | ---: |
| 2,048 | 10.601 s | 10.233 s |
| 8,192 | 43.056 s | 41.695 s |
| 32,768 | 177.390 s | 171.430 s |
| 65,536 | 357.686 s | 346.238 s |

A separate run on the decode machine measured 10.618 → 10.222 s at 2K and 43.175 → 41.601 s at 8K.

At `--parallel 2`, all 12 requests per build matched their solo and serial references and the other build. Each two-stream pair overlapped. Median two-stream throughput was 41.83 → 42.08 tok/s at temperature 0 and 41.34 → 41.47 at 0.8. The base accepted no drafts in the greedy solo check. The head accepted 134 greedy and 136 sampled draft tokens across the two solo prompts.

Both builds reused 32 of 42 chat tokens on all three warm requests and matched the cold reply. Both failed `--require-reuse` for the raw 2,571-token completion. Its four replies per build had zero cached tokens and identical hashes. These checks establish same-checkpoint equality. Independent fidelity and a million-token prompt were outside this run.

## Reproducing the original measurements

The measured head reused the native build's generated CUDA inputs and Zig compiler arguments. To reproduce from scratch, build each revision with `zig build -Dgpu=spark -Dnvcc="$NVCC"`. Set `BASE_BIN` and `HEAD_BIN` to the resulting `zig-out/native/bin/tensorfold-native` executables and `MODEL` to the cached checkpoint snapshot. Run from the repository root with loopback port 8888 free. The wrapper selects only the port. The prompt pack, sampling, negative control, ABBA ordering and verification are the repository defaults.

```sh
export TF_QWEN4_CUDA_EXL3=1 HF_HUB_OFFLINE=1
base=97e033e66693fc62a100efebfe5e7dde9813bc5d
head=f4eaf5e7c98aebaedc35bee93f1dbb54781a1a0c
PYTHONPATH=tools python3 -c '
import socket, sys, perf_receipt
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", 8888))
perf_receipt._free_port = lambda: 8888
sys.exit(perf_receipt.main())' run \
  --base-bin "$BASE_BIN" --head-bin "$HEAD_BIN" --model "$MODEL" \
  --base-sha "$base" --head-sha "$head" --chip gb10 \
  --checkpoint-id aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw@ebf26df2c810d6ab4152787e0c1fdad787894739 \
  --claim 'Accepting split EXL3 MTP projections with shared CUDA packing improves Qwen4 decode without changing greedy or seeded outputs.' \
  --draft --check-draft --serve-arg=--backend --serve-arg=cuda \
  --serve-arg=--context --serve-arg=1048576 --serve-arg=--parallel --serve-arg=1 \
  --serve-arg=--name --serve-arg=local-model --serve-arg=--no-update-check \
  --out measured.json
python3 tools/perf_receipt.py verify measured.json --expect-base "$base" --expect-head "$head"
```

### Additional checks

[Raw measurements](panels.jsonl) record unrounded first-token times, cached counts and SHA-256 digests. The concurrent arrays are `[tokens, token hash, output hash]`. Run `python3 docs/receipts/qwen4-exl3-mtp-gb10/compare.py` to check them.

Use the same server arguments as above with `--host 127.0.0.1 --port 8888`. Start a fresh process per binary and panel. For cold prefill, add `--prompt-cache-gib 0`. The long panel used all four lengths on a second GB10. The short panel used the first two after warming with the first receipt prompt. Both compared base then head on their respective machines.

The following expands the exact token arrays and sends each request through `bench_concurrent` to `/v1/completions`. The client sets `stream`, `stream_options.include_usage` and `ignore_eos` to true.

```sh
PYTHONPATH=tools python3 - <<'PY'
import bench_cache, bench_concurrent
for n in (2048, 8192, 32768, 65536):
    prompt = ([8029, 13053, 20956, 9197, 198] * (n // 5 + 1))[:n]
    item = {"name": "fixture", "kind": "completion", "prompt": prompt}
    row, = bench_concurrent.together("http://127.0.0.1:8888", "local-model", [(item, 1234)], 16, 0)
    print(bench_cache.receipt(row, "first"))
PY
```

For cache and overlap, restart with `--parallel 2` and default retention. The raw completion reuse check runs first. Repeat the same request pattern with the built-in chat fixture, then run the two distinct prompts at both temperatures.

```sh
export PYTHONPATH=tools
python3 tools/bench_cache.py http://127.0.0.1:8888 local-model \
  --tokens 64 --repeats 1 --streams 2 --require-cold --require-reuse
python3 - <<'PY'
import bench_cache, bench_concurrent as b, json
args = ("http://127.0.0.1:8888", "local-model")
item = b.PROMPTS[1]
first = b.stream(*args, item, 64, 0, 1234)
print(bench_cache.receipt(first, "first"))
print(bench_cache.receipt(b.stream(*args, item, 64, 0, 1234), "repeated", first))
for r in b.together(*args, [(item, 1234)] * 2, 64, 0):
    print(bench_cache.receipt(r, "concurrent", first))
with open("prompts.json", "w") as f:
    json.dump(b.PROMPTS, f)
PY
python3 tools/bench_concurrent.py http://127.0.0.1:8888 local-model \
  --levels 1,2 --tokens 128 --reps 2 --temperatures 0,0.8 --prompts prompts.json --alone --serial
```
