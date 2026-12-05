# Qwen4 TFQ packed weights on Arc Pro B70

All five official packs completed the same cold, resumed and four-request serving checks
on one, two and four B70s. Each pack matched its own independent reference for all 33
streams. The [five-pack comparison](https://github.com/ashhart/TensorFold/issues/6427#issuecomment-7436771420)
links each implementation and reports solo decode, shared throughput, cold TTFT and memory per card.

The native Level Zero checker uses the release sidecars, TensorFold's shared TFQ6 layout validator and its independent CPU tile decoder. All 40 layers in each pack passed the host validator. Each layer has 256 routed experts and one shared expert with gate, up and down projections. All 154,200 projection records select A8 Hadamard activation and store one rate per tensor in these revisions.

For every layer, routed/shared expert kind, projection and observed rate, the checker decodes the first and last 16×16 tiles from the first matching tensor. It compares all 256 signed weights byte for byte. A planted bit flip in the device input must be detected once per release. One Xe2 GPU ran the comparisons. A full expert projection additionally requires activation quantization, signs, scales, accumulation and inverse transform. No served decode or TTFT measurement is claimed by this check.

| Official pack | Exact tiles | Matched weights | Stored rate ×2 values |
| --- | ---: | ---: | --- |
| Ultra-4.50 | 1,648 | 421,888 | 7, 8, 9, 10, 11, 12 |
| Pro-4.00 | 1,638 | 419,328 | 6, 7, 8, 9, 10, 11 |
| Balanced-3.00 | 1,772 | 453,632 | 4, 5, 6, 7, 8, 9, 10, 11 |
| Compact-2.50 | 1,504 | 385,024 | 4, 5, 6, 7, 8, 9, 10 |
| Micro-2.00 | 1,362 | 348,672 | 3, 4, 5, 6, 7, 9 |

With the project Zig toolchain and Intel ocloc, run:

```sh
zig build xpu-tfq6-check -Docloc=ocloc -Dxpu-device=bmg -Doptimize=ReleaseFast
zig-out/bin/tf-xpu-tfq6-check "$ULTRA_DIR" "$PRO_DIR" "$BALANCED_DIR" "$COMPACT_DIR" "$MICRO_DIR"
```

`pack-geometry.json` records the five pinned revisions and the number of 128-row blocks at each stored rate. The kernel arguments take their rate parameters from the canonical TFQ6 table.

## Build and serve

Use the project's pinned Zig and the oneDNN nGEN headers. `NGEN_INCLUDE` points to the directory
containing `ngen.hpp`. `RELEASE_ROOT` is an extracted TensorFold release with the Qwen4 tokenizer
bundle under `share/tensorfold/tokenizers/qwen4-ultra`. The native server checks the tokenizer and
chat-template digests when the pack supplies its original tiktoken ranks.

```sh
zig build xpu-native -Doptimize=ReleaseFast -Docloc=ocloc -Dxpu-device=bmg \
    -Dngen-include="$NGEN_INCLUDE" -Dxpu-qwen4-tfq-experimental=true
mkdir -p zig-out/xpu/share/tensorfold/tokenizers
cp -R "$RELEASE_ROOT/share/tensorfold/tokenizers/qwen4-ultra" zig-out/xpu/share/tensorfold/tokenizers/
zig-out/xpu/bin/tensorfold-native serve "$ULTRA_DIR" --name b70-ultra --host 127.0.0.1 \
    --port 8080 --tp 4 --parallel 4 --context 16384 --prompt-cache-gib 3 --no-drafts
```

Set `--tp` to 1, 2 or 4 for the corresponding number of cards. The data below use fresh servers
and the context capacity specified for each receipt.

### Drafting on the native TFQ backend

This backend serves the five TFQ packs with plain target decode. The B70 startup line reports
`plain decode` even when the server requests drafting. The published packs contain a one-layer
MTP head with 31 `mtp.*` tensors per pack. Loading that head and verifying its proposals on B70
are tracked in [#6488](https://github.com/ashhart/TensorFold/issues/6488). All rates in these
receipts use the target alone. The [DFlash2 experiment](https://github.com/ashhart/TensorFold/issues/6376)
uses a separate drafter checkpoint and an FP8 target.

## Ultra serving qualification

For a fresh 512-token XPU server with four request slots, the greedy fixture compares the release chat reply
and five distinct completion prompts with the independent Vulkan Ultra engine at `2a55485618e2`. Each
completion is repeated to check exact cache reuse. The four-stream repeat must show a positive interval
with all requests decoding together. The receipt includes per-request token hashes, cold and resumed
TTFT, token rates and overlap.

```sh
python3 tools/bench_qwen4_tfq_ultra.py http://127.0.0.1:8080 b70-ultra --output ultra-tp1.json
```

Restart the server for each rank count to clear its prefix cache. The program exits unsuccessfully when
a stream differs from the reference, misses its expected cache state or fails to overlap on the four-stream
repeat. The fixture records the checkpoint revision, input-token hashes and exact generated IDs.

The three server receipts contain 33 stream results. The 30-token release chat generated eight tokens.
Five completion prompts of 327–329 tokens generated 16 tokens each. Each TP count matched the
Vulkan token IDs for cold and resumed prompts. Each resumed completion reused all but one prompt
token. The model used plain greedy decode and a host-mapped 38.15 GiB Engram table.

| TP | Solo cold TTFT (s) | Solo decode (tok/s) | Solo resumed TTFT (s) | Four resumed aggregate (tok/s) | Four steady overlap (tok/s) | VRAM per rank (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.274 | 18.57 | 0.055 | 43.82 | 51.73 | 22.40 |
| 2 | 1.983 | 18.71 | 0.055 | 42.99 | 53.97 | 13.41 |
| 4 | 1.842 | 18.77 | 0.056 | 37.01 | 52.14 | 8.92 |

For a context sweep, start a fresh server with at least 32 tokens of headroom beyond the longest input.
The cold run uses one slot and `--prompt-cache-gib 0`. For the shared run, enable the prompt cache,
allow four slots and add `--resume`. Every resumed stream must reproduce the cold stream's token hash.
The input is a deterministic synthetic sequence. Input tokens divided by cold TTFT includes HTTP,
scheduling and the first output token.

```sh
python3 tools/bench_xpu_context.py http://127.0.0.1:8080 b70-ultra --lengths 2048 8192 32768 65504 --output cold-context.json
```

The TP2 sweep reached 161.0, 163.4 and 162.0 input tokens/s at 2,048, 8,192 and 16,384 tokens.
Resumed solo decode held at 18.4–18.5 tok/s and four resumed requests delivered 35.9–36.1 tok/s
aggregate. At 2,048 and 8,192 tokens, TP4 reached 178.2 and 175.5 input tokens/s and 18.5–18.6
resumed solo tok/s. Four resumed requests delivered 31.8 and 31.3 tok/s aggregate. These are
single observations at temperature zero with 16 output tokens. The raw receipts include all durations
and token hashes. [Two cards](ultra-grid-2-warm-2048-8192-16384.json) · [Four cards](ultra-grid-4-warm-2048-8192.json)

The Qwen4 TFQ Ultra combine registration runs `tfq6_routed_sum` and `tfq6_add_shared` on the B70. The
host reference rounds each weighted routed slot to BF16, accumulates in FP32, rounds the sum, then adds the
rounded, gated shared expert. The output bytes must agree for every row. A control omits the shared expert.
The limits audit also checks the serving and projection zebins' workgroup, subgroup, shared memory and register
usage. The packed projection checker reads the release weights for independent A8 and FP32 comparisons.

The live B70 kernel contract includes separate float and BF16 dense stores, hyperconnection down,
four-stream upmix, and the routed and shared combine. The controls shift the source weight column
or omit the shared contribution. The release projection checker also perturbs the A8 code and each
calibration independently. The B70 contract exited 0 with the following summary.

```text
SUMMARY bmg-g31 0xe223 32 kernels: 32 pass gates 1-4, 0 fail, 0 known findings; 21 controls: 21 red as planted, 0 missed; 0 limit problems; gates 10439 ms, limits 1 ms
```

### Cache-disabled TP4 context sweep

One card per rank, one request slot, a 65,536-token context capacity and 16 greedy output tokens.
Each request reported zero cached tokens. Cold TTFT includes the first generated token. The first two
output hashes also matched the four-slot sweep at the same input lengths.
[Per-request timings and hashes](ultra-tp4-cold-context.json)

| Input tokens | Cold TTFT (s) | Input tokens per second of cold TTFT | Decode (tok/s) |
|---:|---:|---:|---:|
| 2,048 | 11.30 | 181.2 | 18.18 |
| 8,192 | 49.37 | 165.9 | 18.30 |
| 32,768 | 194.15 | 168.8 | 18.26 |
| 65,504 | 381.26 | 171.8 | 17.32 |

### Bandwidth estimate for solo decode

The Ultra sidecars preserve the checkpoint's expert quantization. Much of each target step still reads
replicated BF16 matrices. The checkpoint headers give 2,013,265,920 bytes for the 30 DeltaNet QKV,
Z and output projections, 335,544,320 bytes for the ten sparse-attention query projections, and
671,088,640 bytes for the layer hyperconnection input-mix down and up weights. The 1,017,118,720-byte
vocabulary head is split across the ranks. These selected weights amount to 4.04, 3.53 and 3.27 GB per
rank per token at TP1, TP2 and TP4, assuming each weight is read from GDDR6 once per step.

At 608 GB/s per card, those reads alone take about 6.64, 5.80 and 5.39 ms. The calculation omits
routed and shared experts, other projections, KV reads, intermediates, peer traffic and dispatch time.
It is a streaming traffic estimate for this placement. The timing receipts measure the actual endpoint.
[Intel Arc Pro B70 specifications](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html)

### Standard decode benchmarks on four cards

The repository clients ran at temperature zero, 256 requested output tokens and three repetitions.
Solo median decode reached 18.78 tok/s on the raw Fibonacci completion and 18.81 tok/s on chat.
Four code requests delivered 57.4 tok/s aggregate and four chat requests delivered 58.0 tok/s.
All 30 comparisons with independently issued solo requests matched. The four-request steady overlap
lasted 17.10 s for code and 17.04 s for chat. At 16,384 input tokens, the shorter 16-output context
test measured 104.77 s cold TTFT (156.4 input tok/s), 18.45 tok/s resumed solo and 29.98 tok/s
aggregate across four resumed requests, including a steady overlap at 54.04 tok/s.
[Standard decode](ultra-tp4-standard-decode.json) · [Standard concurrency](ultra-tp4-standard-concurrent.json) · [16K context](ultra-grid-4-warm-16384.json)

### Extended Ultra context results

Each fresh server used a 65,536-token context and generated 16 tokens per request. TP1 used one slot and a disabled prefix cache. TP2 and TP4 used four slots and a 6 GiB prefix cache. Cold rows recorded zero cached input tokens. Every resumed row reused all but the final input token and reproduced the cold token hash. The aggregate spans all four requests. The steady value covers only their common decode interval.

| Cards | Input tokens | Cold TTFT (s) | Effective input (tok/s) | Cold decode (tok/s) | Resumed TTFT (s) | Resumed solo (tok/s) | Four aggregate (tok/s) | Four steady (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 32,768 | 200.01 | 163.8 | 17.25 | 0.061 | 18.35 | 21.59 | 53.30 |
| 4 | 65,504 | 392.59 | 166.9 | 18.01 | 0.066 | 18.17 | 21.43 | 51.78 |
| 2 | 32,768 | 202.95 | 161.5 | 18.34 | 0.061 | 18.35 | 28.54 | 55.90 |
| 2 | 65,504 | 410.09 | 159.7 | 18.16 | 0.067 | 18.16 | 28.16 | 50.91 |
| 1 | 2,048 | 13.98 | 146.5 | 18.35 | — | — | — | — |
| 1 | 8,192 | 61.86 | 132.4 | 17.40 | — | — | — | — |
| 1 | 32,768 | 245.19 | 133.6 | 18.15 | — | — | — | — |
| 1 | 65,504 | 483.86 | 135.4 | 17.25 | — | — | — | — |

[TP4 cold and resumed](ultra-grid-4-warm-32768-65504.json) · [TP2 cold and resumed](ultra-grid-2-warm-32768-65504.json) · [TP1 cache disabled](ultra-grid-1-cold-2048-8192-32768-65504.json)

A [per-rank weight inventory and checksummed device read](https://github.com/supernovae/TensorFold/blob/de1b2cc83ab48c8c43969224c3acf431cd4bd8c2/docs/receipts/qwen4-b70-tfq/traffic/README.md) estimates 3.51 GB of selected dense, vocabulary and expert weights on the busiest TP4 rank per solo token for Ultra, versus 3.41 GB for Micro under uniform top-eight routing.
