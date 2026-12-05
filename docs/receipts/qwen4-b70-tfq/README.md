# Qwen4 TFQ packed weights on Arc Pro B70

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
