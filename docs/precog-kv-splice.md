# Request-Local External BF16 State Splice & Capture (`PCKV v1`) for Flash Next

TensorFold's Flash Next Metal backend (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`) exposes an opt-in, request-local, bit-exact BF16 state splice and capture seam on `/v1/chat/completions`.

## Design & Invariants

- **Default-off & zero overhead:** Requests without `precog_splice_path` or `precog_capture_path` follow the unmodified prompt-cache and lane path.
- **Zero Metal shader edits & zero lossy paths in TensorFold:** `precog_splice.zig` copies raw post-RoPE BF16 QSA `K`/`V`/`Idx` tensors (and optional DeltaNet `cs`/`so`, PLE `cin`, and MTP `K`/`V`/`Idx` slices) directly into the request's Metal session buffers.
- **No shared prompt-cache pollution:** Spliced requests clear `marks` and mark `reuse.spliced = true`; capture requests bypass shared prompt-cache lookup and cut a clean chunk boundary at `capture_begin + capture_cnt`.
- **Single-lane & multi-lane support:** Wired identically into both `flashnext_host.zig` (via `flashnext_precog.zig`) and `flashnext_batch_host.zig` (`prefill_metal.zig` + `lane_stream.zig`).

## Binary Layout (`PCKV v1`)

24-byte little-endian header followed by contiguous BF16 payloads:

| Offset | Type | Field | Description |
| --- | --- | --- | --- |
| `0` | `u32` | `magic` | `0x564B4350` (`"PCKV"`) |
| `4` | `u32` | `version` | `1` |
| `8` | `u32` | `begin` | Prompt token offset where the spliced span starts |
| `12` | `u32` | `cnt_map` | Number of spliced token rows (`[begin, begin + cnt_map)`) |
| `16` | `u32` | `n_qsa` | Number of full-attention QSA layers (`12` for FlashNext-125B, `10` for Qwen4-35B) |
| `20` | `u32` | `flags` | Bitmask: `0x1 = FLAG_DELTANET`, `0x2 = FLAG_PLE_CIN`, `0x4 = FLAG_MTP` |

Payload order:
1. For each QSA layer `l in 0..n_qsa`: `K [cnt_map, 512]`, `V [cnt_map, 512]`, `Idx [cnt_map, 128]` (BF16, `2304` bytes/token/layer).
2. If `FLAG_MTP`: MTP layer `K, V, Idx` (`cnt_map * 2304` bytes).
3. If `FLAG_DELTANET`: for each linear DeltaNet layer, `cs` row (`csRowBytes()`) followed by `so` row (`soRowBytes()`).
4. If `FLAG_PLE_CIN`: `PLE_TAIL * wide * 2` BF16 tail activations.

## Request Parameters (`/v1/chat/completions`)

- `precog_splice_path` (`string`): Path to a `PCKV v1` file to splice into the active session. Prefix tokens `[0, begin)` are prefilled natively (reusing prefix cache when cached `<= begin`), `[begin, begin + cnt_map)` are copied from the file, and the remaining tail `[begin + cnt_map, prompt.len)` runs natively through TensorFold.
- `precog_capture_path` (`string`), `precog_capture_begin` (`u32`), `precog_capture_cnt` (`u32`), `precog_capture_flags` (`u32`): Capture exact native session state at token `begin + cnt` for round-trip exactness verification or external dataset/sidecar calibration.

## Verification Receipts (`Qwen3.8-Flash-Next-MLX-oQ4-MTP`, Apple M2 Ultra)

### 1. Exact Round-Trip Capture -> Splice Parity

| Regime | Prompt Tokens | Mode | Bit-Exact Greedy Match | Wall (Native -> 12-QSA Splice) |
| --- | ---: | --- | --- | --- |
| Dense (`< 2048` QSA) | 1,489 | Single-lane & `--parallel 2` | `EXACT_BIT_MATCH=True` | `3.48s -> 2.14s` (`1.63x`) |
| Sparse (`> 2048` QSA) | 4,629 | Single-lane & `--parallel 2` | `EXACT_BIT_MATCH=True` | `8.73s -> 2.19s` (`3.99x`) |

### 2. External Sidecar Integrations ([b-ostrov/PreCog-kv](https://github.com/b-ostrov/PreCog-kv))

External clients can consume this seam without modifying TensorFold's served exactness:

- **Two-Box CUDA/Spark KV Teleportation (`NativeMapperV3`):** Across 13 unseen structured incident, billing ledger, and OOD CSV/YAML/UUID tasks (`3.1K-12.6K` tokens), external pure-BF16 `PCKV v1` splicing achieved `13/13 (100%)` parity with native TensorFold while reducing total wall time from `273.94s` to `102.59s` (`2.67x` over LAN; `~79.68s` / `3.44x` estimated over direct 100GbE). Weights: [B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2](https://huggingface.co/B-ostrov/PreCogKV-Qwen3.8-Next-Flash-Decider-Flash-1.2).
- **Single-Mac Dormant-ANE Gatekeeper Sidecar (zero external GPU):** Running a 100%-ANE CoreML Gatekeeper (`21,047/21,047` ANE ops, `0` GPU/CPU fallbacks, `272.9 ms` p50) + Steering Projector (`99/99` ANE ops, `0.881 ms` p50) continuously via `IOSurface` + 4 KiB atomic seqlock during live TensorFold v1.4.10 Metal decode passed strict ABBA (`OFF -> ON -> ON -> OFF`) zero-contention checks (`< 2%` delta):
  - Projector sidecar (`sidecar-loop`): decode `62.23 -> 63.08 tok/s` (`+1.36%`), TTFT `+0.54%`.
  - Full 32-layer Decider + Projector (`chain-loop`, 100% continuous duty cycle): decode `63.03 -> 61.85 tok/s` (`-1.87%`), TTFT `+0.69%`.
