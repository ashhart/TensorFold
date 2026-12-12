# EXLR8 format core

EXLR8 stores trellis encodes, native expert units and row-stored dense matrices with manifests that select their
widths. [Kindling AI](https://github.com/kindlingai/exlr8) designed the format, packing, manifests, error tables and
codebooks beyond the original ExLlamaV3 components. Thanks to @kindlingai for publishing the specification and
full-table test vectors. The format is available under MIT or Apache-2.0; TensorFold's implementation is its own.
The original ExLlamaV3 attribution remains in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

The implemented contract is [FORMAT.md at 4376bd61](https://github.com/kindlingai/exlr8/blob/4376bd61/FORMAT.md).
It includes `exlr8-v2` and v4 files and manifests. This page describes shared format APIs. Model-family adapters
and whole-checkpoint device qualification have separate acceptance checks.

## Data formats

- All eight codebooks: mcg, mul1, pmcgx, pmul1x, and their `-f16` forms. A file's tensor suffix selects its book;
  each width may select a different book, and `.mix` binds each expert's id into its checksum.
- Every specified width: scalar books K1-K5, or K6 for FP16; pair books K0.5-K5, or K6 for FP16, in half steps.
  E4M3 rounding and FP16/integer products follow the specification. No weight requantization is performed.
- Dynamic expert geometry, including Qwen4 (hidden size 2048, expert width 512, four units, 256 experts). Shared experts can have their own
  unit count. The GLM defaults remain available when metadata is absent.
- Native MXFP4 and FP8 b32 expert units retain their original bytes and HF orientation.
- Dense trellis, row trellis, int4 g32, int8 with groups of 16, 32, 64 or 128, MXFP8, FP8 b128/b32/row, BF16 and FP32. Both input
  and output sharding layouts are supported where the format defines them.
- Strict `matrices` descriptions, legacy-field agreement, named rotations, multiple dense widths, extra files
  and row ranges in split files.

`codec.Trellis` provides decoded FP32 values. `dense.decode` materializes an HF matrix with the reference's
ordered FP32 Hadamard products. `experts.decodeUnit` materializes a trellis or native unit in HF orientation.
`pack.Pack` retains compressed bytes when preparing either GPU backend.

## Profiles and checked overlays

The generic reader also accepts the documented Amazon Ergo two-projection `up/down` layout and its independent
shared-expert unit count. The fused operators consume the same projection jobs.

`manifest.File.open(allocator, io, root, name)` owns JSON or safetensors profile storage. It rejects a release
that ships both file extensions for one profile. The document supports per-expert/per-unit widths, v4 `requires`,
native stores, dense selections and v2 profiles with one scalar per projection per layer.

`experts.Layer.selected(document, expert, projection, unit)` selects a unit, checks the original stored bytes,
then applies eligible qheal side vectors. `dense.files.selected` resolves a multi-width dense matrix;
`manifest.Overlay.matrix` verifies its base checksum before substituting scale tensors. Overrides must address
an existing eligible tensor with the same dtype and shape; floating-point values must be finite. Codes, signs,
records, indices, checksums and error tables cannot be healed. Base files remain immutable.

`node.slices` reads standalone and bundled packed TP slices. It checks cyclic `(U*expert + unit + layer) % TP`
ownership, per-layer expert counts, store sizes, codebook ids, projection bounds and unit checksums. A standalone
slice can take healed side vectors after its original unit verifies. A bundled slice retains its manifest's
identity and tensor namespace. Use its `Layer.healedUnit` with the original base index: it checks original
offsets, checksums, signs and side vectors before accepting the bundled healed vectors.

## Release coverage

The pinned metadata audit covers these 25 releases and the following feature groups:

| Releases | Declared feature groups |
| --- | --- |
| Qwen4-35B-A3B k4 and k2-k3-k4 | Qwen4 geometry; pmcgx and mul1; scalar and per-unit profiles |
| Kimi-K3.1-Pro k1p5 | Pair states, K1.5 and unrounded pmul1x-f16 |
| Ornith-1.5-9B tessa and k2-k3-k4; Qwen3.8-27B bit235; Gemma-4-E4B | Dense width selections, pair books, row trellis and dense formats |
| DeepSeek-v4.1-flash and native | Per-width books, native units, FP8 b32, split/extra files and TP slices |
| GLM-5.3, GLM-5.3-flash, GLM-5.3-vision-beta | Existing GLM layout; current mul1 encodes; plain extra tensors |
| Hy4-flash; Qwen3.8-Flash-Next; Amazon Ergo; ERNIE-5.5-flash; Drama-3; Inkling-2-mini bit225 and k2-k3-k4; Sage-s2.1-flash | Dynamic MoE geometry, profiles and release-selected books |
| Nemotron-3.5-Parse; Qwen3-ASR-1.7B; Qwen3-VL-Embedding-2B and 8B; EmbeddingGemma-2 | Dense/extra/plain tensor APIs |

The original GLM oracle digests remain regression fixtures. Full payloads for the 25 releases are not bundled
with the source. A metadata audit and synthetic format checks do not qualify whole-model inference. A family
must use these generic APIs and pass its own checkpoint, token and device checks before its native loader can
advertise that release.

## Reference comparisons

Build the standalone FP32 dumper with `zigb tf-exlr8-dump`:

```sh
zig-out/bin/tf-exlr8-dump list FILE [SUBSTRING]
zig-out/bin/tf-exlr8-dump plain FILE TENSOR OUTPUT.f32
zig-out/bin/tf-exlr8-dump dense FILE MATRIX OUTPUT.f32
zig-out/bin/tf-exlr8-dump dense FILE MATRIX OUTPUT.f32 ROOT PROFILE NAMESPACE LAYER
zig-out/bin/tf-exlr8-dump expert ROOT LAYER EXPERT gate STORE OUTPUT.f32
zig-out/bin/tf-exlr8-dump expert ROOT LAYER EXPERT down STORE OUTPUT.f32 PROFILE
```

A dense namespace is `dense.L000`, `vocab` or `extra.NAME`. A profile selects each expert unit independently;
without a profile, STORE is a width name such as `k1p5` or a native store name. Expert output assembles all units
into the complete HF projection. Each dump has a JSON sidecar naming its source, tensor, shape, byte count,
xxhash64 and SHA-256. Compare little-endian FP32 payload bytes with the pinned reference loader's materialized
matrix, before comparing hashes. Trellis materialization is intentionally a host-side reference operation.

Host checks are `test-exlr8`, `test-exl3`, `test-exl3-cuda-host`, `check-exlr8-cuda-host` and
`check-exlr8-metal-host`. The backend contract runners register EXLR8 v4 codebooks and new dense layouts with
FP64 bounds, fixed-order FP32 byte comparisons and planted controls. GPU execution and compiler resource
measurements require separate receipts; unmeasured records remain pending.

## Qwen3.8-27B family placement

The bit235 release has a shared, strict tensor plan for the native Metal and CUDA Qwen paths.
It retains PMCGX k2/k3 payloads and BF16 plain weights, including the MTP head and image tower.
See the [Qwen3.8-27B recipe](recipes/qwen3.8-27b.md#kindling-ai-exlr8-bit235) for its current
options and pending device qualification. The host pack diagnostic supplements the generic
reference dumper; neither is a whole-model inference receipt.

## Ornith-1.5-9B placement

The `kindlingai/ornith-1.5-9b-exlr8-k2-k3-k4` release stores each of its 200 text matrices at K2, K3 and K4,
each width with its own PMCGX trellis, record, checksum and side vectors (`M.kK.` names, FORMAT's dense widths).
The shared Qwen plan reads it on the same Metal and CUDA paths as Qwen3.8-27B. `--variant k2|k3|k4` picks
`manifests/exlr8-manifest-NAME.json` (default `k4`; a folder with `bit235` keeps it). Only the selected width is
read, record-checked and checksum-verified; the other widths are header-checked and left unread. MTP and image
tensors stay BF16. See the [Qwen3.8-27B recipe](recipes/qwen3.8-27b.md#kindling-ai-exlr8-ornith-15-9b) for options and
pending device checks.

## Gemma 4 E4B family placement

The Gemma adapter binds all three text profiles, including recorded BF16 projections and the K4 per-layer
row table. See the [Gemma 4 E4B recipe](recipes/gemma-4-e4b-exlr8.md) for selection, file validation,
unbound towers and pending device qualification.

## Qwen3-ASR placement

Kindling AI's Qwen3-ASR-1.7B K4 release (`exlr8-v2`) ships flat `exlr8-dense-{audio,text,global}-NNN` and
`exlr8-vocab` files, each with a SHA-256 digest file under `hashes/`. All 708 of its tensors bind to the BF16
checkpoint's slots. Each file's digest and padding, and each matrix's record and 128-channel block checksums,
are checked before any device allocation. The 341 trellis K4 (mcg), 2 int4 g32 and 2 FP8-row matrices decode
through the core's FP32 decoder and are rounded once to BF16; norms, biases and convolution weights are read as
stored. The CUDA path uses the BF16 path's slots and kernels, and the stored head must equal the embedding
table, as for BF16. Metal has no Qwen3-ASR path. Device transcripts are pending.
