# Inspect UTQ checkpoints on CPU

Run these commands from the repository root. The [format specification](https://github.com/swbiggart/utq/blob/ca896e2f2912802fd73637f5db4e0b1b30c72e99/SPEC.md) describes the wire layout. The reader takes an explicit local path and never downloads weights.

```sh
zig build -Dfixed-cpu test-utq-format
zig build -Dfixed-cpu utq-inspect -- shard "$SHARD"
zig build -Dfixed-cpu utq-inspect -- dir "$CHECKPOINT"
```

- `shard` checks the header and tensor spans, then prints projection metadata. It leaves payload bytes unchecked.
- `dir` checks the manifest, index, shard hashes and any declared compatibility fingerprint. An unsupported required feature returns `UnsupportedRequiredFeature` before the reader opens the shards. The core reader alone rejects complete UTQ 0.1.0 Qwen4 checkpoints because they require auxiliary formats.
- For a declared compatibility fingerprint, use ASCII MoE scale names and seed strings. The reader rejects non-ASCII inputs to this normalization step with `InvalidCompatFingerprint`. It accepts direct snapshot links to regular files in the same Hub repository’s blob directory and rejects chained external links.

## Check a published layer

The regular tests use all 36 pinned vectors. For a separate full-layer check, set `SHARD` to the downloaded [Qwen4 layer 0 source](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources/blob/ff4b37dfcd414df5801646dcf091ca069ca10ff6/model-utq-L000.safetensors) (423,572,352 bytes). Allow several GiB of free RAM for the decoded buffers.

```sh
zig run -O ReleaseFast --dep utq_format \
  -Mroot=zig/tests/utq_source_check.zig \
  -Mutq_format=zig/src/core/utq/utq.zig -- "$SHARD"
```

The check verifies the [published SHA-256](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources/blob/054cb235fabef3b48bb17597418a5528cdc3dfb5/utq_index.json) before decoding any weights. For each of eight projections it compares two SHA-256 digests with the [0.1.0 reference decoder](https://github.com/swbiggart/utq/blob/ca896e2f2912802fd73637f5db4e0b1b30c72e99/reference/utq_decode_ref.py). The inputs to the digests are the signed INT8 codes and the little-endian rotated FP32 weights returned by `decode_codes_and_wrot_bytes`, concatenated in expert order. A mismatch exits with an error.
