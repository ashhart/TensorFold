# Inspect UTQ checkpoints on CPU

Run these commands from the repository root. The [format specification](https://github.com/swbiggart/utq/blob/60690ac1942a4fa09d644a940b84406fc6c36bfc/SPEC.md) describes the wire layout. The reader takes an explicit local path and never downloads weights.

```sh
zig build -Dfixed-cpu test-utq-format
zig build -Dfixed-cpu utq-inspect -- shard "$SHARD"
zig build -Dfixed-cpu utq-inspect -- dir "$CHECKPOINT"
```

- `shard` checks the header and tensor spans, then prints projection metadata. It leaves payload bytes unchecked.
- `dir` checks the manifest, index, shard hashes and any declared compatibility fingerprint. An unsupported feature in the manifest returns `UnsupportedRequiredFeature` before the reader opens the shards. A shard that requires an auxiliary feature missing from the manifest returns the same error during header validation. For complete checkpoints the reader parses and validates `config.json` when present, even with strict UTQ checks disabled. Group-64 INT8 projections, NF4 per-layer embeddings and NF4 multi-token prediction weights are supported. Mixed-rate checkpoints requiring `per_expert_bpw`, `rate_1p0`, and `rate_high` are supported.
- For a declared compatibility fingerprint, use ASCII MoE scale names and seed strings. The reader rejects non-ASCII inputs to this normalization step with `InvalidCompatFingerprint`. It accepts direct snapshot links to regular files in the same Hub repository’s blob directory and rejects chained external links.

## Auxiliary weights

Complete checkpoints with auxiliary features require a `config.json` that agrees with the manifest. The reader checks passthrough shards even when neither file declares auxiliary features. It rejects undeclared INT8 projections and packed NF4 embedding or prediction weights. Each `*.weight_scale` tensor must belong to an INT8, NF4 or FP8 weight. A `*.scale` tensor beside a matching ordinary weight also fails validation.

Directory verification checks scale shapes and hashes the shard bytes. It does not decode each scale. `readGroup` rejects a non-finite scale with `InvalidAuxScale` when it reads the affected group. Keep the files immutable while the plan is in use. The reader checks the inode and size of each supplied file.

- `InvalidAuxIndex` means the plane, row or group is out of range.
- `TruncatedAuxTensor` means a supplied file is shorter than expected or a group read ended early.
- `WrongAuxShard` means a supplied file has a different inode or is larger than expected.

## Check a published layer

The regular tests use all 48 pinned vectors. For a separate full-layer check, set `SHARD` to the downloaded [Qwen4 layer 0 source](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources/blob/ff4b37dfcd414df5801646dcf091ca069ca10ff6/model-utq-L000.safetensors) (423,572,352 bytes). Allow several GiB of free RAM for the decoded buffers.

```sh
zig run -O ReleaseFast --dep utq_format \
  -Mroot=zig/tests/utq_source_check.zig \
  -Mutq_format=zig/src/core/utq/utq.zig -- "$SHARD"
```

The check verifies the [published SHA-256](https://huggingface.co/swbiggart/Qwen4-35B-A3B-UTQ-Sources/blob/054cb235fabef3b48bb17597418a5528cdc3dfb5/utq_index.json) before decoding any weights. For each of eight projections it compares two SHA-256 digests with the [0.1.0 reference decoder](https://github.com/swbiggart/utq/blob/ca896e2f2912802fd73637f5db4e0b1b30c72e99/reference/utq_decode_ref.py). The inputs to the digests are the signed INT8 codes and the little-endian rotated FP32 weights returned by `decode_codes_and_wrot_bytes`, concatenated in expert order. A mismatch exits with an error.

## Check Metal projection exactness

On Apple Silicon, run the host, shader and live device checks together.

```sh
zig build check-utq-metal-shaders test-utq-metal-host test-utq-metal-store-gpu
```

Dense throughput groups share one decoded weight across up to 32 rows. Routed and auxiliary groups use up to 16 rows.
Each SIMD group stages its own eight-column BF16 input tile above eight rows. Smaller groups read the rows directly.
Gate and up share the input reads and retain separate FP32 accumulators. Each dot still uses 16 contiguous chunks,
eight ordered FMAs per column block and the same pairwise final join.

Qwen4 can reuse a rotation within a group of sibling projections, including packed inputs. The input address, signs
address, row count, input width, padded block count and scratch address must match. The graph drops the saved rotation
when the sibling group ends or another operation overwrites scratch.

The device tests compare BF16 words with the single-row kernels, including partial groups and mixed expert formats.
They also check the rotated inputs and activations against the scalar FWHT and require a one-bit fault to fail each check.
