# DeepSeek V4.1 R5-A sidecar host checks

Build the CPU asset tool with `zig build dsv41-assets`. To check an R5-A sidecar, pass the
1017 EXL3 config directory, the adapter directory, the SHA-256 pin of its `loop.json`, and
depth `1` or `2`.

```sh
zig-out/bin/tf-dsv41-loop-check adapter BASE ADAPTER MANIFEST_SHA256 2
```

The tool checks the manifest, contents of the three tensor files, and TP2 weight partition.
It reports the additional device weight bytes and SWA bytes per slot for each rank. These
figures apply to the persistent loop allocations. Add base residency and execution workspace
when setting the device budget. A saved state key includes the base and adapter digests,
depth, rank, and world.

Depth `1` is a single backbone pass with zero loop weight bytes and zero replay SWA bytes.
The tool validates the complete sidecar at either depth.

To run the serial workspace-entry reference, provide the prelude anchor and first core
output as contiguous, little-endian BF16 arrays of shape `[tokens, 4, 5120]`. Write tokens
in order, with four consecutive stream rows per token and 5120 hidden values per row.
Both files must contain the same positive number of whole tokens.

```sh
zig-out/bin/tf-dsv41-loop-check entry BASE ADAPTER MANIFEST_SHA256 ANCHOR PRIOR OUT
```

The reference writes the same shape. It sums RMS terms in stream order and accumulates
both low-rank products in FP32 in increasing input order. The entry result rounds to BF16
once. Projection deltas round to BF16 after scaling. For a row-parallel projection with
reduction enabled, reduce the narrowed rank deltas before adding the result to the reduced
base projection.
