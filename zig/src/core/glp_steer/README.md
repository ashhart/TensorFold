# Weightless GLP steering, Slice 1

This original host core has no GPU dependencies, automatic file loading, serving flag,
environment lookup or inference call site. Import `core.glp_steer` and explicitly call
`load(allocator, io, path)` or `parse(allocator, bytes)` to obtain owned directions.
Call `Steering.deinit()` to release them. `parse` copies its input's directions.

## Container profile

Containers use little-endian GGUF version 3, with the following metadata keys.
The steering spec version is separate from the GGUF version.

| Key | GGUF value type | Required value |
| --- | --- | --- |
| `glp_steer.spec_version` | UINT32 (4) | 1, 2 or 3 |
| `glp_steer.mode` | STRING (8) | `project` |
| `glp_steer.rank` | UINT32 (4) | 1 |
| `glp_steer.alpha` | FLOAT32 (6) | finite, 0 through 8 |
| `glp_steer.hook_point` | STRING (8) | `residual_stream_post_layer` or `hc_fold_pre_engram` |
| `glp_steer.content_sha256` | STRING (8) | optional 64 hexadecimal characters |
| `general.alignment` | UINT32 (4) | optional power of two, 1 through 65536; default 32 |

Spec 3 requires an explicit hook. Specs 1 and 2 default an absent hook to
`residual_stream_post_layer`. Negative zero alpha becomes positive zero. Duplicate
metadata keys and unknown keys in the `glp_steer.` namespace are refused. Other
metadata values are skipped with bounds checks; nested GGUF arrays are refused.

Every tensor is named `direction.<layer>`, using canonical unsigned decimal UINT32
layer indices without leading zeros. All tensors must have one nonempty dimension
of the same width, F32 type (0), aligned offsets relative to the aligned data section,
disjoint byte ranges, finite elements, and squared norm within 0.001 of one.
Norm validation accumulates FP32 elements in FP64 without modifying them.
At least one tensor is required. Directions are returned in ascending layer order.

When present, the checksum is always verified against concatenated raw little-endian
FP32 tensor bytes in ascending layer order, excluding padding and metadata. This
includes signed zero bits. A mismatch refuses the whole container. An absent checksum
sets `content_verified` to false. This digest detects content corruption; it does not
authenticate the metadata or establish the publisher's identity.

The file loader checks regular-file status, limits snapshots to 256 MiB, reads the
opened handle and checks its size and modification time again. Callers must supply
stable regular files; a concurrent path replacement or writer is outside this API's
snapshot guarantee. No partially validated model escapes on errors or OOM.

## Projection API and arithmetic

The projection contract separates exact FP32 invariants from the BF16
quantization boundary. Exactness below means the stated strict, sequential FP32
evaluation, rather than an unrounded real-number dot product.

`projectStreamsF32(enabled, streams, stream_count, direction, alpha)` treats `streams`
as consecutive FP32 rows of `direction.len`. Each row gets its own dot product and
rank-one shift. At alpha one, success guarantees each output dot equals exactly zero.
`projectMeanFoldF32(enabled, streams, direction, alpha)` requires four rows and applies
one shared shift from their mean. Success preserves every coordinate's pairwise FP32
differences; at alpha one the sequential output mean dot also equals exactly zero.
These are checked postconditions for every successful call, with no equality tolerance.

FP32 cancellation, subtraction rounding and approximately unit directions can prevent
those equalities. The FP32 APIs preflight every output invariant and return
`InexactProjection` before any mutation if it cannot hold. They do not normalize a
direction, repair outputs, reassociate reductions or silently relax an equality.
Supply validated, immutable directions disjoint from the writable rows.

`projectStreamsBf16` and `projectMeanFoldBf16` have the corresponding signatures using
BF16 `u16` rows. They use the same internal FP32 scale/subtraction functions without
the FP32 exactness admission check, then one IEEE BF16 round-to-nearest-even (RNE)
conversion per element. They retain the prescribed result for all admitted geometry,
including inputs the checked FP32 APIs must refuse. No intermediate is rounded to BF16.

All four functions return immediately when disabled or alpha equals either signed
zero, before validation or any buffer read/write. Thus off is unconditionally
0-ULP bit-identical, including NaN payloads and signed zeros, even with invalid geometry.
They accept no allocator and allocate no scratch, heap or VRAM. Invalid active alpha
or shape refuses before mutation. All arithmetic is strict sequential FP32 without FMA.

## Exact BF16 rounding boundary (1-ULP contract)

For each internal FP32 result `x`, the output bits must equal `RNE_BF16(x)` exactly;
the 1-ULP bound is not permission to differ from that result by one encoded value.
For finite `x` with finite rounded output, let `u` be the enclosing BF16 interval's
spacing (one local ULP). Then `abs(widen(output) - x) <= u/2 <= u`.
At binade boundaries use the interval containing `x`; subnormals use `u = 2^-133`.
Midpoint ties choose the even retained bit. Infinity is preserved, NaNs are quieted,
and finite overflow rounds to signed infinity; these class rules replace a finite
absolute-error bound when the rounded result is nonfinite.

Independent quantization errors can break orthogonality or pairwise differences.
In real arithmetic the difference of widened outputs deviates from the difference of
FP32 intermediates by at most the two rounding-error bounds' sum; evaluating that
difference in FP32 can add subtraction rounding. Approximately unit directions retain
a norm residual before quantization; BF16 APIs make no universal exact active-mode invariant claim.
The preserved unit-direction counterexamples explicitly require an exact FP32 zero
dot followed by BF16 dot `0.0078125`, and exact FP32 difference `255` followed by BF16
difference `254.75`. Tests also cover refusal of inexact FP32 invariants, exhaustive
BF16 interval midpoint/neighbor rounding on both signs, and unconditional off identity.
Whole-model execution, quality, device speed and VRAM measurements await later slices.

Run `zig build -j2 test-glp-steer-host` for Debug and add
`-Doptimize=ReleaseSafe` for ReleaseSafe. The named step defaults to Debug independently
of the existing build's default optimization mode.
