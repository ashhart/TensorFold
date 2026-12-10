# Experimental target NAX Q8

`TF_QWEN4_TARGET_NAX_Q8=1` enables the target mlx8 group-64 repack and NAX single,
packed and HC paths. It requires an existing Metal 4 queue and tensor units.
Unset or `0` skips preparation, repacking, allocations and NAX dispatch. Empty,
whitespace and malformed text are refused by name before model/device work.
This setting does not enable Metal 4 or change `TF_METAL4`'s false default.
Unsupported devices and queues retain the main paths. The Q8 backbone setting
and extracted `enableQ8` helper retain their current behavior and signature.

The enabled kernels reorder sums. Historical contributor token differences
mean this mode is unqualified for byte equality. Do not promote it to default
or infer main equivalence from drafted-versus-plain equality on one build.
No new speed or hardware qualification is claimed by this carry.

## Qualification scaffold

Use the existing kernel contract's weight-only fixture for mlx8, group 64,
BF16 metadata, and guarded device buffers. Bind the same immutable input bytes
to main's scalar/wide projection and the real NAX cache; compare raw output
bytes with a `replaces` baseline hook as well as independent binary64 outputs.
The reference must read original codes/scales/biases, not the repacked buffer.
Test single, partial/full packed projections, HC down/inject/upmix and the
pre-normalized HC route. Compare every intermediate and output separately.

Cover rows 1, 2, 3, 4, 7, 8, 15, 16, 17, 127, 128; N tiles 16/32 and their
edges, K group/tile edges, unaligned offsets, insufficient padding, unsupported
formats/groups/scales, and empty caches. Refusals must precede encoder creation.
Run finite and NaN/Inf class cases, five repeats with input hashes and guards,
replacement byte checks and exact-sum stress inputs that distinguish FP32
from FP16/BF16 accumulation. Plant independent NaN, repeat, tail and sum faults;
each must turn its own gate red before its positive result is evidence.

The host recording suite runs the production cache preparation/repack/dispatch
code and its off/on ownership paths; it does not execute shader arithmetic.
Device contract adapters, compiled resource measurements and canonical receipts
remain required on M5 Ultra. Use M3 Ultra for unsupported-tensor-unit fallback.
Record source/compiler/device identities, full commands, seeds, input/output
hashes and all failed controls. Keep a known equality failure visible; do not
replace a failed byte baseline with a wider tolerance or weaker golden.
