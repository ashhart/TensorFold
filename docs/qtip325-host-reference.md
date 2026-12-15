# QTIP325 host reference

This module is a host-only coding reference. It has no inference, checkpoint, shader or live format dispatch caller.
Its deterministic Gaussian codebook and little-endian window format are retained.

Configurations support L=1..16, kV=1..L and V=1..16. Scale must be positive and finite, at most max-f32/16 so every
codebook emission stays finite. Targets must be finite. The encoder minimizes blockwise f64 squared error over
the actual scaled f32 decoder values. A rounded transition-cost tie keeps the lowest predecessor index; a terminal
tie keeps the lowest terminal index. This defines the repaired reference objective, not byte identity with the
draft encoder's unscaled f32 objective. Independent tiny packed-stream enumeration checks the optimal cost.

Size and window helpers are fallible and use checked usize arithmetic. Zero blocks need zero bits/bytes and write
nothing. Encoding requires exactly n*V target values; decoding requires at least n*V outputs. Stream buffers need
at least bytesFor(config,n) bytes. Larger stream/output tails stay unused; encoded padding bits are zero.

The preset uses 13n+3 bits for n nonzero four-value blocks: 3.25 bits/value asymptotically, with finite-block overhead.
Its decoder supports multiple windows independently. Encoding scans exact predecessor candidates, hoisting each
state's emission without regrouping rounded predecessor comparisons. Defaults limit scratch payload to 64 MiB
and work to 16 Mi state-component/candidate evaluations. The real preset's one-block encode fits; its second block
exceeds the default work budget and returns ReferenceBudget before allocation. Explicitly increasing Limits is an
operator choice for a slow reference, not a GPU or serving implementation.

Invalid configurations, overflow, short buffers, nonfinite targets and exceeded budgets return named errors before
allocation or output writes. Every acquired scratch owner is released immediately on later failure. Allocation
failure leaves the output stream untouched. The host tests include all allocation boundaries and output guards.
