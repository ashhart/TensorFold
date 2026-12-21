# Experimental NemoChonk expert compaction

The Metal loader keeps the checkpoint's full expert storage by default.
`TF_NEMOCHONK_MOE_COMPACT=1` explicitly enables experimental c4x2 storage compaction.
This switch changes W2 accumulation and may change logits and generated tokens.
It is not a lossless arithmetic mode or a model-qualified serving configuration.
The checkpoint files stay read-only; the loader prepares GPU-owned buffers.

The planner retains live W2 columns, packs W1 rows and W2 nibbles without requantization,
keeps each original scale table and publishes aligned per-expert metadata.
Both decode and tensor-unit prefill have compact dispatches; M1–M4 do not load NAX pipelines.
The raw slab is released only after the packing command buffer completes successfully.
Both projection widths must fill 64-column staging tiles; unsupported geometry or
insufficient savings retains the original slab.
Invalid switch values are refused rather than enabling compaction implicitly.

Preserving stored values does not preserve a floating-point computation.
The compact W2 kernels move terms between lanes, split each original 32-element group into
four-element products and remove zero products. A source-backed FP32 replay with BF16 inputs
has a finite dense result of `0.0` and compact result of `1.0`.
An all-zero W2 row with a NaN activation also changes NaN to zero when every column is removed.
The default policy is covered by a host regression and never selects these compact kernels.

The raw-slab software prefetch keeps the existing dot expressions, per-group scale FMA,
per-lane group order and reductions. The shortlist keeps precise exponentials and main's
partition sizes. Dense NAX descriptors, packed-head guards, LBF11 verification and concurrent
scratch ownership retain main's policy.

Host lint, ABI/layout tests and native compile checks do not qualify Apple execution.
Before claiming device support or speed, run replacement contracts on the served shapes:
nonfinite classes, repeats and guards, raw-versus-compact output bits, independent FP64 error,
accumulation stress, and measured compile/launch limits on each supported chip and Xcode release.
Also compare plain/drafted, resumed/fresh, solo/concurrent and prompt/decode seams at the same
checkpoint and settings. The compact kernels currently have no device replacement registration
or resource receipts. No bit-exact or performance claim is made for the opt-in path.
