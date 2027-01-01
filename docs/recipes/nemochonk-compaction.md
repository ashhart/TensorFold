# NemoChonk expert compaction (retired under Zero-Lossy Pledge)

The Metal loader always keeps the checkpoint's full expert storage and exact W2 reduction order.

`TF_NEMOCHONK_MOE_COMPACT` is retired under TensorFold's 100% Bit-Exact / Zero-Lossy Pledge. The experimental c4x2 compaction path moved W2 terms across lanes, split 32-element groups into four-element products, and removed zero products, which altered floating-point accumulation and could change logits and generated tokens (including turning finite `0.0` into `1.0` and dropping `NaN` activations on zero rows).

TensorFold forbids any output-altering compaction or reduction-order change anywhere, including behind opt-in or default-off environment switches. Always keep full checkpoint expert storage with exact bit-for-bit accumulation.
