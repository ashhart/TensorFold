# Amazon Ergo CUDA operators

The Ergo port contains architecture metadata and CUDA operators for spherical residual boundaries,
per-head normalization, interleaved rotary positions, sigmoid routing, squared ReLU and two-projection
TFQ experts. The CUDA runtime exposes these operators to callers; a complete native serving opener
and forward pass are not included in this port.

The config readers require the published geometry and policy fields. They read `local_attention_window`,
`global_attention_every_n_layers`, `moe_routed_scaling_factor` and `first_dense_intermediate_size`.
The dense first-layer width is separate from the routed expert width. Missing or malformed required
fields are refused with the field name. The implemented routing method is `sigmoid_topk`, with
`moe_expert_output_rms_norm` enabled; other policies are refused.
Supported Ergo geometry allows at most 256 experts and 128 layers; larger counts are refused by field name.

The numerical checks use synthetic data. They cover the intended hidden and expert widths, all
stored TFQ rates, prompt and decode rows, repeated execution and independent streams. The fused
residual also checks both sides of its 8192-element implementation boundary.

Build the focused checks without compiling unrelated CUDA images:

```sh
zig build test-cuda-ergo-host
zig build test-ergo-contract-host
zig build install-cuda-ergo-contract
zig-out/bin/tf-ergo-contract ergo.fatbin tfq5.fatbin
```

The final command requires a CUDA device and the two images compiled from the maintained sources
and flags. A nonzero exit means a numerical check, planted control or resource comparison failed.
The compiler records cover nvcc 13.0 on sm_80, sm_86, sm_89, sm_120 and sm_121; later compiler
versions remain pending. Compilation and host checks do not establish a device result.

No released checkpoint has been loaded for this port. The release's modeling implementation was
unavailable for comparison, so its agreement with the port's BF16 rounding points remains unverified.
Full-model logits and token equality, prompt partitioning, concurrency and DSpark drafting also
require the missing forward integration and device evidence. DSpark configuration describes metadata;
it does not enable a drafter.

The supplied [Amazon Ergo Open-Weights License](../licenses/amazon-ergo.md) accompanies the
architecture metadata. No checkpoint tensors or release fixture values are included.
