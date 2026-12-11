# Maxwell component bring-up

The Maxwell RFC has a host component contract in `zig/src/families/maxwell`.
It is not a registered serving family. No released checkpoint schema or complete forward graph is implied.

`config.Components` requires explicit attention, expert and residual-stream geometry and the shared sparse-index
policy. `loader.read` requires a complete, unique mapping from component roles to checkpoint tensor names.
It reads BF16 attention and expert matrices and FP32 router and mHC tensors without conversion.
The binding names in host fixtures are synthetic role names, not a published checkpoint mapping.

The FP64 component references use the shared attention and top-k reference helpers. Routing ranks
`sigmoid(logit) + bias`, breaks ties by lower expert ID, and normalizes the uncorrected sigmoid weights.
The mHC merge consumes supplied post gates and mixing coefficients; it does not infer their projection,
normalization, Sinkhorn convention or placement around attention and MoE.

Run `zig build -Dfixed-cpu test-maxwell-host test-gradient-serving` for host checks.
The tests cover geometry refusals, actual checkpoint bytes, duplicate or incomplete bindings,
causal selected attention, sigmoid-bias ranking and mHC coefficient orientation.

Before adding serving, agree on the full config and tensor map, block-selection policy, mHC arithmetic and
attention/MoE composition order. Retain checkpoint-backed intermediate references for each boundary, then
qualify Metal and CUDA forwards, drafts/plain output, prompt/decode seams and concurrent/solo equality.
