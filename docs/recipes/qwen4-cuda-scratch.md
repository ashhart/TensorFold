# Qwen4 CUDA transient scratch lifetimes

The audit below uses base `4a5e6c98577116e518c922c6b5e1bcc084f8d856` and the
`families/qwen4` CUDA graph. It covers all transient device allocations in the
forward arena, including optional PLE, dense FFN and routed experts. The batch
size is M, H is hidden width, S is HC streams, L is HC rank, I is FFN width,
V is vocabulary size, K is routed slots, and C is the attention cache capacity.
Every arena allocation starts at 16-byte alignment; element sizes below are bytes.

`gpu_ops.zig` emits each layer in this order: PLE, attention HC, GDN or QSA,
attention writeback, MLP HC, FFN, MLP writeback. Readout HC and the head follow the
last layer. Intervals below are inclusive GPU execution phases, rather than host
allocation or launch-return times. A write-only result's last use is its writer.

| Buffer | Bytes | First write | Last consumer |
| --- | ---: | --- | --- |
| residual h | M H S 2 | embedding upload/copies | readout HC norm, or final feature copy when enabled |
| HC partial sums, each boundary | M H S / 256 * 4 | HC sum | HC norm |
| HC normalized rows | M H S 2 | HC norm | injection projection; readout: HC mix |
| HC raw low rows | M L 2 | down projection | low activation |
| HC low rows | M L 2 | low activation or down-act | up projection or up-mix |
| HC up rows | M H S 2 | up projection | HC mix |
| HC mixed rows | M H 2 | HC mix or up-mix | last branch input read, described below |
| HC mix sums | M H / 32 * 4 | HC mix | HC mix (write only) |
| HC raw injection | M S 2 | injection projection | injection activation |
| HC injection | M S 2 | injection activation | residual writeback |
| packed mixer input | M projection_width 2 | first projection row copy | GDN conv-save copies; QSA output gate |
| packing product, one reusable slot | M matrix_output_width 2 | that matrix projection | its final row copy |
| GDN gated rows | M value_width 2 | GDN chain | output projection |
| GDN sums | M value_width / 32 * 4 | GDN chain | GDN chain (write only) |
| GDN/QSA projected output | M H 2 | output projection | attention writeback |
| QSA gated rows | M heads 256 2 | external output gate | output projection |
| dense gate and up, including shared expert | M I 2 each | respective projection | SwiGLU |
| dense/shared activation | M I 2 | SwiGLU or shared expert gate/up | down projection |
| dense FFN output | M H 2 | down projection | MLP writeback |
| router logits | M experts 2 | router projection | route selection |
| shared gate | M 2 | shared router projection | routed/shared mix |
| shared output | M H 2 | shared down projection | routed/shared mix |
| picks | M K 4 | route selection | final ID-using expert launch or grouping pass |
| weights | M K 2 | route selection | routed/shared mix |
| expert activation | M K I 2 | expert gate/up | expert down |
| expert output | M K H 2 | expert down | routed/shared mix |
| MoE output y | M H 2 | routed/shared mix | MLP writeback |
| selected logits | selected_rows V 2 | head projection | draw/logprob and last-logit copies |
| fused argmax parts | selected_rows ceil(V/256) 16 | argmax partials | argmax merge |

Attention HC mixed rows are last read by the last input projection of the mixer.
MLP HC mixed rows are last read by up for a dense FFN. For a MoE FFN, shared up
and routed gate/up or input rotation must both finish reading them. Readout mixed
rows are last read by the head. The paired EXL3 path
queues an event join before the mix; writeback follows that join on the main
stream. No arena bytes are reclaimed before that stream dependency.

The unfused HC path bounds both existing CUDA HC shortcuts: down-act omits the
raw low allocation, and up-mix omits the up and mix-sum allocations. Projection
chunking and packing reuse retain the original launch and copy order.
At M=1, packing projects directly into output slices, so the packing product and
row copies are absent.

| PLE buffer | Bytes | First write | Last consumer |
| --- | ---: | --- | --- |
| embedding | M ple_dim 2 | staged upload | final PLE projection |
| packed projections | M (H S + H) 2 | key projection row copies | PLE gate |
| packing product | M max(H S, H) 2 | projection | final row copy |
| gated rows | M H S 2 | PLE gate | PLE convolution kernel's norm |
| normalized rows | M H S 2 | PLE convolution kernel | convolution input construction |
| convolution input, each segment | (segment_rows + tail) H S 2 | tail/normalized row copies | tail snapshot copies |
| sums, each segment | segment_rows S 4 | PLE gate | PLE convolution kernel's norm |

Here `tail = (ple_conv - 1) ngram`. Each segment has its own convolution input and
sums. The reservation includes all segment tails and their alignment padding.
The residual remains at its original address through both PLE and writeback.

## QSA launch intervals

The order is upload (0), prep (1), pool (2), scores (3), select (4), chunks (5),
merge (6), optional internal gate (7), diagnostic observation (8), and external
consumption (9). The normal CUDA graph uses the external output gate, preserving
its existing rounding. `cuda_scratch.zig` records these intervals explicitly.
`cuda_attention.sizes` remains the authority for extents at the live context.

| View | Transient | Required alignment | Interval |
| ---: | --- | ---: | --- |
| 1 | position base | 4 | [0,6] |
| 7 | normalized/rotated query | 16 | [1,5] |
| 10 | index query | 16 | [1,3]; dense-only: [1,1] |
| 13 | scores | 4 | [3,4] |
| 14 | selected token IDs | 4 | [4,5] |
| 15 | selected counts | 4 | [4,6] |
| 16 | sparse flags | 4 | [4,6] |
| 17 | partial attention output | 8 | [5,6] |
| 18 | partial maxima | 4 | [5,6] |
| 19 | partial denominators | 4 | [5,6] |
| 20 | merged attention | 2 | [6,7] with internal gate; otherwise [6,9] |
| 21 | internal gated output | 2 | [7,9] |
| 22 | internal gate sums | 4 | [7,9], retained for external callers |

The arena reserves 16-byte alignment for every view, meeting each kernel's
minimum. Dense-only calls omit views 13 through 16, whose kernel arguments are
unused. Calls without the internal gate omit 21 and 22. Trace mode retains every
active transient through phase 9 so observations see the original intermediates.
Read-only weights, packed inputs, and persistent KV/index/pooled views always stay
disjoint from writable scratch, even when their execution phases differ.

## Planning and ownership

`scratch_lifetime.plan` is a pure deterministic first-fit planner in descriptor
order. It checks power-of-two alignment, inclusive intervals, extent arithmetic,
capacity and every pair of overlapping lifetimes. Zero-byte inactive descriptors
consume no space. The encoder independently rejects live aliases before launching.
Neither the planner nor its validator allocates host memory.

The outer reservation deliberately keeps every bump allocation alive through its
boundary writeback. It plans the residual across all boundaries, common attention
HC/PLE across the alternative GDN and QSA envelopes, MLP separately, and readout
with selected logits or argmax parts. QSA's reservation includes trace retention;
normal QSA execution uses its smaller phase plan. These conservative reservation
intervals can be longer than the exact consumer intervals above.

CUDA admission reserves logits for the verification window, at most 128 rows.
`Engine.forwardRowsFull` enables a wide last-only batch only for `.last` or `.none`
heads, one segment, a capable GPU, no trace, no loop and an eligible cascade phase.
Those heads produce one logit row or none. All-row, interior-window and traced
calls retain the ordinary batch limit of 16 rows per segment, and each owned
state also enforces its configured window. Their total cannot exceed
`min(128, window * streams)`, the bound charged by `verifyRows`.
Charging every wide prompt row for logits could force the existing admission
ladder to choose smaller chunks at the same memory budget. Refs #8040.

When an MTP head is present, admission also retains its previous one-window scratch
floor because that head can borrow the target arena. Separately allocated MTP
arenas keep their previous conservative reservation. The MTP input preparation
prefix therefore retains its original budget and remains below its layer mark.

CUDA writeback rewinds only after the residual launch and optional trace read are
encoded successfully. All subsequent writes use the same inference stream.
Failure leaves the previous allocation mark intact. The arena's allocation,
drain, poison and release ownership rules remain in force.

Persistent state, KV cache, weights, RoPE tables, drafter taps, pinned upload owners,
and preallocated expert-owned routing/rotation workspaces are outside this plan.
Their existing budgets and ownership remain unchanged. Host embedding/PLE staging
is released through its existing upload custody. No kernel or arithmetic changes
are required. Smaller reservations can admit a wider existing CUDA prefill window
at the same device-memory budget. Expert formats retain their existing row limits.

Run `zig build test-qwen4-cuda-prefill-plan-host test-qwen4-cuda-prefill-plan-safe-host -j2`
for Debug and ReleaseSafe admission, forward-bound and allocation proofs.
Run `zig build test-qwen4-scratch-host test-qwen4-host -j2` for broader host proofs. The
focused tests print reservation and QSA workspace bytes for M=16,64,256,512,2048
at C=32768, test all live bytes and guards, exercise the actual encoder with a
launch recorder, and reject planted live aliases, alignment errors and overflow.
Host tests and compile checks do not establish whole-checkpoint CUDA qualification.
