# Qwen4 dense native preparation

Qwen4-35B-A3B, the released `qwen4_moe` shape, has its own page: [which CUDA build serves it](qwen4-35b-a3b-cuda.md).

The `qwen4` and `qwen4_text` adapters prepare a dense version of the related Flash Next architecture.
No released Qwen4-27B checkpoint was available for this preparation.
The supplied kernel notes establish supported shapes, not the complete model configuration.
The synthetic Metal and CUDA device gates below pass; a real checkpoint remains unchecked.

Config admission requires explicit hidden, vocabulary, layer, MLP, HC, GDN, QSA, RoPE and PLE geometry.
It accepts `linear_attention`, `indexed_attention` and the `full_attention` spelling for indexed layers.
It refuses MoE, vision, unknown fields and an undeclared positive MTP head by field name.
Copy proposals use the shared lane core; they do not imply a checkpoint MTP head exists.
Native kernels currently require hidden size divisible by 256, GDN head dimensions 128, convolution length 4,
attention head dimension 256 and index dimension 128.
Each stream window admits at most 16 rows and a shared batch at most 128 rows.
Unsupported geometry is refused before device allocation.

The shared graph is `families/flashnext/forward_graph.zig`.
It owns HC, the GDN/QSA boundary, optional PLE and the dense or routed feed-forward boundary.
Qwen4 uses the shared projection and pointwise operators and geometry specializations of maintained mixer sources.
Existing Flash Next factories retain their fixed checkpoint dimensions and their arithmetic.
The new native adapters use the existing engine API, lane host, prompt cache and verification machinery.
The standalone Qwen4 CUDA engine has an experimental split, rotating FP32 GDN state path behind
`TF_QWEN4_GDN_FRAME_ROTATION=1`; it is default-off and is not qualified for checkpoint-level parity or performance.
Admission reserves projection storage for the maximum configured verification window. It allocates lazily on the first
multi-row arbitrary-prefix verify, then stays resident until engine teardown. Split tracing, Qwen4 KV pages, loop4hc
schedules and HC Cascade are refused until their layouts are integrated and qualified. The setting is read only by this
Qwen4 engine. Flash Next state ownership remains on its existing route.
Full-or-zero prefill avoids projection allocation, but still uses the existing non-recurrent row frames and CUDA prefill
window. This work does not remove that restriction; reducing those frames is a separate integration with #6553.

Living Weights currently has a [host QSA backward and CUDA/Metal implementation plan](qwen4-living-weights.md).
That mathematical check does not enable a Qwen4 learner or qualify a device gradient.

Weights remain as stored: BF16, MLX affine 4/8-bit groups 32/64/128, ModelOpt FP8 or ModelOpt NVFP4.
Each projection keeps its own recipe, scales and bias metadata.
Activations stay BF16 and reductions stay FP32.
Small BF16/F16 vectors widen exactly to FP32; original F32 vectors retain their dtype-specific rounding policy.
HF centered norms use `1 + gamma`.
An MLX namespace must explicitly state whether its norm weights are gamma or prepared scale.
The loader validates every tensor header and PLE hash vector before uploading weights.

Synthetic host tests use an independent binary64 forward with explicit BF16 nodes.
Nonzero native-compatible fixtures exercise the actual loader, packed graph, state, cache and shared lane core
through CPU operator instruments, including every prompt cut, concurrent streams and copied proposals.
These tests establish host integration and state semantics; they do not qualify device arithmetic.
Generated native source tests and normal contract-runner Cases cover the individual operators separately.
Attention uses the shared binary64 softmax reference and its stated BF16-probability error allowance.
The maintained Metal split-softmax retains FP32 probabilities; the CUDA tensor-core path rounds P to BF16.
No cross-backend byte equality or whole-checkpoint HF fidelity is claimed from those bounds.

On a host without GPU toolchains, the shader-free checks are:

```sh
zig build test-qwen4-host test-qwen4-projection-host test-qwen4-gdn-host
zig build test-qwen4-reference-host
zig build test-qwen4-qsa-host test-qwen4-native-mixers-host
zig build test-qwen4-projection-bodies test-qwen4-cuda-bodies
```

The normal Metal and CUDA contract runners collect the new Cases.
New CUDA launch records retain pending measurements until actual compiler receipts exist for each SM.
Before advertising a released checkpoint, check its config and tensor names, run the complete backend contract,
and run fresh/drafted/concurrent/resumed/prompt-cut model comparisons with its actual tokenizer and weights.
Measure cold prefill, decode and memory on each claimed GPU; no rate or memory-fit claim is established here.

The explicit synthetic device gates generate deterministic nonzero safetensors through the real checkpoint writer.
The baseline gate loads the serving native engine and compares all 384 BF16 logits and 12 GPU greedy picks with its
binary64 fixture. The separate 16-row rotation fixture is reproducible from the command and hashes in
`fixtures/native-cuda-rotation-binary64.md`.
Metal uses its FP32 split-softmax probability profile; CUDA retains its BF16 tensor-core probability profile.
The Metal reference declares FP32 RMS scalar and rotary scalar nodes, including its stored FP32 frequency table.
No comparison tolerance or logit mask is used. These backend profiles do not claim HF or cross-backend byte parity.
They require byte equality for five repeats, every prompt cut, saved-state resume, concurrent streams,
partial acceptance and abort/retry. The shared lane adapter also checks copied proposals against plain decoding.
A learned MTP head is not declared by this fixture and remains refused by config admission.

On a Mac with the Metal toolchain:

```sh
zig build test-qwen4-metal
```

This step compiles the production shaders at runtime and executes the GPU. It is separate from default host tests.
`zig build compile-qwen4-metal-device` emits the same executable without executing it or producing shaders.
For CUDA on a GB10, build the runner and embedded images, then run both gates:

```sh
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121
./zig-out/bin/tf-cuda-test qwen4
zig build kernel-contract -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121
```

The `qwen4` runner uses per-engine policies so its traced node oracle and resident reference stay unsplit while a
separate production CUDA engine runs the split replay gate. It also checks that split tracing is explicitly refused,
then compares resident state, split replay state and split accepted-prefix state for every accepted prefix in the
16-row verification window. The comparison includes recurrent matrices, convolution and PLE tails, valid KV/indexer
rows, token history, and the following decode logits and token picks. It additionally exercises two split streams with
mixed acceptance, prefix restore, cancellation, lane release and reuse:

```sh
./zig-out/bin/tf-cuda-test qwen4
```

The focused CUDA runner uses the same production engine and device gate. For a released checkpoint that fits both
layouts, it can also check 102 scored cases (plus two warmups) over two distinct token histories and every acceptance
count in a 16-row window. It reads a resident reference before committing a split verification, then checks the
committed logical state and subsequent decode. CUDA events bracket the ordinary keep call; the times include replay
and commit when replay is required.

```sh
zig build compile-qwen4-cuda-device -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120
./zig-out/bin/tf-qwen4-cuda-device MODEL resident > resident.log 2>&1
python3 tools/zig/qwen4_rotation_receipt.py reference resident.log resident.json
./zig-out/bin/tf-qwen4-cuda-device MODEL split resident.json > split.log 2>&1
python3 tools/zig/qwen4_rotation_receipt.py compare resident.log split.log comparison.json
```

For a directory containing the matching `norms.fatbin` and `qwen4_gdn.fatbin` for both SM120 and SM121, the
focused runner can also check the GDN compile resource records with:

```sh
./zig-out/bin/tf-qwen4-cuda-device limits FATBIN_DIRECTORY
```

The runner prints separate PASS receipts for the traced baseline node oracle, resident device reference, split-trace
refusal, and split production replay. The resident engines explicitly disable frame rotation; normal engine startup
still reads the default-off `TF_QWEN4_GDN_FRAME_ROTATION` setting. The split gate explicitly enables the policy and
does not depend on the process environment for control flow.

With `TF_QWEN4_GDN_FRAME_ROTATION_METRICS=1`, engine teardown reports per-stream submitted recurrent copy payload, recurrent kernel-store payload, snapshot copy
payload, projection copy payload, reserved and resident rollback bytes, and verification-width/accepted-prefix
histograms. These are deterministic software counters; physical DRAM traffic and replay/commit latency are unmeasured.
The synthetic checkpoint does not replace released-checkpoint parity or SM120/SM121 measurements for plain and
drafted serving, latency, throughput, memory high-water, context capacity, cancellation and checkpoint exactness.

`zig build compile-cuda-tests` with the same options emits the runner without installing or executing it.
The normal CUDA contract collects the Qwen4 operators and their planted controls, and resolves all four images
for the 32 new launch registrations. Resource measurements are still required; pending records must fail limits.
Synthetic device success does not qualify an unreleased checkpoint or establish cross-backend equality.

Compile the generated runtime libraries and control variants before opening a device on a Mac with the Metal toolchain:

```sh
zig build test-qwen4-metal-sources -j8
```

This uses the runtime's Metal language and math settings and opens no GPU. The explicit `test-qwen4-metal` device gate
also depends on this compiler check. `emit-qwen4-metal-sources` writes the exact source inputs under
`zig-out/qwen4-metal/` for inspection without invoking a shader compiler.

The source inventory rejects buffer indices outside Metal's 0–30 range before emission. Operator repeat controls
share a four-byte constant struct at slot 17, after GDN's production bindings through slot 16. The CPU Metal
instruments also require explicit float-to-bfloat construction, so the generated HC control stores are type-checked
without a GPU; this supplements the actual Metal compiler check.

Before the full Metal comparison, the gate runs a fresh two-token case and prints `QWEN4_NODE` values for embedding,
PLE, HC sums and boundaries, GDN projections/state/output, QSA preparation/pooling/scores/parts/output, and the head.
The same captured two rows first face the legacy BF16-probability oracle as a labelled diagnostic, then the corrected
Metal oracle. No second forward or changed input is used for that before/after comparison.
`QWEN4_FIRST_DIFFERENCE` identifies the first unequal BF16 storage node per row. FP32 reductions and recurrent state
are diagnostic raw bits beside their binary64 values; they are not asserted equal to unrounded binary64 arithmetic.
The two-row QSA range is dense, so no sparse selection result is consumed. The full 12-row gate still checks logits,
tokens and every state seam strictly. The diagnostic copies stay on the inference queue and finish before readback.
Normal native inference has no trace sink and performs no diagnostic copies or host readbacks.

Regenerate the Metal reference with:

```sh
python3 tools/zig/qwen4_reference.py --config zig/src/families/qwen4/fixtures/native-dense.json \
  --probability f32 --native-scalars
```

Add `--tokens 3,5 --nodes` for the two-row node ledger. `--probability bf16` retains the legacy normalized-weight diagnostic.

CUDA's `tf-cuda-test qwen4` also runs the queued two-row node capture before the complete exactness gate. It prints
its rotary frequency view, position base, GDN snapshots, KV keys and values, QSA partial numerators and denominators,
and all shared graph storage nodes. The CUDA oracle declares BF16 exponential weights before the PV product and a
separate denominator, matching the existing CUDA tensor-core kernel. Rounding normalized probabilities is a
labelled legacy diagnostic profile. Metal retains its existing FP32 probability profile and reference files.

Regenerate the explicit CUDA reference with:

```sh
python3 tools/zig/qwen4_reference.py --config zig/src/families/qwen4/fixtures/native-dense.json \
  --probability cuda --native-scalars
```

Add `--tokens 3,5 --nodes` for its node ledger. `test-qwen4-cuda-exact-host` executes the real CUDA probability-store
statements and merge body under a CPU instrument; its matrix products are scalar substitutes for MMA instructions.
`test-qwen4-cuda-nodes-host` checks 129 BF16 nodes exactly, records 13 FP32 diagnostics, and catches the old-profile error.
QK/PV products and denominator reductions are scalar CPU instruments, with a host exponential surrogate.
These host instruments supplement the real CUDA device gate; they do not qualify GPU instruction rounding.
