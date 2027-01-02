# Kernel contract

Every GPU kernel, ours or a contributor's, registers with the kernel contract before it lands. One harness
(`zig/src/core/contract/`) runs five gates on Metal, CUDA and HIP, and each gate has a planted control: a kernel built
to break that gate, which the gate must report as failing. A run where a control passes is a failed run, because then
the gate proves nothing.

A kernel's own unit test usually compares a few outputs within one tolerance. The gates ask more: what happens to NaN
and infinities, whether the bytes repeat, whether every tile edge is covered, whether the sums are really fp32, and
whether the launch fits every chip we serve.

## What a kernel registers

The test of a kernel fills a `contract.spec.Spec` and hands the harness a few hooks (`contract.gates.VTable`, or
`gates.hooks(T)` for a test type with `prepare`, `run`, `count` and `reference`).

`runAll` calls each kernel's optional `VTable.release` before moving to the next kernel, including after a failed
gate or planted control. `gates.hooks(T)` supplies `rig.reset()` for value or pointer rigs with a `reset` method.
Direct `one` callers remain responsible for cleanup.

- Its float64 reference: the kernel's own formula in float64. The input families in `zig/src/core/contract/` cover the
  common cases: `affine` (MLX's affine-quantized projections), `dense` (dots against dequantized weights, in K
  slices) and `rows` (RMS norm, softmax, sums, dots, maxima). Each builds inputs for every gate, computes the reference
  and the magnitude of the terms each output sums, and can replay the sums in another accumulator.
- Its served envelope: the shapes the engine calls it at, and for each dimension its tile, the step a valid size
  moves by and the least valid size.
- Its accumulator (`f32` where a kernel sums) and the depth of its longest chain of roundings at a shape, plus any
  fp32 operations after the sums (`ops`), intermediate roundings to the output type (`mids`), and the precision it
  stores at when that is narrower than the output's element (`store`: bf16 values in fp32 words).
- Whether it may write in place. If it replaces another kernel, the kernel whose bits it must equal.
- Its NaN rule: `propagate` (as float64 arithmetic on its formula does), or a stated rule the test checks itself
  (top-k, argmax, sampling and routing kernels state theirs).
- For gate 5, its launch in `zig/src/core/contract/registry.zig`: threads a group and threadgroup bytes (the source's,
  and any its encoder sets) on Metal, or symbol, image, threads a block, dynamic shared bytes and cluster width on CUDA,
  with the limits its compiles recorded. HIP launches are in `zig/src/core/contract/hip_records.zig`: symbol, code
  object, threads a workgroup and dynamic LDS bytes. XPU launches are in `zig/src/core/contract/xpu_records.zig`:
  symbol, image, work-group size, static SLM bytes, sub-group size and GRF mode, with the values ocloc's `.ze_info`
  recorded for the card class. The seam's records are in `metal_pair_records.zig`, which `registry.zig` concatenates.

## The gates

1. Non-finite. NaN, +Inf and -Inf go into the inputs at known places (a row each, one row holding both infinities).
   Every output's class (finite, NaN, +Inf, -Inf) must equal the float64 reference's, tolerance-free. A kernel with a
   stated rule checks the rule instead. Control: a row maximum by `fmax`, which drops a NaN.
2. Repeat and aliasing. Five runs on the same inputs give the same bytes, the inputs are unchanged afterwards, the
   guard bytes around every buffer are intact, and no output overlaps an input unless the spec says in place.
   Controls: a row sum by atomic adds (its order changes from run to run), and a row sum that writes into its input.
3. Shapes. Every served shape, then each tiled dimension at its least size, a tile minus a step, a tile, a tile plus a
   step and the largest served size. Each output must be within `|want| * outputs' half ulp + gamma(depth) * magnitude`
   of float64, or for a replacement kernel bit-equal to the kernel it replaces. Control: a row sum whose partial tail
   loses its last input; it passes at whole tiles and fails at the edges. A kernel with bf16 rounding points between
   its steps (MLX's op-by-op rows) checks each output against float64's value at those points, as a range over the
   spread its fp32 steps allow, and its controls each drop one rounding point, which that check must catch.
4. fp32 sums. The inputs are integers whose partial sums reach about 2^20 in any order and stay below 2^24, so fp32
   sums are exact whatever the kernel's order; the second half of each row mirrors the first, so the result is small.
   Before the kernel runs, the harness replays the sums on the CPU in fp16 and bf16 (one chain, contiguous halves, and
   32 lanes then their halves) and requires each to miss by at least 100 times the exact-sum bound: fp16 overflows,
   bf16 loses thousands. Then the kernel must meet the exact-sum bound, which enforces "no fp16 sums where fp32 is
   used". Where the output's own rounding hides a sum's error (a bf16 softmax of at most 4,096 terms in [0, 1]), the
   spec says so and the run prints the margins it could prove. Control: a dot product summed in half.
5. Limits. Every registered launch against each chip we serve, from its declaration and recorded compiles, so this part
   runs with no GPU in `zig build test`. Metal: threads a group and threadgroup bytes against M1 to M5; on M1 and M2 a
   pipeline's thread limit falls as its registers rise (simd_qmm_bits' 8-bit tiles compile for 224), so every launch
   records its M1/M2 limit, unless its launcher sizes its groups to the pipeline or its source reserves the threads. A
   tensor-op kernel, which cannot be built for M1/M2 ahead of time, stays at 256 threads. CUDA: registers a thread
   (rounded per warp), static plus dynamic shared bytes, launch bounds and clusters against sm_80, sm_86, sm_89, sm_120
   and sm_121. HIP: VGPRs a wave (a workgroup's waves spread over the WGP's four SIMDs, each rounded to the chip's
   allocation step), static plus dynamic LDS bytes, the kernel's `__launch_bounds__` and its wave size against gfx1030,
   gfx1100, gfx1151 and gfx1201, one chip a generation. Tools re-derive the records: on a Mac, `tf-kernel-contract
   --offline DIR` compiles each pipeline for M1 and M2 with Xcode's Metal toolchain (native code built for T threads
   equal to the plain build means the plain pipeline runs T); on a CUDA build machine, `tf-cuda-test
   kernel-contract-limits DIR` reads registers, shared bytes and launch bounds from the fatbins' ELF images for every
   SM, counted as the driver counts them (sm_120 and sm_121 images keep registers only in the `.nv.info` register
   records, and add the block's reserved 1 KiB to `.nv.shared`); with hipcc, `tf-hip-kernel-contract limits DIR` reads
   VGPRs, SGPRs, LDS, scratch, the bound and the wave size from the AMDGPU metadata note of each chip's code objects. On
   the GPU itself the runners check the loaded kernels and the device's own limits. Controls: Metal, the row
   projection's pipeline launched at 1,024 threads where M1 and M2 compile it for 512, and 36 KiB of threadgroup memory;
   CUDA, a kernel launched past its `__launch_bounds__`, and one needing more registers than a block has; HIP, a kernel
   launched past its `__launch_bounds__`, and 40 KiB of static LDS launched with 32 KiB more (hipcc fits a kernel's
   VGPRs to its bound, so a register overflow shows as a launch past the bound).

## Running it

On a Mac, `zig build kernel-contract -Dcpu=apple_m1` runs every Metal kernel registered for this GPU, the controls
and gate 5. `zig build tf-kernel-contract` builds the program alone; `--only TEXT` runs the kernels whose name holds
TEXT, `--offline DIR` adds the M1/M2 compiles, and `--repro` prints the smallest input behind each known finding.

On a CUDA machine, build with `-Dnvcc` (the controls are compiled only then), and run `zig build kernel-contract
-Dnvcc=/usr/local/cuda/bin/nvcc`. A family's suite alone runs as `zig build int4-contract -Dnvcc=...` (the GPTQ int4
experts and head, its `SUMMARY` line and each control) or as `tf-cuda-test int4-contract` on a built runner; its gate
registrations are in the filtered list too, so `tf-cuda-test kernel-contract int4` selects them without the suite's
skipped-slot check. For the limits of every SM, `zig build fatbins kernel-contract-fatbins -Dnvcc=...
-Dsm=80,86,89,120,121`, then `tf-cuda-test kernel-contract-limits zig-out/fatbin`. Its `RECORD` lines are the values
`registry.zig` holds for that build's nvcc (see [CUDA records per nvcc release](#cuda-records-per-nvcc-release)).

For the sm_110 image set, use `-Dsm=110` in the fatbin build and run the same limits command on that set.
The `DIR` must contain `norms.fatbin` and every registered image; the runner reads `norms.fatbin` first to select
the release or sm_110 audit mode. It reads sm_110 registers, static shared bytes and bounds from each cubin and
checks its device limits; the five release SMs retain their pinned `RECORD` entries.
On sm_110, some 48 KiB dynamic shared-memory kernels carry another 1 KiB of static shared memory.
Only their sm_110 audit uses the opt-in limit already raised by their loaders (`allowDynamicShared`).
For a mixed release and sm_110 set, each planted control must go red on each target separately.

For Volta (`sm_70`), build the contract runner and fatbins with CUDA 12.x (`-Dsm=70 -Dnvcc=/usr/local/cuda-12.9/bin/nvcc`) and run `tf-cuda-test kernel-contract` and `tf-cuda-test kernel-contract-limits zig-out/fatbin` on a Volta GPU. The `sm_70` runner audits the Volta `qmm_volta`, `qwen35` BF16 attention, and `prefill_attention` kernels plus their planted controls through gates 1-5 from compiled `sm_70` cubins without altering the five release SMs' pinned `RECORD` entries.

`tf-cuda-test kernel-contract` alone is the full serial run in one process. Two opt-in modes change that, each apart
from the other, and they compose:

- Filter: `tf-cuda-test kernel-contract WORD...` runs the kernels, controls and launches whose name holds a WORD. It
  skips the standalone suites and the offline limits audit, and marks its `SUMMARY` `(filtered)`.
- Parallel: `tf-cuda-test kernel-contract --jobs N` (N from 1 to 16) starts N child processes of the same binary,
  each a shard `K/N`: every N-th kernel, control, standalone suite and launch record, on the visible GPUs in turn.
  The shares are equal in count; a kernel's cost is not known when they are cut, so one shard can finish before
  another. It prints the children's logs and one merged `SUMMARY`, and exits 1 if any child crashed or printed no
  `TALLY` line, or the merged counts show a problem. N never rises by itself.
  A process is planned for 28 GiB of host memory for a full run and 8 GiB when WORDs filter it, and 7 GiB of GPU
  memory. The run is refused when N processes do not fit the host's available memory (`MemAvailable` in
  `/proc/meminfo`, so Linux only), or when `ceil(N / GPUs)` processes do not fit the smallest GPU's total memory
  (not its free memory); several processes share a GPU only when they fit. On an integrated GPU, which shares the
  host's memory, N times both plans must fit the host's available memory and no GPU total is checked. GPUs that
  differ in compute capability, multiprocessor count or name are refused, since registration reads those to pick
  kernel configurations and their shards would not list the same kernels.
  A shard stops when the process that started it does (`PR_SET_PDEATHSIG`), SIGINT and SIGTERM sent to that process
  are forwarded to its shards, and once one shard fails to finish the others are stopped.
  `--shard K/N [--device D]` runs one shard alone and prints its `TALLY` line (the machine-readable counts the
  parent merges) in place of a `SUMMARY`; `--device` goes with `--shard` only, and so does `--parent PID`, which
  the `--jobs` process passes so that a shard refuses to run once that process is gone.
  With words the filter applies first and each shard takes its share of what is left.
  `kernel-contract --help` prints these options.
  The standalone suites of a full run are the entries of `list` in `contract_back_suites.zig` and of `served` in
  `contract_after.zig`; the serial run and every shard read that one table, so a new suite is listed in one of them
  and a suite called from anywhere else runs in neither.

On an AMD machine, run `zig build hip-kernel-contract -Dhip-arch=ARCH -Dhipcc=...` on a GPU of that chip (the
controls are built with the kernels). For the limits of every served chip, `zig build hip-kernel-contract-limits
-Dhipcc=...` compiles every kernel group and the controls for gfx1030, gfx1100, gfx1151 and gfx1201 and checks each
record against them, no GPU needed; `hip-kernel-contract-objects` installs those code objects into `zig-out/hsaco/`.
Its `RECORD` lines are the values `hip_records.zig` holds for that hipcc. The records hold ROCm 10.1's hipcc (HIP 7.16),
which ROCm 10.1 installs under `core/bin` of its root.

On an Intel GPU host, `zig build -Dxpu-contract=true xpu-kernel-contract-objects -Docloc=... -Dxpu-device=bmg` compiles
every registered XPU kernel and the controls to zebins, and `xpu-kernel-contract-limits` checks each record against the
BMG card's row, no GPU needed. Level Zero does not report a kernel's GRF mode, so the record states it, and the audit
fails a record whose mode is not the zebin's `grf_count`. `tf-xpu-kernel-contract limits DIR` runs that audit on a
directory another host built. The `RECORD` lines are the values `xpu_records.zig` holds for that ocloc.

On an Arc Pro B70, `zig build -Dxpu-contract=true tf-xpu-contract-run` builds `tf-xpu-contract-run` with the zebins
linked in, and `./tf-xpu-contract-run [--device N]` runs gates 1 to 4 over the registrations of the Qwen3.8-27B glue's
`add_rmsnorm`, `add_rmsnorm_dec`, `gated_norm`, `swiglu`, `argmax`, the top-k a sampled row draws from (`topk_part` and
`topk_merge`) and `embed`, the seven planted controls (the top-k's two: a merge breaking ties the wrong way, red at
`shapes`, and a flag read off the candidates only, red at `nonfinite`), the decode attention pair with its two planted controls, and the standalone merge with its two controls. Gate 5 checks the card's own properties against the BMG-G31 row and every loaded kernel's against its record. It loads the same
native zebins the audit reads, so the GRF mode the record states is the loaded image's. Its `SUMMARY` line names the PCI
id it ran on. `xpu-contract-run` runs it on this card. On a host without ocloc, `-Dxpu-images=DIR` links zebins that
another host made with the commands the receipt records.

The Xe2 matrix unit's arithmetic is a host function, `zig/src/core/contract/xe2_dpas.zig` (`mad`, `dot`): bf16 and f16
sum groups of four products and tf32 groups of two, a tf32 operand being its f32 bits cut to ten mantissa bits. Group
after group in slot order, each product is floored into a 27-bit window below the largest window exponent of the group
and of the running sum while that sum is nonzero; a product's window exponent is the sum of its exponent fields, except
that f16 normalises a subnormal operand first. The accumulator is added last with one round to nearest even. NaN, inf x
0 and inf - inf give the one NaN `0xffc00000`; otherwise an infinity wins; an exact zero sum is +0. A DPAS-based XPU
baseline names this model and its K-block order, and its contract computes the expected bits on the host: XPU-ATT-QK
is eight chained k16 steps from +0 (K-block order 0 to 7), XPU-ATT-PV one k16 step a 16-key block in key order.

`zig build -Dxpu-contract=true tf-xpu-xe2-dpas-check` builds the checker. It runs the corpus of `xe2_dpas_cases.zig`
through the card's own DPAS and compares every output with the model bit for bit. The corpus has four parts: hand-built
cases, each aimed at one rule; special values; a slot sweep, a product of 1 and two small products at every slot triple,
whose result says which group each slot is in and in which order groups enter the window; and seeded random classes
(`--tiles N` per class: tight, mid, subnormal, cancelling and near-cancelling, and for bf16 also wide and ties). Each
planted fault (`Fault`) changes one rule: a window of 26 or 28 bits, groups halved, doubled or reversed, products and
the running sum cut instead of floored, the accumulator first, normalisation flipped, a window that never closes or that
narrows to the sum, rounding toward zero or ties away, flushed subnormals, IEEE's zero sign, rounded tf32 operands, the
positive NaN, a chain of f32 fused multiply-adds, and an exact sum. The run fails if a fault is not caught on a format
it applies to, if the sweep misses a window, group or order fault, or if the specials miss the NaN or the zero rule.
`--emit FILE` writes the card's results on a sample of the corpus (`xe2_dpas_vectors.txt`); `zig build
test-xe2-dpas-host` replays it without a card, checks that its operands are still this corpus's, in order, that the
card's results catch every fault as the checker requires, and that each hand-built case catches one. The model was
fitted and the vectors made on an Arc Pro B70 (BMG-G31) with compute runtime 26.35.39758.21 and IGC 2.41.5; a driver or
IGC change is re-validated by running the checker, and a mismatch there means the baseline moved with the driver.

The decode attention registration runs `attn_decode` followed by `attn_merge` as one operator: bf16 query rows,
bf16 K/V cache and a tree table to bf16 attention rows. Gate 3 requires the bytes of the upstream `1a5644892` pair,
whose decode grid is retained in `zig/kernels/xpu/contract_attn_upstream.cl`. It covers single rows and branching
trees of 2, 4, 8, 12 and 16 rows (heap-order parents; chains and other topologies are not fixtures), 32-key slice
edges, and 8,193 through 32,770 visible keys at selected root positions. The positions include 32,768 and 32,769
(zero-based). One control drops the last non-empty slice. The other launches the new kernel on the old
(slices, heads, rows) grid where the number of slices is at most the number of rows. Gate 4 uses uniform attention with cancelling integer values; it tests the value
and normalization sums, without separately proving the query/key dot accumulator. The default NaN rule compares
classes with the independent float64 formula. Int8 caches and multi-stream metadata are outside this registration.

`attn_decode` takes the exponentials of a key's six heads (`exp(m - mn)` and `exp(sc - mn)`) in one 16-lane vector
instead of twelve scalar ones; the arguments, the max and the update order are unchanged, and gate 3's bytes against the
upstream pair are the proof at every served shape. A planted control fills the scores into lanes 0 to 7 only, so every
`p` is `exp(-inf)`, and goes red at gate 3.

The `attn_merge` registration is a replacement: gate 3 requires the bytes of the merge it replaces, retained in
`zig/kernels/xpu/contract_merge_upstream.cl`, on the same partials (random maxima, sums and values, with other values
in the slices a row does not hold) at 1 to 16 tree rows and 33 to 131,073 visible keys, including 32-key slice edges.
Gate 4 uses unit weights and cancelling integer values, and gate 1 plants NaN and infinities in the partials, an
infinity of each sign in a row's last slice among them. Its two planted controls go red at gate 3: the real kernel on
the old one-subgroup-a-head grid, and a copy that weighs the lanes past the last slice (it adds the last slice again).
The tree table is the only row source; the multi-stream row positions are outside it.

On any host, with no device, `zig build cpu-contract` runs the CPU engine's operations (Qwen3.5-2B's affine projection
and RMS norm, its embedding, residual add, MLP activation, attention gate, rotary, head norms, attention and the delta
rule's inputs, decay and recurrence on the host's cores) through gates 1 to 4 and their 36 controls; a CPU kernel has no
launch, so gate 5 has nothing to check. `zig build test-kernel-contract`, CI's no-device step, runs the same gates as a test, and `zig build
test` the kernels' own test that the bytes are the same at 1 to 16 threads and at column splits every 8 columns to 256 and every 256 beyond (each alignment of the four-tile pass), on x86_64 and arm64.

`--only` filters generic Metal launch labels too; both global launch-limit controls still run.

Every run ends with a `SUMMARY` line: kernels passing gates 1 to 4, known findings, controls red, and limit problems.
The program exits 1 on any failed gate, any control that stayed green, or any limit problem.

### Hexagon embedding scale

The V75 test runs one FP32 multiply per element. The input and scale are binary32. The scalar baseline rounds the product once to nearest, ties to even, and encodes a NaN result as `0x7fc00000`. There is no reduction. The grouped implementation issues independent multiplies in groups of four and uses the same arithmetic on the tail.

`zig build test-hexagon-scale-host` runs the bit fixtures and planted controls without the SDK. On the board, the contract compares the grouped kernel with the scalar kernel on the same DSP. The shape cases cover Gemma’s 256- and 2,560-element embeddings, a two-row input and the four-element group boundaries. The controls drop a NaN, damage an output guard and change the last result by one bit. This scalar worker has no GPU launch grid or shared workgroup memory. [Device build and run instructions](../zig/tests/hexagon/sdk/README.md)

### Hexagon Gemma 4 E4B query and key rotation

The layer 0 fixture applies the ordered binary32 RMS baseline to each 256-value query or key head, then rotates
split-half pairs using the selected position's FP32 sine and cosine coefficients. The two variants use the same
multiply and addition order. The SDK-free gate checks all four one- and two-row shapes with 2 or 8 heads against
an FP64 reference, with five grouped repeats and controls for rotation omission, adjacent pairing and position reuse.
Each device invocation runs one fixture on the V75 scalar worker under FastRPC. The runner checks RPC success
and output finiteness. Run all four shapes on the device, then compare the saved outputs across variants and
against the FP64 reference.
[Device build and run instructions](../zig/tests/hexagon/sdk/README.md#gemma-4-e4b-layer-0-query-and-key-normalization-and-rope)

### Hexagon Gemma 4 E4B SwiGLU feed-forward

The layer 0 fixture computes `silu(gate) * up` over the E4B intermediate width of 10,240. The exponent of
`-gate` is the binary32 nearest to that power, with ties to even, computed without a libm call: a double-double
head and 26 Taylor terms, then a decision against the exact midpoint of the two neighbouring binary32 values.
Each of the three remaining steps rounds separately: adding one, dividing the gate by that sum, and multiplying
by `up`. A NaN result is returned as `0x7fc00000`.

`zig build test-hexagon-exp32-host` checks the shared exponential against `(float)exp((double)x)` on 6,000,000
samples over the whole binary32 range, plus hand cases at both ends and one planted one-bit fault.
`zig build test-hexagon-swiglu-host` checks the operator byte for byte against an independent reference that
rounds each step once to binary32, on 15 counts from 0 to 10,240, 36 non-finite gate and up pairs and four
planted faults: the wrong exponent sign, a tanh activation, a dropped `up` factor and a one-bit output error.
[Device build and run instructions](../zig/tests/hexagon/sdk/README.md#gemma-4-e4b-layer-0-swiglu-feed-forward)

### Hexagon Gemma 4 E4B grouped-query causal attention

The layer 0 fixture runs 8 query heads over 2 key and value heads of width 256, four query heads to each
grouped head. Queries hold `rows * 8 * 256` words and each cache three token-major rows of two 256-wide heads.
The query rows are the last causal positions of the cache, so a single row sees all three keys and the second
of two rows sees two. A score is the ordered dot product of one query head and its grouped key head, each
product and addition rounded to binary32, times `1/16`. The softmax subtracts the row maximum, exponentiates
with the shared 0-ulp binary32 exponential and sums in ascending key order; a NaN score wins the row maximum,
so a non-finite score reaches every weight in its row. Each output starts at positive zero and adds
`weight * value` in rising key order, then returns the canonical NaN for any NaN.

`zig build test-hexagon-gqa-attn-host` checks both kernels byte for byte against an independent reference that
rounds each step once, at 19 shapes from 1 to 512 cached keys, repeats each kernel and checks the output
guards. Eight rows carry an infinity or a NaN in a key and in a value at the last cached position. Five planted
faults per shape must be refused: the causal mask, the weight order, the softmax maximum, the grouped head map
and a one-bit output error.
[Device build and run instructions](../zig/tests/hexagon/sdk/README.md#gemma-4-e4b-layer-0-grouped-query-causal-attention)

## Adding a kernel

1. Write its test type in `zig/tests/contract/` (Metal), `zig/tests/cuda/contract_*.zig` (CUDA),
   `zig/tests/hip/contract_*.zig` (HIP) or `zig/tests/cpu/contract_*.zig` (CPU): `prepare` builds
   the inputs for a shape and a gate's fill (usually through an input family), `run` launches once and waits, `count`
   and `reference` give the outputs and their float64 values, `simulate` replays the sums for gate 4.
2. Add it to the runner's list, with its served shapes and tiles.
3. Add its launches to `registry.zig`, or to a records file it concatenates as the seam's are, and fill them from
   `--offline` (Metal) or `kernel-contract-limits`
   (CUDA: nvcc 13.0's in `cuda`, and each later release's set where that release compiles it differently); a HIP
   kernel's go to `hip_records.zig`, filled from `hip-kernel-contract-limits`, and an XPU kernel's to
   `xpu_records.zig`, filled from `xpu-kernel-contract-limits`. Its test type goes in `zig/tests/xpu/contract_*.zig`
   and, where it needs a planted control, `zig/kernels/xpu/contract_gate_controls.cl`.
4. Post the `SUMMARY` lines from each backend you ran in the pull request, and say which chips you could not run.

A replacement kernel names the kernel it replaces and gives `replaced`, which runs that kernel on the same inputs.

## Known findings

A gate failure on a kernel already shipped is reported, not hidden. Until its fix lands, its spec can carry a
`known` entry naming the gate and what fails. That gate must keep failing (the run prints `KNOWN`); once a fix makes
it pass, the run fails until the entry is removed. Today: affine_mm's 4-bit form gives NaN for an infinite input where
MLX's formula keeps the infinity, because its codes enter the MMAs as q + 128 and its bias as b - 128 s. GLM-5.3-Flash's
`tf_glm_scores` scores a NaN dot as 0 where float64 keeps the NaN: its relu is `fmaxf(x, 0)`, as `tl.maximum` is in the
Python family's Triton glue it was ported from. Nemotron's Metal `tf_xup_w3` gives 0 for a NaN dot where float64 keeps
the NaN: its relu2 is `metal::max(bfloat(acc), 0.0f)`; the other up pipelines give its bytes on the same inputs.
HIP's prompt attention tile (`tf_fa_paged_*`, `tf_fa_wide_*`) repairs exceptional seen-value channels with the
serial FP64 softmax formula. Finite dot2 outputs retain their words; a seen infinity with an FP64-zero weight still
produces NaN. Its old known allowance is removed. Device gates and refreshed compile-resource receipts remain required.
Qwen3.8 Flash Next's `tf_sattn_nax` and `tf_attn256_nax` score masked keys -FLT_MAX, the value each row's running
max starts from, so a row whose every score is -Inf weighs its masked keys 1 and gives a finite average where float64
gives NaN. `tf_sattn_nax`'s padding lanes also read key 0 at p = 0, so a non-finite value in key 0's row reaches every
row whose key count is not a multiple of 32 (0 x Inf is NaN where float64 gives the infinity).
MiniMax-M3.1-Flash's `mm_prompt_attention`, Spark-X2.6-4B's `sp_prompt_attention`, Gemma 4's `gemma_prompt_attention`
(31B and 12B, sliding and global), Nemotron's `tf_attention_nax` and Qwen3.8 Flash Next's `tf_attn256_nax` give NaN
for a row whose tile or block reads a non-finite value at a key masked for that row, and Gemma 4's
`gemma_decode_attention` for a decode row whose 32-key step reads one: P = 0 times Inf inside the P x V mma, where
float64 leaves the masked key out. These were seen on the M5, where their cases run. Each kernel has an entry of its own
that plants such a value and carries the finding, so its other entries keep a clean gate 1.
Inkling 2's CUDA attention (#4125: `tf_ink2_attn`, `tf_ink2_attn_fold`, the split launch and `tf_ink2_attn_prompt`)
gives NaN the same way for a row whose block loads a non-finite value at a key that row masks, a later row's key or, on
a sliding layer, a key below its window, inside the key range its merge reads: the NaN lands in the row's outputs at
that value's column and at no other, where float64 leaves the key out (P = 0 times Inf inside the P x V mma). Seen on a
GB10. Each launch has an entry of its own that plants such values and carries the finding, so its other entries keep a
clean gate 1.
Hy4-flash's `tf_hy4_attend_chunks` and `tf_hy4_attend_scored` give NaN for a row and head whose 512-key chunk starts
with a -Inf score, where float64 leaves that key out: the running max is still -Inf there, so the first rescale is
exp(-Inf - -Inf). Its `tf_hy4_attend_nax` gives NaN for a row whose 32-key tile reads a non-finite value at a key it
masks (0 x Inf inside the P x V mma), and 0 for a row whose every score is NaN, where float64 gives NaN: Metal's `max`
drops the NaN, so the running max stays -Inf and the kernel's guard weighs every key 0. Its `tf_hy4_attend_lists_nax`
gives 0 for that row the same way. Each has an entry of its own.
Hy4-flash's `tf_hy4_route_select_rank` ranks a NaN key 0, since every comparison with it is false, so it races the
row's best expert for the first pick; the core select it stands beside never picks a NaN key.
Hy4-flash's `tf_hy4_group_scores` scores a NaN dot as 0 where float64 keeps the NaN: its relu is `max(dot, 0.0f)`.
Hy4-flash's SwiGLU clip, in `tf_affine_experts_up_4` and `_8` and in affine_mm's `am_swiglu`, gives a finite output for
a NaN gate or up sum where float64 keeps the NaN: `min(gate, 10)` and `clamp(up, -10, 10)` drop it. Its 4-bit tensor
gathers carry affine_mm's +128 code offset finding above.
mlx_tf's `tfq5_moe_down_rmsnorm_sum_bf16` gives a finite output for a NaN in its activations where float64 keeps the
NaN: `tfq5_rowblk_dot_fused`, the row-block helper it shares with `tfq5_moe_down_f32`, clamps its rotated input to
fp16's range, which drops the NaN. It has an entry of its own that plants the NaN. The contract and `--repro` both
fail unless exactly that happens: every output of the planted row NaN in float64 and finite on the GPU, and every
other row finite and equal to the bytes of the two kernels serving runs.

HIP’s MLX stream tile keeps its finite dot2 sums unchanged. A non-finite result with an actual non-finite
operand is recomputed by full quantization groups using the factored float64 formula. The plain tile is
registered at all six supported bit widths and groups of 32, 64 and 128, with no known finding.

HIP's routed item-rows stream tile (`Routing.item_rows` on plain fp32-output `affine_dot2_stream`, 4-bit, 4 rows,
enabled on RDNA3.5 for single-round `K <= 1024` plans), whose rows past an item's count leave the lane fold, replaces
`item_rows = 0` byte for byte when the largest item holds 3 or 4 rows. Its controls run over items one row short and go
red at gate 3.

HIP's shared-row decode score (`plan_rows.hip`: q fp32, d = 256, spans of 16,384 keys or more, launches of more than
one row) replaces `tf_plan_score256_*` byte for byte with two launches on its grid, a block a plan row. First
`tf_plan_lone_score256_*` scores the rows of one-row slots as `tf_plan_score256_*` does, at its occupancy, and its other
blocks leave. Then `tf_plan_rows_score256_*`, counted from each multi-row slot's `first`, has the block of every second
row score that row and the next of the same slot from one read of the keys; the other blocks leave, so a chunk never
crosses a slot. Its registrations run both head groups (16 over 2, 24 over 4) and both cache kinds as one operator, on
launches of 1 to 64 rows: slots of 3, 1, 4 and 2 rows one position apart (at the span's end, mid-span, across a block's
first key, at the span's start), and 5 and 7 slots of one row each, over spans of 16,384 to 262,144 keys with NaN and
infinite keys that some rows of a chunk see and others do not. Its controls go red at gate 3: one leads the chunks over
the whole launch (every slot's `first` 0 and its count every row), so a chunk crosses a slot, and one launches the
chunks alone, so no launch scores the rows of one-row slots. A row scored by both launches gets the same bits from
each, so no control can show it; each kernel's own exit test keeps the two sets apart.

HIP's shared-row decode values (`plan_rows.hip`, under the same conditions with at most 8 query heads a block) replace
`tf_plan_apply_*` byte for byte with two launches on its grid. `tf_plan_lone_apply_*` weighs the rows of one-row slots
as `tf_plan_apply_*` does, and `tf_plan_rows_apply_*` has the block of every fourth row of a multi-row slot, counted
from its `first`, weigh up to four rows of that slot from one read of each 128-key tile's values. Each row sums only
its own keys in key order; a key past them is left out, not weighed 0, so a NaN or infinite value there cannot reach
the row. Its registrations take fp32 scores and stats as inputs and run both head groups and both cache kinds on the
score's launches (slots of 3, 1, 4, 2 and 6 rows, and 5 and 7 one-row slots), with NaN and infinite values at the key
only a slot's last row weighs, at the key past all its rows and at scattered keys, and NaN and infinite scores and a
NaN max at gate 1. Gate 4 weighs every key 1, 1/2 or 1/4 and sums integer values. Its controls go red at gate 3: one
leads the chunks over the whole launch, and one launches the chunks alone.

The HIP relu^2 replacement retains every non-finite plant and checks both unfused bytes and every
independent float64 output class. No inherited infinity discrepancy is accepted.
The paired launch retains every table plant and checks both members' separate-launch bytes and every
float64 output class, without an inherited exception.
Limits do not count scratch, so `spills_on_gfx1100` in `hip_records_relu2_widths.zig` names any relu^2 width record
that spills on gfx1100 (none under the records' hipcc), and its test fails when a record spills that the list does not
name or a named one stops spilling.

## Isolated masked-value panels

`metal masked-V` entries isolate one hidden +Inf or NaN in otherwise finite Q/K/V. Every output class and every
finite output is checked against binary64 over the actual visible set, including a visible exceptional-value control.
The fixtures cover causal tiles, sliding rings, indexed/padded lists, page mappings and shared-context masks.
Latent MLA treats its shared K/V storage as both key and value; a visible poisoned latent can also make its score NaN.
The tensor kernels' dropped visible NaN scores and zero residual probability parts times visible Inf are separate
known findings from hidden-value leakage. No production kernel is repaired by these registrations.

The source-only focused runner builds without an offline Metal compiler:

```sh
zig build --build-file build.masked-values.zig tf-masked-values test-masked-values-host -Dcpu=apple_m1
./zig-out/bin/tf-masked-values
```

It runs the same entries registered in the main Metal runner. Its equal-score/unit-value panels do not discriminate
accumulator precision, so gate 4 states that limitation instead of claiming a stress proof. The two device controls
plant a hidden NaN leak and erase a visible infinity; each must fail gate 1. A known finding must still reproduce.
LFM3 entries register only on a tree that actually contains its source. DeepSeek CSA2 and H3 are operator checks,
not new native serving paths. Flash Next is excluded. This focused run does not replace the complete backend gates.

## Coverage

The kernel-by-kernel inventory is in [Kernel contract coverage](kernel-contract-coverage.md).
Metal: softmax, RMS norm, bf16 top-k, the row projection (3, 4, 6 and 8 bits), affine_mm (4 and 8 bits), simd_qmm (4
bits) and simd_qmm_bits (3, 6 and 8 bits), and the lane projection (6-bit groups of 32 on every chip; 4- and 8-bit
formats on the M5's tensor units, where its reg kernel must equal the cooperative one bit for bit), and tile_qmm's
prompt tiles and their decode twin (4, 6 and 8 bits; the twin bit-equal to the tiles). Gate 5 also holds the rest of
tile_qmm's pipelines and GLM-5.3-Flash's hc_expand_10.
On the M5's tensor units, Metal also checks what nax.h's `mma_16x32` keeps of an fp32 operand
(`metal_mma_operand.zig`): the left, the right and both (attention's fp32 P, `gemm_nax`'s f32 kernels), each output a
single product bit-equal to float64 on operands with their low 13 mantissa bits cleared. That is 10 bits kept, rounded
toward zero, fp32's exponents and subnormals kept, NaN and the infinities passed. Four controls state the operand as
fp32 or as rounded to nearest at 10 bits, on each side, and must go red at `shapes`. The cut was measured on the tensor
units only, so the cases run only there; what M1-M4 keep of an fp32 operand is not measured.
`core/attention_range.zig` names that cut (`operand_cut`, 2^-10) as a form's `p_cut`: one-sided, since each p only
shrinks, so it moves an output down by up to 2^-10 of its positive values' share and up by its negative values'. On the
M5, Nemotron's `tf_attention_nax` states its fp32 P with it, and MiniMax-M3.1-Flash's `mm_prompt_attention` does on
every chip (before the M5 that only widens its range); each bf16 output must lie between its range's ends rounded to
bf16. Nemotron's adds a case with P spread over about
[2^-6, 1] and values in [0, 1), where the cut's bias adds up; its control, the same range without the cut, goes red at
`shapes`. Before the M5, `tf_attention_nax` keeps attention_ref's bound.
Qwen3.8 Flash Next's prompt attention on the M5 does too: `tf_sattn_nax` (the indexer's dense and selected rows) and
`tf_attn256_nax` (the causal chunk without the indexer), head dim 256, 24 heads over 2. Each bf16 output,
bf16(bf16(o) * bsig(gate)), must lie between its range's ends rounded to bf16 and through the gate's rounded sigmoid.
Each adds a P-spread case whose cutless range is a planted control, and a source edit gate 3 must catch: `tf_sattn_nax`
counting its padding lane (key 0 again), `tf_attn256_nax` seeing one key past the row. Before the M5 neither is
registered.
On the M5, Nemotron's SSD steps (`prefill_mixers.zig`'s Mamba mixer) run `gemm_nax`'s five f32 kernels with both
operands fp32, so each product enters cut, smaller by up to 1 - (1 - 2^-10)^2. Their entries
(`metal_nemotron_ssd_gemm.zig`, y = sur x dtx and the state dd^T x bh^T a head, at the step's served row counts) state
it as a one-sided range: float64's value less that share of the positive terms and plus that of the negative, beside
the fp32 sums' `mma_step` roundings for every k16 step. Gate 4 runs 11-bit integers times 5-bit ones, which the cut
keeps. Two cases take operands in (0, 1], where the bias adds up; their controls state the operands as fp32 and go red
at `shapes`, as does a source edit dropping the ragged K tail's last column. Before the M5 they are not registered;
their launches are in `nemotron_ssd_records.zig`.
Spark-X2.6-4B's `sp_prompt_attention` registers both pipelines the engine builds (sliding layers over a 512-key window
in a 2,560-slot ring, and full layers), its fp32 P stated with the cut, each with a P spread case
and its cutless control, and one source edit each (a key past the window, a key past the row); before the M5 they are
not registered.
On the M5, Gemma 4's `gemma_prompt_attention` (the 31B's and 12B's sliding and global layers) and
`gemma_decode_attention` with `gemma_attention_merge` (their global layers; the 12B's assistant launches the 12B's)
state their fp32 P with the cut too, each form's counts taken from the kernel's own steps, at the sliding ring, image
rows and decode chunks the engine serves. A P-spread case on the 31B's global prompt and decode has a cutless control
each, red at `shapes`, and a score edit (2 log2e) in each kernel is a control. Their launches are in
`gemma_attention_records.zig`.
LFM2.5-24B-A2B's shared rounds: the greedy pick (`lfm2_argmax`) and the conv and attention kernels that run every
stream's rows in one dispatch, each bit-equal to the per-stream kernels it replaces. Four controls edit the source: a tie
to the highest id, a nonfinite logit not flagged, and every stream reading or writing the first stream's state or cache.
Their launches are in `lfm2_records.zig` with the M1 and M2 limits from `--offline`; `lfm2_attn_segs` reserves its 128
threads in its source, as Metal cannot build it for M1 or M2 at another count.
Metal also checks Nemotron's routed experts on the engine's route tables, one row to 128: `tf_xup_w3` and `tf_xdown_w3`
against float64 at tf_load16's bf16 x sums (up's relu2 as an interval over its two bf16 roundings), and the rows2, rows4
and six geometry pipelines of each projection bit-equal to them (two controls: member rows read from one row, and
w3's x sums without their bf16 steps).
Metal also checks DeepSeek V4.1's routed experts at hidden 5120, width 2304, rows 1 to 16: the gate/up (`tf_dsv41_xp_up`:
fp8 act_quant of the input, bf16 projections, clamped SwiGLU, route weight, bf16, act_quant of the result) against an
oracle in the kernel's fp32 order whose silu may move by exp's error, and the down (`tf_dsv41_xp_down_one`/`_rows`, a
DeepSeek-only copy of Kimi K3's chains with the full E8M0 scale range) against its bytes (also over the release's real
FP4 expert bytes), each with four controls. The copied plan and combine (`tf_dsv41_route_plan`, `tf_dsv41_xp_combine`)
are checked end to end through the GPU's own plan, and every launch is recorded for gate 5.
Metal also checks DeepSeek V4.1's FP8 rows tile (`fp8_tile.metal`, `tf_dsv41_fp8_tile_*`), which runs decode launches
of 6 to 16 rows on simdgroup MMA: one registration replaces `tf_dsv41_fp8_w*` run one row a launch and must be
bit-equal to it at every shape of its shapes gate (the seven release projections and every row count from 1 to 16),
beside f32, bf16, forced-form and release-fixture registrations against float64. A probe holds the tile byte-equal to
the row kernel one row a launch on every dense FP8 shape the decode forward runs, f32 and bf16, rows 1 to 16 from row 0
and 1 to 15 from row 1 at every form, the 16/17 seam and a three-launch batch, with NaN and Inf planted. Four controls
go red: non-finite inputs flushed, group and slice roots added in a chain, group roots rounded to fp16, and writes past
its output.
Metal also checks DeepSeek V4.1's one-row EXL3 projection (`core/exl3_projection.metal`, `tf_exl3_matmul_row`), which
takes a decode row instead of `tf_exl3_matmul_hoisted`: five registrations (mcg 2 and 8 bits, mul1 2.5 and 4 bits,
3inst 6 bits; bf16 and f32 out) must equal that kernel's bytes, all rows in one launch, at the eight dense decode
shapes (`wq_a`, `wkv`, `wq_b`, a `wo_a` group, `wo_b`, the shared expert's w1/w3 and w2, `ix_wq_b`) and the N and K
edges, each row launched alone. Its control drops the TwoSum error term and goes red at `shapes`.
Its 2 to 16 row kernels (`core/exl3_rows.metal`, `tf_exl3_matmul_rows{rp}x{q}`: q lanes share a column's decode and
each keeps rp rows) are held to the same five registrations' bytes at 2 to 16 rows, all rows in one launch, with every
count routed to them; their control drops the rows body's TwoSum error term and goes red at `shapes`. Two registrations
of `tf_exl3_swiglu` (w1 mul1 2.5 and w3 mcg 2 bits; w1 3inst 6 and w3 mul1 1.5 bits with biases) must equal the bytes
of w1 and w3 through `tf_exl3_matmul_hoisted` then `tf_dsv41_f_swiglu`, y then its act_quant round trip, at the shared
expert's 1, 2, 4 and 16 rows; their control drops the up clamp.
The opt-in `TF_DSV41_EXL3_EXACT` lane (`deepseek_v41/exl3_exact_units.metal` and `exl3_exact_walk.metal`, M5 tensor
units) has two launch registrations, mcg 6 bits to bf16 and 8 bits to fp32: one launch is `tf_dsv41_x3x_prep`, the
`tf_dsv41_x3x_{12,16}_{1..4}` kernel of its row count and `tf_dsv41_x3x_redo`, and its bytes must equal
`tf_exl3_matmul_row_walk`'s at 16 slices, each row launched alone, at the eight dense decode shapes over 1 to 16 rows
(every digit tile count) and the row, N and K edges. Gate 4's stress inputs are past the int8 digits' range, so they
take the lane's fallback, as such inputs do in service; the certified sums are integer sums with no fp16 or fp32
accumulator. `tf_dsv41_x3x_colnorm` has two registrations that check each column's norm against the host decoder's
weights in float64. Five controls go red: the certificate off (non-finite: a NaN or Inf row keeps its int8 sums), and
at shapes the digits of x in base 512, the int8 sums 2^-13 too large, every sum redone by a fold without its low
part, and norms 0.2% short.
The opt-in `TF_DSV41_EXL3_ROUND` lane (`deepseek_v41/exl3_round_units.metal`, `exl3_round_wide.metal` and
`exl3_round_row.metal`, M5 tensor units) replaces no kernel's bytes: its registrations carry their own check, each fp32 sum against the host's integer
sum of the same halves and weights rounded once, then the launch's bytes against the default lane's rotate_out of those sums.
Two registrations, mcg 6 bits to bf16 and 8 bits to fp32, launch `tf_dsv41_x3r_clear`, `tf_dsv41_x3r_prep`, the
`tf_dsv41_x3r_{12,16}_{1..4}` kernels of the row count and `tf_dsv41_x3r_wide` on the rows the digits cannot hold; two
more put `tf_dsv41_x3r_wide` on every row. The shapes are the eight dense decode shapes at 1 to 16 rows and three
prompt launches of 40, 65 and 256 rows, with the row, N and K edges. A fifth registration is `tf_dsv41_x3r_row`, the
one-row kernel of 6-bit matrices, on each row of the eight 6-bit decode shapes and the N and K edges, every row a launch
of its own. Seven controls go red: no row flagged (non-finite: a NaN or Inf row keeps its int8 sums), the wide kernel
giving a NaN row zeros (non-finite), the one-row kernel marking no row (non-finite), and at shapes a sum rounded toward
zero, the digits of x in base 512, the wide kernel without its low limb, and the one-row kernel without one product in
sixteen.
The decode gate/up and down for an expert's slot of 2 to 16 rows (`tf_dsv41_xp_upc_rows`, `tf_dsv41_xp_down_rows`)
decode its weights once for every row of a pass, each row in the one-row kernel's order: both run with every row on
the same six experts as well, and a probe holds a launch's act, out and combine output bit-equal to each row launched
alone at 1 to 16 rows on the same, disjoint and random experts, with NaN and Inf planted. Rows that read their pass's
first row are a control in the registrations (red at shapes) and in the probe.
DeepSeek V4.1's routed experts over EXL3 trellises (`deepseek_v41/experts_exl3.metal`, host `experts_exl3.zig`) run
main's route plan, `tf_exl3_rotate_in` for each (token, expert) pair, `tf_dsv41_x3_up` (gate and up) or
`tf_dsv41_x3_down` over each slot's pairs, in which a lane owns a column and adds a pair's products in
`tf_exl3_matmul_row`'s order, then `tf_dsv41_x3_act` (gate and up rotated out to bf16, main's clamped SwiGLU times the
route weight, rounded to bf16), `tf_exl3_rotate_out` into main's per-pair layout and main's combine. Four registrations
(up and down; mul1 at 2 to 5 bits by expert, and mul1, mcg and 3inst by expert; f32 and bf16 combine) must equal the
serial reference (`experts_exl3_ref.zig`: the one-row reference's dot per pair, flush-to-zero fp32 rotations and the
device's silu read as a table over every bf16 gate) byte for byte, slot sums included, at 1 to 16 rows and at the
5120 x 2304 release shape. A lane runs the whole chain at 1, 2, 3, 4, 8 and 16 rows, holding each pair's sums equal
to `tf_exl3_matmul_row` launched alone and to routed `tf_exl3_matmul_hoisted`. Three controls go red at shapes: the
up's and the down's TwoSum error term dropped, and the act without the route weight. A descriptor table shorter than
the call's experts is refused (`error.ShortExpertTable`) before any launch, its outputs left as they were.
The decode MoE's `tf_dsv41_route_gate_plan` (the router's matvec, route and plan in one launch: the last of its groups
to finish reads the logits as atomics, ranks the picks and plans) registers twice: its matvec in the matvec suite (exact
bytes at 384 experts, 1 to 16 rows, four controls under `TF_GCTL`), and its route and plan in the route suite on given
logits (k 0) with the route's four controls.
The row-split seam's four kernels (`pair_rows.metal`, launched by `pair_rows.zig`) move bf16 frames, never sums:
`pair_stage` copies this rank's half of a frame row into the slot the relay sends, and `pair_gather` writes both halves
of every row, its own natively and the peer's from the relayed frame. `pair_argmax` flags a row whose logits are not
finite (its id word carries bit 31, its value word a NaN) and takes the lower id on a tie; `pair_pick` turns a flagged
rank's word into the id sentinel, so both Macs refuse a non-finite round where one Mac does. Six controls edit the
source: a stage reading the peer's half, a gather writing its own half twice, and an argmax or pick tie to the higher
id must go red at `shapes`, and an argmax or pick that does not flag at `nonfinite`.
The Llama family's own kernels (`metal_llama*.zig`): its glue (embedding, the norms at HF's rounding points, the
residual add, RoPE with bf16 cos and sin, the SiLU gate, the decode attention's partials and their merge, the argmax
draw by its stated rule), its row projections (1 to 32 rows) and, on the M5's tensor units, its four GEMM forms and the
prompt attention at both served geometries; gate 5 reads their pipelines on this GPU. Twelve controls edit the
source, one a kernel group: an embedding reading its own row, a norm's mean over the threads, a subtracting add, an
add-norm dropping its residual, a SiLU with gate and up swapped, a rope at the window's first position, a decode that
never rescales, a merge dropping each block's scale, a row projection dropping its tail, a GEMM reading its weights
untransposed and a prompt attention seeing the next key go red at `shapes`, and an argmax never picking a NaN at
`nonfinite`. The INT4 release's row projections and dequantization have two more: every group taking its row's first
zero point, and a word's nibbles read in reverse, both red at `shapes`. MLX checkpoints add the embedding's dequantized
rows (`ll_embed_affine` at 4 and 8 bits, its control rounding once where MLX rounds twice) and the shared row kernels'
strided form and `affine_mm` at the family's four widths with q, k and v side by side at the row's pitch (a control each
writing every part at its own width, red at `shapes`); `affine_mm`'s 4-bit form keeps its known finding.
Ripple-65B's own kernels (`metal_ricursive*.zig`): its glue, each output inside float64's range at the release's bf16
rounding points over the spread its fp32 steps allow (the scaled embedding; the add-norm in the forms the forward runs,
the value residual's lerp, the sublayer's add and both; q and k's norms with RoPE and a ring slot on sliding layers,
without RoPE on global ones; the output gate's fp32 sigmoid; the clamped SwiGLU), the decode attention's partials over a
1,024-key window in a 3,072-slot ring and over a global layer's every key, and on the M5's tensor units the prompt
attention for both layer kinds; the NVFP4 MLP (E2M1 nibbles low first, an unsigned E4M3 scale a block of 16, the
tensor's fp32 global): its row kernels, bf16 of the global times the fp32 sum, the prompt's exact dequantization and the
GEMM taking the global before its one rounding. Llama's row projections, merge, argmax and GEMM forms register again at
Ripple's shapes (k to 40,960, 80 query heads, 100,352 logits), and Nemotron's `tf_sample_full`, Ripple's sampled draw,
is held to a stated rule: each draw equals lanes' `gpu_full` twin. Fifteen controls edit the source, each red at
`shapes`: an embedding reading its own row, an add-norm not writing its residual back, a lerp dropping its blend, a prep
rotating a global layer or writing one ring slot late, a gate rounding its sigmoid's exp to bf16, a clamp missing its
lower bound, a decode seeing the key before its window, a prompt attention seeing the 64 keys before it, one whose keys
wrap 64 slots early, nibbles read high first, a scale's exponent bias off by one, the global applied after the sum
rounds, a dequantization leaving out a block's scale, and a GEMM never taking the global. Their launches are in
`ricursive_records.zig`.
CUDA: the RMS norm rows (16-byte form and the fp32-out tree), the bf16 residual's norm tails (MLX's rounded rows and
the once-rounded ones, each checked on its residual and its output, with four controls each dropping a rounding point), Nemotron's router logits (and their 128-row tiles,
bit-equal to them) and top-k, the latent top-k's decode form (bit-equal to `tf_super_topk`), the latent combine and
shared add over bf16 share sums (bit-equal to `tf_super_combine` and `tf_super_moe_out` over the fp32 shares), the
Mamba scan of a verify window (its host twin's bytes), qmm_group's cluster tile, lane_gemv and its split-K form (both
bit-equal to it), the split-K form segmented over projections of one input (bit-equal to `decode()` on each), prompt16's FP4 tile with bf16 and fp32 out and its gate/up SwiGLU pair (bit-equal to two lean products then `tf_q35_mlp_act`; controls: gate and up swapped, the gate's scale one fp32 ulp up), qmmf's FP4 tiles with fp32 out (K slices met in a
cluster, fused, or by `reduce_kernel<true>`), the checkpoint math's FP8 128-row prompt tiles (both slice meetings,
bit-equal to the 64-row tiles) and NVFP4 experts: the decode-sized forms and the prompt tiles (up to down's NVFP4
rows, fp32 down and the down summing two width shares, each bit-equal to the kernels it replaces; sm_120 up), and the
reduce-scatter's `tf_rank_sum`, GLM-5.3-Flash's float32 norm weight forms `tf_glm_rmsnorm_4096_f32w` (its rows and
64-sums) and `tf_glm_hc_finish_f32w` (its normed rows, 64-sums, post and Sinkhorn comb), full GLM-5.3's bf16-weight
norms `tf_glm_rmsnorm_6144` and `tf_glm_rmsnorm_2048` (rows and 64-sums against float64; two controls, each width
launched with stride 0 so every row reads row 0), and the activation rows in
MLX's bf16 steps (GeGLU, and SwiGLU as DFlash drafters round it; twelve controls, each dropping one rounding point;
their 64-value sums bit-equal to the fp32 tree).
CUDA also checks the MLX affine token rows (4 bits, and 2 to 6 or 8 bits times a bf16 scale, each
output bit-equal to float64 at its rounding points; two controls, one dropping the rounding point, one folding the scale
into the group's scale and bias).
CUDA also checks qk_rows' attention inputs at head dims to 512 with a unit v norm and MLX's bf16
rows (three controls, each dropping one option).
CUDA also checks `window_attention`'s rows at head dims 256 and 512 (`window_rows.cu`: decode chunks and their merge,
prompt tiles with P as bf16 or in two halves, a row's last key, windows over a ring or none over a linear cache), each
output within float64's range over the spread its fp32 steps and tensor-core sums allow (`core/attention_range.zig`;
seven controls, each one planted fault).
CUDA also checks DeepSeek V4.1's prefill attention core, the AOT Triton `_fused` (H 32, BMQ 32, HG 8) a kit compiles
from the recipe's `csa2/attn_pf.py`, with the head copies around it as the engine emits them (`prefill_heads.zig`):
two ranks' 32 heads direct, three ranks' 24 and 16 and four ranks' 16 padded to 32, over fp8_ds_mla rows (e4m3 NoPE
tiles with a UE8M0 scale, bf16 RoPE dims), compressed rows on and off, rings of 256, 4,096 and 8,192 rows. The
compressed rows are read flat, as split KV serves them from its exchange, and paged as the pool without split serves
them: 584-byte records through a page table at PSH 8 and 7 (256 and 128 rows a page), the pages scrambled among decoy
pages, every third row's list opening on the page edges. A paged `_fused` (PSH > 0) is compiled only for the pool
without split, so those registrations need a kit planned that way. A kit with no paged `_fused` prints each paged
registration and page control it picks as `NOT RUN` and counts them in the summary, so its flat results still read; a
kit with some paged variants but not one a registration needs fails it with `MissingTritonVariant`. Each output is
within float64's range at the core's own rounding points (`attention_range.headSink`: one 512-wide dot of 32 mma
steps, an online softmax over 32-key tiles, P as bf16, the sink, then the inverse RoPE of all 256 pairs). The image is
not built here, so `tf-dsv41-prefill-contract AOT_DIR [TEXT]` (`zig build dsv41-prefill-contract`, for Linux) loads a
kit's `aot/`. Ten controls (six on a kit with no paged `_fused`): an extract copy reading one group late (red at
`nonfinite`), one writing an element past its output (`repeat`), the sink copy cut to 16 of 24 heads, each row's last
compressed key dropped, P checked as exact, and four paged faults (the page table read one entry late, two of its
entries swapped, each page's rows stored one slot late, the rows stored at half the page the core reads), all red at
`shapes`, and a row's first compressed key in place of its last (`sums`). Gate 4 weighs every key 1 (+-1
queries against keys mirrored over the dims) and sums cancelling integers; over a compressed list, one dim holds 240 in
the first three keys of each of 32 lanes and 1 in the rest, so a bf16 lane loses its 1s.
Its NaN rule is stated: `_tile`'s max (max.f32) drops a NaN score beside any other entry of its 32-key tile, a
masked slot counting as -inf, so a tile whose other entries are masked or -inf is skipped with its NaN (a NaN query
on a row whose window holds one key gives the sink's 0, not NaN), while a tile of 32 NaN scores keeps it; and the
inverse RoPE's (1, 0) on NoPE pairs turns a non-finite NoPE output's pair partner NaN.
CUDA also checks Dory's nGPT rows: the L2 norm rows with and without their bf16 add, and the normalized lerp residual
(`norms_l2.cuh`), each output within float64's range at its bf16 points (three controls, each dropping one point).
CUDA also checks the Qwen3.5 family's pending kept rows (`contract_qwen_pending.zig`): each `tf_q35_gdn_slots_*` scan
replaying them, written back or not, and `tf_q35k_apply_pend`, bit-equal to `tf_q35k_apply` and then the scan at the
27B's widths (two controls: the last pending row dropped, the last two swapped).
CUDA also checks Dory's paged caches (`window_pages.cu`): `tf_wrows_put` places rows in a shuffled arena bit for bit, and the
head dim 256 decode and prompt kernels read them through a page table, each output within float64's range (two controls:
swapped stream tables, a stale page id).
CUDA also checks Gemma 4 31B's V-only global pages (`window_vonly.cu`, `TF_GEMMA4_V_ONLY`), each a replacement
bit-equal to the K+V path, NaN, infinities, signed zeros and subnormals included: `tf_vonly_keys` makes keys from values
equal to the keys `tf_qk_rows_round` wrote and `tf_wrows_put` placed (pages of 256 and 37, positions to 262,163), and
the V-only decode `tf_wrows_part_512_pg_vo` + `tf_wrows_merge_512_pg_vo` equals `tf_wrows_part_512_pg` +
`tf_wrows_merge_512_pg` over K+V pages, its float64 replay included; `tf_wrows_put_v` places V as `tf_wrows_put` does
(three controls: one bit of one made key flipped, keys without the bf16 rounding of w * V, keys from another k norm).
CUDA also checks Dory's attention inputs (`qk_l2.cuh`): RoPE first, each head's L2 norm, q times its scale vector, v as is, at
head dim 256 and positions past 199,800 (two controls, each dropping one rounding point).
CUDA also checks Dory's activation rows (`act_l2.cuh`): the scaled sigmoid output gate over all heads and the scaled SwiGLU,
each row then L2-normed, against float64's ranges at their bf16 points and expf's ulps (four controls, one point each).
CUDA also checks `dense_rows`' scaled epilogue (Dory's logits, fp32(bf16(x . w)) times a per-column scale), bit-equal to its
unscaled tile's outputs rounded and scaled on the host.
CUDA also checks EXL3's replacements of `linear_body` (`exl3_linear.cu`), each byte-equal to it at every row count it
takes: the mid-M kernels (3, 4, 5 and 6 bits) and `linear_wc` (4 and 6 bits) at 1-128 rows (`Linear.min_rows` 1 runs
them below 17 rows), the projection groups against each member's own launch, and `tf_exl3_rot_group` against
`tf_exl3_rot_in` (1-16 rows). Their served shapes reach every form `plan()` gives them (row passes, warps, split or
unsplit K, `linear_wc`'s tiles); a host test sweeps K and N to 16384 through `exl3.pick` and `groupable` and fails on a
form no registration runs. A fixed plan keeps the linear. Gate 4 proves an fp16 sum would overflow on a constant-weight
stress input (all-ones states: one weight at every width). Six controls: another K split (3, 4 and 5 bits; `linear_wc`),
swapped scales, a swapped suh.
HIP: the RMS norm rows, a wave a row (fp32, fp16 and bf16 out) and a block a row (fp16 and bf16 out).
HIP also checks the decode tail (`tf_tail`): the residual add, of a row of the activation kind or of nine slots' fp32
rows times their weights summed in slot order, and the RMS norm after it, against float64 at Qwen3.6-35B-A3B's and
Qwen3.8-27B's widths, decode rows and windows, and the widest row the launch takes.
HIP also checks the 64-row prompt attention tile (`prefill.hip`): `tf_fa_paged_bf16` and `tf_fa_paged_f16` over a
permuted page table at the 27B's, the 35B-A3B's and Nemotron's head counts, each output within attention_ref's float64
bound, and `tf_fa_wide_bf16` and `tf_fa_wide_f16`, which no model calls, bit-equal to them on flat keys. A build runs
its chip's cache type (fp16 on gfx1030, bf16 on the rest); gate 5 holds all four.
HIP's unquantized embedding gather (`tf_embed_dense`) reads a BF16 table byte for byte and an fp32 table bit-equal to
the gather before its table kind; two controls gather the next row and read a BF16 table as fp16.
HIP also checks Clef's joint schema head (`joint_schema.hip`, `contract_js_*.zig`): the affine layer norm, the row
softmax over FP32 scores to 16,384 keys, GELU, BF16 widening and rounding, the span sums over piece rows and over table
rows by id (FP32 in prompt row order) and their means, step 5's option summary, and step 7's logits (prior, cosine and
the scorer's input rows) and their gate, each within float64's bound at the head's BF16 points. Two controls: a layer
norm summed in bf16 and a softmax that skips non-finite scores.
CUDA checks the same head (`joint_schema.cu`, `zig/tests/cuda/contract_js_*.zig`) with the same cases, plus the
lexical sums read from the engine's packed or row-major BF16 lm_head (`tf_js_lex_sums_v2`) and the head's residual add and broadcast.
Every kernel has a planted control (`contract_js_controls.cuh`), each naming the gate that catches it.

CUDA also checks Ling-3.1-flash's own kernels (`tf-cuda-test ling-contract`): ling_glue's residual add, MoE combine (by
slot and by expert), row copy and expanded prompt MLA rows (`tf_ling_pattn`), and ling_act's SwiGLU in Ling's order at
both blocks with its 64-sums. The shared kernels the family calls (the mla image, the EXL3 finish-after, the
group-limited top-k) are checked with their own images.

HIP also checks the router over the rows a checkpoint already holds in bf16 (`tf_router_bf16`, and its fp16-activation
form), bit-equal to the fp32-rows router it replaces at 1 to 16 rows, with both kinds' non-finite plants through gate 1
and the exact sums of gate 4.

Metal also checks Idol (`metal_idol*.zig`, each part's controls in [its recipe](recipes/idol.md)): the denoiser's fp16
projections and GELU form, split-K fp32 rows, LayerNorms, RePo's angles, heads, elementwise steps and four attention
forms at idol-sdk's fp16 points, and `id_gemm32`'s true fp32 sums, the NAX fp32 path a gate-4 control (19 controls); the
decoders' point embedding, fp16 stem cast, `to_kv`, RMS-normed heads and attention, P V as fp16 P hi + lo, which a
control without the lo half must fail on heads whose O is that remainder alone (15); the FLUX.2 VAE encoder's
convolutions (direct, implicit GEMM, Winograd), GroupNorm, 512-wide attention and condition rows in fp32 against float64
(12); DINOv3's bf16 projections, LayerNorms, RoPE heads, LayerScale, SwiGLU and attention at transformers' bf16 points
(11); and BiRefNet's fp32 implicit GEMM convolutions in nine served forms, 3x3, LayerNorms, shifted-window attention,
align_corners resize, patch and tile copies, modulated deformable columns, pool, gate and head against float64 (21).

HIP also checks the DeltaNet prompt recurrence at half a value head a block (`tf_gdn_prompt_128`, its y and state),
bit-equal to the plain window scan `gated_delta_tile` on the same tokens.
Its prompt prework in one launch (`tf_gdn_prompt_prep`: conv, q and k head norms, v, gate, beta and the new conv state)
is bit-equal to the chain it replaces (`tf_conv_prefill`, `tf_copy_cols`, `tf_rms`, `tf_gdn_gate_prefill`).
Four controls: the recurrence one row short of the prompt and with one key head, and the prework norming q with k's
weights and writing gate and beta to each other's outputs.

HIP also checks Flash Next's indexer block score kernel (`tf_fn_idx_scores`, `contract_idx_scores.zig`, record in
`hip_records_sparse.zig`): staging each tile's rows of `q` in LDS when `heads * dims <= 512`, checked against the
fp64 relu-summed head dots with one control leaving out each row's last head (`shapes`), and Flash Next's group-8
lanes sparse attention (`tf_fn_sparse_lanes8_{f16,bf16}`, `contract_sparse_lanes.zig`, records in
`hip_records_sparse.zig`): 1 wave per query head across groups of up to 8 query heads per kv head (Qwen4-35B's
`16/2`, plus `8/1` and the non-full `7/1` edge), bit-equal to `tf_fn_sparse_parts8` and checked against float64 with
one control halving the attention scale (`shapes`).

HIP also checks routed ModelOpt NVFP4 experts (`quant/nvfp4_routed.hpp`, `contract_nvfp4_routed.zig`, records in
`hip_records_nvfp4.zig`): W4A16 BF16-activation one-column decode (`tf_nvfp4_routed_col1`, ignoring ModelOpt
`input_scale`) and 64x64 tiled prefill (`tf_nvfp4_routed_block`) over `hip.moe` `(items, members)` with per-expert
single or split gate/up global scales, 65- and 128-member multi-strip items, and isolated no-work sentinels
(`(e = -1, nrows = 1)` and production `(e = num_experts, nrows = 0)`). `col1` is pinned bit-equal to `block` on the
same GPU buffers for both split and single globals; `block` is checked against float64 with tight two-stage depth
`16 + K/16 + 1`, a two-stage exact-FP32 stress witness across sequential/pairwise/strided orders, and one planted
control per kernel swapping the gate/up global scales (`shapes`).

CUDA also checks FITQ 2.0 on the EXL3 kernels (`contract_fitq2.zig`, `contract_fitq2_step.zig`,
`contract_fitq2_experts.zig`): dense layers at 4 and 6 bits and plain8 (`tf_exl3_linear_{72,76,80}`) with and without a
bias, the experts' grouped products at 2, 2.5 and 4 bits (`tf_exl3_grouped_fitq_{4,5,8}`) with uneven shares, gate's and
up's unequal too, and the two output steps, each against float64. The dense reference starts from the raw input and
core's own FITQ reader's FP32 weights, and takes nothing from the device. A sum is scaled in the reader's order, `(sum *
unit) * s_row`, as Metal's FITQ 2.0 kernels scale theirs. So raw inputs that rotate to a single 1 read the reader's
weights back bit for bit, and up to four active inputs give the bits of FITQ's own `s_row * unit * sum`, through the
output rotation, signs and bias. A sum over weights the reader rounds first is another sum, held to the float64 bound. A
projection group must equal its members alone, and the prompt kernels must equal decode, byte for byte, over scratch
filled with NaNs. Eleven controls: tiles in their stored word order (dense and experts), outputs without their signs
(dense and both output steps) or their bias, weights read back under one folded scale, a width table one block short, an
output step past its expert's share, and scales swapped in a group and between gate and up.
The kernels take neither a record's unit nor its rotations, and trust the experts' tables. So a dense weight carries its
record's terms and its buffers, and each launch checks them again: the width's own unit, rotations of 128, sizes,
alignment and the columns it covers (`fitq2_tiles.launches`). `Side.table` checks each expert's record and share, uploads
the tables itself, and decode and prompt launches take those addresses alone (`fitq2_launch_test.zig`,
`fitq2_admit_test.zig`). GLM's loader builds both from a FITQ 2.0 folder (`cuda_fitq_load.zig`).

HIP also checks EXL3's projections for decode rows (`exl3/exl3.hip`, CUDA's `exl3_block/linear.cu`): `tf_exl3_rot_in`
(bf16 rows times suh, rotated by 128 and rounded to fp16) and `tf_exl3_linear` at 2, 3, 4, 5, 6 and 8 bits (mul1) on 4
and 8 waves, each against float64 at deepseek_v41's indexer wk and Engram wkv (and its head at 8 bits) and the plan's
8-wave edge. The linear's gate 4 is exact: all-ones trellis states give one weight (-0.651 at every width), so 6144
terms of 4096 times it stay integers under 2^24 where fp16 overflows. Two controls: rot_in reading the next block's suh,
and the linear reading its input rows one row late.

HIP also checks DeepSeek-V4.1's indexer top-512 (`deepseek_v41/topk512.hip`, Metal's `topk512.metal` arithmetic:
`contract_dsv41_topk512.zig`, records in `hip_records_dsv41.zig`) at Metal's served shapes, rows and rule, each row against
the CPU's stable sort. Four controls, as on Metal: NaN ranked above +inf (`nonfinite`), ties going to the higher index
and the last visible score dropped (`shapes`), and a write into its input (`repeat`).
HIP also checks DeepSeek-V4.1's MoE route select (`deepseek_v41/route.hip`, `route.metal`'s `tf_dsv41_route_select`
arithmetic, a wave a row and eight rows a block: `contract_dsv41_route.zig`, records in `hip_records_dsv41.zig`) for the
backbone (`tf_dsv41_route_select_backbone`, 384 experts, 6 picks) and the drafter (`_drafter`, 128 and 3) at Metal's
served shapes, rows and rule: a NaN logit or bias is never picked, ties go to the lower id, and each weight is its
unbiased score over the picks' sum. Four controls a width, as on Metal: a tie going to the higher id and the bias added
to the weight (`shapes`), a NaN key winning (`nonfinite`), and a weight written past the last row's picks (`repeat`).
The decode launch that fuses the gate, the route and the plan (`tf_dsv41_route_gate_plan`) has no HIP port yet.

HIP also checks Inkling 2's attention at Mini's 24 query and 8 key heads and at tiny-inkling2-mini's 4 and 2
(`inkling2/attention.hip`, `contract_inkling2*.zig`, records in `hip_records_inkling2.zig`;
`tf-hip-kernel-contract image inkling2`). It does not match #4125's CUDA bits; it keeps CUDA's rounding points and is
held to the same float64 reference (`core.contract.inkling2_attn_ref`, with HIP's scalar fp32 chains and each call's
bias extent): `tf_ink2_prep` (sliding and global, tau at n_floor 8,192), the bias table (`tf_ink2_rel_table` and its
extents below), and the chunked attention and its merge on sliding layers (`tf_ink2_attn`) and global ones
(`tf_ink2_attn_fold`) to 1M keys on a ring that wraps. Every P is rounded to bf16 before its sum and P V, the sink enters
last as a raw logit and the merge takes the raw gate's sigmoid, rounding once. The split launch (a block a 1,024-key
sub-chunk) and the prompt launch (`tf_ink2_attn_prompt`: 8 pairs a block share one LDS stage while the next tile loads
into registers, 37,120 bytes or 36.25 KiB) are bit-equal to the fold, and three streams in one launch are bit-equal to
each stream alone, at its row and cache offsets (prep, sliding, fold and split). The float64 bound allows P's bf16
rounding either way, so two exact cases pin it (sliding and fold): rows below position 64 with q 0, no sink, a gate
whose sigmoid is 1 and integer values, and biases drawn so each bf16(exp2f) is certain, where every sum is exact in
fp32 and each output must equal bf16(fp32(sum P v / sum P)) bit for bit. Eight controls go red at `shapes`: a bias one
distance late, no sink, one q a bf16 step up (prompt), a window one key long, the sink and gate given after their
sigmoid (as #4387's glue did), tau off, a table read one column late, and a prep writing one stream's keys into
another's slots. `attend()` refuses a ring that is not whole 64-key tiles or is shorter than the window plus the
call's rows less one, a call with no streams (only one stream takes the prompt kernel), and partial buffers holding
fewer than rows x heads x stride partials. It does not refuse a global position past the ring, since the contract's
4,096-slot ring over 1M keys wraps on purpose: the engine glue keeps a global layer's positions inside its ring.

The bias table follows each layer's extent from the checkpoint config (`config.Text.extent`: the window on local
layers, `rel_extent` on global ones). `tf_ink2_rel_table` is built at Mini's 1,024, `tf_ink2_rel_table_e256` and
`tf_ink2_rel_table_e128` at tiny-inkling2-mini's 256 (global) and 128 (local). Each reads `rel_logits_proj` as
[16][extent] and writes a row of 1,024 distances, zeros past its extent, so the attention kernels read one layout at
every extent and keep their code. `relTable()` refuses any other extent (`UnsupportedRelExtent`), and `layerExtent()`
says which layer, its extent and the three built. The float64 reference takes the extent per call (`Call.extent`,
1,024 by default, so CUDA's cases keep their bits). Tiny-mini's registrations run each path at its 4/2 heads: the two
new tables, prep, sliding rows at window 128 (edges at 127 to 129 keys) and across a 256-key chunk, global fold, split
and prompt rows past extent 256 (edges at 255 to 257 keys) and across 1,024-key sub-chunks and 16,384-key chunks, three
streams in one launch bit-equal to each alone, the split and prompt bit-equal to the fold, and the exact-P rows; gate
4's values cancel over its 128-key window. Four more controls go red at `shapes`: each new table read a column late,
global rows given bias past extent 256, and a window one key past 128.

HIP also checks Inkling 2's loop kernels (`inkling2/loop.hip`, `contract_inkling2_loop*.zig`, records in
`hip_records_inkling2_loop.zig`; `tf-hip-kernel-contract image inkling2_loop`), in their own group built with the strict
flags. They are built at two compile-time hidden widths: Inkling 2 Mini's 2,304, whose symbols carry no suffix, and
tiny-inkling2-mini's 256, whose symbols end in `_w256`; `hip_loop.zig` launches the set of the geometry's width. Its
`geometry` reads that geometry from the parsed config: hidden_size picks the set, the core layer count is
core_end - core_start and eps is rms_norm_eps. It refuses by name every other hidden width (`UnsupportedLoopHidden`,
whose message names the width and the two built), a gate rank other than the kernels' fixed 64
(`UnsupportedLoopGateRank`) and a config without a loop (`Inkling2LoopRequired`). Each width's kernels are their own
registrations with their own controls, and every row below is that width wide. Their math is Zig 0.17's f32 tanh and
exp, ported operation for operation in `inkling2/zmath.hpp`, and 1 / sqrt as a correctly rounded square root, then a
division (not rsqrt). `tf_ink2_loop_math` holds the three to Zig's bits at every branch edge of the ported functions,
all 65,536 bf16 patterns and 262,144 random f32. A control runs the device's own tanhf, expf and rsqrtf instead and goes
red at `shapes`.

The loop kernels' sums follow named HIP baselines, which the host model in `contract_inkling2_loop_ref*.zig` restates on
its own. In a W32 sum, element e goes to lane (e / 8) % 32 of one wave, each lane's chain runs ascending from +0 through
`fmaf`, and the 32 partials then join by an xor butterfly at offsets 1, 2, 4, 8 and 16 (depth n / 32 + 5). HIP-RMS-W32
is rho: the W32 sum of `fmaf(x, x)`, mean = s / hidden, inv = 1 / sqrt(mean + eps), then x * inv. HIP-RETRIEVE-W32 is
the message logits: the W32 sum of q * b, times binary32(1 / sqrt(hidden)), Mini's 1/48 and the tiny checkpoint's 1/16.
`tf_ink2_loop_messages` computes the cross-pass message for each row, core layer and role (q, k, v, mlp) from the bf16
banks (the previous pass's last finished block and partial: Mini's B_12 and P_18, the tiny checkpoint's B_6 and P_12)
and the f32 queries, into f32 [message][rows][hidden], as CUDA lays them out: rho of both banks, the two logits, a
softmax through the ported exp, and each output's two shares summed from +0, so it is +0 where both shares
are -0 (CUDA and Metal give -0 there). The cells cover 1, 4 and 8 rows at one and all core layers (Mini's 12, the tiny
checkpoint's 6), and prompt calls up to 2,048 rows. Two order cells ride in them. A dot cell: in every call the last
layer's q is +1, +2^24, +1, -2^24 at elements 0, 8, 16 and 24 (lanes 0 to 3) and 0 elsewhere, and from two rows on the
last row's banks are +-1,024, so b is exactly +-1 and the logit sum is 1 under W32, 0 as one serial chain and 2 with the
butterfly reversed. A rho cell: from three rows on, the row before it has bank 0 = 2^12 and then ones, whose squares
sum to 2^24 + 31 x hidden / 32 under W32 (2^24 + 2,232 for Mini, 2^24 + 248 at 256) and to 2^24 in one serial chain,
which moves every f32 output. Five controls go red at `shapes`: messages with rsqrt, with the second share fused,
without the +0 start, with rho's squares in one serial chain, and with the butterfly reversed. The bf16 banks' squares
are exact in fp32, so an unfused square cannot differ there; that control belongs to the gates. The launches refuse no
rows or more than 2,048, no core layers or more than the geometry has, and tensors not 16-byte aligned.

`tf_ink2_loop_gate_down` and `tf_ink2_loop_gate_up` compute the message gate for one to three gates a launch (q, k and v
together). Down: rho of the f32 h and m under HIP-RMS-W32, the joined norm rounded to bf16 (h's half first), and each
zeta under HIP-ZETA-W32, the W32 sum of the 2 x hidden bf16 products through `fmaf`, rounded to bf16; a wave runs one
rank. Up, HIP-GATE-UP-R64: each forget and gain chain is 64 unfused terms in rank order, through Zig's f32 tanh, then
(1 - F) * h + G * m as four fp32 steps. A gate may write over its own h, as the engine's gates do; the contract's second
and third gates do. The cells cover 1, 4 and 8 rows for one and three gates, an up block's row edges, and prompt calls
of 16, 64 and 2,048 rows. Gate 0 carries the order cells in its weights and, from two rows on, its last row. Ranks 0-3
hold 2^-24, 1, 2^-24, -1 at m's elements 0, 8, 16 and 24, whose joined values are 1, so zeta is 2^-24 under W32, 0 as
one serial chain and 2^-23 with the butterfly reversed. Ranks 4 and 5 read one joined element each, and columns 0-2 read
ranks 0, 4 and 5 alone. The cell row's h is 2^12 and then ones, with a readout placed so that its bf16 joined value, and
its column's output, differ between the W32 and the serial inverse (the row's squares sum to 2^24 + 31 x hidden / 32 or
to 2^24). Its m is near 1 with a readout placed so that its joined value differs between fmaf and rounded squares. Gate
4's h and m of +-1 (+-3 at width 256, so that bf16 sums still lose them) with three +-256 sum their squares exactly in
fp32 and overflow fp16. Five controls go red at `shapes`: gates with the device's tanhf, with the last two steps fused,
with rho's squares in one serial chain, with the butterfly reversed, and with each square rounded before its add. The
launches refuse no rows or more than 2,048, no or more than three gates, and tensors not 16-byte aligned.

HIP-DOT-Q4, the HIP column's serial dot baseline. Input e of a dot goes to chain (e div 32) mod 4, so whole 32-input
chunks go round the four chains in turn. Each chain starts at +0 and runs ascending in e, one `fmaf(w, x, acc)` a step,
with bf16 w and x widened exactly. The chains join as (c0 + c1) + (c2 + c3) in plain fp32 adds, and the result is
rounded once to bf16 (round to nearest even). Nothing else is contracted: its kernels build with `-ffp-contract=off`.
The order is the same at every row count and route grouping, so no output depends on the rows computed beside it, and
every faster kernel must give its bytes, with no tolerance.

HIP also checks Inkling 2's routed experts (`inkling2/experts.hip`, `contract_inkling2_experts*.zig`, records in
`hip_records_inkling2_experts.zig`; `tf-hip-kernel-contract image inkling2_experts`) bit for bit against HIP-DOT-Q4,
with no float64 bound, first at Inkling 2 Mini's geometry: `tf_ink2_nvfp4_gu` and `tf_ink2_mxfp8_gu` (w13's gate row 2j
and up row 2j + 1 against a token's 2,304 inputs, then bf16(softcap4(g) * sigmoid(g) * softcap25(u)) on the bf16 g and
u), `tf_ink2_nvfp4_down` and `tf_ink2_mxfp8_down` (1,152 inputs to 2,304), and `tf_ink2_combine` (a token's eight routes
from fp32 zero in ascending expert id, then bf16). Weights decode in registers as `families/inkling2/loop_model.zig`
decodes them: NVFP4 as bf16(E2M1 * E4M3 * (bf16(amax) / bf16(denominator))), MXFP8 as bf16(E4M3 * 2^(scale - 127)), so
scale 255 is 2^128 (code 0x30 gives 2^127) and not CUDA's infinity. Every gate/up and down dot is HIP-DOT-Q4 over those
bf16 weights and the bf16 activations; the host model (`q4Dot` in `contract_inkling2_experts_ref.zig`) restates it with
`@mulAdd(f32)` chains over loop_model's decode, and keeps loop_model's activation and combine. A gate/up or down block
(256 threads) gives each of its 64 outputs a quad of lanes, lane j running chain j: a lane loads a chunk's 16 code bytes
(NVFP4; 32 for MXFP8) and its scales, decodes them in registers (NVFP4 through a per-expert LDS table of every scale and
magnitude), and the quad joins its four chains by two lane exchanges, so an NVFP4 quad reads 64 contiguous bytes of a
row a load. One pass over an expert's rows serves up to four of its routes, in the same order as one. A reduction of 16
mod 32 inputs (NVFP4 only) runs its last chunk's first half alone, on 8-byte loads; a NaN output is 0x7fc0. The
activation runs Zig 0.17's f32 `std.math.tanh` and `@exp` (compiler-rt's expf), ported operation for operation, since
the device's own tanhf and expf give other bits: `tf_ink2_act_factors` holds both factors to Zig's bits at all 65,536
bf16 inputs, and a host test shows loop_model's activation is one fp32 product of those factors, rounded once. Two
one-hot down cells cover every MXFP8 (code, scale) pair and every NVFP4 pair at eight amax values, and four cells give
each of 4 and 8 tokens' routes its own expert; the MXFP8 cells route to Mini's last experts through a weight base that
many experts early. Plain cells' reductions also run at 16, 112, 128 and 144 inputs (NVFP4) and 32, 96, 128 and 160
(MXFP8), around HIP-DOT-Q4's four chunks. Gate 4's stress rows (128 terms of 1.5 * 2^16 * (1 + 2^-7), 129 of -1.5 * 2^16
and a +1 alone in its scale group) sum exactly in fp32 in any order, overflow fp16 and miss by over 100x in bf16; the
combine's terms are 2^20, 3, 5, 7, 9, 11, -2^20 and 1. An id past the 128 experts gives a NaN row (gate/up, down) or is
skipped (combine). Five controls go red at `shapes`: the factors through the device's own tanhf and expf, w13 given as
gate rows then up rows, one input a bf16 step up, each row's scales read one group late, and the combine's fp32 route
weights rounded to bf16.

HIP-DOT-Q4's order cells (`contract_inkling2_experts_order.zig`; each projection at both geometries, 1 and 8 tokens)
plant rows that tell it from the orders a faster or a wrong kernel could run. Their weights are +-1 at unit scale and
their x values 2^-24, 1 and 64, all in an activation's range. The chains row (+2^-24, +1, +2^-24 and -1 at inputs 0, 32,
64 and 96) gives 2^-24, where one serial chain and the join ((c0 + c1) + c2) + c3 give 0 and c0 + (c1 + (c2 + c3)) gives
2^-23. The lanes row (the same terms at 0, 8, 16 and 24) gives 0, where W32 lanes (input e to lane (e div 8) mod 32, a
butterfly join) give 2^-24. The quarters row (+1 at 8, then +2^-24 and -1 at the first multiple of 128 in a later
quarter and 8 past it) gives 0, where contiguous quarters give 2^-24, also at 256 inputs. The overflow row (weights
-1.5 * 2^121, 2^122, -2^120 and a negative fourth against x 64; NVFP4 through an expert whose phi is 2^112) cancels its
2^128 product in fused steps and is infinite when each product is rounded first; through the activation that is +0
against 100. A host test runs every order through the real decode and the activation and shows each gives other bits
than HIP-DOT-Q4 on some row at 2,304, 1,152 and 256 inputs. Six controls a projection and geometry, kernels of the same
template with one order planted (`tf_ink2_ctl_<order>_<projection>`), go red at `shapes` on the order cells: one
ascending unfused chain (the serial order), W32 lanes, contiguous quarters, the sequential join, the join c0 + (c1 +
(c2 + c3)), and unfused products. HIP-DOT-Q4's serial reference is the host model's `q4Sum`, written apart from the
kernels: it walks the inputs in ascending order, adds each product to its chain with one `@mulAdd(f32)`, joins (c0 +
c1) + (c2 + c3) and rounds once to bf16 (`q4Dot`); every cell asserts the kernels' bits equal to it.
`families/inkling2/loop_model.zig` stays, as LOOP-MODEL-SERIAL, the named host reference for the teacher-forced
fidelity report; no contract or test compares it with HIP-DOT-Q4.

The same kernels run at tiny-inkling2-mini's geometry (hidden 256, intermediate 256, 16 experts, top-4; NVFP4 on layers
0-13 and MXFP8 on 14-17), registered beside Mini's: NVFP4 and MXFP8 gate/up and down at 256 by 256 over 1, 4, 16 and 64
tokens, the combine at top-4 over 1, 16 and 2,048 tokens, four cells whose routes each read their own expert (1 and 4
tokens, all 16 experts at 4), and the four order cells. Plain cells hold eight experts, ids 0-7 for NVFP4 and 8-15 for
MXFP8, and gate 1's id past the experts is 16. At 256 inputs gate 4's stress rows hold 64 terms of 1.5 * 2^16 * (1 +
2^-6) and 65 of -1.5 * 2^16, and the top-4 combine's terms are 2^20, 35, -2^20 and 1. Each of the nine other cells has
its own control, red at `shapes`: w13 as gate rows then up rows (NVFP4 gate/up, MXFP8 gate/up with distinct experts),
one input a bf16 step up (MXFP8 gate/up, MXFP8 down, NVFP4 down with distinct experts), each row's scales read one group
late (NVFP4 down, NVFP4 gate/up and MXFP8 down with distinct experts) and the combine's fp32 route weights rounded to
bf16. A compile-time check gives every registration its own name, every tiny-inkling2-mini and order cell a control of
its own kind, cover and geometry, and every control a cell. Host tests read both checkpoints' config and folded model
header and check the geometries above.

The launches take their geometry from the checkpoint's config (`hip_experts.geometry`: hidden_size, intermediate_size,
n_routed_experts and num_experts_per_tok), and `layerFormat` maps each layer's w13 precision to NVFP4 or MXFP8. What
they cannot serve is refused by name, the message naming the value and the bound: a reduction or output width past
2,304, the widest the contract proves (`UnsupportedExpertWidth`); more than 16 routes a token (`UnsupportedExpertTopk`);
more experts than 32-bit signed ids hold (`UnsupportedExpertCount`); softcaps other than the activation's 4 and 25
(`UnsupportedExpertSoftcap`); and a layer whose experts are neither NVFP4 nor MXFP8 (`UnsupportedExpertFormat`). The
launches also refuse a reduction not of whole scale groups, an NVFP4 call without amax or denominator and more than
65,535 routes (`Inkling2ExpertsShape`), and misaligned codes or activations off 16 bytes (`Inkling2ExpertsAlign`).
Output widths need no multiple: a block masks its outputs past n.

HIP checks Inkling 2's dense bf16 projections under HIP-DOT-Q4 (`inkling2/dense.hip`, `contract_inkling2_dense*.zig`,
records in `hip_records_inkling2_dense.zig`; `tf-hip-kernel-contract image inkling2_dense`), in their own group.
`tf_ink2_dense` takes up to eight segments of one depth in a launch (x bf16 [rows][k], w bf16 [n][k], out [rows][n] in
bf16 or f32): a layer's q, k, v, rel, gate and sink with a global layer's k and v taps in one launch, and wo and the
router's f32 scores in one each. A quad of lanes computes an output, lane j running chain j over chunks 4i + j, and one
weight read serves up to 16 rows; no sum depends on how a call groups its rows. `hip_dense.zig`'s `geometry` reads the
widths from the parsed config (q and gate num_attention_heads x head_dim, k and v num_key_value_heads x head_dim, rel the
heads x d_rel, sink the heads, the taps the key heads x 4, wo's depth the heads x head_dim, the router n_routed_experts)
and refuses by name a hidden_size or a wo depth that is not a multiple of 128 (`UnsupportedDenseDepth`, whose message
names the field and its value). The launches refuse no rows or more than 2,048, no segments or more than eight, a
segment of no columns (`Inkling2DenseShape`), a depth of 0 or not a multiple of 128 (`UnsupportedDenseDepth`), and an x,
w or out base off a 16-byte boundary (`Inkling2DenseAlign`). The host model in `contract_inkling2_dense_ref.zig`
restates HIP-DOT-Q4 with `@mulAdd(f32)` chains and the pairwise join, and `check` compares every output's bits, NaN as a
class. The cells cover Inkling 2 Mini's and tiny-inkling2-mini's sliding and global attention calls, wo and the router
at 1, 4, 8, 16, 64, 128 and 2,048 rows. In every call the last row of each input is a cell row, which columns 0 to 3 of
each segment read. A chain cell (+1, +2^24, +1 and -2^24 at inputs 0, 32, 128 and 160) gives 2 under HIP-DOT-Q4, 1
with W32 lanes, 0 in one serial chain and 0 or 1 in contiguous quarters. A join cell (the same values at 0, 32, 64 and
96, one a chain) gives 1, 0 joined in sequence and 2 joined from the right. An overflow cell (w = 2^64 at inputs 65 and
66 against x = -2^63 and 2^64) ends at 2^127 through `fmaf`, while products rounded first overflow to inf. A subnormal
cell, which the router's f32 scores keep, gives 2^-148 through `fmaf` and 3 x 2^-149 with the products rounded first. At
64 rows an invariance cell runs row 37 alone and requires the bytes it has inside the call. Gate 4's stress plants a
column whose first and last 32 products are +2^16 and -2^16 and the others +1: exact in fp32 in any order, an overflow in
fp16, and the ones lost in bf16. Seven controls go red at `shapes`, at each checkpoint's global layer: W32 lanes, one
serial chain, contiguous quarters, a sequential join, products rounded before their add, x one row late, and q and k
written into each other's output.

HIP names two more baselines for Inkling 2's logits. HIP-SOFTCAP-Z caps a logit's HIP-DOT-Q4 sum v as
ztanh(bf16(v) / cap) * cap in f32: v rounded once to bf16 (round to nearest even), divided by the cap with a correctly
rounded division, `ztanh` from `inkling2/zmath.hpp` (Zig 0.17's `std.math.tanh` for f32, operation for operation), then
one f32 multiply. HIP-TOP1 picks a row's greedy token by the same total order `tf_argmax` already uses
(`ops/draw.hpp`): a NaN ahead of every value (the lower id among NaNs), then the larger value, then the lower id among
equal values, -0 and +0 being equal; any reduction tree gives that pick.

HIP checks Inkling 2's logits (`inkling2/logits.hip`, `contract_inkling2_logits*.zig`, records in
`hip_records_inkling2_logits.zig`; `tf-hip-kernel-contract image inkling2_logits`), in their own group. `tf_ink2_logits`
takes up to 128 rows of x bf16 [rows][k] from row head0 against the unembed's first n rows, w bf16 [n][k], and writes
f32 logits [rows][n] under HIP-DOT-Q4 and HIP-SOFTCAP-Z; it runs `inkling2/q4.hpp`'s rows loop, the one
`tf_ink2_dense` runs, with the cap as its store. `tf_ink2_top1` writes each row's HIP-TOP1 id over its first n f32
logits, plus a base, and that logit. `tf_ink2_tobf` writes the bf16 rows the HIP drawer reads: the first n logits
rounded to nearest even, every NaN to 0x7fc0, -inf to the row's width, from a column col0 of a wider out row.
`hip_logits.zig`'s `geometry` reads hidden_size, vocab_size, unpadded_vocab_size and final_logit_softcapping from the
parsed config; it refuses a hidden_size that is not a multiple of 128 through the dense projections' geometry
(`UnsupportedDenseDepth`) and a cap that is not a positive finite number (`UnsupportedLogitsCap`, whose message names
the field and its value). config.zig already refuses an unpadded_vocab_size past vocab_size. The launches refuse a
depth of 0 or not a multiple of 128 and a cap that is not positive and finite, as the geometry does; no rows or more
than 128, no columns, a pick whose columns pass its stride or whose last id passes i32, and a bf16 row whose columns
pass its width or stride or whose width passes its out row (`Inkling2LogitsShape`); and an x or w base off 16 bytes or
an f32 base off 4, or a bf16 out base off 2 (`Inkling2LogitsAlign`). The host model in `contract_inkling2_logits_ref.zig`
caps the dense projections' host model's HIP-DOT-Q4 sums with `std.math.tanh`, and `check` compares every logit's bits,
NaN as a class, every pick's id and logit, and every bf16 of the out row, the columns outside the window included. The
cells cover Inkling 2 Mini's and tiny-inkling2-mini's unembeds, 200,058 columns over 2,304 and over 256, at 1, 2, 4,
8, 16, 17 and 128 rows, with edges at 1, 255, 256 and 257 columns; x sits two NaN rows past its buffer's start. The
last x row is the dense projections' cell row with -2^63 at input 67, and the first 34 columns hold the cells: the
chain and join cells, which stay apart through the cap; a fused cell (w = 2^64 at inputs 65, 66 and 67) whose dot is 1
through `fmaf` and inf with the products rounded first; and dots of one input each at both sides of ztanh's branch
points (|v / 30| about log(3) / 2, log(5 / 3) / 2, 10 and 2^-126, with 0x1.ep-122 / 30 exactly 2^-126), at 0, where
gfx1151's `tanhf` and `ztanh` differ, and where x * (1 / 30) and x / 30 differ. Gate 4's stress plants the dense
projections' column, so fp16 sums give NaN and bf16 sums lose the ones before the cap. The pick's rows are eighths with
ties, a row with two NaNs, a row whose largest values are -0 and +0, and a row of -inf, each followed by 64 NaN
columns past n; its edges are at 1, 1,023, 1,024 and 1,025 columns. The bf16 rows hold fp32 bit patterns of every
class with exact ties between two bf16 values. Eleven controls go red at `shapes`: at each checkpoint, the device's
`tanhf` for `ztanh`, the cap applied before the bf16 round, x * (1 / cap) for the division and W32 lanes for
HIP-DOT-Q4's chains; then ties picked at the higher id, a NaN compared as the hardware does, and bf16 by truncation. Inkling 2's short convolutions, their rewind and its router picks have [their own page](kernel-contract-hip-inkling2.md).

XPU checks Inkling 2's glue on the same card as the named baselines XPU-RMS-S16 (embed and mix norms), XPU-MIX,
XPU-ROWDOT and XPU-ROUTER (router scores and top-k), XPU-TOPK, XPU-CONV, XPU-SOFTCAP, XPU-PICK and XPU-DENSE-DPAS16
(kernels in `zig/kernels/xpu/inkling2/glue*.h`; launch plan in `families/inkling2/xpu_glue.zig` and `xpu_proj.zig`;
registrations in `contract_inkling2_glue{,_case,_rows,_conv,_pick,_proj}.zig`; records in
`xpu_records_inkling2_glue.zig`). Every glue image (the product's two, the frozen copy and the planted builds) is built
with `-cl-fp32-correctly-rounded-divide-sqrt`, so `/` is IEEE fp32 and a host model divides as the card does; `exp`,
`tanh` and `rsqrt` are the card's own and have no such option. The sums are the card's: a norm's squares add per
work-item in column order, then `sub_group_reduce_add`, then the 16 sub-group partials in order; `sub_group_reduce_add`
adds halves onto halves (lanes i and i + 8, then i + 4, i + 2, i + 1), which the router's sums reproduce bit for bit
(the embed's and the norms' squares add the same way); the mix's scores, softmax (`exp` and `/`) and weighted sum run
state by state in order; the conv's four taps are a left fold, then `(y + x)` divided by the f32 literal
2.2360679774997896 or by 3; the router's chains are lane strides of eight products, the reduce and six partials in
order, then `1 / (1 + exp(-s))`; `ink2_proj` cuts K in eight slices, each a chain of k16 DPAS calls from +0, adds the
slices in order in fp32 and rounds once to bf16. The build also has a second image for Mini-tiny (`-DHIDDEN=256
-DKV_WIDTH=256`); `Geometry.check` accepts the hidden and key widths of those two builds and no others, with at most
128 experts and 16 picks.

Each op has a registration against a host model, a gate 3 comparison with the kernels frozen from the
`ink-xpu-baseline` engine (`contract_inkling2_glue_upstream.cl`, comments stripped, compiled to the source's machine
code but for three module-hash words) and a comparison with its other path: each row alone against the grouped call,
each stream alone in windows of 8 against its rows together, a rewound state against the log's rows. Those byte
comparisons have no tolerance. The host models are exact where the card's arithmetic is: the conv (outputs, states and
the exact window's log) is an fp32 chain of the kernel's own roundings, bit for bit; `ink2_proj` and the head's logits
are the DPAS model of `xe2_dpas.zig` over eight K slices, bit for bit, subnormal and infinite operands among them; the
router's raw sums come from a second launch of `ink2_dense` with its activation off and equal the fp32 chain bit for
bit; `ink2_topk` and the picks are exact in every class; `ink2_conv_keep` equals the log's rows byte for byte. The
places that pass through a builtin the card does not round correctly (`rsqrt`, `exp`, `tanh`; OpenCL: 2, 3 and 5 ulp,
no correctly rounded option) take the card's own result: `contract_probe_glue.cl` runs the builtin (for the soft cap,
`tanh(x / cap) * cap` as one expression) on the exact fp32 argument the host model reaches, in the glue's own module,
and the model consumes it, bit for bit. The embed's and the norms' rows take the card's `rsqrt` of the mean square; the
router's scores take its `exp` of each sum; the mix's h is a full fp32 model (the squares' and query products' sums in
the card's order, the norm's `rsqrt`, `rsqrt(C)`, the scores, the max, the sum of `exp` and each `exp / sum`, then the
weighted sum over the states in order). The soft cap's check runs every bf16 value through `ink2_softcap` and equals
the probe on all 65,536. The probe has to be built in the glue's module: a builtin's polynomial compiles to fused
`mad`s in a module that has no unfused multiply and add of its own, and unfused in one that has, and `tanh` differs by
1 to 3 ulp between the two for five bf16 logits (0x4196, 0x4246, 0x42ca, 0x4319, 0xc171). The chunk bests and the picks
follow the card's capped values exactly. The frozen copy has Mini's literals, so Mini-tiny's image is checked against
its host models and its own paths only. Sixteen planted controls go red at `shapes`. Seven are against the frozen
kernels (a rounding to bf16 cut in the embed, none in the conv's residual, the mix norm's last sub-group partial read
as the first, ties to the higher id, the soft cap's divide a multiply by the inverse, the last K slice read as the
first in the router's scores and in `ink2_proj`). Nine are against the host models alone: the bf16 rounding cut in the
embed, the conv and the mix norm, and the slices after the first added last to first in the router's sums and in the
head's logits, then one build with `exp`, `rsqrt` and `tanh` a few ulp off (`exp` times 1.0000002, `tanh` times
1.0000003, `1 / native_sqrt` for `rsqrt`), run against the embed, the mix, the router and the head; each is a change of
at most one bf16 ulp, one fp32 rounding or a few ulp of a builtin that the earlier bounds let through. The NaN rule:
every non-finite input flows as the model does and gives the baseline's (or the other path's) bytes, payload included;
a NaN score never wins a pick, and a row with no valid score picks id 0. The plan refuses, before any launch: a conv
log over 16 rows a stream, a rewind past 16 rows, a key and value pair whose second buffers lie 2^32 elements or more
after the first, before it, or an odd number of bytes from it (`launch.dispatch` sets integers as 32 bits), an embed
epsilon other than 1e-6 (the mix has it written in), a mix over 9 states or 3 queries, a projection of more than 32
rows on the decode kernel (a prompt runs `ink2_proj_p`), a head of more than 64 rows or whose tiles are
not the vocabulary's. The embed does not bound its ids: the engine's open does.

HIP names four baselines for Inkling 2's norms and attention residuals; the first two are the loop kernels' W32 sums,
the same definitions under the same names. In a W32 sum, element e goes to lane (e / 8) % 32 of one wave, each lane's
chain runs ascending from +0 through `fmaf`, and the 32 partials then join by an xor butterfly at offsets 1, 2, 4, 8 and
16 (depth n / 32 + 5). HIP-RMS-W32 is rho: the W32 sum of `fmaf(x, x)`, mean = s / hidden, inv = 1 / sqrt(mean + eps)
with eps the config's rms_norm_eps, a correctly rounded square root and division (not rsqrt), then x * inv.
HIP-RETRIEVE-W32 is a residual's logits: the W32 sum of q * (x * inv), times binary32(1 / sqrt(hidden)), Mini's 1/48 and
the tiny checkpoint's 1/16. `inkling2/w32.hpp` holds their lane step, butterfly and inverse, and
`contract_inkling2_w32.zig` their host model, whose order cells are the loop contract's: the dot cell (+1, +2^24,
+1 and -2^24 at elements 0, 8, 16 and 24) sums to 1 under W32, 0 in one serial chain and 2 with the butterfly
reversed, and the rho cell (2^12, then ones) sums its squares to 2^24 + 31 x hidden / 32 under W32 and to 2^24 in one
serial chain. HIP-NORM-W weights a normed row: bf16(w * (x * inv)), the bf16 weight times x * inv, two f32 multiplies
in that order and one bf16 round (round to nearest even, every NaN to 0x7fc0). HIP-AR-SHARES mixes a row's sources, the
completed blocks in order and then the partial, for one query: the max of the logits from -inf in source order, e_j =
zexp(logit_j - max) with `zexp` from `inkling2/zmath.hpp`, their sum from +0 in ascending source order, w_j = e_j / sum
correctly rounded, and h = (+0 + w_0 z_0) + w_1 z_1 + ... with z_j = x_j * inv_j, each share an unfused product, added
in ascending source order and kept in f32.

HIP checks Inkling 2's norms and attention residuals (`inkling2/norms.hip`, `contract_inkling2_norms*.zig`, records in
`hip_records_inkling2_norms.zig`; `tf-hip-kernel-contract image inkling2_norms`), in their own group. A block takes a
row. `tf_ink2_embed` reads each row's int32 token id, its bf16 table row and embed_norm's weight, and writes bf16
[rows][hidden] under HIP-RMS-W32 and HIP-NORM-W. `tf_ink2_ar` takes up to eight completed blocks (bf16 [rows][hidden])
and the partial (bf16 or f32) against one to three f32 queries and writes each query's residual unrounded, f32
[nq][rows][hidden], under HIP-RMS-W32, HIP-RETRIEVE-W32 and HIP-AR-SHARES; a wave finds a source's inverse and logits.
`tf_ink2_mix` writes the same residual normed by its query's weight under HIP-RMS-W32 and HIP-NORM-W, bf16
[nq][rows][hidden]; with no query it norms the partial alone, which serves layer 0's attention and the gated rows.
`hip_norms.zig`'s `geometry` reads hidden_size, rms_norm_eps and the residual's sources (the blocks of
n_layers_per_attn_res_block, then the partial) from the parsed config, and refuses by name a hidden_size that is not a
multiple of 256 (`UnsupportedNormsHidden`, whose message names the field and its value); the hidden size is a launch
argument, so every such width runs one build. The launches refuse a width of 0 or not a multiple of 256 by that name,
more than eight blocks (`UnsupportedNormsSources`) and no query or more than three (`UnsupportedNormsQueries`); no
rows or more than 2,048, a missing source, norm, id or out, a raw residual without queries, and a query-0 mix with
blocks or more than one query (`Inkling2NormsShape`); and an id base off 4 bytes or any other base off 16 (`Inkling2NormsAlign`). The host model in
`contract_inkling2_norms_ref.zig` restates the four baselines with `@mulAdd(f32)` lanes, Zig's f32 `@exp` and f32
division, and `check` compares every output's bits, NaN as a class. The cells cover Inkling 2 Mini's and
tiny-inkling2-mini's sliding, global and MLP residuals and mixes, query 0 on a bf16 and an f32 row, and the embedding,
at 1, 4, 8, 16, 64 and 2,048 rows and one to nine sources; and the embedding, a global residual and a global mix at
hidden 256 with rms_norm_eps 0.25, which a kernel that drops its eps fails. From two rows on, a residual's last row has
banks of +-1,024 (x * inv exactly +-1) against the dot cell in its third query; from three rows on, the row before it
starts with the rho cell. A norm's last row starts with 2^12 and then values in [1/2, 1], and at the checkpoints' eps a
weight is found where the row's W32 and serial inverses round to different bf16. At 64 rows an invariance cell runs row 37 alone and requires the bytes
it has inside the call. Gate 4's stress rows are +-1 with three +-256, +-1,024 where the residual is normed, and
two-term queries, so every fp32 sum is exact in any order and fp16 squares overflow; at eps 0.25, a quarter zeros and
+-1, so mean + eps is exactly 1. Thirty-five controls go red at `shapes`, sixteen at each checkpoint and three at eps
0.25: the embedding with rho's squares in one serial chain and x * inv rounded to bf16 before the weight; the residual with
rsqrt, rho's squares or the dots in one serial chain, the butterfly reversed, squares rounded before their add, shares
fused, the softmax and shares in descending source order and the device's `expf`; the mix with rho's squares in one
serial chain, the butterfly reversed, the residual rounded to bf16 before its norm, the partial left out, x * inv
rounded before the weight and query 0's norm skipped; and each kernel with its eps fixed at 1e-6.

XPU checks Inkling 2's attention on the Arc Pro B70 at Mini's 24 query and 8 key heads, as the named baselines
XPU-ATT-QK, -SOFTMAX, -PV, -FOLD-256, -FOLD-128 and -MERGE (kernels in `zig/kernels/xpu/inkling2/`, launch plan in
`families/inkling2/xpu_attention.zig`, registrations in `contract_inkling2_{rows,prep,fill}.zig`, records in
`xpu_records_inkling2.zig`, image `inkling2_attention` of `ink2_prep`, `ink2_rel_table`, `ink2_attn`, `ink2_attn_pq`,
`ink2_attn_pf` and `ink2_merge`). The scores chain eight k16 DPAS steps over the 128 head dimensions from +0 (the Xe2
model above), then `(qk scale + bias) log2e` with the multiply and the add apart (`FP_CONTRACT OFF`); P is bf16 `exp2(s - mu)`;
partials (m, l, o) are kept for 256 global or 128 sliding keys at absolute positions, and `ink2_merge` folds a row's
chunks in order, then the sink as one raw logit with no value, then the sigmoid of the raw gate, rounding once to bf16.
The merge uses the device's own `exp` and `exp2`, so the float64 bound carries their error. A prompt (more than 32
rows) runs `ink2_attn_pf` instead of `ink2_attn_pq` and `ink2_merge`: a work-group folds its rows' chunks in order in
registers with the merge's statements, four passes of 16 (row, head) pairs over the same 21 rows, and writes the output
itself (7,168 bytes of local memory, no spill, no partial in memory); its bytes are those of the frozen baseline's
pair. All three images are built with `-cl-fp32-correctly-rounded-divide-sqrt`, so `/` and sqrt are IEEE fp32; `exp`, `exp2`, `log` and `rsqrt` have no
such option. Gate 3 has four byte comparisons. Two are against kernels frozen from the `ink-xpu-baseline` engine
(`contract_inkling2_upstream*.cl`, KV8 off, built with the same divide flag): the served launches, and `ink2_prep` with
`ink2_rel_table`. Two are of the new kernels against themselves: the verify and prompt launches against one-row decode,
and three streams in one launch against each stream alone. `ink2_prep` is checked against a host model of its own
arithmetic, bit for bit: the squares in the kernel's pairs, the card's reduce (`sub_group_reduce_add` adds halves onto
halves: lanes i and i + 8, then i + 4, i + 2, i + 1), sqrt and `/` correctly rounded, `fmin(NaN, 1)` = 1 (no clip),
`rsqrt` and `log` taken from the card itself: the probe is a separate image, `contract_probe`, whose source includes
`attention.cl`: it runs them on the exact fp32 arguments the host reaches, and the model consumes the results. It is
built so, because the compiler fuses a builtin's polynomial into `mad`s in a module that has no unfused multiply and
add of its own and keeps it unfused in one that has; the soft cap of the Inkling 2 glue showed the difference. Both
that and the order of `sub_group_reduce_add` (halves onto halves) are observations on this ocloc and IGC (compute
runtime 26.35.39758.21, IGC 2.41.5) and on bmg-g31, not rules. The same exact model, replayed with fp16 and bf16 sums,
serves gate 4, whose rows have integer sums that are exact in any order: the window is 0. `ink2_rel_table` is 16 fp32
products added in tap order and rounded once to bf16, and is held to the bit too; a planted output one bf16 step off
goes red. The exact-P rows and gate 4's rows (p = 1, integer sums,
any context) are held to the bit with `bf16(fp32(o / l))`; the random-P rows keep their float64 bound for the card's
`exp`, `exp2` and DPAS chain. Two planted builds of `ink2_prep` (`1 / native_sqrt` for `rsqrt` in the value norm,
`native_sqrt` in the clip) go red at `shapes`, each one bf16 step off. Two exact cases pin P's bf16
rounding (sliding and global): rows below position 64, q 0, no sink, gate 1 and integer values, where every sum is
exact and each output must equal bf16(fp32(sum P v / sum P)), bit for bit with no tolerance, on gate 3's random rows
and on gate 4's rows alike (the image's `/` is correctly rounded, so a quotient near a bf16 tie rounds as the host's
IEEE division does). A third shape, one row at position 2, makes all 3,072 outputs such ties (l = 1.4375, 240 integer
value triples); the same images built without the flag fail it on the card (output 2 of the 1 x 3,072 x 3 shape is one
bf16 ulp off). Eleven planted controls go red at `shapes`: P cut to bf16 by truncation, a tile's 16-key blocks summed
last to first in P.V, a 1,024-key fold in place of 256, no sink (a sink above every key, run as -inf, so dropping it
moves the output by its whole size) and no gate; and six of the prompt fold, each against the frozen bytes: its chunks
folded last to first, its last chunk forgotten, its 16-key blocks last to first, no sink, no gate, and a pass with live
slots skipped as a dead one (the skip is the work-group's own, so every barrier still matches).
The NaN rule: prep writes a value row that is not finite as zeros and
its key row as NaN, so a NaN key makes every row that sees it NaN (the float64 reference gives the same classes), and
the panels also plant a NaN q, +inf and NaN sinks and infinite gates. `attend()` refuses, before any launch: a ring
that is not whole 64-key tiles, a ring shorter than the window plus the call's rows less one (a global layer: shorter
than its rows), a call with no streams, a prompt over more than one stream, a prompt whose first row is not row 0,
partial buffers too small for the call or that cannot hold one prompt tile, and a tile table that is not the rows'. A
prompt window is at most 24 tiles of 21 rows (504 rows). `Geometry.fromText` and `Kernels.load` refuse any geometry but
the compiled one (24 query heads, 8 key heads, 1,024 positions): there is no per-geometry build yet. INT8 caches are
outside it.

On BF16 HIP builds (`gfx1100`, `gfx1151`, `gfx1201`), HIP also checks the wave32 BF16 decode kernels
(`dense_decode_wave<DotBF16, 1>` for `m = 1` and `dense_decode_wave<DotBF16, 4>` for `2 <= m <= 4`, fp32 and BF16 out,
records in `hip_records_qwen3.zig`). Each replaces `dense_gemm_block<DotBF16, 8>` byte for byte on identical GPU buffers
across served decode shapes and column/K tile edges, with one planted control (`tf_ctl_dense_dec1_fold64`, folding every
64 K elements instead of every 128-element group) going red through `replaces` at gate 3 (`shapes`).

XPU-DENSE-DPAS16 has a prompt form, `ink2_proj_p`, an nGEN kernel (`zig/tools/xpu/ink_proj_prompt.hpp`, built with
`-Dngen-include`, one image for Mini and Mini-tiny) that takes any number of rows in one launch: 64 rows by 16 tiles of
16 weight rows a work-group, K in steps of 16 with the same eight contiguous K slices as `ink2_proj`, each a chain of
k16 DPAS calls from +0, the slices added in order in fp32 from -0, bf16 by round to nearest even with subnormals kept
(bit 30 of cr0). It is checked three ways at tolerance 0: against the DPAS model of the slices, against the frozen
baseline's `ink2_proj` run in windows of 32 rows, and against ours in the same windows, on 33 to 300 rows of the
global and sliding layers' joined weights, the output projection and the head (Mini), and the same three layers'
shapes on Mini-tiny, NaN, infinity and subnormal-only outputs among the inputs. A sub-group runs two tiles on the one
input its first tile names, so the plan launches once only when every input's run of tiles is even; Mini-tiny's sink
is one tile, so there each run launches alone (`xpu_proj.runs`). Six planted controls go red, three against each of
the two references: four K slices, bf16 by truncation and bf16 denormals flushed.

XPU checks Inkling 2's loop on the same card as three named baselines (kernels in `zig/kernels/xpu/inkling2/loop.cl`;
launch plan in `families/inkling2/xpu_loop.zig`; registrations in `contract_inkling2_loop{,_case,_gates,_msg}.zig`;
records in `xpu_records_inkling2_loop.zig`). XPU-GATE-DOWN (`ink2_gate_down`): the 2 * hidden inputs are the layer's
mixed row and the message, each multiplied by its 1 / rms in fp32 and rounded to bf16 by the hardware's round to
nearest even; sub-group p of the 12 chains the 32-input steps k = 32 p, 32 p + 384, ... as k16 DPAS calls from +0, the
12 chains are added in order in fp32 and the sum is rounded once to bf16. XPU-GATE-UP-R64 (`ink2_gate_out` for decode
rows, `ink2_gate_out_p` from 33 rows): forget and gain are each four k16 DPAS calls in input order from +0, then
`(1 - tanh(f)) * h + tanh(g) * m` with no fused multiply-add, `tanh` the card's own (the prompt kernel's four lanes
at a time, which gives the same bits). XPU-MSG (`ink2_message`): per state, the squares and the query products of the
row add per work-item in column order (items i, i + 256, ...), then `sub_group_reduce_add`, then the 16 sub-group
partials in order; the norm is `rsqrt(sum / C + 1e-6)`, the score `(dot * r) * rsqrt(C)`, the softmax the max, the sum
of `exp(score - max)` in state order and each `exp / sum`; a message is the states added in order of
`w * (x * r)` from +0, and its 1 / rms is `rsqrt(sum of squares / C + 1e-6)` by the same work-group sum. The images are
built with `-cl-fp32-correctly-rounded-divide-sqrt`; `exp`, `rsqrt` and `tanh` come from `contract_probe_loop.cl`, built
in the loop's own module on the exact fp32 argument the host model reaches. Each op has a registration against its host
model (DPAS model of `xe2_dpas.zig`, fp32 chains), one against the kernels frozen from the `ink-xpu-baseline` engine
(`contract_inkling2_loop_upstream.cl`), and its other path: each row alone, the decode gate output against the prompt
one, a message layer by layer. All are byte comparisons with no tolerance, and NaN and infinity panels hold the same.
The models equal the card here; no claim is made about `loop_model.zig`. The planted controls (19, all red at `shapes`)
are the first and last gate-down chains swapped, the down projection cut to bf16, the four gate-up blocks chained last
to first, the norm's last sub-group partial read as the first, the score's scale folded first, the states added last
to first, a term scaled after its weight, the divides as multiplies by the inverse, and one build with `exp`, `rsqrt`
and `tanh` a few ulp off, each against the host model and a part of them against the frozen kernels. Every launch of a
case is preceded by an `ink2_gate_out` on scratch memory (and a one-row launch likewise): the gate down once gave a
result that depended on the launch before it, because an integer divide of a stride compiled to a float emulation that
left the rounding mode in a state the DPAS conversion then inherited. A planted control builds that old form
(`FAULT_CR0`): it is red with the work before each launch, and the same registration with nothing before it passes,
which is why the work stays. The plan refuses a width that is not a multiple of 64 or is over 2304, a loop config with
another gate rank, more than 9 states, a message without rows or layers.

XPU checks Inkling 2's DSpark drafter kernels on the same card as `XPU-DSPARK-*` baselines (kernels in
`zig/kernels/xpu/inkling2/dspark.cl`; launch plan in `families/inkling2/xpu_dspark.zig`; registrations in
`contract_inkling2_dspark{,_case,_norms,_attn,_head}.zig`; records in `xpu_records_inkling2_dspark.zig`). The drafter
only has to be deterministic (the target's verify keeps the stream exact), so the contract pins the kernels' own bits,
not an engine's. Against host models of the card's arithmetic, bit for bit: XPU-DSPARK-MIX (`dsp_mix`: the four taps
added in order as `bf16 * alpha` from the first, squares per work-item in column order, then the sub-groups' butterfly
and their partials in order, `rsqrt(sum / C + 1e-6)`, `(m * inv) * w` rounded to bf16), XPU-DSPARK-ADDNORM (`dsp_addnorm`:
`resid = bf16(x + resid)` or `x`, the same norm), XPU-DSPARK-EMBED (`dsp_embed`: `w * (e * inv)`, the mask rows copied),
XPU-DSPARK-SILU (`bf16(bf16(x / (1 + exp(-x))) * up)`), XPU-DSPARK-RNN-IN (a copy, exact), XPU-DSPARK-GATES (the gates
and the candidate each rounded to bf16, `exp` and `tanh` the card's, the state `bf16(kept + blend)`) and XPU-DSPARK-STEP
(`dsp_step_a` and `dsp_step_b`: the soft cap `30 * tanh(x / 30)` per column, each chunk's best with ties to the lowest id
and padding never winning, the sum of `exp(v - best)` as a work-group sum, then the pick over the chunks and its chance
`1 / z`). XPU-DSPARK-PREP (`dsp_prep`: the head's sum of squares as a work-group of 64 adds it, the card's rsqrt, `(x * inv) * w`
rounded to bf16, the rope angle `pos * exp2(-(t / 64) * log2(1e6))` with the card's exp2, cos and sin, the stores at
`pos % ring` from `keep_from` on) and XPU-DSPARK-ATTN (`dsp_attn` with `dsp_merge`: each key's eight-dim lane chains and
the butterfly, the running maximum over four keys, the card's exp, then the chunks' maximum and fold in order) also have
host models, and run against the baseline's frozen bytes (`contract_inkling2_dspark_upstream.cl`) and, for prep, each row
alone. The plan's own rules are rows too: attention at `lowKey` for a local block at p = 1023..1026 (1024 context keys
plus the 8 block keys, never 1025), prep at the plan's `keepFrom`. The tap mapping is a host test: each tap is the state
before the last visit of an attention-residual block, and the last is the final norm; whether that equals SGLang's
`partial` is the numeric comparison no row here can make. `exp`, `rsqrt` and `tanh` come from `contract_probe_dspark.cl` (with `exp2`, `cos` and `sin` for the rope), built in the drafter's
module. The planted controls (23 registrations, all red at `shapes`) are a work-group's partials added last to first,
the residual sum cut instead of rounded, silu's rounding dropped, the gate complement unrounded, a tie going to the
highest id, the attention chunks folded last to first, and one build with `exp`, `rsqrt` and `tanh` a ten-thousandth
off. Every launch is preceded by a `dsp_addnorm` on scratch memory. No planted control builds the gate-down's old form
for this module: it has no integer divide of a stride, and no result here has been seen to depend on the launch before
it; the work before each launch stays as the guard. The plan refuses a checkpoint without a draft head, or one whose
width, heads, block, rank or last tap are not Mini's. The GEMMs between the kernels are ink2_proj's (X2). At the engine
level, `tf-inkling2-dspark-xpu` checks that drafted tokens equal the undrafted stream's.

Inkling 2's image tower has XPU kernels, one image `inkling2_vision` (`zig/kernels/xpu/inkling2/vision*.h`, launch plan
`families/inkling2/xpu_vision.zig`, which reads every width, head count and depth from `vision_config`; registrations
`contract_inkling2_vision*.zig`, records `xpu_records_inkling2_vision.zig`). Each torch op's output is rounded once to
bf16 and its sums are fp32, as in `metal/vision.zig`, which is the structure reference only. Five baselines, each checked
at tolerance 0 against a host model of the card's own arithmetic, and each run on Mini's shapes and Mini-tiny's.
XPU-VIT-GEMM-DPAS16 is one chain of k16 DPAS calls over the whole K from +0 (patch rows K 1200, the projections, the
MLP and the merger), fp32 sums or bf16 by round to nearest even; it is not `ink2_proj_p`, which needs K a multiple of
256 and splits it in eight slices. XPU-VIT-LN is 256 strided partials a row, each sub-group reduced by the hardware's
halves butterfly and the 16 partials added in order, `rsqrt` the card's. XPU-VIT-ROPE is the bias, bf16, and the 2D axial
rotation of each adjacent pair (`v c + sign partner s`, products rounded to fp32 first). XPU-VIT-ATT is the fp32 fma
chain over the head dimension in #5119's form, scale, softmax with the card's `exp` and one reciprocal, and the value
chain in key order, in chunks of queries. XPU-VIT-MERGE's activation is the card's `erf` between the two bias-free
projector products. The expected bits of `exp`, `erf` and `rsqrt` come from probe kernels in a separate image, not from
a formula. Gates 1 to 4 and the planted inputs hold with the rows launched together and each row (or chunk) apart. Seven
controls, one image each, go red: K blocks chained last to first, bf16 by truncation (the GEMM and the norm), a norm's
last partial read as the first, a score dot walked down the head dimension, the rotary's partner sign, the merger's
activation left unrounded and the position taps left unrounded. `tf-xpu-vision-run REFDIR PICTURE...` runs the whole
tower and prints each layer's differences against the HF rows and the SHA-256 of each picture's projector rows; the
Inkling 2 engine serves the tower behind `--vision`.

XPU serves Inkling 2's logprobs and decision scores from the card's capped f32 logits rows without a new kernel
(`families/inkling2/xpu_logrow.zig`, baseline XPU-LOGROW; checked by `tf-inkling2-logprobs-xpu`, not by the kernel
contract). A row is the head's capped f32 logits read back and reduced on the host by the lanes' `f32Row`: the maximum
of the values; the sum in f64 of `exp(x - max)` in id order; `lse = max + ln(sum)` kept in f64; a logprob is
`f32(f64(x) - lse)`, rounded once; the best ids by raw logit descending, ties to the lower id. (`bf16Row`, the CUDA and
Metal row, rounds `lse` to f32 first, so its logprobs can differ from these in the last bit; its ids and order do not.)
A decision's `score` runs the prompt through a free state slot in the prompt's own chunks, then reads the last row: one
widened logit per label and, with `mass`, its f64 logsumexp; a non-finite logit is refused. The card check compares
every served row with an independent full sort over the logits of the forward driven directly (the
best id is the forward's argmax), the tokens with logprobs on and off, four streams with logprobs against their solo
runs, and the score hook against a direct scoring, also while a stream is live. Structured output is served from the
same capped f32 row (`xpu_mask.zig`): a masked row's greedy token is the largest allowed logit with ties to the lower
id, a seeded one the keyed draw among the allowed ids; `first_masked` redraws the prompt's last row (kept under a
grammar), and a window's rows take their own mask words. The card check runs a grammar-constrained stream against the
same constraint applied over the forward's rows step by step, four streams with masks against their solo runs, and the
packed `decide` hook (each branch scored as trunk then branch, no sharing of the trunk) against `score` over the same
labels, logits bit for bit and the same argmax; a bad decision is refused with its problem before any work.

On gfx12, HIP also checks the WMMA dense tile (`dense_wmma12_gemm`, both block geometries, fp32 and BF16 out). The
small block meets its depth-k bound. The big block (64-deep K steps over swizzled LDS rows) replaces the 32-deep block
it was before #2245's second lever, byte for byte: gate 3 runs a frozen copy of that block (`tf_ref_wmma12_k32`, in the
controls' code object, with its own gate-5 record) on the same inputs, and the kernel tests hold both geometries to
float64. Three controls go red: the small block summing each 16-deep step in BF16 (`tf_ctl_wmma12_bf16_sum`) at gate 4,
and at gate 3 against the frozen block, the big block loading its operands without the stores' swizzle
(`tf_ctl_wmma12_unswizzled`) and the big block without its K loop's barriers (`tf_ctl_wmma12_unordered`). The last is a
race, so gate 3 launches it up to eight times a shape and counts it red if any launch differs.

On gfx12, HIP also checks the WMMA product with silu x up in its epilogue (`dense_wmma12_gemm_silu`, a 2-wave 16 x 64
block and the 128 x 128 block, BF16 out), over a gate/up weight interleaved in 16-row groups. Each block replaces the
plain WMMA product on that weight, its split into gate and up columns (`tf_copy_cols`) and `tf_silu_mul`, byte for
byte, at Qwen3-8B's served rows and each block's edges; gate 1 holds the unfused bytes and every float64 class, and
gate 4 negates the stress rows' x so that every gate and up sum is positive and silu keeps its error. One control goes
red at gate 3: the pair epilogue applying silu to the fp32 gate sum instead of its BF16 rounding
(`tf_ctl_silu_unrounded`), once the served kernel shows the unfused bytes on the same inputs.

RADIO's fused bias, activation and residual (`tf_vit_bias_act`) replaces `tf_vit_bias` then
`tf_vit_pointwise`, byte for byte.
CUDA also checks GLM-5.3-Flash's KV page kernels on a page table out of order: the latent write and the pooled keys
(`tf_glm_lat_write`, `tf_glm_pool_keys`), the index scores and the selected tokens' rows (`tf_glm_scores`,
`tf_glm_dsa_tokens`), and the MLA chunks through their merge (`tf_glm_chunks_16` and `tf_glm_chunks_32`, dense and
sparse). The same eight cases also run on `TF_GLM_KV_SPLIT`'s two regions (every page's pooled keys, then every page's
latent rows), each launch with its region's table and stride, and each control giving it the other region's table.
Its prompt indexer (`tf_glm_index_scores`, `tf_glm_index_pools`) is bit-equal to `tf_glm_scores` and
`tf_glm_select_rows`, its decode windows' scores (`tf_glm_index_scores` at the decode tiling) to `tf_glm_scores`,
and its decode select at a 1,024-thread block a row (`tf_glm_select_rows_wide`) and in spans over many blocks
(`tf_glm_dsel_scan`, then `tf_glm_dsel_merge` a block a row) to `tf_glm_select_rows`; both stated
rules rank any NaN above +inf, as the GPU's `s + 0` makes every NaN one positive NaN.
Full GLM-5.3's indexer values run on the same kernels (`contract_glm_full.zig`): `tf_glm_scores` at pools of 1 with
64 roped query dims against float64 (allowing the roped queries' bf16 rounding), `tf_glm_index_scores` bit-equal to
it, `tf_glm_dsa_tokens` at pools of 1, and `tf_glm_index_write`'s LayerNormed keys roped on 64 dims, with four
controls: queries or keys left unroped, keys read as pools of 4, and token lists one position late.
CUDA also checks GLM-5.4's loop (`contract_glm_loop.zig`): the second cycle's key lists (`tf_glm_loop_tokens`), after
the first cycle's picks and after every key, exact against the host's, and the gate (`tf_glm_loop_gate`) against
float64 through its sigmoid. A row launched alone gives the bytes it gives in its batch. Two controls: the second key
set read one row late, and bf16's epsilon in the gate's norm.
The second cycle's attention (`contract_glm_loop_attend.zig`) is launched as the engine launches it
(`cuda_loop.attend`): the key lists, the chunk tiles `tf_mla_chunks_r16_wp`, then `tf_glm_merge`. Each row's bytes
equal the same tiles' over the same keys laid in order, a row a launch. Rows with two weighted keys, at 64 score gaps,
give the bits the host computes with fp32 weights, also where the two cancel but for a weight's rounding. Four controls:
the second key set read one row late, laid before the first set and after it, and the host's weights kept as one and
as two bf16 parts.
CUDA also checks `TF_GLM_KV_HOST`'s gather (`tf_glm_kvh_*` in `glm_ops.cu`, launched by `cuda_kv_host.zig`): the
marks (a slot for each distinct pick; past its slots, the call flagged and no row left marked), the picked rows into
their slots from host pages or the layer's row cache, the token lists' slots, the marks cleared, the dense rows through
pages out of order, and the layer's cache kept, each exact against the host's replay (nine controls, one a kernel: a
stale mark, a dropped row or swapped slots).

Ornith-1.5-122B's routed block on Metal registers the experts' decode rows with the shared expert as an extra matrix
(`q27_rows_extra`, 4 and 8 bits), the router's softmax and top-k with renormalized bf16 weights (`q27_route`: picks
equal to the host's, each weight within float64's range at its bf16 points), the tensor units' expert sort and gather
(bit for bit), the experts' SwiGLU, and the weighted combine with the gated shared expert (in place and from its slot).
The same kernels register at Qwen3.6-35B-A3B's served widths (experts of 512 over 2,048).
qwen27's attention registers at the 27B's 24 query heads over 4 and the 35B-A3B's 16 over 2: a round's rows through the
engine's own plan and launcher against float64 attention, prompt rows through the prompt kernel on every chip that
builds it (`attention_prompt_sg` before the M5), and attention_io's packing, append and keep checked bit for bit (keep
a second time on the caches the first left). A plan check shows the decode shapes plan prefix_1 to _6 for chains and
_2 to _6 for trees, and a tree over two tail chunks. Its known finding: before the M5 a masked key's zero probability
times an infinite value gives NaN in P V. Its controls: a row seeing one key past its own, the one-Mac merge dropping
a round's later tail chunks, the prompt kernel losing its bounded last step, and an append one row late. prefix_5 and
_6 have no launch record yet: past 256 threads they need a reserved thread count before M1 and M2 can admit them.
GLM's Metal window projections register narrow and wide rows at 2, 3, 4, 5, 6 and 8 bits, plus both gathered paths.
Independent FP64 linear cases accompany byte replacements against frozen pre-window-optimization kernels.
The gathered SwiGLU keeps its predecessor's clipped BF16 output and nonfinite rules; gate/up taps qualify its dots separately.
Controls dispatch real source mutations that couple rows or select the wrong expert; host tests validate their witnesses.
GLM-5.3-Flash's other served Metal launches (`metal_glm_launch.zig`, names `metal glm launch ...`) each run the loader's
own library text beside the kernel they replace, on the same inputs, and must give its bytes in every written buffer,
untouched guards and poisoned padding included. The decode select's merge (rows within 3,072 blocks) and its mark and
merge (past 8,192 blocks, to rows past 65,536 blocks where the merge falls back to the whole row) keep
`glm_index_select`'s key lists over ties, signed zeros, NaNs, infinities and a floor that overshoots. The windowed KDA
step (`glm_kda_window`, 64 heads, and `glm_kda_window_tp`, 32) keeps `kda_rows`' outputs, next state and next conv
window at 2 to 16 rows. A window's dense attention as `attendRows` launches it (`glm_latent_scores_rows`,
`glm_softmax_rows`, `glm_latent_values_rows`) keeps main's one-row launches' scores, probabilities and outputs row by
row, 1 to 2,048 keys across the 256-key join and the 1,024-key split, against a frozen copy of main's `glm_attn.metal`.
The hyper-connection boundary as `core/hc.zig` launches it (the expand's parts on six groups a slice to 4 rows) keeps
main's expand and split (a frozen `hc_boundary.metal`) in the streams, partial sums, normed row, post and comb, as raw
words, for separate streams, in place and at a first read. The decode experts at `moe.zig`'s outputs a simdgroup keep
the four-output gate/up and down kernels' activations and outputs. On an Ultra's GPU the KDA step's two groups a head
with the norm after (`glm_kda_parts`, `glm_kda_norm`) keep `kda_rows`' bytes at 2 to 16 rows. The boundary's two-group
split runs in the same boundary entries, and the attention entry runs the prefetched score and value bodies with a
control that multiplies the prefetched block. The one-row router and indexer-gate logits (`glm_route_logits_one`, fp32
and bf16 out) also meet float64 at every gate, each row its own one-row launch, and give `tf_route_logits`' bits. The
core route select (`tf_route_select`, its picks by simd max and min and its groups' offsets by prefix sums) keeps main's
picks, weights, held groups, pick lists and counts at GLM's shape (every expert held, or either half) and Step-5's, over
ties, NaNs, signed zeros and -inf biases. `glm_mla_norms` (three roles, and four with the query norm) keeps main's
`glm_rms`, `glm_layer_norm` and `glm_scale` launches; the attention entry's scores kernel scales the queries by 1/16 as
it loads them, against main's `glm_scale` first. The boundary that combines a MoE block's picks (`tf_hc_expand_mix_moe`,
and its parts to 2 rows) keeps main's combine then expand, and a one-row MoE layer whose gate/up groups replay the
select keeps main's select then the one-row gathers (its picks held to the 16 experts given weights by -inf biases
elsewhere). A prompt chunk's routed experts and deep dense products in column groups (`glm_gather_glu_32`/`_64`,
`glm_gather_scatter_32`/`_64`, `glm_mm_grouped`) keep `core/affine_mm.metal`'s one-launch gathers and `tf_affine_mm` at
both gather heights, with a partial last column group in the dense entry. Gate 1 plants NaN and both infinities and
requires the predecessor's bytes, NaN payloads included; these
entries compare and keep sums rather than requalify them, so gate 4 does not apply. Each has a control, a planted source
fault red at `shapes`, and its launches are in `glm_launch_records.zig`.
GLM's Metal DFlash2 drafter also registers its ring-buffer block attention (`glm_draft_attend`, `glm_draft_attend_merge`), top-k selector (`glm_draft_topk`), candidate-subset gather head (`glm dflash2 head`, q4/q8 affine gather and row paths), same-buffer GPU accept (`glm_draft_accept`) and GPU follow (`glm_draft_follow`), with planted controls for ring overrun, masked-key leakage, stream-0 ring aliasing, candidate-score tie/drop faults, wrong accepted token, and oversized sliding window.
CUDA also checks LFM2.5-24B-A2B's kernels: the router's fp32 logits (`tf_lfm2m_route`) and its top-4 rule, Liquid's
3-tap short conv with its per-row state snapshots and the state commit (`liquid_conv.cuh`), each against the host's
replay of its fp32 and bf16 steps (three controls: ties to the higher expert, bx unrounded, every stream committing into
the first stream's slot). Their paged attention at head dim 64 runs over shuffled 512-key pages with several streams
a launch: the decode rows' chunks and merge (`tf_paged_attn_chunk_segs_64`, `tf_paged_attn_merge_segs_64`) and the
prompt rows (`pattn_kernel<64, 8, 4, 8>`), head by head within `attention_ref`'s float64 bound (two controls: the
decode reading its values from the neighbouring lane's dims, the prompt from the neighbouring 8 dims).
CUDA also checks DeepSeek V4.1's release-format kernels (`release_proj.cu`, `release_glue.cu`, sm_121a only): the FP8
activation round trip byte for byte against its reference (alone and after the reference RMSNorm), the RMSNorm rows
against float64, and the block-scaled FP8 and BF16 projections with their fixed split tree against float64 at the
world-4 shapes. Beyond the gates, `kernel-contract dsv41_rel` checks prompt rows
against decode rows byte for byte, one row at every tile position, the same bytes from one CTA looping every tile and
from stage-free warp tiles, and a cancellation across K slices against float64 (the mma's FP32 accumulation rounds
-2^25 + 1 toward zero, so two slices give 2 where float64 gives 1, inside the bound).
CUDA also checks the affine-3 experts' split decode pair, bit-equal to the pair kernel it replaces (two controls,
one dropping a last round of K groups short of the warps, one chaining the groups in reverse).
CUDA also checks Flash Next's NVFP4 experts on prompt tiles with the decode form's sums (SwiGLU gate-up and fp32
down, each bit-equal to the decode instance it replaces; the scaled-code prompt tile is the planted control).
CUDA also checks Flash Next's GPTQ int4 experts and head (`fn_int4.cu`, `zig/tests/cuda/contract_int4.zig`) at the
checkpoint's widths: gate/up with SwiGLU, down to fp32 and bf16, the head's dense rows and the two prompt forms
bit-equal to the plain ones, each output against float64 at the weights `qweight` and the fp16 scales store. A gate/up
output's allowance is its epilogue's own worst case (`int4_ref.zig`; the arithmetic is in
[int4 contract allowances](int4-contract-allowances.md)): the two fp32 sums through silu's slope and the up value,
then bf(g), bf(u), bf(silu) and the store, each at its own value's size, and the silu 0 that expf's fp32 overflow
leaves where float64 keeps a denormal-sized value. Gate 4's bf16 proof of that epilogue stops at 1 / (4.0393 u) =
63.4x, because the halves of a mirrored row cancel and a bf16 sum misses by want itself, so the registration states
60. The epilogue's scalar model (`tf_ctl_int4_swiglu` at fault 0) passes the same gates. Five controls: a group sum
rounded to bf16 before its scale (gate 4, the down), each group's sums rounded to bf16 (gate 4, the gate/up), a head
whose words are packed unshuffled (gate 3), and on the gate/up silu of the up sum times the gate sum (gate 3) and
gate, up and silu cut toward zero (gate 3).
A plan whose shared expert's slot is skipped must leave those rows untouched. The 21 launches' usage is in
`int4_records.zig`: nvcc 13.0's from each SM's cubin, the release fatbins' compiler, and nvcc 13.3's where it differs
(the `cuda_133` set).
CUDA also checks the bf16 experts (`experts_bf16.cu`, a checkpoint's own bf16 weights: Nemotron 3.5 Transcribe's routed
and shared experts): relu^2 up, fp32 down and bf16 down, in the decode and prompt forms, against float64 (two controls:
the fp32 down launched one 32-input group short, and a down summing in bf16). nvcc 13.2's prompt forms and 13.3's
decode forms on sm_120 and sm_121 take other registers than 13.0's and have their own records.
CUDA also checks the MXFP4 experts (`experts_mxfp4.cu`, E2M1 codes and E8M0 scales read as stored, each weight decoded
to bf16 in registers, then the bf16 experts' chain): SiTU's up (an expert's gate and up matrices, each sum rounded to
bf16, then ERNIE 5.5's SiTU at beta 4 and linear beta 25), fp32 down and bf16 down, in the decode and prompt forms,
against float64 on ERNIE 5.5's routed shapes (four controls: the fp32 down launched one 32-input group short, each
group's scale read from the next, the up's gate and up matrices swapped, and SiTU's up unclamped). The up's bound adds
SiTU's slopes times how far each sum's bf16 can move within the sum's error. Its records are nvcc 13.0's.
CUDA also checks act_rows' SiTU (`tf_situ_rows`: bf16 gate and up rows and the two betas as arguments, on the MXFP4
experts' SiTU body in `common/act.cuh`; ERNIE 5.5's shared expert and dense MLP) against float64's SiTU at beta 4
and linear beta 25 and at 2 and 8, on ERNIE 5.5's widths 2,048 and 14,336 (three controls, each a launch with wrong
arguments: the up rows read as the gate and the gate rows as the up, the up unclamped, and the betas swapped). Its
records are nvcc 13.0's.
CUDA also checks GLM's NVFP4_NZ5 block 32 experts (`tf_nvfp4_nz5_*`), each bit-equal to the block 16 instance it
replaces on the same values: a planted +5 is a 4 there under its scale two e4m3 steps up (x1.25), and the E2M1
entry reading NVFP4_NZ5's codes, each +5 as -0, is the planted control. Gate 4's stress fill holds +5s among its 4s
and 6s, two on equal inputs mirrored by a -4 and a -6 (NVFP4_NZ5 has no -5), with the float64 reference reading
0b1000 as 5; the same E2M1 entry on that fill is a second control, red at gate 4.
CUDA also checks Nemotron's pocket (`nemotron_ops.cu`, the learned neurons the living-weights learner adds beside the
shared expert): relu^2 up into act rows and down added into the shared expert's slot, a block row a row and tiled, the
down to fp32 and bf16, against float64, the neurons past the count NaN so a read of one shows (two controls: the up's
relu by `fmaxf`, and the down launched one neuron short).

CUDA also checks Flash Next's looped overlay (`flashnext_loop.cu`, `zig/tests/cuda/contract_flashnext_loop.zig`): the
streams' RMS norm, the LoRA down and up steps (bf16 and fp32 rows, the up step adding or storing), the workspace entry,
the cross-pass mixer in place, the shared expert's act rows and their 32-wide sums, the bf16 widening, and LoopCD-Hidden
(`fn_loop_cd`: m + omega (m - ref) in place, rescaled to m's RMS over the whole row of four streams, over each stream, or
unscaled; shapes are rows, groups and the columns a group, so every column edge is valid). The bf16 up step, the act sums
and LoopCD's scale state why gate 4 cannot tell their sums apart; LoopCD's gate 4 fill uses omega 0.5 so every product and
sum stays exact. Seven controls launch the real kernels with a planted fault: the down step one input short, the up step
one rank term short, the norm over one column fewer, LoopCD's reference read as its own rows and LoopCD over one column
fewer go red at `shapes`; the fp32 add onto the last run's columns and LoopCD on the last run's rows go red at `repeat`.

Metal also checks DeepSeek V4.1's CSA2 attention (`csa2_attn.metal`): decode rows (ring or linear windows) and prompt rows
(16-key tiles at absolute positions), fp32 and bf16 out, against float64's softmax over the window, the selected rows and
the sink with the inverse RoPE, and a row's bytes equal across chunk splits and between the two launches (four controls,
each one planted fault, and one on the row bytes). Its slot kernels (`*_segs`: the window key, the ratio-2 pool with
the inputs it keeps, the FP4 round trip, the key packing and the decode attention) run the rows of several slots in one
launch over a table of the slots' state, each bit-equal to its per-slot kernel launched a slot at a time at 1 to 4 slots
and 1 to 17 rows, NaN and infinities included; each but the prefetch attention has a control that reads or writes the
first slot's state for every row. The indexer's decode scores (`tf_dsv41_ix_scores_dec_segs`) and candidate blocks
(`tf_cand_segs`) do the same over each slot's keys, position and key count, bit-equal to the per-slot launches at
ratios 1 and 2, with and without a candidate mask, and a slot with no keys left alone; the top-512 runs unchanged over
score rows of one stride. Their controls score the first slot's keys and count the first slot's keys for every row.
The slot table entry `TfDsv41Seg` lives in one header (`segs.h`) the five sources start with; a kernel reads back its
size and field offsets against segs.zig's `Seg`. After the gates, every per-slot kernel these slot kernels share a body
with is checked byte-equal to the base's body, kept only in the tests (`dsv41_base`), on the same random and non-finite
inputs at one stream.

CUDA also checks the grouped EXL3 experts' `tf_exl3_plan_finish`: its bf16 and fp32 SwiGLU and its fp32 and bf16 down
epilogues bit-equal to main's kernel (kept in `contract_controls.cu`), and its SwiGLU-OAI (`act_mode` 2,
MiniMax-M3.1-Flash's) against float64 at its rounding points (two controls: the up without its + 1, alpha 1).
Its twin `tf_exl3_plan_finish_after` clamps silu's output instead, `min(silu(g), L) * clip(u, -L, L)` (Ling-3.1-flash's
order): its fp32 SwiGLU at limits 10 and 2 and without one, and its fp32 down, against float64 at Ling's widths. A
control runs `tf_exl3_plan_finish` against the after order at limit 2, where silu's term differs by up to L - silu(L)
(0.24; 4.5e-4 at limit 10).

CUDA also checks the grouped EXL3 experts (`tf_exl3_grouped_0`, `_1` and `_2`, one a codebook), which on sm_120 and
sm_121 load a warp's next k tile while the current one decodes: each bit-equal to main's loop (kept in
`contract_controls.cu`) at one, two and three k tiles a warp and at GLM-5.3-Flash's, MiMo-V2.6-Flash's and the Qwen3.5
EXL3 pack's widths (two controls: the next load reading tile i + 2, the last tile decoding the words before it).
Older SMs build main's loop, and their records are main's.

CUDA also checks MOSS-Image's glue (`moss_image.cu`: the norm, plain and modulated; q/k norm and rotary into packed
rows; situ; the gated add), each output within float64's range at its torch bf16 points (five controls, each dropping
one point), and `vision_kernel` at head dim 128 against `contract_attn.zig`'s float64 reference (`moss-contract`).

CUDA also checks Nemotron 3.5 Transcribe's audio encoder glue (`nemo_audio.cu`: log-mel frames, their per-feature
normalisation, q/k norm and rotary in both stacks' forms, the speaker head's taps, ReLU and predictions, and the fusion
of the two branches), each output within float64's range at its bf16 points, and its head-64 attention against
`contract_attn.zig`'s float64 reference (`audio-contract`; eight controls built from `nemo_audio.cuh` with one thing
dropped each).

CUDA also checks GLM-5.3-Flash's image tower on that attention: `vision_kernel` at head dim 64 against the same
float64 reference (`contract_vit_full.zig`, the MOSS-Image test's type at any head dim), and `glm_vis_qk`, which
norms and rotates q and k in place in the rows it reads, bit-equal to `glm_vis_qkv` at segments of one row (one
control: the rotation before a head's bf16 rounding).

On sm_121 with 48 SMs, `ernie5_5-qmmf` checks three FP8G 128x128 bulk-copy kernels.
The plain bf16 and fused bf16/fp32 outputs must match the 64x64 lane byte for byte
with the same K slices, including a pinned single slice and a padded 576-column tail.
Each stage copies two 64-column weight slabs and loads their fp32 scales separately.
Barrier storage follows the three stages and any shared slice totals. One control
multiplies the fused bf16 result by 1.5. Only ERNIE split prompts at 1,024 or 2,048
rows can select these entries. The shape filter in `ernie5_5/qmmf_bulk.zig` also
checks the input stride, output type and effective slice count.


CUDA also checks ERNIE 5.5's MultiMax (`ernie5_5/head.cu`, `tf_ernie55_multimax`), which rewrites the head's fp32
logits in place as x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2 + t3 relu(x - r3)^2, each step rounded
once in the vendor's order with nothing fused. Each output must be the host's replay of those fp32 steps
(`ernie5_5/multimax.zig`), at a decode row and a 16-row verify window over the 201,216-logit vocabulary and over a
TP=2 rank's half; gate 4 runs whole logits with whole ranges and power-of-two weights, where every step is exact
(`ernie5_5-head`; two controls: each term's multiply and add fused into an fma, and the last term's square dropped).

CUDA also checks ERNIE 5.5's DSA indexer keys (`ernie5_5/index.cu`, `tf_ernie55_index_key`): k's LayerNorm with k_norm's
weight and bias (eps 1e-6; the mean, then the squares about it, in fp32), then vLLM's NeoX RoPE on the first 64 dims
(pairs i and i + 32 turned at the fp32 angle inv[i] times the position, inv from the config's `rope_theta`, sincosf),
rounded to bf16 once. Each key must be within the float64 bound of the host's (`ernie5_5/key.zig`), from prompt chunks
and a decode row at the first position to decode rows past sincosf's fast range and at the 1M context's end; gate 4 runs
rows of 254 to 260 in steps of 2, where fp32 sums are exact and fp16 and bf16 sums lose the steps (`ernie5_5-index`;
three controls: GPT-J's pairs (2i, 2i + 1), the LayerNorm without its bias, and the next position's angle).

CUDA also checks ERNIE 5.5's DSA key lists (`ernie5_5/index.cu`, `tf_ernie55_window_merge`): each row's indexer
picks (`topk_rows`' out, `picked` of them held to [0, k] and ending at the first -1), then its sliding window's
min(seq, 128) positions up to seq - 1, then -1, as vLLM-ERNIE's `merge_swa_topk` lays them out for the sparse MLA,
with the count of entries a row. The lists must be the host's (`ernie5_5/window.zig`) to the byte, and every row's
entries, rows told a negative count or one past k included, are rows below seq that ascend to seq - 1 with its picks
below the window, from a decode row at the first position and deep in context, across seq = 128 and seq = k + 128,
to prompt chunks and the 1M context's last rows (`ernie5_5-index`; three controls: every row taking all k picks, the
window's oldest position dropped, and the page table ignored). The lists on a pool's pages, ERNIE 5.5's DSpark tap and pick, and its TFQ v6 A8 experts' X-ahead prepasses have [their own page](kernel-contract-ernie5_5.md).

CUDA also checks ERNIE 5.5's HCA key lists (`ernie5_5/index.cu`, `tf_ernie55_hca_lists`): a call's rows at their
positions, each its window's rows from max(0, p - 127) on the store's ring of window keys, then the compressed rows of
every 128-token block it has finished, 0 past its count, and the count. The lists and counts must be the host's
(`ernie5_5/state.zig`'s `Store.lists`) to the byte for calls at the store's first rows, at a random row and at its last
rows, over the served context's prompt chunk, verify window and decode row (rings of a 256-row chunk) and the fixture's,
rings of every position among them (`ernie5_5-hca-lists`; two controls: the window listed off the ring, and a block
counted from the row after its last).

CUDA also checks ERNIE 5.5's mHC pre side (`ernie5_5/mhc.cu`, `tf_ernie55_mhc_pre`): a row's 24 mixes of its 4 bf16
streams with fn's float32 rows (a thread's 64 terms in one fma chain, then the warps' butterflies), times ERNIE's mix
RMS 1 / (sqrt(mean) + eps); pre, post (2 sigmoid) and comb (each row's softmax plus hc_eps, then 20 rounds of
Sinkhorn's column and row sums); then the collapse sum_s pre_s x_s, its RMSNorm from the unrounded sums' squares, and
the norm's weight times the bf16 collapse, rounded to bf16 once. Each output is held to its float64 bound alone, as
GLM's float32-weight finish is: the normed rows, post and comb (`ernie5_5/mhc.zig`), from rows near unit RMS, offset
by 8 and below 1e-6, where the mix RMS's eps outweighs sqrt(mean); gate 4 runs pre at 1/2 on one stream, where every
fp32 sum is exact (`ernie5_5-mhc`; two controls: the plain mix RMS 1 / sqrt(mean + eps), and comb's softmax over a
column). A verify window's few rows take pre split: `tf_ernie55_mhc_mix` sums each mix of each row in a block of its
own, each thread's chain and the warps' order as pre's, and `tf_ernie55_mhc_pre_mixed` finishes from those mixes; the
three outputs are held to the same bounds (one control: every row's mixes from row 0's streams).
CUDA also checks GigaChat 4's GatedNorm (`gigachat4/gated_norm.cu`, `tf_gc4_gated_norm`), one row a block: the RMSNorm
times its weight, rounded to bf16, then the row times 2 sigmoid(down(silu(up(row)))) through the 16-wide gate, with
torch's bf16 roundings after the normed row, up, silu, down and the sigmoid, and the scaled row's. Each output must
lie in float64's range at those points, where fp32's sums and steps may land (`contract_interval.zig`), at the 37B's
hidden width (a decode row, a 7-row verify window, 16 and 512-row prompt chunks), q_a (1536) and kv_a (512); gate 4
runs integer rows whose squares reach 2^20 with the gate's weights zero (`gigachat4-norm`; five controls, each
leaving one of the five rounding points in fp32).

CUDA also checks ERNIE 5.5's mHC post side (`ernie5_5/mhc.cu`, `tf_ernie55_mhc_post`): a layer's bf16 output x into
its row's 4 streams, stream o = post[o] x + sum_i comb[i][o] res[i] as vLLM's `mhc_post` forms it, from the product,
then the input streams in order in fma, rounded to bf16 once. Each stream must be within the float64 bound of the host's
(`ernie5_5/mhc.zig`); gate 4 runs streams 0 to 2 equal to x under comb -130, 131 and -130 against post 129, and stream
3's +-1 under 1/2: integer terms that fp32 holds in any order, cancelling to +-1/2, whose fp16 and bf16 roundings do not
(`ernie5_5-mhc`; two controls: comb read transposed, and the layer output added without post).

CUDA also checks ERNIE 5.5's hc_head (`ernie5_5/mhc.cu`, `tf_ernie55_hc_head`): the last layer's 4 streams into one
bf16 row as vLLM's `hc_head` forms it, its 4 mixes and the squares summed as the pre side sums them, the plain RMS
1 / sqrt(mean + eps), pre = sigmoid(m r scale + base) + hc_eps, then sum_s pre_s x_s rounded to bf16 once. Each
output must be within the float64 bound of the host's (`ernie5_5/mhc.zig`), from the pre side's rows; gate 4 runs pre
at 1/2 on one stream (`ernie5_5-mhc`; two controls: ERNIE's pre-side mix RMS 1 / (sqrt(mean) + eps), and the mixes
without hc_head's scale).

CUDA also checks ERNIE 5.5's first-layer mHC pre (`ernie5_5/mhc.cu`, `tf_ernie55_mhc_pre_broadcast`): vLLM-ERNIE's
broadcast, the embedding row e as each of the 4 streams, its 24 mixes with fn's 4 column blocks summed at load (a
thread's 16 terms in one fma chain, then the warps' butterflies), the mix RMS over e's own 4096 squares, then the pre
side's pre, post, comb and normed collapse, and e written into the 4 streams. Each output is held to its float64 bound
alone (`ernie5_5/mhc.zig`, whose host test holds it to the pre side of e's 4 copies), from the pre side's rows; gate 4
runs pre at 1/2 on half-integer rows, where every fp32 sum is exact (`ernie5_5-mhc`; two controls: the mix RMS's mean
over pre's 4 x 4096 values, and e written into stream 0 alone).

CUDA also checks ERNIE 5.5's HCA compressor (`ernie5_5/hca.cu`, `tf_ernie55_hca_compress`): a compressed row from its
128 tokens' fp32 kv and score, as vLLM's C128 compressor forms it: each channel's softmax over the tokens of score + ape
(indexed by the token's offset in the block) pooling kv (the max, then e^(s - M) summed and kv e in fma, the tokens in
order, one division), the row's RMSNorm 1 / sqrt(mean + eps) times its weight, and GPT-J's pairs on the last 64 dims
turned at the block's first position (YaRN's frequencies at compress_rope_theta), rounded to bf16 once. Each row must be
within the float64 bound of the host's (`ernie5_5/hca.zig`), from rows near the start, the first block, a prompt chunk
and the 1M context's last blocks; gate 4 sets every exponent to 0 (score = 4 - ape), so each pool's sums are exact, with
odd kv whose second half cancels the first (`ernie5_5-hca`; two controls: the pool without ape, and the rope at the
block's last position).

CUDA also checks ERNIE 5.5's HCA attention (`ernie5_5/hca_attn.cu`, `tf_ernie55_hca_chunks`, then the mla image's
`tf_mla_merge_sink`): core's chunk tiles (`common/mla.cuh`'s `chunks_wide<16>`, the body of `glm_glue`'s
`tf_glm_chunks_16`) over 512-wide q and keys, a key row its own value, with each row's keys as its list gives them (the
window's rows, then every compressed row), merged with each head's fp32 sink as a zero-value key. Each output must be
within the float64 bound of the host's (`ernie5_5/hca.zig`, whose host test holds it to vLLM's softmax over the scores
and the sink), from rows of one to four keys, the window filling and the first compressed row, a block's last token,
512 and 513 keys at 32 heads, the 1M context's end (17 chunks) and a prompt chunk; gate 4 sets q to 0, so every weight
is 1, with 2^15, 3/16 and -2^15 at three positions all rows see and 1/16 elsewhere, so each output is 1/16 and its sums
exact (`ernie5_5-hca-attn`; three controls: the sinks left out, the sinks times the scale, and the compressed rows not
counted).
Lists of at most 512 keys take one launch: `tf_ernie55_hca_rows` runs the same tiles up to the one of a row's last key
and merges the sink itself. It must give the two launches' bytes, non-finite outputs included, at the shapes above that
fit one chunk, a single row of 512 keys and a rank's 1,024 rows of a prompt chunk (`ernie5_5-hca-attn` too; two
controls: the sinks left out, and every list one key short).

CUDA also checks ERNIE 5.5's VHA (`ernie5_5/hca.cu`, `tf_ernie55_vha`): each dim of a token's 64 attention heads mixed as
o + V (U^T o) at rank 16, z = U^T o over heads 0 to 31 and 32 to 63, each from 0, the two added once (as two ranks'
all-reduce of z), and V z in fp32, then o added and the sum rounded to bf16 once. Each
output must be within the float64 bound of the host's (`ernie5_5/hca.zig`, whose host test holds it to the matrix form
and to the fold I + V U^T), at a decode token, four tokens and a prompt chunk of 512 dims, four tokens of DSA's 256, and
widths at and around a block of 256 threads; gate 4 sets U to 1 and V to 1/16, with 2^20, 24 and -2^20 at a dim's first
three heads and 1/4 at the rest, so z is 39.25 and its sums exact, where bf16's lose the 24 to 2^20 and fp16's overflow
(`ernie5_5-vha`; two controls: o left out, and U and V read rank-major).
Its two-rank parts (`tf_ernie55_vha_z_part`, a rank's z over its heads from 0, and `tf_ernie55_vha_out_part`, a rank's
outputs from the summed z) must give `tf_ernie55_vha`'s bytes at every shape, non-finite outputs included, with the two
ranks' z added in fp32 between, as an all-reduce of two (`ernie5_5-vha` too; two controls: each rank's outputs from its
own z, with no all-reduce, and the split at head 16).
A served single-rank path has to keep both splits: VHA's z as two 32-head halves, each summed from 0 and added once,
and `wo_b`'s two fp32 halves added once. Otherwise one rank stops matching two; `ernie5_5-layer-hca` checks the whole
HCA block on one rank and on two.

For split prompts, `tf_ernie55_vha_gathered` must give the bytes of the fp32 rank sum followed by
`tf_ernie55_vha_out_part`. It starts each of the 16 components at rank 0's value, adds rank 1's and scales by one.
`tf_ernie55_vha_gathered_back` must match that chain followed by `tf_ernie55_inv_rope_heads`, with VHA rounded
to bf16 before turning the last 64 dimensions and rounding again. The contract tests 32 heads at 9, 1,024 and
2,048 rows, 512 dimensions for both kernels and 256 for the sum alone. Gate 1 plants NaN and positive infinity
in the two parts and negative infinity in the residual. Gate 4 adds 2^20 and -2^20 + 24 with V set to 1/16,
a residual of 1/4 and zero rotation. The exact result is 24.25, where bf16 loses the 24 and fp16 overflows.
The two controls in `ernie5_5-vha` must fail the byte comparison on ordinary inputs, one reading rank 0 alone
and the other turning the unrounded VHA output.
A rank that holds both halves of the heads over its own prompt rows mixes them in one launch, in place:
`tf_ernie55_vha_halves` must give `tf_ernie55_vha`'s bytes, and `tf_ernie55_vha_halves_back`, for HCA's rows, those of
`tf_ernie55_vha` followed by `tf_ernie55_inv_rope`. `ernie5_5-vha` runs both at 9 and 1,024 rows of 512 dimensions and
the first at 256 as well, with the same planted non-finite values as the parts and gate 4's column, whose 24 is 96 for
the second, which rounds to bf16 twice (two controls: the halves swapped, and the rows turned back at the next row's
position).

CUDA also checks ERNIE 5.5's inverse rope on the attention output (`ernie5_5/hca.cu`, `tf_ernie55_inv_rope`): each of a
token's 64 heads with its rope dims 448..511 turned back as GPT-J's pairs at the row's position (the HCA rope's YaRN
frequencies, the angle their fp32 product with the position), x_e c + x_o s and x_o c - x_e s with each step rounded,
then bf16, the nope dims copied. Each output must be within the float64 bound of the host's (`ernie5_5/hca.zig`, whose
host test holds it to vLLM's inverse rope and to the rope undone), sincosf's 2 ulp and the steps 8 units of the terms,
at rows from position 126, position 0, a prompt chunk from 4,000, position 199,999 (past sincosf's fast range) and the
1M context's last two positions; with no sums, gate 4 does not apply (`ernie5_5-inv-rope`; two controls: the pairs
turned forward, and the next position's angle).
Its rank's part (`tf_ernie55_inv_rope_heads`, rows of n of the 64 heads) must give `tf_ernie55_inv_rope`'s bytes at
every shape, non-finite outputs included, at two ranks of 32 heads and at one of all 64 (`ernie5_5-inv-rope` too; a
control: rank 1 at the next position).

CUDA also checks ERNIE 5.5's output gate (`ernie5_5/hca.cu`, `tf_ernie55_out_gate`), the input of HCA's and DSA's
`wo_b`: each value z times the sigmoid of its gate logit g at torch's two roundings, the sigmoid computed in fp32 as
`torch.sigmoid` does at bf16 (expf, the add, the division) and cast to bf16, then the product cast to bf16. Each output
must be within the float64 bound of z sigmoid(g) (expf's 2 ulps, the add, the division and the sigmoid's rounding) and
between torch's form at both ends of the fp32 sigmoid's error (core's `headGateRange`), at 1, 4 and 64 rows of HCA's
8,192 values, 64 of DSA's 16,384, 4 of a TP=2 rank's 4,096, and widths around a block's 2,048; with no sums, gate 4
does not apply (`ernie5_5-out-gate`; two controls: the sigmoid left in fp32 for the product, as core's `tf_gate_rows`
has it, which only the ends catch, and the sigmoid of -g).
CUDA also checks ERNIE 5.5's router (`ernie5_5/moe.cu`, `tf_ernie55_route`): a row's 512 experts scored from its two
routers' fp32 logits as sigmoid(l0) + sigmoid(l1), the top 10 of score + bias by core's row select (ties to the lower
id, a NaN never picked, the picks in ascending ids), and each pick's score over the picks' sum, at least 1e-20, times
its expert's scale, as vLLM-ERNIE's routing forms them. The picks must rank as the host's (`ernie5_5/route.zig`), with
only near-ties swapped and exact ties to the lower id, and the weights must be within 2^-20 of its float64 ones, at
a decode row, a verify window and a prompt chunk (`ernie5_5-moe`; two controls: one sigmoid of the two logits
summed, and weights from score + bias).

CUDA also checks ERNIE 5.5's range slots (`ernie5_5/moe.cu`, `tf_ernie55_moe_own`): each pick's expert in a range of
the 512 (a rank's half at two ranks, or each owner's half for the unsplit run's two partials) as its id from the range's
first (else -1), and its weight's bits (else 0). The ids and weights must be the host's to the byte, the range's edges
(first - 1, first, its last, first + count) and a negative id planted and NaN and both infinities among the weights,
at a window's and a prompt chunk's picks for both halves (`ernie5_5-moe-own`; two controls: the range's end taken in,
and the ids not moved to the range's start). It has no sums, so gate 4 has nothing to replay.

CUDA also checks ERNIE 5.5's rank partial (`ernie5_5/moe.cu`, `tf_ernie55_moe_combine`): a rank's fp32 partial at two
ranks, each row's slots in order folded as fma(weight, y, acc) from +0 with y read only at the rank's slots (its
range slot's id at least 0) and 0 taken at the others', so the others' rows of y need not be written or zeroed. Its
bytes must be moe_glue's `tf_moe_combine`'s over the same weights and a y zeroed at the others' slots, while the
kernel's own y holds NaN there, at a decode row, a verify window and a prompt chunk of the release's 10 picks over its
2,048 latent dims, and their edges; gate 1 plants NaN and both infinities in the rank's y and an infinite weight at
another's slot (NaN across its row, as the zeroed y gives); gate 4 runs fp32-exact sums that fp16 and bf16 miss
(`ernie5_5-moe-own`; two controls: y read at every slot, which the NaN there catches, and the others' fma left out,
caught where a row's own slot leaves the sum at -0 and the others' +0 products turn it to +0).

CPU: Qwen3.5-2B's affine projection (4 bits, groups of 64, `cpu_kernels.zig`) at the widths the 2B calls it, one row
to a 128-row prompt chunk, registered once for each chain count of its projection classes (16; 32 for the delta rule's
a and b; 8 for the head), and its RMS norm over 2048-wide rows; each registration's runs take 1 to 8 threads in turn,
so gate 2's five runs are five thread counts (the 16-output a and b projections have two tiles, so all five of theirs
run on two). Eight controls: a projection zeroing a non-finite activation, writing its
activations, skipping the rows past its last block of eight, and summing each group in half; a norm taking a
non-finite input as zero, writing its output over its input, scaling by the next element's weight, and summing its
squares in bf16. The CPU engine's other operations (`cpu_ops.zig`, `cpu_mixers.zig`) are registered beside them, each
at a decode step's, a verify window's, the verify batch's and a prompt chunk's rows (the per-segment delta rule at a
step's, a window's and a chunk's): the embedding, residual add, MLP activation, attention
gate and rotary (one float64 expression an output, rounded to bf16 through fp32, no sums); the q/k head norm over 256 and the delta
rule's gated output norm over 128 (the `rows` family's RMS reference); the attention (one query row's softmax over up to
4096 keys, its bound carrying the fp32 dots' error through the softmax); the delta rule's inputs (the four-tap conv,
SiLU, L2 norms and beta), its decay (fp32) and its recurrence (one head's fp32 state over a window, its bound carried
through the state token by token). Twenty-eight more controls: each taking a non-finite input as zero, the residual
add, attention, recurrence and delta inputs writing an input, each reading a wrong operand (the next group's scale, half
the residual, the next up value, the query half as the gate, the next position, the next weight or z, the row's own key
left out, the decay skipped, the taps reversed, a's sign flipped), and the attention and the recurrence summing in half
precision.

CUDA also checks the mla image (`mla.cu`, MLA over a 512-wide latent with 64 roped columns and 128-wide heads, on
GLM's chunk bodies): the head-wise gate, the rope (plain, and with YaRN's attention factor at 900,000 positions), the
128-wide absorb_q and expand_v, full GLM-5.3's 192-wide absorb_q (`tf_mla_absorb_q_192`, 21 and 22 heads), the
256-wide expand_v (`tf_mla_expand_v_256`), and the chunk tiles (`tf_mla_chunks_r16`, 576-wide q and keys over a linear
cache, through `tf_glm_merge`; the split form with `tf_mla_merge_part`; and through the sink merge,
`tf_mla_merge_sink`, which counts each head's fp32 sink once as a zero-value key, at four chunks of 32 heads, one of 64
and two of 32; and `tf_mla_chunks_r16_wp`, whose softmax weights stay fp32, held to a bound that `tf_mla_chunks_r16`
fails), each against float64 (thirteen controls, real launches each given one planted fault: the gate reading the
next head's column, the plain rope one position late, the YaRN rope without its factor, both absorb_q forms and both
expand_v forms reading the next head's weights, both r16 chunks the next head's queries, the split chunks reading a
rank's page z as chunk z, the per-rank merge one chunk short, and the sink merge with every sink left out). Its
body is Hy4-flash's (`tf_hy4_attend_merge`, which now instantiates it from `common/mla.cuh` in its own image), and
`tf-cuda-test mla-sink` checks the two give the same bytes at Hy4-flash's shapes.

The mla image's 16-key stages (`common/mla_occ.cuh`, `tf_mla_chunks_k16w` and `tf_mla_merge_k16w`) give the chunk
tiles' partials with two blocks an SM, and a deep row takes wider chunks, the widest that leave it 2^lg of them.
`tf-cuda-test mla-k16w` runs gates 1-4 against the same float64 reference at lg 6 (512-key chunks) and at lg 0 (rows
from 1,024 keys on 1,024-key chunks), with two controls: the chunks reading the next head's queries, and the merge
counting a row's chunks under a smaller lg. It also checks that each row of two windows equals its own one-row launch
byte for byte. Their stages add a key's four query quarters in another order than the tiles, so the two forms agree
within the float64 bound, not bit for bit.

## CUDA records per nvcc release

nvcc allocates registers differently from one release to the next, so the CUDA records are kept per release.
`registry.cuda` holds what nvcc 13.0 compiles, the compiler of the release fatbins. `registry.cuda_sets` lists what
each later release compiles differently from the release before it: nvcc 13.2's set holds `tf_rms_rows`, `lane_gemv`
and its split-K form, prompt16's FP8 tile, qmmf's FP4 32-row cluster tile and its FP4 and MXFP8 16-row cluster
tiles, five 64-row fused-slice tiles of the MXFP8
and FP32-output paths, FP8G's 32-row cluster tile with FP32 output, the common EXL3 prompt products, Super's
decode-sized latent top-k and NVFP4 up experts, the Mamba scan and Super's NVFP4 prompt down kernels, three of
GLM-5.3-Flash's packed matmuls and three of its DFlash2 launches, and the training launches it compiles differently,
and nvcc 13.3 keeps 13.2's and changes four of GLM-5.3-Flash's KV page launches, its two prompt-indexer launches,
its wide decode select, the span scan `tf_glm_dsel_scan` and 12 of the GPTQ int4 launches' 21 instantiations.
`kernel-contract` and `kernel-contract-limits` read the release from each image's `.note.nv.tkinfo`, check the image
against the newest set at or below that release (13.0's when an image names none), and print which set they used.
A release with no set of its own is checked against the one below it, so its differences show as stale records:
re-derive them with `kernel-contract-limits` and add a set for that release rather than loosening the audit.
Launch dimensions, dynamic shared memory, the device's limits and the planted controls are checked the same way under
every release.

`-Dnative-fp-decode` (off by default; nvcc 13.2 or later) builds prompt16, qmmf and fp8_experts for `sm_<n>a` from
sm_120 on and decodes their FP4/FP8 weight pairs with PTX ISA 9.2's `cvt.rn.bf16x2.e2m1x2`/`.e4m3x2` (qmmf: FP4 only).
Known finding: the hardware decode equals `fp4pair` on all 256 e2m1 bytes and `fp8pair` on every e4m3 pair without a
NaN code; the 1,020 pairs holding `0x7F` or `0xFF` decode to NaN, where the software gives ±480 (`tf-cuda-test
native-fp`). Those codes are NaN in e4m3, so only a broken checkpoint can tell the two apart. Default images keep the
software decode.

A restored 13.0 receipt can arrive after the later compiler sets. Such records mark `later_pending` so 13.0 and
13.1 use their base usage, while 13.2 and later keep their independently measured or pending selection.
A missing later receipt remains pending; a 13.0 measurement never substitutes for it.

Gemma 4 CUDA tower QKV norms and nine-term pooling register FP32 sums and BF16 outputs.
Their contract keeps the exact FP32 mirror and adds independent FP64 ranges at the BF16 nodes.
The sum fixtures use integers with exact FP32 partials below 2^24, including pooling cancellation near 2^20;
FP16 and BF16 simulations must fail in each of the three accumulator orders. Pooling declares its nine-term
reduction separately from the physical grid width, so the small stress grid remains a valid launch.
NaN and both infinity signs have explicit class controls. These registrations still require the device gates.

## Qwen4 routed FP8 prompt tiles

[Gate 5 records](../zig/src/core/contract/q4wide_records.zig) for the `q4wide_fp8` image use the
`Fp8Experts.run` launch and the kernels' 128-thread bound. Both launches have cluster width 1.

| Symbol | Threads per block | Dynamic shared bytes | sm_121 registers per thread | sm_121 static shared bytes |
| --- | ---: | ---: | ---: | ---: |
| `tf_q4wide_up` | 128 | 0 | 182 | 32,768 |
| `tf_q4wide_down` | 128 | 0 | 182 | 32,768 |

The [sm_121 measurements](receipts/cuda-gate5-sm121/README.md) are provisional pending compiler and
image verification. The other four release SMs and later compiler sets still need measurements.

## Qwen4 CUDA dense prompt projection

`tf_q4wide_dense` replaces `tf_qwen4_projection` in the CUDA contract. Gate 3 compares every BF16 output byte
with the scalar projection on the same buffers, slicing the baseline into views of at most 128 rows.
The dense grid covers 128 rows by 32 columns per block. The checks include both sides of the 32-row and
8-column specializations, tile edges, a 129-by-35 double tail, 512-by-32 outputs at K=2048, and separate
row, column and K probes reaching 8192. Contiguous and padded destinations exercise the output stride.
The runner checks the padding before packing rows for comparison.

The 22 cases use BF16 activations. BF16, FP16 and scaled E4M3 weights allow single-element K tails.
NVFP4 uses one E4M3 scale per 16 weights and a global scale, with K a multiple of 16. These four layouts
accumulate in groups of 64. MLX4 and MLX8 use whole groups of 32, 64 or 128 with BF16, FP16 or FP32
scales and biases. Each lane accumulates FP32 FMAs in increasing K order before the lane-zero XOR tree
(16, 8, 4, 2, 1). Group totals add in order before a single round to nearest even BF16.
The shared fixtures check nonfinite classes against FP64, five guarded repeats and FP32 accumulation.
Three shape controls omit the last row, swap two BF16 inputs across lanes, or split MLX4 groups of 128
into pairs of 64 with duplicated metadata. The latter two turn an exact zero into one on the cancellation row.

Gate 5 records the nvcc 13.0.88 sm_121 compile for `q4wide_dense` (`zig build fatbins -Dsm=121`, fatbin SHA-256
`eab3a1b20de7d2ae92bfc9baca06193653675ee18b6e68991214eeb62c62d3de`, with the BF16 entries below
and `tf_q4wide_hc_norm`).
The launch and bound are 256 threads, with 255 registers per thread, 49,152 B static shared memory
(two 24,576 B panels) and zero dynamic shared memory. The raw `cuobjdump` count of 50,176 B includes
the block's reserved 1,024 B, which [the cubin reader](../zig/src/core/contract/cubin.zig) subtracts.
`ptxas` reports an 8 B stack frame, 4 B of spill stores and 4 B of spill loads. The disassembly has one
`STL` and one `LDL` at the same stack offset even though `cuobjdump` reports `LOCAL:0`.
Other SMs, independent later compiler records and device gates remain pending.

## Qwen4 BF16 prompt projections on sm_121

The contract runner loads all three specializations from `q4wide_dense` only on sm_121.
Each has its own Gates 1–4 case and lane-order control. Gate 3 compares every output bit with
`tf_qwen4_projection` over the same BF16 inputs and weights, slicing the scalar calls at 128 rows.
The control swaps two inputs in a cancellation row and requires the result to change from zero to one.

| Symbol | Rows per block | Columns per block | Threads | Registers per thread | Static shared bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tf_q4wide_bf16_64` | 128 | 64 | 256 | 248 | 49,152 |
| `tf_q4wide_bf16_32` | 64 | 32 | 128 | 179 | 24,576 |
| `tf_q4wide_bf16_tiny` | 4 | 1 or 4 | 128 | 36 | 0 |

All use group 64, K divisible by 64 and zero dynamic shared memory. The two unmasked kernels need
complete tiles and 16-byte aligned inputs and weights. The narrow kernel requires exactly 32 columns.
The wide cases include multiple column tiles and multiple 512-row stripes. The tiny path tests both
column counts and partial final blocks. Single rows go through the separate head projection.
All cases check contiguous and padded output strides. For the shortened probes in Gates 1, 2 and 4,
the runner allocates and launches a full unmasked tile. The nonfinite and FP32 checks inspect the
requested rows and the repeat check compares the entire result.

[Gate 5 measurements and reproduction](receipts/cuda-gate5-sm121/README.md#bf16-prompt-projections)
cover nvcc 13.0.88 only. All three specializations have zero stack and spill bytes.

## Qwen4 CUDA prompt HC writeback and norm on sm_121

`tf_q4wide_hc_norm` (body in `zig/kernels/cuda/q4wide_hc.cuh`, entry in the `q4wide_dense` image) writes a prompt's
attention residual and the next MLP's HC norm in one launch, one block per row and stream. It replaces
`qwen4_hc_pointwise` (branch), `fn_hc_writeback0` and `fn_hc_normalize_cols`, which the prompt path runs in 128-row
tiles. The suite (`zig/tests/cuda/contract_q4wide_hc.zig`) loads it only on sm_121 and compares the written residual
and the normalized rows byte for byte with those launches over 17 to 2,048 rows, in both mid-rounding modes, with
planted non-finite rows. Its controls use eps 1e-2 or skip the last row; both are red at shapes.

It declares FP32 sums of depth 22 (a square, five warp adds, eight ordered warp sums, eight slice sums) and six FP32
operations after them. Gate 4 fills each (row, stream) with 2,048 alternating BF16 residuals of 1.0 and 0.0625 and
gamma 1.015625. FP32 sums of the squares give 1,028 in any order, and BF16 sums give 1,024. After the root that gap
moves each output by about one BF16 step, under the 100x margin the generic check asks for, so the spec sets both
margins to zero. Instead, each output's signed interval holds only the BF16 values that FP32 sums plus six FP32
roundings can reach: one value on these inputs, which a host test checks in all three orders. A third control,
`tf_ctl_q4wide_hc_norm_bf16_sums` (the same body with every add of the squares rounded to BF16), must be red at
gate 4.

The Gate 5 record is 256 threads, 40 registers and 260 B static shared memory (an 8 by 8 `float` array of warp sums and
one scale), with zero stack and spill bytes ([receipt](receipts/cuda-gate5-sm121/README.md#bf16-prompt-projections),
nvcc 13.0.88 only).

## Qwen4 CUDA final-only prompt GDN

The generated `qwen4_prompt_state` image holds `qwen4_gdn_prompt` and three strip kernels that replace it on
sm_121 for 16 key heads, 32 value heads and row counts divisible by eight: `qwen4_gdn_prepare` (convolution,
normalized Q/K, gates), `qwen4_gdn_recur` (the FP32 recurrence over strips of up to 1,024 rows, carrying the final
state between strips) and `qwen4_gdn_finish` (gated norm and group sums). The contract runner loads them only on
sm_121. Gate 3 runs the three in order and compares every byte of the BF16 output, the FP32 group sums and the FP32
final state with `qwen4_gdn_prompt` on the same buffers. The cases cover the four production weight masks (3, 7, 11,
15) under both gates, 8 to 8,192 rows, and the strip edges 1,016, 1,024 and 1,032. Gate 1 plants NaN and both
infinities in the projection and the prior state and requires the same bytes. One control per kernel must go red at
Gate 3: copying key head 1 over key head 0 after preparation, restarting each strip's recurrence from the prior
state, and gating every strip's norm with the first strip's rows.

[Gate 5 measurements](receipts/cuda-gate5-sm121/README.md#prompt-gdn) cover nvcc 13.0.88 on sm_121 only.

| Symbol | Threads | Registers per thread | Static shared bytes |
| --- | ---: | ---: | ---: |
| `qwen4_gdn_prompt` | 1,024 | 61 | 2,060 |
| `qwen4_gdn_prepare` | 128 | 53 | 0 |
| `qwen4_gdn_recur` | 64 | 80 | 0 |
| `qwen4_gdn_finish` | 128 | 19 | 516 |

All four have zero stack, spill and dynamic shared memory. Other SMs and later compilers remain pending.

Gate 3 also runs the production `qwen4_gdn` strip loop (`Kernels.encode`) for both recurrence variants against
`qwen4_gdn_prompt` at 8, 16, 128, 2,048, 8,191 and 8,192 rows and at 1,023, 1,024 and 1,025. It compares the same
three buffers, exercises all four weight masks and both gates across the variants, and checks the same nonfinite
inputs and planted faults, including a restart control for each recurrence. These production-image strip records
remain pending in `qwen4_m1_opt_records.zig`, distinct from the measured `qwen4_prompt_state` variants above.

## Qwen4 draft tap gather

Qwen4's draft-only `tf_q4d2_gather_taps` copies raw BF16 words from tap planes into position-major draft rows.
The `qwen4-dflash2 gather` entries compare all bytes with independent row copies, including nonfinite payloads,
contiguous and scattered rows, ring wraps, five repeats, input guards and 16-byte vector tile edges.
Each entry has a wrong-position launch control that must fail shapes. There are no sums or output/input aliases.
`qwen4_dflash2_records.zig` declares 256 reserved threads and zero threadgroup storage; compiler reflection and
device runs remain required. The pipeline belongs to the drafter, and its gather encodes before draft arithmetic
in the same command frame. It does not prepare or dispatch target projections.

## Shared M5 attention products

The shared `attention_nax` defaults to the relaxed tensor P x V: float P is truncated to ten fraction bits.
`TF_ATTENTION_PV_FP32=1` opts into full float P with FP32 FMA accumulation on M5; unset preserves the old arithmetic.
The cut registration's independent formula includes the operand cut, while the full registration uses the full P.
A third registration executes the real cut kernel against the full FP32 bound and must fail the shapes gate.
The product fixture writes float output so BF16 rounding cannot conceal that control.
Both modes still require exceptional-class, repeat, guard, shape, accumulator and separate launch checks.
See [the mode's scope and device checks](recipes/m5-attention-precision.md); other families' rounding is unchanged.

Flash Next's BF16 shared-down entries `tf_qmmf_shared16_half`, `tf_qmmf_shared16`, `tf_qmmf_shared32` and
`tf_qmmf_shared64` preserve the contiguous projection's FP32 result and store it directly in expert slot 10.
The baseline shared expert has all 640 intermediate channels and runs only on rank 0 at two ranks.
The contract checks all four geometries, nonfinite inputs, output bytes and untouched routed slots.
`moetile_records.zig` holds launch geometry and measured nvcc 13.0 resources on all five served SMs.
Later compiler receipts remain pending. Check each build with `tf-cuda-test kernel-contract-limits zig-out/fatbin`.
`tf-cuda-test moetile` compares the direct slot and the BF16 prompt tile plus scatter with the lane's contiguous
product and scatter at 1, 16, 17, 32, 64, 65, 1536 and 4218 rows, five repeats with guards.
`moetile-contract` runs the replacement gates and planted control.
`moetile-bench` rotates GPU event timings of the three at 64 to 4218 rows; no timing is a gate.

BF16 prompt K32 staging registers two unfused 128x128 entries, one for BF16 output and one for FP32 output.
They read the parent's K64 weight packs in two K32 halves and keep the K16 MMA order and output rounding.
Only unsplit prompt calls select K32; fused slices retain the parent K64 tile.
`qmmf-prompt` compares each new output directly with the parent's 128x128 K64 output, including forced small rows.
`qmmf-prompt-contract` keeps the four parent entries and adds both K32 replacements and their scaled controls.
Each new control launches K32 for its output type at small and production row counts.
`qmmf-prompt-bench` times the 64-row lane, prompt16, the parent K64 tile and K32 on each Flash Next BF16 shape.
Measured nvcc 13.0 resources cover both K32 entries on sm_120 and sm_121; later compiler receipts remain pending.

HIP TFQ v6 A8 Hadamard MoE (`quant/tfq6_moe.hip`, group `tfq6`, `launches/tfq6.zig`) registers `tf_tfq6_moe_gu_a8`
(fused gate, up, and SwiGLU plain/clamp/softcap over `items`/`members`, rejecting gateless `.relu2`) and
`tf_tfq6_moe_down_a8` (with foreign-expert sentinel zeroing) in both BF16 and FP32 I/O under
`tf-hip-kernel-contract image tfq6`. `full` deterministically covers all 10 rates `3..12`, multi-expert permuted
routing (`x_div = 2` on gate+up), Gate 4 FP32 accumulation on both kernels, and BF16/FP32 solo vs batched bit equality
across `rows = 4`, `9` (`8 + 1` strip), and `11`. Both kernels share wave32 zero-LUT IH-4 SWAR decode, FWHT-128,
dynamic per-128-block INT8 activation quantization with NaN propagation, `sdot4`/`sudot4` integer dots, and ascending
per-block FP32 FMA order. `hip_records_tfq6.zig` records Gate 5 usage across all four RDNA chips (`gfx1030`, `gfx1100`,
`gfx1151`, `gfx1201`), and two planted controls in `contract_controls.hip` (`tf_ctl_tfq6_moe_gu_omit_su`,
`tf_ctl_tfq6_moe_down_omit_sv`) drop `S_u` or `S_v` calibration and must go red at `shapes`.

`TF_GLM_INDEX_NAN=1` selects NaN-preserving GLM-Flash score kernels and removes that known
nonfinite finding for the Flash score contract. Full GLM keeps its separate finding.

TFQ6's A16 decode rows (`tfq6_rows.cuh`, `tf_tfq6_decode_a16_rows_r3` to `_r12`) read a matrix once for 2-8 rows.
Each row must equal its own one-row `tf_tfq6_decode_a16` launch byte for byte: `tf-cuda-test tfq6-rows-contract` runs
gates 1-4 at rates 8 and 10, with main's row-count split as the planted control, red at `shapes`.
`tfq6_rows_records.zig` holds nvcc 13.0's usage on all five SMs; nvcc 13.3 compiles the same registers and shared bytes.
The same command holds the 6-bit A8 projection (`tfq6_project.cuh`, `tf_tfq6_project_a8_m1` to `_m8`) to its rows'
one-row `tf_tfq6_decode_a8_r12` launches, with columns summed in two slices as its control; later compilers are pending.
A 128-column block's int8 dot is exact in int32 and enters the FP32 sum as one term, so gate 4 replays the sum over
blocks, each at its own scale. FP16 and BF16 replays must miss by over 100x, and a control that puts the host's BF16
replay in place of the kernel's outputs goes red at `sums`.
GLM-5.4's 6-bit matrices take their inputs on tensor cores (`tfq6_f16_rows.cuh`), also from a file marked A8, whose mark
the loader drops. `tf_tfq6_f16_rotate` turns each row by the matrix's signs and FWHT-128 in FP32 and rounds it once to
FP16. `tf_tfq6_f16_rows` (16 rows a block, a slice of the columns each) and `tf_tfq6_f16_prompt` (64 rows) sum the dots
in FP32 in one order, set by the matrix's shape alone: each slice of the columns in order, then the slices. The same
command holds 1 to 130 rows to their one-row launches byte for byte, and gate 4 replays the sum from the rounded
inputs. The A16 decode kernel, which rounds no input, posing as these rows is the control. `tfq6-heads` holds
`kv_b`'s two matrices, a head's blocks each and its columns in order (`tfq6_f16_heads.cuh`), to their one-row launches
byte for byte and near float64; its controls give every head the next one's blocks.

Group-limited routing for a few rows (`moe_glue.cu`, `tf_moe_topk_sigmoid_score_groups_row`) gives each row a block,
an expert a thread, where the warp form gives a row one warp. `cuda.moe_glue` keeps the warp form as default and takes
the row form only when `Route.groups_row` opts in up to 8 rows with whole-warp groups and at most 512 experts.
`tf-cuda-test` checks it in the moe contract at 512 experts, 4 of 8 groups kept, at 1 and 8 rows against
`tf_moe_topk_sigmoid_score_groups` byte for byte (16 and 300 rows take the warp form), with its own planted control
that keeps the highest of equal groups.

TFQ's routed experts for a window: `tf_tfq6_moe_gu_half` and `tf_tfq6_moe_gu_finish` run a narrow layer's gate and
up in their own blocks, and `tf_tfq6_moe_gu_group` and `tf_tfq6_moe_down_group` let a window's rows that pick one expert
share its decode. Every row must equal its own one-row launch byte for byte: `tf-cuda-test tfq6-expert-rows` runs
windows of 1 to 32 picks on a narrow and a wide layer, five times each, with NaN and infinities in the input, and a
control that reads the next row's picks, red. For several streams, `tf_tfq6_moe_plan` lists the same groups for up to
512 slots (64 rows of 8 picks) and `tf_tfq6_moe_gu_plan` and `tf_tfq6_moe_down_plan` run them; the same test runs
planned windows of 1 to 100 rows and 8 to 512 slots against the one-row launches, with a control that reads the next
row's picks and a refusal past 512 slots. `tfq6_moe_rows_records.zig` holds nvcc 13.0's usage on all five SMs; nvcc
13.3 compiles the same registers and shared bytes.

TFQ v6 experts on FP16 inputs (`tfq6_moe_f16.cuh`, `MoeLayer.fp16`): `tf_tfq6_moe_gu_f16_16` and
`tf_tfq6_moe_down_f16_16` take up to 16 rows of one expert, and the `_64` pair a prompt's 64. An input is turned by
its matrix's signs and FWHT-128 in FP32 and rounded once to FP16. The int8 weights are exact in FP16, and the tensor
cores' dots are summed in FP32: a 128-column block from zero, then scaled into the row's sum, in column order. Every
tile uses that one order, so a row's bytes do not depend on the rows beside it. `tf-cuda-test tfq6-expert-rows` holds
windows of 1 to 100 rows to their one-row launches, five times each, with NaN, infinities and values past FP16's range
once turned in the input, one expert over several tiles, and a control that reads the next row's picks. It also
compares three rows with float64 on the same rounded inputs: within 1e-4 of the outputs' size, where the A16 kernels,
which round no input, must stand further off. Later compilers' usage is pending.

Inkling 2 Mini's Metal DFlash 2 selector adds `tf_ink2_df2_walk_sample` (`zig/kernels/metal/inkling2/dflash2_sample.metal`,
registered in `inkling2_dflash2_metal_records.zig` with 256 threads and 528 bytes of threadgroup memory, tested by
`metal_inkling2_dflash2*.zig`) for keyed-Gumbel coupled sampled walks matching `lanes.gpu_full`'s SplitMix64 uniform,
with planted controls for dropping Gumbel noise (`walk_sample`) and unguarded invalid predecessors (`walk_sample_nonfinite`).

## GLM-5.4 looped-layer MLA

GLM-5.4 (`glm_loop`) runs its 28 loop layers twice. `cuda_loop_plan.zig` maps each of the release's 106 runs to
its stored layer and to that layer's full key bank. Each later pass also gets a ring of its own newest keys. A
later pass reads the top-k picks of its first pass and runs no indexer. Every other run reads the newest indexer
at or before it. `check` refuses a plan that breaks any of these rules, and six planted routing faults must fail it.

The CUDA engine runs the first cycle on full GLM-5.3's tiles, `tf_mla_chunks_r16` and `tf_glm_merge`, which round each
softmax weight to BF16 for the tensor cores' product with the values. The second cycle runs `tf_mla_chunks_r16_wp`,
which multiplies the FP32 weight: the tensor cores take it as three BF16 parts, whose sum is its 24 bits for any weight
from 2^-110 up, and add each part over a tile's keys in FP32. The row rounds to BF16 once, at the end. Scores 0 and
-11/16 with values 0 and 1 give `0x3eab`; a BF16 weight would give `0x3eac`. The transformers model rounds its weights
to BF16 after dividing them by their sum. `tf-cuda-test glm-loop-check` holds the engine to that model's FP32
run: each prompt's hidden rows together no further from it than the model's own BF16 run, a single row at most 1.5 times
as far, and at most 1.25 times that run's next-token misses. The rest of this section is about `glm_loop_mla`, which the
engine does not launch.

`glm_loop_mla` runs one warp per (row, head, split) with 128-thread blocks of four heads. No block reads another
row, so a row's bytes are the same alone or in any batch. Bank A takes the row's own top-k count in whole
128-key units over 16 splits, cut as the Metal family cuts them. On a later pass, split 16 holds the newest 128
keys of the pass's ring. Every operation is an IEEE add, multiply, FMA or division (`--fmad=false`). Each lane
accumulates latent columns `lane + 32 i` and roped columns `lane`, `lane + 32` in that order, then the XOR
butterfly (16, 8, 4, 2, 1) gives the score. `tf_exp` comes from `common/glue_math.cuh`. The softmax weights
stay FP32. The merge takes the largest live maximum and one factor per split, accumulates FP32 FMAs in split
order, and rounds once to BF16 as the latent's format. A ring holds the window plus a launch's rows, so a prompt
chunk stores every row before attending without lapping a key one of its rows still reads.

`test-glm-loop-cuda-mla-host` runs the kernel source itself on the host, with its warps as coroutines and its
shuffles as the same butterfly. Its bytes equal `cuda_loop_mla.zig`'s lane model on cycle 0 and on a later
pass, and a batch equals each row launched alone (M=1). A later pass's 16-row prompt chunk equals its rows
decoded one by one, both while the window fills and across the ring's wrap. Over 2^20 arguments, `tf_exp` gives
the model's bits. The two control kernels (keys visited backwards, each weight rounded through BF16) differ from
the served bytes and equal the model's faults of the same kind. Three more faults must also fail:
- splits cut from the batch's largest count, which breaks batch equality;
- a later pass run without its window;
- a stale pick bank.

A ring without room for the chunk breaks prompt-decode equality, and the shape check refuses it.

`tf-cuda-test glm-loop-mla` repeats these comparisons on the device with 64 heads. Its gate
registration and its records remain pending.
