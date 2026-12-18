# Qwen NVFP4 prompt V2 experiment

`TF_QWEN35_CUDA_NVFP4_PREFILL_V2=1` selects experimental prompt tiles for dense Qwen ModelOpt NVFP4 on sm_121.
Unset and `0` retain the existing path. Blank, padded and other values are refused at startup.
Calls below128 rows, MoE, other chips and other weight formats retain their existing selections.
The decode/verify `TF_QWEN_NVFP4_SK1` experiment keeps its existing precedence.

The input cold2K profile attributes1128 of1333ms, about85%, to two projection groups.
It supplies motivation, without a candidate measurement or speed claim.
The production lean tile is128x256 with three stages and76848B of shared memory.
Its checked-in nvcc13.0 sm_121 records use253/251/247 registers for BF16/FP32/SwiGLU.

V2 uses64x128 for plain BF16/FP32 products and64x256 for the paired SwiGLU.
Both have two stages:25632B plain and34848B paired, including their barriers.
Their FP32 accumulator arrays hold64 values per thread instead of128.
One A fragment stays live at a time; each output keeps the original ascending K-group/K16 MMA chain.
The pair keeps the original gate/up mapping, global scales, BF16 roundings and SiLU epilogue.
The next buffer copies before computation of the current buffer, and waits for its previous consumer before reuse.
All consumers arrive on empty after computation. There is no cross-CTA synchronization.
Persistent grids cap at three plain or two paired blocks per physical SM, or fewer when there are fewer tiles.
Those are scheduling caps, not measured resident occupancy.

The Qwen owner resolves three new functions from its existing prompt module only when enabled on sm_121.
It borrows the module, stream, packed weights, activations, outputs and optional device row-count table.
There is no new allocation, module, host readback or scratch lifetime.
The shared prompt loader and its default symbols do not change their behavior.

Host checks:

```sh
zigb test-nvfp4-prefill-host check-nvfp4-prefill-contract-host test-environment-host test-gradient-serving -Dfixed-cpu
```

The first step records actual optional symbol loading and launch arguments, strict parsing, pending resource records,
fragment ownership at2K and odd tails, and the two-stage queue across odd group counts and persistent tile transitions.
The second emits the actual device contract bodies without running them. Neither step executes CUDA or an MMA.

Device checks on a GB10 sm_121:

```sh
zigb fatbins kernel-contract-fatbins compile-cuda-tests -Dsm=121 -Dnvcc=CUDA_COMPILER
zig-out/bin/tf-cuda-test nvfp4-prefill-contract
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
zig-out/bin/tf-cuda-test kernel-contract
```

The focused suite registers six positive cases and six real launch controls.
Plain BF16/FP32 each have production-byte replacements plus independent FP64 cases.
The byte cases include2K Q/K/V/O and gate/up/down projection widths; FP64 uses compact asymmetric2K shapes.
It tests nonfinite classes and production bytes, five repeats, immutable inputs, guards, tile edges and FP32 stress.
The pair compares production bytes, including NaN payloads, both at full rows and with a smaller device row count.
Its arithmetic is a raw byte replacement; gate4 does not independently prove the pair's sums or SiLU.
Each plain output and the pair have scale and missing-tail launch controls that must fail shapes.

Every new compile-resource receipt is pending. Geometry is derived from the source; registers, spills and achieved
occupancy are unknown. Gate5 refuses qualification until measured records replace the missing usage.
Inspect the default instances' SASS against the base under the same compiler as well.

Before any speed claim, run fresh-process, cache-off cold2K ABBA on identical checkpoint/tokenizer revisions,
rendered token IDs, precision, rank count, sampler and output length. Keep all attempts and raw timings.
Require equal tokens for unset/0/1, drafted/plain, resumed/fresh and concurrent/solo cases before interpreting timings.
Retain2K/8K/32K/64K cold receipts where admitted, group and total GPU time and peak footprint.
No CUDA compiler, device-resource, GPU arithmetic, model invariance or performance receipt accompanies this experiment.
