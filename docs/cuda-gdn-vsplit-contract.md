# CUDA parallel-V GDN contract

The ordinary CUDA contract registers three real `fn_gdn_chain_v8` cases and two controls.
They use the production launch wrapper with separate state at cuts 15 and 17, and in-place state at cut 16.
Each case compares every readout, final state and both snapshots with the frozen two-thread predecessor.
The frozen source is the single-rank definition from main `ad26bc468184091d701c74ac4043bf3a5c565f18`.
The trailing separator and half-head export are excluded; its recurrence body is unchanged.

Fixtures include 15/16/17, 64/65, 129, 257 and 1024 rows, plus short gate fixtures.
Both snapshot positions are distinct, nonzero and within the prepared row count.
The gates check nonfinite bytes, five repeats, input immutability, allocation guards and FP32 accumulation.
The FP32 witness has exact integer sums and exposes FP16 overflow and BF16 accumulation loss in unrounded state.
Controls swap query/key inputs or move the first snapshot by one row; each must fail shapes.
The in-place fixture restores only its output state before each run; registered input buffers stay unchanged.

Host checks, without CUDA images or devices:

```sh
zigb -Dfixed-cpu test-flashnext-gdn-vsplit-host test-flashnext-gdn-vsplit-contract-host
zigb -Dfixed-cpu test-gradient-serving test-environment-host check-native-cuda-host
```

Build and run on a GB10 with the matching CUDA compiler:

```sh
zigb fatbins kernel-contract-fatbins install-cuda-contract-runner -Dnvcc="$NVCC" -Dsm=121
zig-out/bin/tf-cuda-test kernel-contract fn_gdn_chain_v8
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
zig-out/bin/tf-cuda-test kernel-contract
```

The name-filtered run diagnoses the three entries and two controls; it is not the full qualification receipt.
Retain the complete SUMMARY and the first failing gate, if any.
The new resource records state actual launch dimensions and deliberately keep compiler usage pending.
They declare 32 threads and 35,328 dynamic bytes for the candidate, and 256 threads and 49,664 for its reference.
Gate 5 remains unqualified until actual per-compiler/per-SM register, stack, spill and static-shared receipts exist.
An author-reported register count is not a measured local compiler record.
Other supported SMs require their own compiler and device evidence.

The contributor's runtime kernel, selector, front/conv/norm ordering and default-off flag are unchanged.
Model qualification still needs identical checkpoint, prompt IDs and settings with unset/0/1 switch arms.
Require default-versus-main, drafted-versus-plain, resumed-versus-fresh and solo-versus-concurrent token equality.
Measure cold prefill/TTFT, decode rate and peak memory only after those comparisons pass.
