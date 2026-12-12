# Auto-fit startup executor

`tensorfold serve MODEL --auto-fit` applies the single fit receipt before model or
text startup. Without that flag, serve retains its existing behavior and performs
no auto-fit metadata read or hardware probe.

The executor publishes context, exact stream count and prompt-cache budget as one
startup tuple. It preserves explicit values verbatim, including context 0 and an
explicit zero cache. Checkpoint quantization and KV precision remain unchanged.
An impossible plan, unknown component, unsupported placement or host allocation
failure stops startup with a diagnostic. No automatic precision conversion,
weight conversion, offload guess or retry after a partial model load is performed.
Native admission checks capacity again; a concurrent allocation can invalidate a
planning snapshot. A receipt is neither a physical fit guarantee nor a no-OOM promise.

The initial priced adapter is dense BF16 Qwen4 on Metal, at most eight streams,
without a positive MTP head, a learned drafter, a variant or auxiliary features.
It validates the actual config and tensor inventory through the native loader and
calls the existing whole-path admission at every context/stream candidate.
All device state, recurrent state, scratch, auxiliary storage and draw bytes are
included through the family cost hook. Those combined costs appear in the
receipt's scratch component; a zero KV component does not mean zero KV memory.
Every stored tensor payload is conservatively charged again in shared RAM beside
the Metal buffers, including retained lexical mappings. This may refuse a case
whose reclaimable pages would otherwise permit it. The automatic cache target is
1 GiB, with a floor of zero. Fixed overrides remain fixed.

Other families and formats remain explicitly unpriced. Qwen4's synthetic host
adapter is not a newly qualified released checkpoint. Metal4, a Q8 backbone,
non-default devices, rank splits, learned/disk caches, external drafting, vision,
residency overrides and unpriced runtime overrides are refused rather than ignored.
The standalone `fit` command and serve use the same family costs and hardware
source. Family inventory validation can read and map checkpoint data read-only;
it does not construct a model engine or upload device weights.

Metal probes its working-set ceiling and held allocations with the existing
serving margin. CUDA uses a temporary primary-context view, queries the same
admission pool and restores/releases the view on every exit; no model buffers,
streams or kernel modules are created. HIP retains its named unavailable probe
until its runtime ownership is adapted. CUDA and HIP family costs remain unpriced.
A missing driver or unknown free count is never replaced by total capacity.

Host gates:

```sh
zig build test-auto-fit-host test-auto-fit-runtime-host -Dfixed-cpu
zig build check-native-cuda-host -Dfixed-cpu
```

On a reserved Mac, build `native -Dcpu=apple_m1` and run the host gates. Qualify any
actual checkpoint separately: match tokens/logits/state against the same explicit
tuple with auto-fit off; test cold and restored requests and concurrent versus solo
execution. Measure context/cache/stream diagnostics and peak physical/device memory.
A host fixture or compiling server does not establish that device qualification.
