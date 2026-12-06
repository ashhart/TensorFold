# Qwen4 FP8 XPU admission

The experimental Qwen4-35B-A3B FP8 W8A16 path admits the published configuration through `xpu_shape.zig`.
The loader calls this gate before creating devices or loading weights.
It checks dimensions, layer order, FP8 block geometry and the arithmetic implemented by the fixed kernels:
SiLU, sigmoid output gates, FP32 recurrent state, unbiased attention, separate embeddings,
RMS epsilon `1e-6`, rotary fraction `0.25` and default RoPE with theta `10000000`.
Missing fields, wrong scalar types and incompatible values return `UnsupportedXpuFlashNextShape`.
The published configuration remains admitted. The existing affine `qwen4_exp` path keeps its gate.

Host checks:

```sh
zig build test-flashnext-xpu-host test-gradient-serving
```

These checks establish admission and host contracts, not B70 qualification.
The FP8 image still requires `-Dxpu-qwen4-fp8-experimental=true`; TP=2 and TP=4 are the admitted FP8 layouts.

On the contributor's Arc Pro B70 pair or four-card set, build both main and the candidate:

```sh
zig build xpu-flashnext -Dxpu-qwen4-fp8-experimental=true
zig-out/bin/xpu-flashnext "$MODEL" --check-checkpoint
XPU_TP=2 XPU_CTX=65536 zig-out/bin/xpu-flashnext "$MODEL" --teacher-forced=prompt-and-target-ids.txt 2048
XPU_TP=4 XPU_CTX=65536 zig-out/bin/xpu-flashnext "$MODEL" --teacher-forced=prompt-and-target-ids.txt 2048
XPU_TP=2 XPU_CTX=65536 zig-out/bin/xpu-flashnext "$MODEL" --sweep-chunks=8192 256
XPU_TP=4 XPU_CTX=65536 zig-out/bin/xpu-flashnext "$MODEL" --sweep-chunks=8192 256
```

Use the same immutable checkpoint, token arrays and runtime for each comparison.
Require identical teacher-forced logit hashes and token IDs between main and the candidate at each TP degree.
Require the chunk sweep's token equality checks to pass, and record load time, prefill time and decode tokens/s.
Keep TP=2 and TP=4 receipts separate. External DFlash2 serving is a separate, unfinished path.
