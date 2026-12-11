# Inkling 2 Mini on RTX 5090

This comparison includes two source builds of TensorFold for the same checkpoint and DFlash2 drafter. The patch in this directory's parent PR changes two dense BF16 projections during prompt processing. The full native profile also includes the earlier decode and attention work. BLACKFURY v1.0.1 is a separate build with different target arithmetic.

| Build | Source and reproduction |
| --- | --- |
| Scoped TensorFold patch | Build this checkout with `zig build native -Dsm=120 -Dstrip=true` in a configured CUDA environment. |
| Complete optimized TensorFold profile | [Full source at 90bbc9982](https://github.com/Maharajahu/TensorFold/tree/90bbc9982ede74ab280118d88f766cc3a7f5a50c). Build with the same command and CUDA 13.4.3. Set `TF_INKLING2_STATIC_GRAPH=1` and make the CUDA cuBLAS library available. |
| BLACKFURY Inkling2 Mini v1.0.1 | [Full source, build and launch instructions](https://github.com/Maharajahu/TensorFold/blob/ef0242417fc09f4a58d4055db0e2aff0f45750e7/tools/blackfury_inkling/README.md) · [Windows release](https://github.com/Maharajahu/BLACKFURY-Inkling2-Mini/releases/tag/v1.0.1-r4) |

I used one RTX 5090, a 131,072-token context, a cold request of 129,024 input IDs, and 2,048 generated tokens. Each figure in the end-to-end comparison is one request. Code, JSONL and prose use separate prompts. DFlash2 was active in all three builds. Published checkpoint files are identical. BLACKFURY uses FP8 KV and its release kernels. The native build keeps TensorFold's arithmetic. Across the three long requests, the released profile and native profile can generate different IDs.

Launch the scoped build with the pinned model and drafter directories from [the measurements](measurements.json). Use the same arguments on main. The public [workload generator](https://github.com/Maharajahu/BLACKFURY-Inkling2-Mini/blob/4c8e3f9c9ec6c6d363dc1e3d5f52ff53aa5c48ce/benchmarks/run_workloads.py) provides three shareable example requests. The measured requests used different project material. The data records their prompt-ID hashes so an exact match can be identified.

```sh
tensorfold-native serve "$MODEL" --backend cuda --parallel 1 --context 131072 --prompt-cache-gib 0 --temperature 1 --drafter "$DRAFTER"
```

The [raw measurements](measurements.json) include token-ID hashes, the generated choice hashes, DFlash2 counters and paired operator timings. The operator measurements repeat 192 captured activation rows to fill the 2,048-row tile. End-to-end rates use the full request. Token-ID hashes in the scoped comparison use little-endian uint32. The BLACKFURY record preserves its release hash format.


## Measurements

| 128K cold coding request | Prefill (tok/s) | Time to first token (s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| TensorFold main | 4,301.93 | 29.993 | 163.05 |
| Main with this patch | 4,537.09 | 28.438 | 165.41 |

I measured a 1.55 s reduction in time to first token in this pair. All 2,048 output token IDs, returned choices and speculative counters matched. Both runs accepted 1,643 proposals from 2,621 across 404 rounds. This patch only changes prompt processing. The difference in decode is a single observation.

| Complete build | Decode code (tok/s) | Decode JSONL (tok/s) | Decode prose (tok/s) | Prefill range (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Optimized native TensorFold profile | 216.56 | 174.32 | 106.15 | 4,870–4,877 |
| BLACKFURY Inkling2 Mini v1.0.1 | 459.75 | 319.61 | 204.92 | 12,040–12,088 |

On the integrated native profile, changing the same two prompt tiles reduced cold coding prefill from 28.053 s to 26.457 s. The sampled code, JSONL and prose choices from the full native profile matched the saved TensorFold reference on these requests. The full BLACKFURY source build reproduced its own release token IDs, choices and DFlash2 counters on all three.

The [TensorFold fixed-pack receipt](fixed-pack.json) checks short prompts outside this dispatch. The output hashes matched, and the draft-on comparison matched the plain greedy reference. ABBA aggregate decode was 120.635 tok/s on main and 119.707 on the patch (−0.77%). The default speed gate failed. The integrity and exactness check passed with `python tools/perf_receipt.py verify docs/receipts/inkling2-sm120-prompt-64x16/fixed-pack.json --allow-no-speedup`.

After the shared CUDA copy primitives replaced local inline assembly, the SM120 kernel text built with nvcc 13.4.3 was byte-identical to the measured implementation. Its 34,176 bytes have SHA-256 `f150d98b21190bf84f77cbc4df5253a3ef66572088ccfb7d8fbfe2a28ad5f027`. The SM120 resource check records 198 registers and 20,480 bytes of shared memory for nvcc 13.2–13.4, and 158 registers with the same shared memory for nvcc 13.0.2.

A later fix makes the 64 by 16 kernel round each product before adding it, as the staged kernel does, in place of a fused multiply-add. Two finite BF16 inputs whose product overflows could otherwise give a finite sum where main gives infinity. Every timing, the kernel text hash and the register counts on this page were measured before that fix. They need a new SM120 run on the fixed source. Until that run, the kernel contract lists this kernel's compiler usage as pending (`zig/src/core/contract/inkling2_ops_records.zig`) and holds none of the register counts above. The one fixed-source count it holds is sm_121's, measured live on a GB10 with nvcc 13.0.88: 161 registers and 20,480 bytes of static shared memory at 256 threads. Serving still dispatches this kernel on SM120 only; on other GPUs the kernel contract runs it directly so its bytes are checked there too.
