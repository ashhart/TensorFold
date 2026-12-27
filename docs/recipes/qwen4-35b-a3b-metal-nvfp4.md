# Qwen4-35B-A3B NVFP4 experts on Metal, within a byte limit

An application that opens the Qwen4 engine sets `native_admission.Options.expert_cache_bytes`. For a ModelOpt NVFP4
checkpoint on Metal the routed experts then stay in the checkpoint's files, and at most that many bytes of them are
held in GPU memory. No server flag or `TF_*` switch sets it.

| `expert_cache_bytes` | What the engine does |
| --- | --- |
| `0` (default) | As without this option: Metal has no other routed path for NVFP4, so the open is refused |
| below one pass's experts | Refused by name before anything is allocated |
| from there to every expert | Holds that many whole experts, reads a missing one from the files and evicts by CLOCK |
| every expert or more, below `maxInt(u64)` | Reads each expert once and never evicts |
| `maxInt(u64)` | Fills what the admission budget leaves, less a 160 MiB margin; a budget short of one pass's experts is refused as `Qwen4PathDoesNotFit` |

One pass can route each of its rows to eight experts, up to a layer's 256. The widest pass is the larger of
`prefill_window` (16 rows unless set) and 16 rows a stream, up to 128 for all of them. An expert of the 35B shape is 1,769,472 bytes,
so with the default window one stream needs at least 128 experts (226,492,416 bytes), and two or more streams 256
(452,984,832 bytes); a window of 32 rows or more needs 256 with one stream too. The limit covers the experts' codes and
scales. The slot map, read tickets, scale tables and the gate and up outputs are charged to admission beside it.

Each routed layer submits its route, waits for the GPU, reads the experts it picked and misses, then runs them. The
arithmetic does not depend on the limit: `q4_route`, the indexed NVFP4 kernels, the SwiGLU kernel and `q4_mix` run on
the same operands at every size. HC-Cascade routes a second time outside the pool and is refused with it. A folder that
also holds packed experts (FITQ, UTQ, TFP6, TFQ5 or EXLR8), which the engine would serve instead, is refused as well.

The pool opens the checkpoint's shards itself. A shard replaced or resized between the checkpoint's open and the pool's
is refused as `CheckpointChanged`, and so is one resized later, at the next read from it. Later the pool keeps reading the
file it opened, whatever its path then names. A rewrite in place that keeps the length is not detected. A read that fails
inside a forward publishes nothing and fails the engine, as any failed forward does.

## Checks

```sh
zig build test-qwen4-expert-source-host      # sizing, order of evictions, failed and changed files, without a GPU
zig build test-qwen4-admission-host          # the engine's charge, limits and refusals, without a GPU
zig build test-qwen4-metal-nvfp4-pool        # each output against the expert's own projections, and whole engine runs
zig build tf-qwen4-nvfp4-pool-check
zig-out/bin/tf-qwen4-nvfp4-pool-check CHECKPOINT 18119393280 226492416 452984832:together auto 226492416:drafted 226492416:resumed
```

The last command runs three prompts for 256 greedy tokens at each limit and fails unless every logit and token equals
the first run's. `auto` is `maxInt(u64)`. `:together` runs three concurrent streams, `:drafted` passes of right and wrong
next tokens with the wrong ones rolled back, and `:resumed` saves, releases and restores each stream twice. It takes the
command queue the served engine takes; `TF_METAL4=0` selects Metal 3.
