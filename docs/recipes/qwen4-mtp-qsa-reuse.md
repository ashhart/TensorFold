# QSA selection reuse candidates in Qwen4 MTP

`TF_QWEN4_MTP_QSA_REUSE=1` is a default-off experiment for CUDA MTP on the exact Qwen4-35B-A3B geometry. Other Qwen4 shapes, Qwen3.8 Flash Next, other model families, and target QSA do not enable this path. The normal fresh-score and fresh-selection path remains the reference and fallback.

The default remains fresh selection. `TF_QWEN4_MTP_QSA_REUSE=1` opts into one policy for the embedded MTP drafter; policy `0` is exact, while policies `1` to `3` are approximate draft-only experiments. None of these paths changes target QSA.

| Candidate | Reuse rule | Role and correctness contract |
| --- | --- | --- |
| Fresh selection | Score and select on every MTP step. | Reference and mandatory fallback. |
| Exact reuse (`POLICY=0`) | Reuse only after an exact BF16 query match and unchanged complete-pool count. | Separately provable exact candidate. A miss runs fresh scoring and selection. |
| Step-zero (`POLICY=1`) | Reuse the first eligible selection through later steps of this proposal while the completed pool count is unchanged. | Approximate MTP candidate. New pooled blocks force a fresh selection and replace the anchor. |
| Periodic (`POLICY=2`) | Reuse one eligible step, then refresh on the next eligible step; repeat. | Approximate MTP candidate. New pooled blocks force a fresh selection regardless of period. |
| Adaptive (`POLICY=3`) | Reuse only below four proposal steps, after a prior-window acceptance EMA of at least 0.5, and when relative query L2 drift is at most 2%. | Approximate MTP candidate. A drift miss or newly completed pool block forces fresh selection. |
| Partial candidate refresh | A subset of cached candidates would be rescored and merged. | Not implemented: the maintained selector consumes scores indexed by absolute pooled-block ID and guarantees a global ordered top-512. A candidate-only score buffer needs a new merge kernel and an independent ordering contract; this patch does not treat that as a safe or practical partial refresh. |

The CUDA kernel fixtures span 513 short blocks, then 16K, 64K, 128K, 256K and 1M-token cache positions. They exercise exact hits with a changed causal tail, exact query-mismatch fallbacks, and a newly completed pool block that must take the fresh path. A sign-flipped synthetic query also forces a different fresh top-512 set and reports selected-block overlap against step-zero reuse. These are selector-mechanism fixtures; they do not replace checkpoint-backed MTP lifecycle or performance measurements.

## Reuse condition

The MTP lane owns its own QSA indexer weights, pooled-key cache, query anchor and selected-ID anchor. No target selection or target cache is shared. Reuse is possible only at the immediately following position within the same proposal and with no newly completed pooled block. Exact mode compares every BF16 query word; adaptive mode checks relative L2 drift. A failed guard runs the existing score arithmetic and selector. Approximate hits reuse ordered pooled IDs, then rebuild the causal tail, selected-key count and sparse flag for the current row.

The reuse hook sits behind the existing fresh QSA selector entry point. Any alternate selector branch that bypasses that entry point remains authoritative and is not overridden by MTP reuse.

Build with `-Dflashnext-qwen4-moe=true` and use a checkpoint routed to the embedded Flash Next CUDA drafter. The standalone Qwen4 loader and the 48-value-head Flash Next image have no dependency on these kernels. Each enabled draft reserves 9,216 additional bytes after its output row for a 512-word BF16 query and 2,048 ordered 32-bit IDs. Owned, carved and paged drafts charge the same amount.

Only a single-request proposal of depth two or greater can use a policy. The first eligible sparse row primes the anchor. The ordinary KV, indexer and pooled-key writes run first, and a newly completed block forces fresh selection. The completed pool cannot be modified between eligible appends. The page table belongs to the same draft for the duration of that invocation.

The selected-ID anchor and policy counters live on the proposal stack. Returning or unwinding discards them before acceptance, rejection, rollback, cancellation, reset, prefix restoration or lane reuse. Adaptive mode reads only a per-draft acceptance EMA; selection IDs never survive verification. Grouped passes, multirow inputs, media, dense rows, cluster selection and missing optional symbols retain the ordinary path. On cluster-capable hardware the long-context crossover at 131,072 tokens therefore tests fallback. Graph capture remains enabled with separate fresh, prime, exact, forced-reuse and drift-guard keys. Concurrent proposals have disjoint draft allocations.

## Qualification before enabling

Pin the #6281 CUDA baseline to a qualified revision containing the embedded Qwen4 MTP head (`68b047448c`). The [#6544 closing note](https://github.com/ashhart/TensorFold/pull/6544#issuecomment-7517923124) confirms that #6590 carried the drafter into main. Record the exact baseline revision and checkpoint for each run.

Compare fresh MTP (`TF_QWEN4_MTP_QSA_REUSE=0`) with each policy (`=1`, `POLICY=0..3`) on the same binary build, checkpoint revision, tokenizer, prompt token IDs, seed, context, MTP depth, cache state and serving settings. Also compare each against drafts-disabled execution for served-output correctness. Approximate policies may have different draft IDs, logits and tokens; target-verified served sequences must still match exactly.

Cover MTP depths 1, 2, 3, 4 and 8 where supported; short prompts and 16K, 64K, 128K, 256K and the maximum admitted context (1M where the device and checkpoint admit it); prose, code, reasoning and long-context retrieval; greedy and seeded sampling; cold, warm and restored prefixes; full acceptance, partial acceptance, rejection, cancellation, reset and lane reuse; solo and concurrent requests.

For each paired cell, retain:

- Byte-identical target logits at matching logical positions, target state after save/restore, and exact served token arrays against fresh MTP and drafts-disabled execution.
- For exact reuse, bit-identical ordered MTP selected IDs on each reuse hit against a fresh selector reference; query mismatches, changed pool counts and invalidated state must take the fresh path. For approximate policies, record selected-ID overlap without requiring fresh-selection, draft-logit or draft-token parity; the gate is exact target-verified served output and a statistically supported end-to-end gain.
- Acceptance by draft position, selected-ID overlap, accepted tokens per verification round, selector and total drafter latency, target verification latency, end-to-end decode TPS, TTFT, physical VRAM and scratch high-water marks.
- The exact command, binary/checkpoint identities, GPU, repetitions, warmups, prompt IDs, seeds, cache state and all passes, failures and skips.

For selected-index overlap, run a separate diagnostic pass with `TF_QWEN4_MTP_QSA_REUSE=1 TF_QWEN4_MTP_QSA_REUSE_OVERLAP=1`; parse `QSA_MTP_SELECTED_OVERLAP` lines and retain them with the prompt, seed, depth and policy. The diagnostic reruns fresh selection, synchronizes and reads IDs back, and disables MTP head graphs. It is correctness instrumentation only and must not be included in selector-latency, drafter-latency or throughput samples. Measure selector latency with a separate Nsight Systems trace, and keep all traced runs out of throughput samples.

Exclude profiling, tracing, diagnostic launches and any instrumented run from throughput results. Record the qualified #6281 baseline and verify the current #6546 cache lifetime and #6378 indexer contracts before interpreting a result. Use paired, alternating baseline/candidate runs and enough repetitions to distinguish the gain from run-to-run noise. A draft-acceptance change alone is not a performance win. Disable or fall back from every policy where it provides no statistically supported end-to-end throughput gain. Keep `TF_QWEN4_MTP_QSA_REUSE` unset or `0` until all exact-output, lifecycle and performance gates pass.

## Current qualification status

The source and CUDA contracts establish selector mechanics and guard policies. They do not establish checkpoint-backed target-logit parity, saved/restored production state parity, served-token parity, concurrent-request behavior under a live scheduler, or a performance gain. Approximate policies remain disabled by default until those receipts and statistically supported end-to-end throughput gains are recorded per configuration.
