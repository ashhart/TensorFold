# Exact QSA selection reuse in embedded Qwen4 MTP

`TF_QWEN4_MTP_QSA_REUSE=1` enables a default-off exact reuse candidate for the embedded Qwen4-35B-A3B MTP drafter in Flash Next CUDA. Other model shapes and families do not load it. Target QSA always uses fresh selection. The normal fresh-score and fresh-selector path remains the reference and fallback.

## Reuse condition

The MTP lane owns its QSA indexer weights, pooled-key cache, query anchor and selected-ID anchor. Target weights, pools and selections are separate. The hook runs behind the existing fresh QSA selector entry point, so an alternate selector branch that bypasses that entry point remains authoritative.

The first eligible sparse row runs fresh scoring and selection and saves the query and ordered pooled IDs in that draft's private scratch. Reuse is allowed only on the immediately following position in the same proposal, while the completed pool count is unchanged and every BF16 query word matches bit for bit. Any query mismatch, pool growth, position gap or unsupported selector path runs fresh selection. A hit copies the pooled IDs and rebuilds the current causal tail, valid-ID count and sparse metadata. Reuse eligibility is stack-local to the proposal; stale scratch is ignored by the next proposal.

On GPUs with the clustered selector, eager MTP falls back to fresh selection from 128K tokens because that selector has a different tie order. Scored MTP pieces captured as window graphs use the ordinary selector during capture, so exact reuse remains eligible at those contexts when the graph path is active.

Each enabled draft reserves 9,216 extra bytes after its output row: 512 BF16 query words and 2,048 ordered 32-bit IDs. The allocation is charged consistently for owned, carved and paged drafts. Fresh MTP selection remains available by leaving the switch unset or setting it to `0`.

## Selector contract

The CUDA contract compares the fresh selector and exact reuse for one-row Qwen4 shapes from 513 through 262,144 completed pooled blocks. Fixtures cover ties at the top-512 boundary, reversed physical page order, causal-tail changes, bitwise query mismatches, unchanged queries, exact query matches containing distinct NaN payloads, a newly completed pooled block and a deliberately corrupted cached ID control. The cached path must produce byte-identical ordered IDs and metadata to the fresh selector.

These operator contracts do not establish live checkpoint, scheduler, served-output or performance qualification. They also do not cover Qwen3.8 Flash Next or any other model family.

## Qualification

Pin the fresh MTP baseline to the qualified #6281 dependency containing the embedded Qwen4 MTP head (`68b047448c`), and record the exact baseline revision and checkpoint for each run. Verify the current #6546 cache lifetime and #6378 indexer contracts before interpreting results.

Compare fresh MTP (`TF_QWEN4_MTP_QSA_REUSE=0`) with exact reuse (`=1`) using the same build flags, checkpoint, tokenizer, rendered prompt IDs, seed, context, MTP depth, cache state and serving settings; pin the baseline and candidate binaries to their source revisions. Also compare each with drafts disabled. Require identical target logits and target state, plus exact served token sequences for greedy and seeded sampling, across fresh and resumed prefixes, solo and concurrent requests, rejection, rollback, cancellation, reset and lane reuse.

Cover MTP depths 1, 2, 3, 4 and 8 where supported; prose, code, reasoning and long-context retrieval; short contexts and 16K, 64K, 128K, 256K and the maximum admitted capacity, including 1M where supported by the device and checkpoint. Record per-depth acceptance, accepted tokens per verification round, selector latency, total drafter latency, target verification latency, end-to-end decode TPS, TTFT impact, physical VRAM and scratch high-water marks. Use paired prompts and seeds, and retain all pass, fail, skip and unrun cases. Keep exact reuse disabled in configurations where it has no measured end-to-end benefit.

For exact-ID diagnostics, run a separate pass with `TF_QWEN4_MTP_QSA_REUSE=1 TF_QWEN4_MTP_QSA_REUSE_OVERLAP=1`. Each `QSA_MTP_SELECTED_OVERLAP` line reports block overlap and ordered-ID equality against a fresh selector. This path synchronizes, reads back IDs and disables MTP head graphs, so exclude it from selector, drafter and throughput timings.

Step-zero reuse, periodic refresh, drift- or acceptance-based refresh, and partial candidate refresh are unsupported under TensorFold's zero-lossy policy and are not part of #6545.

Keep `TF_QWEN4_MTP_QSA_REUSE` unset or `0` until the exact served-output, lifecycle and performance gates pass.
