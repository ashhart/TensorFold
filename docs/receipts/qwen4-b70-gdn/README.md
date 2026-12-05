# Four-B70 cold prefill

The official Qwen4 FP8 checkpoint ran at TP=4 with native W8A16 expert projections and Engram. Each server started with `XPU_FLASHNEXT_WARM=1 XPU_CHUNK=64 XPU_CHUNK_SOLO=2048`, `--context 65536 --parallel 4 --prompt-cache-gib 0` and no drafter. Each arm ran a 512-token warm-up, followed by one uncached request per measured length in ascending order. All 256-token continuations matched the original greedy reference and each other. Single observations do not establish a timing confidence interval.

For each prompt length `n`, construct IDs with `[(j * 7919 + n * 17 + 13) % 200000 for j in range(n)]`. Send a streaming completion with temperature 0, seed 1234 and `max_tokens=256`. The client uses `tools/bench_concurrent.py` to time first-token arrival and hash token IDs. The JSON records full timing precision and the matched hashes. Effective prompt throughput is prompt length divided by client-observed TTFT.

| Prompt tokens | Reader parent TTFT | Candidate TTFT | Candidate prompt tok/s |
| ---: | ---: | ---: | ---: |
| 2,048 | 0.659 s | 0.661 s | 3,098 |
| 16,384 | 5.696 s | 5.192 s | 3,155 |
| 32,768 | 11.820 s | 10.791 s | 3,037 |
| 65,152 | 24.843 s | 22.848 s | 2,851 |

## Short-prompt decode control

`tools/perf_receipt.py run` used the standard prompt pack, one mirrored ABBA block, the same four B70s, official FP8 weights and no drafter. Aggregate decode measured 76.724 → 77.551 tok/s, with 0.14% base-to-base variation. The seeded negative control diverged and the greedy token digests matched. Verify the raw receipt with `python3 tools/perf_receipt.py verify docs/receipts/qwen4-b70-gdn/perf-receipt.json --allow-no-speedup`.

The strict PR verifier compares the named base with upstream main and enforces a short-prompt decode gain. Main cannot yet serve this FP8 checkpoint on Xe2. The base in the receipt is the FP8 reader parent. On the local checkout the strict check reported:

```text
FAIL perf-receipt (1 error(s))
ERROR: stale base_sha 44066a80f091 != expected merge-base 86ccfdca1087
```
