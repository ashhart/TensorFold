# Four-B70 cold prefill

The official Qwen4 FP8 checkpoint ran at TP=4 with native W8A16 expert projections and Engram. Each server started with `XPU_FLASHNEXT_WARM=1 XPU_CHUNK=64 XPU_CHUNK_SOLO=2048`, `--context 65536 --parallel 4 --prompt-cache-gib 0` and no drafter. Each arm ran a 512-token warm-up, followed by one uncached request per measured length in ascending order. All 256-token continuations matched the original greedy reference and each other. Single observations do not establish a timing confidence interval.

For each prompt length `n`, construct IDs with `[(j * 7919 + n * 17 + 13) % 200000 for j in range(n)]`. Send a streaming completion with temperature 0, seed 1234 and `max_tokens=256`. The client uses `tools/bench_concurrent.py` to time first-token arrival and hash token IDs. The JSON records full timing precision and the matched hashes. Effective prompt throughput is prompt length divided by client-observed TTFT.

| Prompt tokens | Reader parent TTFT | Candidate TTFT | Candidate prompt tok/s |
| ---: | ---: | ---: | ---: |
| 2,048 | 0.659 s | 0.656 s | 3,122 |
| 16,384 | 5.696 s | 5.635 s | 2,908 |
| 32,768 | 11.820 s | 11.262 s | 2,909 |
| 65,152 | 24.843 s | 22.869 s | 2,849 |

## Selection and peer exchange

Build the native server with `-Dxpu-qsa-check-indices=true` and the experimental FP8 reader. Serve the pinned checkpoint on four B70s with `--prompt-cache-gib 0 --context 65536 --parallel 4`. Run `python3 docs/receipts/qwen4-b70-qsa/boundaries.py --url http://127.0.0.1:8080 --model MODEL --chunk 2048`. For the 4,096-row test, use the wide-chunk integration commit recorded in the JSON and set `XPU_CHUNK_SOLO=4096`.

Each case runs twice with different token IDs. The test covers the 255/256/257-row threshold and a full chunk with either one row missing or one extra. The server recomputes counts, flags and ordered selections on all four consumers. The two builds checked 1,426,780,000 and 2,098,688,080 IDs, respectively. The 2,048-row plain build emitted 120 eligible layer assertions and the 4,096-row drafted integration emitted 100. Plain serving reserves the last prompt token for a separate step. Its two additional lengths exercise the 257-row tail and the first row beyond a full chunk. The short and 255-row cases stayed on local selection. The eight output tokens also matched the previous integration runs at all 28 cells.

The standalone `xpu-qsa-exchange-contract` target checks all transferred tile bytes on four devices at both capacities. Run `zig-out/bin/tf-xpu-qsa-exchange-contract`. Swapping the owner tile or dropping the final flag word from a peer copy must produce a mismatch.

## Short-prompt decode control

`tools/perf_receipt.py run` used the standard prompt pack, one mirrored ABBA block, the same four B70s, official FP8 weights and no drafter. Aggregate decode measured 76.927 → 76.641 tok/s, with 0.27% base-to-base variation. The seeded negative control diverged and the greedy token digests matched. Verify the raw receipt with `python3 tools/perf_receipt.py verify docs/receipts/qwen4-b70-qsa/perf-receipt.json --allow-no-speedup`.

The strict PR verifier compares the named base with upstream main and enforces a short-prompt decode gain. When this receipt was captured, main did not yet serve this FP8 checkpoint on Xe2; the base in the receipt is the FP8 reader parent (#6424, now landed on main). On the local checkout the strict check reported:

```text
FAIL perf-receipt (3 error(s))
ERROR: stale base_sha 44066a80f091 != expected merge-base 86ccfdca1087
ERROR: ABBA pair 0 did not beat base in both mirrored arms
ERROR: mean speedup -0.37% does not exceed noise/min floor 0.50%
```
