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

The strict PR verifier compares the named base with upstream main and enforces a short-prompt decode gain. When this receipt was captured, main did not yet serve this FP8 checkpoint on Xe2; the base in the receipt is the FP8 reader parent (#6424, now landed on main). On the local checkout the strict check reported:

```text
FAIL perf-receipt (1 error(s))
ERROR: stale base_sha 44066a80f091 != expected merge-base 86ccfdca1087
```

## Model-free rank geometry and state aliasing

The replacement contract runs 1, 17, 64, 1,024, 2,048 and 4,096 rows for both rank geometries (8V/4QK and 16V/8QK per rank). At each shape the existing and candidate kernels first use separate input/output state. Each kernel also runs from the same initial state with the input and output state pointers aliased. The test compares every output and final-state byte against the separate-buffer original. The 4,096-row cell tests the kernel directly; the production prefill limit stays at 2,048.

On BMG-G31 (0xe223) all 12 shapes matched and the old-grid control failed at 1×8×4, byte 128. The full XPU contract passed 28/28 kernel gates, 17/17 planted failures detected and zero launch-limit findings. Exit 0.

[Updated standard prompt pack with logprobs](https://github.com/ashhart/TensorFold/pull/6433#issuecomment-7433282639)

The [64-token served check](next-64.json) used cold prompts of 2,048 and 16,384 IDs. All 64 greedy output IDs matched between the FP8 reader and GDN change at TP=2 and TP=4, and between rank counts. The server reported zero cached tokens on every measured completion.
