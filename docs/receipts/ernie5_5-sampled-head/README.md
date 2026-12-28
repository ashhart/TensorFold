# ERNIE 5.5: a sampled verify window's head on each rank's half of the vocabulary

- Source tested: `fc25685077d1bbe7d3894a2d0a538e2cb9a32cca`, against main `3c7816fe140d8d5eadf6de52c89e0dba78fb4158`.
- Date: 2026-12-28 (UTC). Grades: served speed, exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, split head, split head, main. Each ran the pack once unscored and once recorded.
- Measured: 38.193 tok/s on main and 38.842 on this source, +1.70%, summed over the streams. Main's own two starts differ by 1.31%. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- One of the four prompts is sampled and three are greedy, and only the sampled stream's windows change. The pull request has the rows with every stream sampled.
- Record: [perf-receipt.json](perf-receipt.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 37.944 | 2026-12-28T03:15:19Z | [record-1-main.json](record-1-main.json) |
| 2 | split head | 38.881 | 2026-12-28T03:19:00Z | [record-2-head.json](record-2-head.json) |
| 3 | split head | 38.804 | 2026-12-28T03:22:37Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 38.443 | 2026-12-28T03:26:14Z | [record-4-main.json](record-4-main.json) |
