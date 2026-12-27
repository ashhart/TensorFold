# ERNIE 5.5: a verify window reads each index key once

- Source tested: `d5fdd58fdd1e06d20b97923ddd72646696745425`, against main `50c9aaee6d605f2bf96a44a6608e1b853e1eb86d`.
- Date: 2026-12-27 (UTC). Grades: served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, keys read once, keys read once, main. Each ran the pack once unscored and once recorded.
- Measured: 38.198 tok/s on main and 38.390 on this source, +0.50%, summed over the streams. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- This receipt shows that the pack moves by less than main's own two starts differ (1.00%) and that its tokens are the same. The pack's prompts are short, and the change saves time in proportion to the length of the conversation. So it passes `verify` with `--allow-no-speedup`, not in CI's form, which asks for a speedup, and has another name than `perf-receipt.json`. The pull request has the rows where the change acts.
- Record: [standard-pack.json](standard-pack.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify --allow-no-speedup`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 38.008 | 2026-12-27T05:24:02Z | [record-1-main.json](record-1-main.json) |
| 2 | keys read once | 38.381 | 2026-12-27T05:27:44Z | [record-2-head.json](record-2-head.json) |
| 3 | keys read once | 38.398 | 2026-12-27T05:31:22Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 38.389 | 2026-12-27T05:34:59Z | [record-4-main.json](record-4-main.json) |
