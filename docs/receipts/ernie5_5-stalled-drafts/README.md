# ERNIE 5.5: a sampled stream's stalled drafts start again

- Source tested: `e68382a4211b9b3cf0b4f0d54a4177bb2b7678fc`, against main `913e2954e00bfe3e3f207bc4a4e678b6d9708ab8`.
- Date: 2026-12-29 (UTC). Grades: served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, this change, this change, main. Each ran the pack once unscored and once recorded.
- Measured: 38.359 tok/s on main and 38.615 on this source, +0.67%, summed over the streams. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- This receipt shows that the tokens of the pack are the same. It does not show a speedup: the second start of this change (38.314 tok/s) does not beat the main start after it (38.373). The change acts only on a sampled stream whose drafts have stalled, and the pack holds none. So the receipt passes `verify` with `--allow-no-speedup`, not in CI's form, which asks for a speedup, and has another name than `perf-receipt.json`. The pull request has the rows where the change acts.
- Record: [standard-pack.json](standard-pack.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify --allow-no-speedup`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 38.344 | 2026-12-29T16:06:16Z | [record-1-main.json](record-1-main.json) |
| 2 | this change | 38.917 | 2026-12-29T16:11:03Z | [record-2-head.json](record-2-head.json) |
| 3 | this change | 38.314 | 2026-12-29T16:15:13Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 38.373 | 2026-12-29T16:19:20Z | [record-4-main.json](record-4-main.json) |
