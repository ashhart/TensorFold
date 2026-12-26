# ERNIE 5.5: no draft block when a copy is ahead

- Source tested: `424873dca4ed1757646808c2b27833bbd1c05b45`, against main `295d2272fb7dd397832da7b1c8ac645e5692395a`.
- Date: 2026-12-25 (UTC). Grades: served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, copy first, copy first, main. Each ran the pack once unscored and once recorded. One more start of main, before the last run, was thrown away before any round, by a limit set beforehand on the engine's own start-up timing: a window of one row took 76.75 ms there, and 56.0 to 57.7 ms in the four runs.
- Measured: 38.138 tok/s on main and 38.033 on this source, −0.28%, summed over the streams. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- This receipt shows that the pack moves by less than main's own two starts differ (0.29%) and that its tokens are the same. The change reaches one stream at a time, and the pack runs four at once. So it passes `verify` with `--allow-no-speedup`, not in CI's form, which asks for a speedup, and has another name than `perf-receipt.json`. The pull request has the rows where the change acts.
- Record: [standard-pack.json](standard-pack.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify --allow-no-speedup`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 38.194 | 2026-12-25T22:03:43Z | [record-1-main.json](record-1-main.json) |
| 2 | copy first | 38.061 | 2026-12-25T22:07:24Z | [record-2-head.json](record-2-head.json) |
| 3 | copy first | 38.005 | 2026-12-25T22:10:58Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 38.082 | 2026-12-25T22:17:56Z | [record-4-main.json](record-4-main.json) |
