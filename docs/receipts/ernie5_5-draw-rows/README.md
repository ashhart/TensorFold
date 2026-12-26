# ERNIE 5.5: a sampled window's rows drawn at the same time

- Source tested: `ba92dd1b4cd7b0baba63cabd2bfcfef2b71aab8e`, against main `295d2272fb7dd397832da7b1c8ac645e5692395a`.
- Date: 2026-12-25 (UTC). Grades: served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, drawn at once, drawn at once, main. Each ran the pack once unscored and once recorded.
- Measured: 38.263 tok/s on main and 38.189 on this source, −0.20%, summed over the streams. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- This receipt shows that the pack moves by less than main's own two starts differ (0.43%) and that its tokens are the same. The pack sends `top_k` 20 with every sampled prompt, and the change acts only when `top_k` is off. So it passes `verify` with `--allow-no-speedup`, not in CI's form, which asks for a speedup, and has another name than `perf-receipt.json`. The pull request has the rows where the change acts.
- Record: [standard-pack.json](standard-pack.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify --allow-no-speedup`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 38.345 | 2026-12-25T15:13:30Z | [record-1-main.json](record-1-main.json) |
| 2 | drawn at once | 37.770 | 2026-12-25T15:17:11Z | [record-2-head.json](record-2-head.json) |
| 3 | drawn at once | 38.607 | 2026-12-25T15:20:45Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 38.182 | 2026-12-25T15:24:21Z | [record-4-main.json](record-4-main.json) |
