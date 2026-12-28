# ERNIE 5.5: a due probe after a grant of none keeps its drafts

- Source tested: `afddb36c58ddfeee2da5b62560addcffc4b0d9ac`, against main `295d2272fb7dd397832da7b1c8ac645e5692395a`.
- Date: 2026-12-27 (UTC). Grades: served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, probe kept, probe kept, main. Each ran the pack once unscored and once recorded.
- Measured: 38.238 tok/s on main and 38.047 on this source, −0.50%, summed over the streams. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- This receipt shows that the pack moves by less than main's own two starts differ (0.58%) and that its tokens are the same. The change acts only in the rounds where a stream that was granted no drafts is due a probe. So it passes `verify` with `--allow-no-speedup`, not in CI's form, which asks for a speedup, and has another name than `perf-receipt.json`. The pull request has the rows where the change acts.
- Record: [standard-pack.json](standard-pack.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify --allow-no-speedup`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 38.127 | 2026-12-27T11:00:04Z | [record-1-main.json](record-1-main.json) |
| 2 | probe kept | 38.394 | 2026-12-27T11:03:41Z | [record-2-head.json](record-2-head.json) |
| 3 | probe kept | 37.700 | 2026-12-27T11:07:15Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 38.350 | 2026-12-27T11:10:51Z | [record-4-main.json](record-4-main.json) |
