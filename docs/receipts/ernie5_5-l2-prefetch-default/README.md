# ERNIE 5.5: the per-rank L2 prefetch by default at two ranks on GB10

- Source tested: `6d75d462f7b9d310a8271bb14ba9eb67121664b5`, against main `4f5c627045f0f8cb07f537fc0ab43496af4279a2`. Neither server had `TF_ERNIE55_L2PF` set: main's prefetch is off when it is unset, this source's is on.
- Date: 2026-12-24. Grades: served speed and served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, plain decode, one stream, prompt cache off.
- Order: four fresh starts, one after another: main, default on, default on, main. Each ran the pack once unscored and once recorded.
- Measured: 17.761 tok/s on main and 18.388 with the prefetch on by default, +3.53%. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- Record: [perf-receipt.json](perf-receipt.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 17.702 | 2026-12-24T08:36:14Z | [record-1-main.json](record-1-main.json) |
| 2 | default on | 18.363 | 2026-12-24T08:39:53Z | [record-2-head.json](record-2-head.json) |
| 3 | default on | 18.414 | 2026-12-24T08:43:32Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 17.820 | 2026-12-24T08:47:12Z | [record-4-main.json](record-4-main.json) |
