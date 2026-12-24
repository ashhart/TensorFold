# ERNIE 5.5: the per-rank L2 prefetch (`TF_ERNIE55_L2PF=1`) at two ranks on GB10

- Source tested: `cabad927b48ea6233ae31fc1d065810ae47630ff`, against main `bf958f4bc28eb617b140b025bc8c24ab12c93249`.
- Date: 2026-12-23. Grades: served speed and served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, plain decode, one stream, prompt cache off.
- Order: four fresh starts, one after another: main, prefetch, prefetch, main. Each ran the pack once unscored and once recorded.
- Measured: 17.619 tok/s on main and 18.499 with the prefetch, +4.99%. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- Record: [perf-receipt.json](perf-receipt.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify`. Its rank groups `tp2-1` and `tp2-2` are the first and second launch of each build on the same two machines.

| run | build | tok/s | recorded (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 17.564 | 2026-12-23T03:51:26Z | [record-1-main.json](record-1-main.json) |
| 2 | prefetch | 18.444 | 2026-12-23T03:54:55Z | [record-2-head.json](record-2-head.json) |
| 3 | prefetch | 18.555 | 2026-12-23T03:58:25Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 17.675 | 2026-12-23T04:01:56Z | [record-4-main.json](record-4-main.json) |

- At the source tested, the prefetch was off unless `TF_ERNIE55_L2PF=1`.
