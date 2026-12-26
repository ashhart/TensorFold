# ERNIE 5.5: verify windows share each layer's feed-forward pass at two ranks

- Source tested: `39ce0f381cc7e517575b233bb65848ffc816996d`, against main `8390af6983800869e72ead1becf2c908f8f7f932`. Neither server had `TF_ERNIE55_BATCH_FFN` set: this source shares the pass when it is unset, main has no such setting.
- Date: 2026-12-25 (UTC). Grades: served speed and served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, its bundled draft on, four streams at once, prompt cache off.
- Order: four fresh starts, one after another: main, shared FFN, shared FFN, main. Each ran the pack once unscored and once recorded. Before run 1, three servers of main timed their verify windows slowly at start-up: 72, 79 and 56 ms for one row and 104, 85 and 111 ms for eight, against the usual 57 and 87. Each was stopped before any request and started again. While the server of run 1 was still loading its weights, I set `vm.compaction_proactiveness` from its default 20 to 0 on both machines, because the kernel's memory compaction had been running during such starts; it was 0 for every timing and every round recorded here.
- Measured: 34.711 tok/s on main and 38.841 with the shared pass, +11.90%, summed over the streams. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- Record: [perf-receipt.json](perf-receipt.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify`.

| run | build | tok/s | round started (UTC) | file |
|---|---|---:|---|---|
| 1 | main | 34.625 | 2026-12-25T01:44:38Z | [record-1-main.json](record-1-main.json) |
| 2 | shared FFN | 39.010 | 2026-12-25T01:48:15Z | [record-2-head.json](record-2-head.json) |
| 3 | shared FFN | 38.673 | 2026-12-25T01:51:49Z | [record-3-head.json](record-3-head.json) |
| 4 | main | 34.797 | 2026-12-25T01:55:17Z | [record-4-main.json](record-4-main.json) |
