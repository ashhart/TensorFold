# ERNIE 5.5: the per-rank L2 prefetch (`TF_ERNIE55_L2PF=1`) at two ranks on GB10

- Source tested: `cabad927b48ea6233ae31fc1d065810ae47630ff`, against main `bf958f4bc28eb617b140b025bc8c24ab12c93249`.
- Date: 2026-12-22. Grades: served speed and served exactness.
- Setup: `baidu/ERNIE-5.5-Flash-Preview` at revision `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, plain decode, one stream, prompt cache off.
- Measured, one launch of each build: 17.621 tok/s on main and 18.493 with the prefetch, +4.95%. The token hashes of the four prompts run are the same on both; the pack's logprobs prompt is skipped, because this model does not serve logprobs.
- Record: [perf-receipt.json](perf-receipt.json), written by `tools/perf_receipt_multi.py` and checked by `tools/perf_receipt.py verify`.
- The prefetch is off unless `TF_ERNIE55_L2PF=1`.
