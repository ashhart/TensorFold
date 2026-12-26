# ERNIE 5.5: prompt chunks of an odd number of rows, split between two ranks on GB10

- Source tested: `24f200844fdd3ed0eb3b1eca1cd379c0086f4f56`, against main `ef3327e0a00bb67b7f8356c7dd101c41f3eb3a74`.
- Setup: Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8@cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 routed experts, the rest baidu/ERNIE-5.5-Flash-Preview@ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe, two GB10s at TP=2 over RoCE, prompt cache off except for the resumed prompts.
- Order of both receipts: four fresh starts, one after another: main, this change, this change, main, one recorded round of each pack a start.

| file | what it shows |
|---|---|
| [odd-prompt-receipt.json](odd-prompt-receipt.json) | the claim: three cold prompts of about 2,000 tokens, each an odd count, +5.57%, 10.782 to 11.383 tok/s, base-against-base noise 0.27%, identical tokens |
| [odd-prompt-pack.json](odd-prompt-pack.json) | the prompts of that receipt, for `tools/perf_receipt.py verify --pack` |
| [author-perf-receipt.json](author-perf-receipt.json) | the control: the standard pack, +0.81%, 18.749 to 18.900 tok/s, base-against-base noise 0.23%, identical tokens. Its prompts are shorter than 512 tokens and never split, so this is no claim |
| [gpu-tests.txt](gpu-tests.txt) | one GB10: `ernie5_5-moe-rows` (seven row counts, 513 and 2,001 among them, with NaN in the padding row) and `ernie5_5-hca-rows` (1,024, 2,001 and 2,048 rows) give every output byte for byte as the whole chunk does and catch their planted faults; then ERNIE's other GPU tests |
| [drafted-vs-plain.json](drafted-vs-plain.json) | 11 prompts of 511 to 32,001 tokens, drafted and with `"draft": false`: equal tokens on both builds and between them |
| [resumed-vs-cold.json](resumed-vs-cold.json) | two prompts resumed from the prompt cache equal the same prompts cold; what is left to run ends in an odd chunk of 903 and 921 rows |
| [decode-starts.json](decode-starts.json) | one-stream decode over six starts a build, which this change does not reach |
