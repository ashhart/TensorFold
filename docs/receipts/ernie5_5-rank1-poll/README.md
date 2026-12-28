# ERNIE 5.5: rank 1 polls for rank 0's next call before it sleeps, on two GB10s

- Source tested: `86e65a574bde6c4596f109e94015e131d2632917`, and `af434188f9becc5829bbdcf50689b7e948901d1b` for the two receipts (it adds host tests and moves two settings into small functions), against main `64d43517b943155bbf6179c7a5dfea86abac8bc9`.
- Setup: Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8@cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 routed experts, the rest baidu/ERNIE-5.5-Flash-Preview@ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe, two GB10s at TP=2 over RoCE, prompt cache off.
- Order of both receipts: four fresh starts, one after another: main, this change, this change, main, one recorded round of each pack a start.

| file | what it shows |
|---|---|
| [decode-starts.json](decode-starts.json) | the claim: one stream and four over 6 decode-only starts of main and 8 of this change, then two starts a build after cold prompts, two with `--drafter`, and the four starts of the receipts; identical tokens |
| [perf-receipt.json](perf-receipt.json) | the standard pack, +1.15%, 18.895 to 19.112 tok/s, base-against-base noise 0.45%, identical tokens; it verifies as a speedup |
| [long-prompt-receipt.json](long-prompt-receipt.json) | three cold prompts of about 2,000 tokens, whose replies this change reaches and whose prompts it does not: +0.49%, 11.793 to 11.851 tok/s, base-against-base noise 0.08%, identical tokens; it verifies with `--allow-no-speedup`, because the gain is under the tool's floor of 0.5% |
| [long-prompt-pack.json](long-prompt-pack.json) | the prompts of that receipt, for `tools/perf_receipt.py verify --pack` |
| [drafted-vs-plain.json](drafted-vs-plain.json) | 11 prompts of 511 to 32,001 tokens, drafted and with `"draft": false`: equal tokens on two starts of each build and between the builds |
| [rank-1-wait.json](rank-1-wait.json) | why: six profiled starts before this change, rank 1's gap between two calls against the time per token |
| [cpu.json](cpu.json) | the cost: the CPU of each rank's server while a request decodes and with no request |
