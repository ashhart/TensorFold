# ERNIE 5.5: mHC on each rank's own prompt rows, on two GB10s

- Source tested: `7f6b75120df74985a048cdf116895878e75015f4`, against main `62ad8f2b858501d82325ce4e331ad412e6739cfb`.
- Setup: Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8@cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 routed experts, the rest baidu/ERNIE-5.5-Flash-Preview@ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe, two GB10s at TP=2 over RoCE, prompt cache off except for the resumed prompts.
- Order of both receipts: four fresh starts, one after another: main, this change, this change, main, one recorded round of each pack a start.

| file | what it shows |
|---|---|
| [long-prompt-receipt.json](long-prompt-receipt.json) | the claim: three cold prompts of about 2,000 tokens, +1.76%, 11.590 to 11.794 tok/s, base-against-base noise 1.03%, identical tokens. Its tok/s also counts the tokens each prompt decodes, which this change does not reach |
| [long-prompt-pack.json](long-prompt-pack.json) | the prompts of that receipt, for `tools/perf_receipt.py verify --pack` |
| [author-perf-receipt.json](author-perf-receipt.json) | the control: the standard pack, -0.26%, 19.021 to 18.972 tok/s, base-against-base noise 1.41%, identical tokens. Its prompts are shorter than 512 tokens and never split, so there is no gain to claim: it verifies with `--allow-no-speedup` |
| [gpu-tests.txt](gpu-tests.txt) | one GB10: `ernie5_5-mhc-rows` gives mHC's rows of 2, 3 and 4 ranks byte for byte as the whole chunk has them, at six row counts, and catches its planted fault; then ERNIE's other GPU tests |
| [prompt-logprobs.json](prompt-logprobs.json) | the log-probabilities of every prompt row at 2,000, 2,001 and 4,609 tokens: one hash a prompt over two starts of each build |
| [drafted-vs-plain.json](drafted-vs-plain.json) | 11 prompts of 511 to 32,001 tokens, drafted and with `"draft": false`: equal tokens on two starts of each build and between the builds |
| [resumed-vs-cold.json](resumed-vs-cold.json) | two prompts of 11,352 tokens, resumed from the prompt cache at token 6,980, equal the same prompts cold on the other build |
| [decode-starts.json](decode-starts.json) | decode, which this change does not reach: one stream over 8 starts a build (two of them after cold prompts), with `--drafter` over 4, sampled with 12 seeds a prompt, and with the release's own experts over 4 |
| [decode-around-a-long-prompt.json](decode-around-a-long-prompt.json) | the same decode before and after a cold 32,000-token prompt inside one server, over 4 starts a build |
