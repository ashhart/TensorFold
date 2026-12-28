# ERNIE 5.5: both halves of VHA's heads mixed in one launch on a rank's own prompt rows, on two GB10s

- Source tested: `e23c52cf0a5157839b88dd0264fffc55a8c35ee0` against main `e88bf4eab0e0d7e483479a06fcd3cc510d315e81`. The decode-only starts ran the same change on another base: `48de782c50` on `86e65a574b`.
- Setup: Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8@cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 routed experts, the rest baidu/ERNIE-5.5-Flash-Preview@ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe, two GB10s at TP=2 over RoCE, prompt cache off.
- Order of both receipts: four fresh starts, one after another: main, this change, this change, main, one recorded round of each pack a start.

| file | what it shows |
|---|---|
| [cold-prompts.json](cold-prompts.json) | time to first token of cold prompts of 256 to 32,000 tokens and four prompts at once, two starts a build, and two with `--drafter` |
| [long-prompt-receipt.json](long-prompt-receipt.json) | three cold prompts of about 2,000 tokens: +2.29%, 11.775 to 12.046 tok/s, base-against-base noise 0.69%, identical tokens; it verifies as a speedup |
| [long-prompt-pack.json](long-prompt-pack.json) | the prompts of that receipt, for `tools/perf_receipt.py verify --pack` |
| [author-perf-receipt.json](author-perf-receipt.json) | the control: the standard pack: -0.12%, 19.135 to 19.113 tok/s, base-against-base noise 0.97%, identical tokens; it verifies with `--allow-no-speedup`. Its prompts are shorter than 512 tokens and launch none of the changed kernels, so there is no gain to claim, and it is not named `perf-receipt.json`, which CI checks for a speedup |
| [decode-starts.json](decode-starts.json) | one stream, four streams and the first token of two short prompts, over 24 decode-only starts without the change and 24 with it, then two starts a build after cold prompts and two with `--drafter`; identical tokens |
| [gpu-tests.txt](gpu-tests.txt) | the CUDA kernel and layer tests of this change on one GB10 |
| [drafted-vs-plain.json](drafted-vs-plain.json) | 11 prompts of 511 to 32,001 tokens, drafted and with `"draft": false`: equal tokens on two starts of each build and between the builds |
