# ERNIE 5.5: HCA's attention and its sink merge in one launch, to each row's last tile, on two GB10s

- Source tested: `670e939ff7c924a90455f715a59f3b172fad7021` against main `280db243dda97ab5b34641ae2db30e8b9a73b49c`. The decode-only starts ran the same change on another base: `5d456adf3a` on `48de782c50`.
- Setup: Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8@cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 routed experts, the rest baidu/ERNIE-5.5-Flash-Preview@ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe, two GB10s at TP=2 over RoCE, prompt cache off.
- Order of both receipts: four fresh starts, one after another: main, this change, this change, main, one recorded round of each pack a start.

| file | what it shows |
|---|---|
| [cold-prompts.json](cold-prompts.json) | time to first token of cold prompts of 256 to 32,000 tokens and four prompts at once, two starts a build, and two with `--drafter` |
| [long-prompt-receipt.json](long-prompt-receipt.json) | three cold prompts of about 2,000 tokens: +3.07%, 11.840 to 12.204 tok/s, base-against-base noise 0.28%, identical tokens; it verifies as a speedup |
| [long-prompt-pack.json](long-prompt-pack.json) | the prompts of that receipt, for `tools/perf_receipt.py verify --pack` |
| [perf-receipt.json](perf-receipt.json) | the standard pack: +1.24%, 19.118 to 19.354 tok/s, base-against-base noise 0.09%, identical tokens; it verifies as a speedup |
| [decode-starts.json](decode-starts.json) | one stream, four streams and the first token of two short prompts, over 16 decode-only starts without the change and 16 with it, then two starts a build after cold prompts and two with `--drafter`; identical tokens |
| [gpu-tests.txt](gpu-tests.txt) | the CUDA kernel and layer tests of this change on one GB10 |
| [drafted-vs-plain.json](drafted-vs-plain.json) | 11 prompts of 511 to 32,001 tokens, drafted and with `"draft": false`: equal tokens on two starts of each build and between the builds |
