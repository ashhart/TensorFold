# ERNIE 5.5: 32-row A8 expert tiles for prompt chunks of 64 rows and more, at two ranks on GB10

- Source tested: `61898f850c235e0158a896aaf8e948b2034677a8`, against main `1266a8ad112e42c1b0e622e6420737334293f8d1`.
- Setup: `Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8@cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 routed experts, the rest baidu/ERNIE-5.5-Flash-Preview@ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, two GB10s at TP=2 over RoCE, prompt cache off except for the resumed prompts.
- Order of both receipts: four fresh starts, one after another: main, this change, this change, main, one recorded round of each pack a start.

| file | what it shows |
|---|---|
| [prompt-2k-receipt.json](prompt-2k-receipt.json) | the claim: three cold prompts of about 2,000 tokens, +3.46%, 10.904 to 11.281 tok/s, base-against-base noise 0.04%, identical tokens |
| [prompt-2k-pack.json](prompt-2k-pack.json) | the prompts of that receipt, for `tools/perf_receipt.py verify --pack` |
| [author-perf-receipt.json](author-perf-receipt.json) | the control: the standard pack, +0.07%, 18.124 to 18.137 tok/s, base-against-base noise 0.73%, identical tokens. Its prompts have 31 to 54 tokens and never reach the 32-row tiles, so this is no claim |
| [gpu-tests.txt](gpu-tests.txt) | one GB10: `ernie-tfq6-a8-tile` twice (every output equal byte for byte at 17 row counts, three planted faults caught, the 32-row tiles faster from 64 rows on) and ERNIE's other GPU tests |
| [drafted-vs-plain.json](drafted-vs-plain.json) | 11 prompts of 2,047 to 32,000 tokens, drafted and with `"draft": false`: equal tokens on both builds and between them |
| [resumed-vs-cold.json](resumed-vs-cold.json) | two prompts resumed from the prompt cache equal the same prompts cold |
| [decode-starts.json](decode-starts.json) | one-stream decode over 16 plain and 12 `--drafter` starts, at `ecf2c6ab8f`, the commit before the two-rank condition was put back |

- One rank does not load these kernels and keeps the 16-row tiles.
