# GGUF CPU engine: attention in vector lanes

- Source tested: `e97675f049b7da9033521ed18190f515e7c5bbee`, against main `8940a5756e10211f59e94b104d6dcbbda04adddc`.
- Date: 2026-12-26. Grades: host timing, served speed and served exactness.
- Setup: `bartowski/SmolLM2-135M-Instruct-GGUF` at revision `09816acd5d99df7be770d85ea30822623dab342c`, Zig 0.17.0, `-Dcpu=baseline`, one stream, prompt cache off, on hosted Ubuntu 24.04 machines.

One token by the number of tokens already held, Q8_0, in milliseconds: the median of eight runs a side in four main, branch, branch, main blocks, from `zig/src/core/gguf_forward_bench.zig`. The logits' bits are equal in every run. The last three columns put the open projection change, #12022, in both builds.

| CPU | Tokens held | Main | Branch | | Main with #12022 | Branch with #12022 | |
|---|---:|---:|---:|---:|---:|---:|---:|
| AMD EPYC 9V45 | 0 | 127.9 | 127.9 | 1.00x | 41.3 | 40.8 | 1.01x |
| AMD EPYC 9V45 | 512 | 143.4 | 133.5 | 1.07x | 56.1 | 46.5 | 1.20x |
| AMD EPYC 9V45 | 1,024 | 158.9 | 138.5 | 1.15x | 72.4 | 52.3 | 1.39x |
| AMD EPYC 9V45 | 2,048 | 187.2 | 149.5 | 1.25x | 102.6 | 65.4 | 1.57x |
| AMD EPYC 9V45 | 4,000 | 246.2 | 178.5 | 1.38x | 162.4 | 90.6 | 1.79x |
| Arm Neoverse-N2 | 0 | 142.7 | 142.8 | 1.00x | 68.1 | 67.8 | 1.00x |
| Arm Neoverse-N2 | 512 | 167.3 | 153.2 | 1.09x | 92.7 | 78.1 | 1.19x |
| Arm Neoverse-N2 | 1,024 | 190.9 | 162.2 | 1.18x | 115.7 | 87.1 | 1.33x |
| Arm Neoverse-N2 | 2,048 | 242.3 | 185.4 | 1.31x | 166.6 | 110.2 | 1.51x |
| Arm Neoverse-N2 | 4,000 | 340.2 | 220.3 | 1.54x | 263.4 | 144.9 | 1.82x |

Served, a 1,200-token prompt and 128 output tokens, Q8_0. The last two columns are the whole pack's gain and main against itself.

| CPU | Main tok/s | Branch tok/s | Decode | Main TTFT | Branch TTFT | Pack | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| AMD EPYC 9V45 | 7.43 | 9.81 | 1.32x | 106.9 s | 91.4 s | 16.5% | 6.7% |
| Arm Neoverse-N2 | 4.98 | 5.96 | 1.20x | 170.0 s | 151.3 s | 13.4% | 0.3% |

- Records: [long-prompt-x86_64.json](long-prompt-x86_64.json) and [long-prompt-aarch64.json](long-prompt-aarch64.json), written by `tools/perf_receipt.py` with [long-prompt-pack.json](long-prompt-pack.json). `verify` needs the same `--pack`, and Python 3.12 or later as in CI: 3.11 rounds the Neoverse-N2 mean the other way.
- The challenge pack holds at most 198 tokens, where attention is a small share. Its gain is 2.2% on the Neoverse-N2, in [perf-receipt-aarch64.json](perf-receipt-aarch64.json). On the EPYC it is 2.8% against 3.3% noise, so [challenge-x86_64.json](challenge-x86_64.json) shows equal tokens and no proven speedup.
- Exactness: the token hashes of every prompt run are the same on both builds. The challenge pack's logprobs prompt is skipped, because this engine does not serve logprobs.
