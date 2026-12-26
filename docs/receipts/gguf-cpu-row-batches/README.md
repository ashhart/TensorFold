# GGUF CPU engine: affine rows projected sixteen at a time

- Source tested: `5f5366ac3c5ee0167f1f3b386b6b85c6f8ff8314`, against main `c661398aa54f1da50006300198bb4d74b43101cf`.
- Date: 2026-12-26. Grades: served speed and served exactness.
- Setup: `bartowski/SmolLM2-135M-Instruct-GGUF` at revision `09816acd5d99df7be770d85ea30822623dab342c`, `zig build native-cpu` with Zig 0.17.0 and `-Dcpu=baseline`, one stream, prompt cache off, on hosted Ubuntu 24.04 machines.
- Order: main, branch, branch, main, twice, each round on a fresh server.
- Exactness: the token hashes of the four prompts run are the same on both builds. The pack's logprobs prompt is skipped, because this engine does not serve logprobs.

| CPU | Quant | Main tok/s | Branch tok/s | Decode | Main against itself | Main TTFT, 70 tokens | Branch TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| AMD EPYC 7763 | Q4_K_M | 5.93 | 15.39 | 2.60x | 0.32% | 9.34 s | 3.38 s |
| AMD EPYC 7763 | Q8_0 | 6.13 | 13.75 | 2.24x | 0.66% | 8.97 s | 3.91 s |
| Arm Neoverse-N2 | Q4_K_M | 6.57 | 13.33 | 2.03x | 0.06% | 8.41 s | 4.06 s |
| Arm Neoverse-N2 | Q8_0 | 6.76 | 13.60 | 2.01x | 0.03% | 8.10 s | 3.94 s |

Records, written and checked by `tools/perf_receipt.py`: [perf-receipt-q4km-x86_64.json](perf-receipt-q4km-x86_64.json), [perf-receipt-q80-x86_64.json](perf-receipt-q80-x86_64.json), [perf-receipt-q4km-aarch64.json](perf-receipt-q4km-aarch64.json), [perf-receipt-q80-aarch64.json](perf-receipt-q80-aarch64.json).

To check the standalone projection benchmark, build it with Zig 0.17.0 and run a 17-row case (one batch plus a tail):

```sh
zig build-exe -O ReleaseFast -femit-bin=gguf-project-bench zig/src/core/gguf_project_bench.zig
./gguf-project-bench q8_0 17 256 5
```
