# Flash Next SSD acceleration on a 32 GiB Mac (draft receipt)

This compares `a7c58712d5dc7460a3435ae08e49681db2d8352d` (main) with
`e396771fb4527e3f2a9afa7287572d73c06655a1` (SSD acceleration) on an Apple M6 (Mac18,1),
32 GiB unified memory, macOS 27.2.1 (26B7131), Zig 0.17.0 and Xcode 27.2.
The checkpoint was `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` at
`2b170fa6309d5d1ee380b35636075fac7945f286` (MLX affine 4-bit, group 32, MTP).
The exact binary hashes are in [data.json.gz](data.json.gz).

Both servers used `--ssd-experts 4 --ple-on-ssd --context 65536 --parallel 1 --prompt-cache-gib 0`.
Each had one warmup request, then two runs of the same 16,384-token prompt with 32 output tokens
and two runs of the same 23-token prompt with 256 output tokens. Sampling was greedy, EOS was ignored,
and all requests had zero cached prompt tokens. Runs were grouped by binary (main first, branch second).
All reported values below are medians of two runs; the individual values and every output token ID are in
[data.json.gz](data.json.gz), and both exact input token arrays are in [prompts.json.gz](prompts.json.gz).
Run `python3 docs/receipts/flashnext-ssd-3667/compare.py` to verify the hashes and token equality.

| Request | Main wall | Branch wall | Main phase speed | Branch phase speed | Output IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| 16,384 prompt → 32 output | 60.69 s | 53.71 s | 316.20 prefill tok/s | 347.66 prefill tok/s | 32/32 equal |
| 23 prompt → 256 output | 80.36 s | 44.37 s | 3.29 decode tok/s | 6.08 decode tok/s | 256/256 equal |

Main and branch also returned the same output IDs across both repetitions of each request.
This is a two-run, one-stream comparison on one M6 with a warm filesystem. Runs were not alternated by binary.
It does not establish resident-versus-SSD equality, drafted-versus-plain equality, concurrent or resumed equality,
sampling behavior, 2K/8K/32K/64K cold prefill coverage, or performance on M1–M5 and other RAM classes.
The original server was restored and passed its health check after the comparison.
