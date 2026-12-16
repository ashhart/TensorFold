# Flash Next Metal DFlash2 on a 32 GiB M6

This is the single-stream text evaluation for [#1484](https://github.com/ashhart/TensorFold/issues/1484). Flash Next uses SSD-backed experts and PLE, an 8,192-token context, a 4 GiB expert pool, and no prompt cache.

The measured implementation snapshot is `c665581633b29e8652dc0507842b0968fc9540a9` on base `5c5e15f512403b0e5e512d58bbf3b2e985246a9a`. The code was later rebased for review. All arms used the same measurement binary (SHA-256 `bfda529f2ce08182acd1a5682c7b12bd41d8ba658bc7353bc3a44fff2aa5e30a`), Zig 0.17.0, Metal compiler 32023.922, and macOS 27.2.1 build 26B7131. The target is `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP@2b170fa6309d5d1ee380b35636075fac7945f286`. The drafter is `incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744e85c17364dcc54a6a420af7135d4c7f6` (Apache-2.0).

| 64-token reply | BF16 DFlash2 | Built-in MTP and copy drafts |
| --- | ---: | ---: |
| Prose decode | 1.90 tok/s | 5.82 tok/s |
| Code decode | 4.82 tok/s | 5.13 tok/s |
| Lifetime peak physical footprint | 17.59 GiB | 15.84 GiB |

Each prompt had a plain request and two draft-enabled requests per arm. The SSD policy selected a zero-depth round plan once per prompt in the MTP arm. The MTP speed cells use the one active draft run for each prompt. The BF16 cells use the median of two active draft runs. Every reply token ID matched the corresponding plain request across both arms. The full token arrays and acceptance counters are in [comparison results](comparison).

The default Q4 drafter also matched plain decode for 32-token prose and code replies and an eight-token reply to a 2,828-token prompt. DFlash2 accepted six of 21 proposals in the latter cell, which exceeds its 2,048-row window. The Q4 process peaked at 17.06 GiB. See [Q4 results](q4-and-ring). These shorter runs have different workloads from the 64-token comparison.

To rerun, supply the binary and the two pinned checkpoint directories. The script starts one loopback server at a time.

```sh
python3 bench.py "$SERVER" comparison-rerun bf16 mtp --model "$TARGET" --drafter "$DRAFTER" --tokens 64 --reps 2
python3 compare.py comparison-rerun
python3 bench.py "$SERVER" q4-rerun q4 --model "$TARGET" --drafter "$DRAFTER" --tokens 32 --reps 1 --long
python3 compare.py q4-rerun
```
