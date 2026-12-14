# gfx1201 Flash Next WMMA prompt-tile receipt — 57805d5f2

## Scope

One binary of main at `57805d5f2557c4e60d1a0c56d104637c0ac72e31` ("docs: 1.4.1 release notes", clean tree; the merged gfx12 WMMA tile series from #4687, `0045a6e6d` through `332ab5848`, is in its history), built with Zig 0.17.0 on ROCm 7.2.4 (HIP 7.14.60850, AMD clang 23.0.0git), serving `TensorFold/Qwen3.8-Flash-Next-MLX-oQ2-MTP` at `0a1bf6fa` (checkpoint verified against public Hugging Face metadata in [checkpoints.json](checkpoints.json): 29 files, 0 mismatches).

The battery ran twice on this same binary, once with `TF_HIP_GFX12_WMMA=0` (w0, the dot2 tiles main picks by default) and once with `TF_HIP_GFX12_WMMA=1` (w1, the WMMA affine tiles), the switch exported for every rank and visible in each rank's banner. World 4, one rank per gfx1201 card, one host; decode at `--parallel 4 --context 4096`, cold prefill at `--parallel 1 --context 40960`, all with `--prompt-cache-gib 0`. The comparison axis is the switch state, not a different build or world.

## Cold prefill, `--parallel 1 --context 40960`, median of 3

| tokens | w0 (switch off) | w1 (switch on) | gain |
|---|---|---|---|
| 512 | 1,214 tok/s | 2,038 tok/s | +67.9% |
| 2,048 | 1,593 tok/s | 2,299 tok/s | +44.3% |
| 8,192 | 1,530 tok/s | 2,156 tok/s | +40.9% |
| 32,768 | 1,428 tok/s | 1,981 tok/s | +38.7% |

## Decode, `--parallel 4 --context 4096`

| | w0 | w1 | w0→w1 |
|---|---|---|---|
| bench_openai fibonacci-raw | 128.9 tok/s | 121.6 tok/s | −5.7% |
| bench_openai gpu-chat-no-think | 108.4 tok/s | 113.9 tok/s | +5.1% |
| concurrent code 1 / 4 streams | 130.1 / 259.7 tok/s | 122.0 / 271.7 tok/s | −6.2% / +4.6% |
| concurrent chat 1 / 4 streams | 108.7 / 220.9 tok/s | 113.8 / 244.6 tok/s | +4.7% / +10.7% |

Every `alone` comparison equal (30/30 per battery), every `serial` comparison equal (4/4), zero failed cells, and output hashes identical across repeats within each state — both switch states are fully deterministic.

## Reading

The WMMA tiles are a prefill gain at world 4: +39–68% across the four widths measured, largest at 512 tokens, where the switch-on path gained the most across the engine's own forward drift. The decode cells move in both directions, and for a measured reason: at temperature 0, every greedy reply diverged between the switch states — no cell shares an output hash between w0 and w1 — which is the summation-order rounding this opt-in documents (a greedy reply can take another path after a 1-ULP shift). Decode throughput on diverged text is not an engine-speed comparison, and the cells should be read as reply-content variance, as the PR's own receipt found. Within each state everything repeats exactly.

## Evidence

- [provenance.json](provenance.json): commit, build command and exit, the binary's SHA-256, the switch definition.
- [summary.json](summary.json): every cell of both batteries with medians, gains, equality counts and the divergence record.
- [w0-bench-openai.json](w0-bench-openai.json) / [w1-bench-openai.json](w1-bench-openai.json), [w0-bench-concurrent.json](w0-bench-concurrent.json) / [w1-bench-concurrent.json](w1-bench-concurrent.json): raw bench output, per-repeat throughput and output hashes.
- [w0-prefill.log](w0-prefill.log) / [w1-prefill.log](w1-prefill.log): every prefill repeat and median.
- [prefill-token-arrays.json](prefill-token-arrays.json): the prompt arrays, from this commit's own README, RUNBOOK and CHANGELOG (pool 308,005 tokens), tokenized by the receipt's own `/v1/tokenize`.
- The rank logs (`w0decode-rank0.log` … `w1prefill-rank3.log`) retain each rank's own startup report, including the `TF_HIP_GFX12_WMMA` state in the banner. [provenance.json](provenance.json) records the build: the exact command, the exit code and the binary's SHA-256; [build.log](build.log) is the build's captured output, empty because the build was quiet on success.
- [system.txt](system.txt), [checkpoints.json](checkpoints.json), [SHA256SUMS](SHA256SUMS).

## Notes

- All four cards carried one rank each in every session; the host's display shares no measured card.
- The switch is exactly `0` or `1`; any other value is refused at startup, and it travels to the other ranks with the policy (visible in every rank banner).
- The 512-token width is the tile's own tier; 2,048/8,192/32,768 match the earlier gfx1201 receipts' prefill widths, which used the same pool method (different pool: each receipt tokenizes its own commit's files).
