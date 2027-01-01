# Qwen4 Metal: shared UTQ input rotations and staged BF16 prefill rows

Date: 2026-12-31
Base: `d7d1a71c763586b3e454f8a4c2328ef84cf2de4c`
Head: `8b04a85f62d86f61eebb6c2b19571efa8a4e8079`
Grade: `kernel_contract`, `served_exactness`, `served_speed`

Checkpoint: `swbiggart/Qwen4-35B-A3B-UTQ-3.92bpw-16G@e05050f1d124a7907b26663fcfa82a7b43cf4ef1`.
M5 Ultra: 80 GPU cores, 512 GiB unified memory, macOS 27.2. Zig 0.17.0, Xcode 27.3 (`27C47`).
Runs alternate `base`, `head`, `head`, `base` with `0.00M` swap before and after every round.
**Every token hash is equal on base and head.**

## Time to the first token of a cold prompt, no drafter

Measured with `prompt-m5-ultra.json` (`--no-drafts --prompt-cache-gib 0 --parallel 1 --context 16384 --no-thinking --temperature 0`, exact 2,048- and 8,192-token prompts, 16 generated tokens).

| Prompt tokens | Base TTFT | Head TTFT | TTFT change | Base prefill | Head prefill | Prefill change |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 1.024 s | 0.918 s | **-10.40 %** | 1,999.31 tok/s | 2,231.45 tok/s | **+11.61 %** |
| 8,192 | 4.137 s | 3.704 s | **-10.46 %** | 1,980.34 tok/s | 2,211.76 tok/s | **+11.69 %** |

Binary SHA-256: base `0ffdfecd28969026e3e7acfdc79a2297e25085cdc32c30be3a0a2709f57c7f83`, head `7a4aabe4433026de30550d3c226e26634d271d23bfcde03c7f2a7dc0cc2ac662`.
Token SHA-256 (equal across all 4 ABBA rounds):
- 2,048 tokens: `3a3cfc361c39ea71c91262f03b885e896f3b99c62aec8447381bde92a2a0d788`
- 8,192 tokens: `91718366c117528dea91a62d9c2ad3caa2a39915fca18c17572aa995784fb653`

## One request decode check, `decode-m5-ultra.json`

Measured with `tools/perf_receipt.py run` (no drafter, ABBA order `base,head,head,base`, receipt hash `9cb43c1a05c8cb2e28924b271de9da2bc05ef926ad32d14719e4e3cf8f4b1209`, exactness hash `3545d1127468a87004dec68fc709fdde36d78cd6cc91c2ddc9ef0b9361bb050f`). All four non-skipped prompts matched (`token_equal: true`) and the seeded negative control diverged (`diverged: true`).

| Base mean | Head mean | Change | Noise, base against base |
|---:|---:|---:|---:|
| 110.852 tok/s | 111.202 tok/s | **+0.32 %** | 0.223 % |

## Kernel contracts and 0-ULP checks

- `tf-kernel-contract` on Apple M5 Ultra: 7 kernels passed gates 1-4 (0 fail, 0 known findings), 3 planted controls red as planted (0 missed), 23 selected registered Metal launches passed M1-M5 limits with 0 problems.
- Exactness suite (`metal_utq_kernels_gpu`): 2,499,032/2,499,032 BF16 words matched (`max_abs_diff == 0.0`, 0 ULP) across 132 shapes with 2,884 planted 1-bit faults caught.
- Fixture verification: 23 tensors, 32 expert slices, 1,055 L2 outputs 0-ULP against strided reference (max L2 abs err `2.256e-3`).
- Swap usage stayed `0.00M` throughout all checks and receipt rounds.

Rebase note: measured at byte-identical code commit `8b04a85f62d86f61eebb6c2b19571efa8a4e8079` against `d7d1a71c763586b3e454f8a4c2328ef84cf2de4c` prior to `CHANGELOG.md`-only rebases onto `a9dce22ffeba1167578f51e1d14881fe5e904e0f` and the test-only commit (`zig/qwen4_utq_overlap_host.zig`, `zig/src/metal/utq/dense.zig`, `zig/tests/contract/metal_utq_edges_gpu.zig`); this PR's Qwen4 UTQ serving code, kernels, and receipt JSONs are unchanged vs `8b04a85f62d86f61eebb6c2b19571efa8a4e8079`.
