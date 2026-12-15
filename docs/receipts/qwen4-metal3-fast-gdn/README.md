# Qwen4 Metal 3 Batched-R1 and Last-Only Fast GDN Receipt (Apple M1 Max)

## Environment

- Base commit: `2ffb478b924bd6136f8602b395d2fff0f21a5d4e`
- Head code commit: `f00fa38531c79ec2d9f2959e13957709f763b2a1`
- Machine / GPU: Apple M1 Max (32-core GPU, `applegpu_g13`, `tensorUnits=false`, 64 GiB unified memory)
- OS / Toolchain: macOS 27.0.1, Xcode 27.2 / Metal Toolchain 27B47, Zig 0.17.0
- Checkpoint: `TensorFold/Qwen4-35B-A3B-TFQ-4.60@ecc9af014a43f7fe9d2774f008dae816544dfce4`
- Serve flags: `--host 127.0.0.1 --context 8192 --parallel 4 --no-update-check` (`--prompt-cache-gib 0` for cold runs; `--prompt-cache-gib 2` for warm-cache runs)

## 1. Kernel-Level Parity and Timing (`NK=16, NV=32`, 30 GPU-timestamp medians)

| Shape (`NK=16, NV=32`) | Legacy `qwen4_gdn_chain` (µs) | `gdn_fast` / `gdn_batch` (µs) | Speedup | Output / Conv / State Bytes | Metal 3 Dispatch |
| --- | ---: | ---: | ---: | --- | --- |
| Single `rows=1` (`last_only=false`) | 35.7 | 41.9 (`step_r1_split`) / 35.8 (`step_r1`) | 0.85× / 0.99× | 0/4096 diff (0-ULP) | Keeps `qwen4_gdn_chain` |
| Single `rows=4` (`last_only=false`) | 40.8 | 60.3 (`step_split`) | 0.68× | 0/16384 diff (0-ULP) | Keeps `qwen4_gdn_chain` |
| Single `rows=16` (`last_only=false`) | 95.7 | 134.6 (`step_split`) | 0.71× | 0/65536 diff (0-ULP) | Keeps `qwen4_gdn_chain` |
| Single `rows=16` (`last_only=true`) | 95.7 | 96.4 (`step_split`) | 0.99× | 0/65536 diff (0-ULP) | `qwen4_gdn_step_split` + `norm_gate_b4` |
| Batched `2 streams × 1 row` | 64.7 | 61.5 (`batch_r1_split`) | 1.05× | 0-ULP identical | `qwen4_gdn_batch_r1_split` + `norm_gate_b4` |
| Batched `4 streams × 1 row` | 96.1 | 82.6 (`batch_r1_split`) | 1.16× | 0/16384 diff (0-ULP) | `qwen4_gdn_batch_r1_split` + `norm_gate_b4` |
| Batched `8 streams × 1 row` | 182.9 | 137.2 (`batch_r1_split`) | 1.33× | 0/32768 diff (0-ULP) | `qwen4_gdn_batch_r1_split` + `norm_gate_b4` |
| Batched `16 streams × 1 row` | 363.1 | 248.6 (`batch_r1_split`) | 1.46× | 0-ULP identical | `qwen4_gdn_batch_r1_split` + `norm_gate_b4` |
| Batched `4 streams × 4 rows` | 120.4 | 133.6 (`step_batch`) | 0.90× | 0/65536 diff (0-ULP) | Keeps `qwen4_gdn_chain` |

## 2. Full-Model `TFQ-4.60` Matched Base vs Head Results

### 4-Stream Concurrent Challenge Pack (`tools/receipt_prompts.json`, `--concurrency 4 --rounds 2`, `"draft": false`)

- `prose_greedy` (`128` tok): base `819af62ba8e2` == head `819af62ba8e2` (identical)
- `code_greedy` (`128` tok): base `6b3e4be60bbc` == head `6b3e4be60bbc` (identical)
- `reasoning_greedy` (`128` tok): base `34871297b11f` == head `34871297b11f` (identical)
- `prose_seeded` (`64` tok, `seed=424242`): base `94e12460362d` == head `94e12460362d` (identical; planted control `seed=99991` diverged: `c6981a3a574b`)
- `logprobs_long`: skipped identically on both arms (`logprobs are not supported by this model or backend`)
- Aggregate throughput: base `8.691 / 8.734` (mean `8.712` tok/s), head `8.679 / 8.744` (mean `8.712` tok/s, within 0.49% run-to-run noise; stock TFP6 MoE dominates wall time on M1 Max).

### 1-Stream Decode (`tools/bench_openai.py`, `--tokens 64 --reps 2 --temperatures 0`)

- `fibonacci-raw`: base `7.308` tok/s (`ttft=0.734s`) vs head `7.190` tok/s (`ttft=0.741s`), tokens identical
- `gpu-chat-no-think`: base `6.916` tok/s (`ttft=2.115s`) vs head `6.986` tok/s (`ttft=2.101s`), tokens identical

### Solo vs Concurrent & Drafted vs Plain (`tools/bench_concurrent.py`, `--levels 1,4 --alone --serial --tokens 64 --reps 1`)

- `code` (`N=1, N=4`): base `agg=7.3 / 12.9` (`steady=14.6`), head `agg=7.2 / 12.7` (`steady=14.4`); `alone` 4/4 equal, `serial` 1/1 equal (`accepted=37`, `plain_drafted=0`), all token hashes identical between base and head.
- `chat` (`N=1, N=4`): base `agg=6.9 / 10.4` (`steady=14.2`), head `agg=6.9 / 10.3` (`steady=14.1`); `alone` 4/4 equal, `serial` 1/1 equal (`accepted=28`, `plain_drafted=0`), all token hashes identical between base and head.
- Across all 31 matched requests in the cold suite (`record-group` + `bench_openai` + `bench_concurrent`), base and head produced 31/31 identical `token_sha256` digests.

### Prompt Cache Resumed vs Fresh (`--prompt-cache-gib 2` vs `--prompt-cache-gib 0`, 2-turn chat)

- Base: Turn 2 warm plain (`cached_tokens=272`, `ttft=1.701s`, `sha=b5b6a0a68152`) == Turn 2 warm drafted (`cached_tokens=288`, `ttft=0.991s`, `sha=b5b6a0a68152`) == Turn 2 fresh cold (`cached_tokens=0`, `ttft=13.552s`, `sha=b5b6a0a68152`).
- Head: Turn 2 warm plain (`cached_tokens=272`, `ttft=1.710s`, `sha=b5b6a0a68152`) == Turn 2 warm drafted (`cached_tokens=288`, `ttft=1.000s`, `sha=b5b6a0a68152`) == Turn 2 fresh cold (`cached_tokens=0`, `ttft=13.458s`, `sha=b5b6a0a68152`).

### Memory Footprint (`--context 8192 --parallel 4 --prompt-cache-gib 0`)

- Base: RSS `25.29 GiB` (`26,520,688 KiB`), `phys_footprint: 9616 MB`, `phys_footprint_peak: 9622 MB`
- Head: RSS `25.28 GiB` (`26,509,808 KiB`), `phys_footprint: 9616 MB`, `phys_footprint_peak: 9622 MB` (0 MB delta)
