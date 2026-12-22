# Flash Next HIP double-buffered async bounce pipeline on RX 9070 XT

Hardware receipts for commit `316ddd323ab7cfd5994c1b6333008f92d855cf93` against base `ae8fb09077ae93b74d57e2cf281201999199d603` (`main`), replacing the synchronous bounce loop in `zig/src/families/flashnext/hip/snapshot.zig` with a `2x16 MiB` async ping-pong ring over `Fx`'s existing 32 MiB pinned host buffer.

## Environment

- GPU: AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB VRAM)
- Toolchain: Zig `0.17.0`, ROCm `7.2.1`, Linux `x86_64`
- Build: `zig build native-hip -Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseFast`
- Checkpoint: `changliu8541/Qwen4-35B-A3B-MLX-2bit-P50@618125d88c55f72351fc1e6e9f735a70949ff8a8` (Apache-2.0, 40 layers, 128 experts, MLX affine q4/q2 g64; 9.29 GiB device weights)

## End-to-end warm prefix cache ABBA (`--context 16384 --prompt-cache-gib 4`)

Mirrored ABBA server runs (`base1 -> head1 -> head2 -> base2`) over `/v1/chat/completions` with shared 6K and 13K system prompts, 6 serial warm repeats and 2 concurrent warm restores per arm (`temperature=0`, `seed=1234`, `enable_thinking=false`). Every warm repeat matched its cold request's `token_sha256` and matched identically across all four base/head arms.

| Prompt / Cached tokens | Cold TTFT (base / head) | Warm TTFT `ae8fb0907` (base1 / base2 mean) | Warm TTFT `316ddd323` (head1 / head2 mean) | Warm E2E TTFT delta | `token_sha256` (all 4 arms) |
|---:|---:|---:|---:|---:|---|
| 6,122 / 6,080 | 2,789.4 / 2,791.8 ms | 192.41 ms (192.74 / 192.07) | **186.09 ms** (184.98 / 187.20) | **-6.32 ms (-3.28%)** | `01844eb0754e...` |
| 13,162 / 13,120 | 3,347.5 / 3,339.9 ms | 245.97 ms (246.53 / 245.40) | **237.71 ms** (237.23 / 238.19) | **-8.26 ms (-3.36%)** | `12e25f5c6577...` |

On the 13,162-token prompt, both 2-stream concurrent warm restores also matched the cold `token_sha256` on all four arms (`hits=17, misses=1, evicted=0, refused=0, failed=0`).

## Direct `snapshot.save` / `snapshot.restoreAgreed` ABBA (40L, 10 sparse, 32 MiB bounce)

Idle-system mirrored ABBA directly timing `snapshot.save` and `snapshot.restoreAgreed` (`cap=16448`, `bf16`, 5 timed medians per arm, `std.mem.eql(u8, ...)` bit-exact verified on every case):

| Prefix `at` | Snapshot size | `save` `ae8fb0907` | `save` `316ddd323` | Save | `restoreAgreed` `ae8fb0907` | `restoreAgreed` `316ddd323` | Restore |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 105.3 MiB | 41.37 ms (2.67 GB/s) | **35.06 ms (3.15 GB/s)** | **1.18x** | 15.04 ms (7.34 GB/s) | **9.45 ms (11.70 GB/s)** | **1.59x** |
| 2,048 | 140.0 MiB | 58.33 ms (2.54 GB/s) | **44.40 ms (3.31 GB/s)** | **1.31x** | 17.31 ms (8.48 GB/s) | **10.78 ms (13.62 GB/s)** | **1.61x** |
| 8,192 | 278.7 MiB | 102.16 ms (2.86 GB/s) | **95.30 ms (3.07 GB/s)** | **1.07x** | 26.48 ms (11.04 GB/s) | **17.16 ms (17.04 GB/s)** | **1.54x** |
| 16,384 | 463.7 MiB | 166.35 ms (2.93 GB/s) | **142.70 ms (3.41 GB/s)** | **1.17x** | 37.54 ms (12.96 GB/s) | **25.49 ms (19.08 GB/s)** | **1.47x** |

## Concurrency & decode exactness (`--context 8192`)

- `tools/bench_concurrent.py --levels 1,2,4 --tokens 64 --reps 1 --alone --serial` on head `316ddd323` (`--prompt-cache-gib 4`):
  - `streams=1`: `alone equal=1/1`, `serial equal=1/1`, `failed=0` (`end_to_end_tps=91.0`)
  - `streams=2`: `alone equal=2/2`, `serial equal=1/1`, `failed=0` (`aggregate_tps=148.9`, `steady_tps=178.6`)
  - `streams=4`: `alone equal=4/4`, `serial equal=1/1`, `failed=0` (`aggregate_tps=174.6`, `steady_tps=241.8`)
- Standard fixed-pack challenge receipt ([`fixed-pack.json`](fixed-pack.json), `receipt_sha256` `af8708985ea38ac231b9ebd7d3433b2a34bcbfb5658bd20285eec825d59b1f45`, `exactness_sha256` `9cf032a21459eec9eaf4942cfa33cba96cc8481ffdb9ae2109c07bac22699f37`):
  - Note: `tools/perf_receipt.py` runs with `--prompt-cache-gib 0`, so `snapshot.zig` is not on the hot decode path, and community checkpoint `changliu8541/Qwen4-35B-A3B-MLX-2bit-P50` is not in the private `TF_GOLDEN_TOKEN_HASHES` map (following `docs/receipts/inkling2-sm120-prompt-64x16/fixed-pack.json`). This receipt verifies end-to-end exactness (`token_equal=true` on all four active prompts, `diverged=true` on the seeded negative control) and zero decode regression (`102.72 -> 104.04 tok/s`, `+1.28%`, `base_noise_pct=0.78%`).
  - Verified with `python3 tools/perf_receipt.py verify docs/receipts/flashnext-hip-bounce-rx9070xt/fixed-pack.json --expect-base ae8fb09077ae93b74d57e2cf281201999199d603 --expect-head 316ddd323ab7cfd5994c1b6333008f92d855cf93` -> `PASS`.
