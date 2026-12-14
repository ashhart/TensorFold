# DSpark-16 serving on GB10

Results for `5d7323fc` against `32aa5262`. Parent `99e8d8a6` replays all nine #7870 changes from `c4488ca4` with matching patch IDs. Four serving commits follow. The series retains the two-line build prelude, existing readout and Metal refusal tests. Every touched source stays within 600 lines.

## Single-session decode

One server binary ran four rounds per target, alternating stock, DSpark, DSpark, stock. Each server warmed up before two rounds of code, prose and planning prompts. Each measured response produced 192 tokens with greedy decoding, no prompt-cache hits and the same token and text hashes across all four arms. A round’s rate is the sum of generated tokens after the first divided by total decode seconds. Each column averages its two rounds. These are short-prompt results at a 1,048,576-token capacity.

| Target | Stock mode | Stock tok/s | DSpark tok/s | Overall change | Code | Prose | Planning |
|---|---|---:|---:|---:|---:|---:|---:|
| TFQ Balanced | MTP + copies | 23.26 | 26.88 | +15.59% | +43.92% | +4.07% | +5.63% |
| TFQ Ultra | MTP + copies | 22.02 | 25.99 | +18.06% | +39.61% | +9.76% | +9.27% |
| EXL3 5.05 bpw | Copies only | 24.98 | 42.12 | +68.62% | +122.73% | +58.38% | +43.16% |

Only lone rounds used DSpark proposals. Shared rounds use copy verification. No multi-user speedup is claimed.

## Correctness and memory

Main, the candidate without the optional archive, and the candidate with the drafter all matched. Each target passed seven single-lane requests including serial, drafted, seeded and resumed replies. The warm request reused 48 tokens. The two-lane Balanced test ran two concurrent request pairs, disconnected during streamed output, and then matched both post-disconnect requests against their serial references. This tests visible recovery after a disconnect. It does not time GPU work reclamation.

| DSpark target | Lanes | Peak process RSS (GiB) | Largest observed system available-memory drop (GiB) | Minimum available (GiB) |
|---|---:|---:|---:|---:|
| Balanced | 1 | 5.76 | 47.15 | 70.71 |
| Balanced | 2 | 5.77 | 71.91 | 45.92 |
| EXL3 | 1 | 21.81 | 51.59 | 66.16 |
| Ultra | 1 | 5.76 | 50.85 | 66.97 |

The monitor sampled process VmHWM and system MemAvailable every 100 ms. Unified memory includes system activity and caches. Neither figure isolates GPU allocations.

## Optional archive

The CUDA 13.0.88 build completed 241/241 steps, including both ABI tests. The contract passed all three local kernels, all six planted failures, 30 launch checks and the launch-limit control. The ring matched at 150 shapes. The independent workspace test measured a 57,470,976-byte free-memory drop for 56,305,280 explicit bytes per additional lane. The reference scheduler matched all 480 tokens over 72 cases with the pinned drafter and synthetic target inputs. A deliberately changed token failed as expected. Individual external kernels and cuBLASLt internals have no separate numerical certification from this run.

[Device results](device-results.json) include binary and model identifiers, controls, hashes, memory and per-request timing. See [rounds](validation.txt) and [panel checks](panel-check.txt). The optional archive checks on this combined candidate do not certify #7870’s separate published revision.

## Extended decode and prompt comparisons

The extended test rebuilt the optional archive from the same source. It records its own binary hash. Default and DSpark requests used that same binary, selected at startup. Each single-session figure below is the median of three 256-token runs. The pairs within each cell are stock → DSpark-16 in tok/s. Sampled runs used temperature 1 and matching seeds. All token and text hashes matched.

| Model | Fibonacci greedy | Fibonacci sampled | GPU explanation greedy | GPU explanation sampled |
|---|---:|---:|---:|---:|
| Balanced | 23.46 → 28.57 | 23.38 → 27.16 | 23.14 → 27.21 | 22.72 → 25.35 |
| Ultra | 23.01 → 27.05 | 22.35 → 28.23 | 22.86 → 26.41 | 21.79 → 25.52 |
| EXL3 | 25.27 → 50.74 | 24.01 → 41.85 | 25.19 → 38.83 | 24.00 → 37.21 |

Balanced admitted three 1M lanes and refused four. The following rates are aggregate throughput at each client count, with mixed solo and shared rounds. Only solo rounds are eligible for proposals. The rates do not isolate shared-round acceleration.

| Clients | Greedy stock → DSpark | Sampled stock → DSpark |
|---:|---:|---:|
| 1 | 25.8 → 33.3 | 26.5 → 35.7 |
| 2 | 30.2 → 31.2 | 29.1 → 29.1 |
| 3 | 34.3 → 35.2 | 32.8 → 32.9 |

All 36 concurrent requests per arm matched the corresponding reference outputs. Only Balanced was tested for the complete multi-lane and long-prompt comparisons. The initial checks covered single-session resume on all three checkpoints.

| Balanced cold TTFT in seconds | Main | Candidate stock | DSpark-16 |
|---|---:|---:|---:|
| 1 lane, 2K | 28.86 | 28.37 | 27.69 |
| 1 lane, 8K | 115.50 | 114.09 | 111.63 |
| 1 lane, 32K | 467.27 | 458.75 | 445.45 |
| 1 lane, 64K | 932.86 | 922.53 | 892.02 |
| 3 lanes, 2K | 29.02 | 28.97 | 28.26 |
| 3 lanes, 8K | 116.32 | 115.79 | 112.78 |
| 3 lanes, 32K | 469.28 | 465.28 | 455.91 |
| 3 lanes, 64K | 936.73 | 928.94 | 903.18 |

One cold request per length with the prompt cache off. [Extended measurements](broader-results.json) contain all 37 benchmark reports. The targeted Mac suite passed 1,098 tests with one archive-dependent skip. The full suite replicated the base failures and passed the frozen server corpus. [Host comparison](host-comparison.json).

## Verification

Run `python3 compare.py` in this directory. The extended results retain per-request counts, hashes and timings used in the comparison. The 1M setting is context capacity. Cold prompts were at most 65,536 tokens.

See the [build and serving instructions](../../recipes/qwen4-dspark16-cuda.md). For the single-session comparison start the same archive-enabled server with and without `--drafter` for each checkpoint. No weights are bundled.
