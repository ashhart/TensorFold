# Optional Qwen4 CUDA prefill projections

`TF_QWEN4_FAST_PROJ=1` extends the existing fast projection policy. Activations and
outputs stay BF16; weights stay in their published BF16 or FP16 format. The new
tiles retain the reference pair-FMA, shuffle and group-add order. They remain an
exact candidate pending device byte comparisons, compiled resource receipts and
an isolated comparison with main. No throughput gain is qualified here.

Unset and `0` retain `tf_qwen4_projection`, with no new optional symbol lookups,
feature queries, scratch allocations, packed copies or launches. The existing
environment parser's blank-value behavior is unchanged. Metal's policy and
kernels are unchanged by these CUDA additions.

| Route | Admitted shape and fallback |
| --- | --- |
| FP16 row tiles, 10 symbols | K is a whole multiple of 512 or 256 and inputs and weights are 16-byte aligned. Tile heights are 1, 2, 4, 8 and 16. Ragged K or insufficient alignment uses the original projection. |
| Wide BF16/FP16, 4 symbols | More than 16 rows, whole 64-element K groups, 2-byte aligned weights and aligned input scratch. Heights 32 and 24 follow the occupancy planner. Few outputs need a grid that fills the device. |
| Regrouped BF16/FP16, 4 symbols | A wide pass may reuse a packed copy. Heights 16 and 8 retain the reference group order. Missing copies or symbols retain the unpacked wide route. The 16-row tile's larger direct-call planner shapes do not enlarge native serving. |
| Split BF16/FP16 and finish, 3 symbols | More than 16 rows, at most 512 outputs and whole 64-element K groups. A permutation precedes independent group sums; finish adds groups in ascending order. A filled wide grid takes precedence. |
| Permutation and column copy, 2 symbols | Permutation copies each 64-element group's bits into the reference lane order. Column packing copies projected BF16 bits and preserves all other columns; a missing symbol retains per-row copies. |

The native server still uses 16 rows per stream. Shared rows may reach wider
projections; the adapter slices native projection calls at 128 rows. Wider direct
planner shapes and the reported 768-row prototype are separate from this window.

Admission resolves the CUDA projection policy and reserves optional storage before
weight placement. At input width 8192, input scratch is 2 MiB and split scratch
is 12 MiB. If that scratch does not fit the remaining budget, row tiles and the
reference fallback remain available without it. Persistent copies cost `N*K*2`
bytes each, share a cache capped at 64 MiB and fit only within the remaining
admission budget. Cache hits allocate nothing. Budget exhaustion, device allocation
refusal or host map allocation refusal retains the unpacked route. Map capacity is
reserved before a packing launch. Constructor failure releases partial scratch.

The admission plan separates reserved optional bytes from actual allocated bytes.
The CUDA memory counters include scratch and packed DeviceBuffers in their live
and peak totals. A configured reservation is not a measured peak. Host descriptor
size and embedded image size can grow even with the policy off.

## Qualification

Host checks record actual constructor lookups, function selection, grids, buffers,
copies and launches. The same off transcript is checked on main and the candidate.
The device contract registers all 23 changed symbols, raw BF16 replacement checks,
intermediate permutation checks, finite/nonfinite inputs, repeat/guard checks,
row and column tails, FP32 accumulation stress and planted negative controls.
Direct kernel checks supplement the production adapter's selection tests.
Copy-only operators declare no accumulation.

The contributor supplies nvcc 13.0 resource records for all 23 symbols on SM
80/86/89/120/121. Raw compiler logs were not supplied here; newer compiler
versions remain pending. Both the contributor's forced tile cases and the
maintainer's byte/control cases remain registered. These records do not establish
physical byte equality or model qualification. Rebuild and audit the fatbins
before treating the enabled route as qualified:

```sh
zig build install-cuda-contract-runner -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121
zig build fatbins kernel-contract-fatbins -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=80,86,89,120,121
zig-out/bin/tf-cuda-test kernel-contract tf_qwen4_fast_f16 tf_qwen4_wide tf_qwen4_split tf_qwen4_pack_columns
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
```

Retain complete gate summaries, sensitive control failures, every compiled resource
record, actual image bytes and load/packing peak memory. Require raw output and
intermediate bits equal the reference. Compare main/off, candidate/off, main/on
and candidate/on at the same checkpoint, expert path, context, prompts and native
window. Record cold prefill/TTFT and decode separately. Equal generated token hashes
alone do not establish projection byte equality or an isolated performance gain.
