# Runtime memory diagnostics

`GET /memory` and `GET /v1/memory` return a read-only JSON snapshot with `schema_version: 1`.
Both routes require an API key when authentication is enabled, including with `--metrics-open`.
Neither route resets counters; `reset_peak=1` has no effect here. `/health` retains its existing contract.

All sizes are integer **bytes**. Optional objects and fields are omitted when their source is unavailable;
zero means a measured or configured zero. The endpoint publishes no paths, UUIDs, keys, hostnames or prompts.

| Field | Meaning |
| --- | --- |
| `context_window` | Loaded engine's prompt-plus-reply token limit; omitted when unspecified. |
| `context_fitted` | Whether startup memory fitting reduced the context. |
| `process.source` | `darwin_rusage_info_v4`; this scope is currently available on macOS. |
| `process.physical_footprint_bytes` | Kernel physical footprint, including charged Metal buffers. |
| `process.lifetime_peak_physical_footprint_bytes` | Kernel lifetime maximum, including peaks between polls. Never reset by TensorFold. |
| `energy.source` | `darwin_rusage_info_v6`; present on macOS when the kernel reports it. |
| `energy.energy_nj` | Cumulative process energy in nanojoules since process start. |
| `energy.user_time_ns`, `energy.system_time_ns` | Cumulative user and system CPU time in nanoseconds (scaled from Mach ticks via `mach_timebase_info`). |
| `device.active_bytes`, `device.cache_bytes` | Existing backend allocator counters, where implemented. |
| `device.peak_bytes` | Backend peak since startup or the last `/health?reset_peak=1`. |
| `device.peak_scope` | `since_start_or_health_reset`; distinct from the process lifetime peak. |
| `prompt_cache_plan` | Immutable retained-prefix budget applied at startup, reported by Nemotron, Flash Next, Qwen3.8-27B, Qwen3.5-MoE, Gemma 4, LFM2.5-24B-A2B and LFM3-1.7B on Macs, and by Qwen3.5-2B with `--prompt-cache-gib`. |

The cache plan contains `source`, `budget_bytes`, and `explicit_budget`. With OS readings,
`source` is `physical_footprint` and the plan also includes the sizing inputs: `ram_bytes`,
`ready_footprint_bytes`, `cap_bytes`, `room_bytes`, and `margin_bytes`. Qwen3.8-27B's `room_bytes` also leaves out the
memory its stream slots take on first use, which `ready_footprint_bytes` does not count yet; its startup line names
that figure. Without `--prompt-cache-gib`, the budget is
`room_bytes` up to 16 GiB, so `budget_bytes` can sit below `room_bytes`. The cap, margin, refusal and override
behavior are unchanged. `over_cap` records an applied budget above the computed room,
rather than merely the presence of an override flag.

Without both OS readings, the existing fallback uses an explicit budget (`source: explicit`) or the spare
Metal working set up to 16 GiB (`source: metal_working_set`). Its OS inputs and unknown `over_cap` remain omitted.
Nemotron, Flash Next, LFM2.5-24B-A2B and LFM3-1.7B report a disabled retained-prefix cache as a known `budget_bytes: 0`;
Qwen3.8-27B, Qwen3.5-MoE and Gemma 4 omit `prompt_cache_plan` when their budget is 0. GLM-5.3-Flash and the CUDA server
omit it too: GLM keeps `--prompt-cache-gib` or 16 GiB inside its load limit, and the CUDA server keeps `--prompt-cache-gib`
or 16 GiB inside what its streams leave and names that size in its startup line. The 2B keeps prompt states only with
`--prompt-cache-gib`, and then reports the plan, `budget_bytes: 0` included.
This plan is a cache allowance, not a process limit, current cache occupancy, or an admission guarantee.

`/metrics` keeps `tensorfold:process_footprint_bytes` and adds `tensorfold:process_footprint_peak_bytes`
for the same kernel lifetime peak. Both gauges are omitted when the OS reading is unavailable. Existing
device gauges retain their backend scope and reset behavior. Process and device counters overlap on
unified memory: do not add them. RSS, allocator peaks and physical footprint are different measurements.
The Darwin structure follows Apple's `sys/resource.h` `rusage_info_v4` layout; host tests check its size
and both footprint offsets, and exercise the kernel reader on macOS.
On macOS, `/metrics` also reports `tensorfold:process_energy_nj_total`, the cumulative process energy in
nanojoules from `rusage_info_v6`, when the kernel reports it. The same reading feeds `/memory`'s `energy`
object (with `user_time_ns` and `system_time_ns` scaled from Mach absolute ticks via `mach_timebase_info`);
both are omitted on platforms or kernels that do not provide it. Host tests check the v6 structure size,
its energy offsets, Mach timebase scaling, and read the counters on macOS.
`tensorfold:open_connections` gauges admitted client connections — over TCP and the Unix socket alike — until
close, including the scrape itself and idle keep-alive connections; rejected-over-limit connections are
excluded.

Linux has no physical footprint count, so the footprint gauges stay macOS only. On Linux, `/metrics` reads
`/proc/self/status` at scrape time and reports the resident set: `tensorfold:process_resident_bytes` (`VmRSS`),
its parts `tensorfold:process_resident_anon_bytes` (`RssAnon`), `tensorfold:process_resident_file_bytes`
(`RssFile`) and `tensorfold:process_resident_shmem_bytes` (`RssShmem`), and
`tensorfold:process_resident_peak_bytes` (`VmHWM`, the kernel's lifetime peak, never reset by TensorFold).
A count the kernel does not report is omitted. The resident set holds no device or driver memory, so it is
not a physical footprint.

Route/auth regression checks use the CPU-only fake engine:

```sh
python3 zig/tests/server/test_memory_http.py zig-out/server/fake_serve zig/tests/server/fixtures
```

For certification, record startup, prefill, decode and cleanup boundaries; sample current footprint and
retain the kernel peak. A lifetime peak includes startup and all earlier workloads, so start a fresh
process for each independent matrix cell. Record context, concurrency and cache state alongside the
memory data. A constrained run on a larger Mac is budget emulation, not a measurement on a smaller Mac.
The API does not predict a smallest compatible RAM class or certify a workload by itself.
