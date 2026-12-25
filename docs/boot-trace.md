# Boot trace and startup ceilings

`tensorfold serve MODEL --trace-boot` prints where the start's time went: one line once the server accepts connections, and one when the first token of any reply lands.
It is off by default.
`TF_BOOT_TRACE=1` does the same, and `TF_BOOT_TRACE=json` writes JSON on stderr instead.
`--confidential` refuses `TF_` settings, so use the flag there.

```text
[tensorfold] boot 5.000 ms: cli_parse 1.250, weights_map 1.500 x3, other 2.250
[tensorfold] boot first_token 12.500 ms (request at 7.000 ms, token at 19.500 ms)
```

These numbers show the format; they are not a measurement.

## Reading it

Times are milliseconds from the first clock reading in `main`.
A phase's time is the wall time with at least one of its spans open, so nested, repeated and parallel work counts each moment once; `x3` is the number of spans.
Different phases can overlap (the tokenizer loads beside the model), so they do not add up to the total.
`other` is the time outside every phase.

| Phase | Covers |
| --- | --- |
| `cli_parse` | From `main` until the flags, config file and environment are read and checked |
| `model_probe` | Finding the model, downloading it if needed, and checking that this machine and its settings can serve it |
| `weights_map` | Opening and mapping safetensors shards in the shared loaders, other files Metal maps, and tensors read after their shard was opened |
| `tokenizer_init` | Loading the tokenizer and chat template |
| `gpu_pipeline_compile` | Metal source compiles and pipeline builds |
| `kv_pool_alloc` | Metal's paged KV pools, Qwen3.8-27B's KV caches and attaching CUDA's KV pool |
| `server_bind` | Opening the TCP or Unix listening socket |
| `first_token` | From a request's arrival to its first token; it follows the ready line |

Work without a phase of its own counts as `other`: safetensors read by a family's own loader (Qwen3.5 on a CPU, HIP or Vulkan, for example), formats that map their own files (GGUF, TFQ3 to TFQ6, EXLR8 and SIOQ), uploads to a CUDA device, precompiled Metal libraries, and CUDA, HIP, XPU and Vulkan kernels.
Embedding, image and audio requests do not report a first token.
A follower rank and `--check-request` print nothing, and a socket passed with `--listen-fd` has no `server_bind`.

Off, each hook costs one atomic load and a branch, and reads no clock.

## JSON

Each record is one stderr line that starts with `boot-trace `.
Times are nanoseconds.

| Field | Meaning |
| --- | --- |
| `schema` | `1` |
| `event` | `ready` or `first_token` |
| `port` | The port on `ready`, `0` on a Unix socket; null on `first_token` |
| `ready_ns` | From `main` to accepting connections |
| `unattributed_ns` | The part of `ready_ns` outside every phase |
| `phases` | Every phase above by name; null when it never ran |

A phase has `start_ns`, `end_ns`, `busy_ns` (its time as described above), `calls` (its spans) and `open` (spans still running at ready).
The `first_token` record repeats the ready record's numbers with `phases.first_token` filled in.

## Startup ceilings

`tools/bench_startup_gate.py` fails when a build gets larger or slower to start than the ceilings in `tools/bench_startup_budgets.json`.
It needs macOS or Linux and Python 3.9 or newer.

```sh
python3 tools/bench_startup_gate.py zig-out/native/bin/tensorfold-native
python3 tools/bench_startup_gate.py zig-out/native/bin/tensorfold-native --model "$MODEL"
```

The first checks the size of the binary, `--version` and `--help`.
The second also starts a server on a local checkpoint, asks it for one token and stops it.

| Exit | Meaning |
| --- | --- |
| 0 | Every number is within its ceiling |
| 1 | At least one is over |
| 2 | Something could not be measured or has no ceiling |

Each case runs once uncounted, then five times (`--runs`); times are medians, memory is the largest.
Every run is a new process with an empty home folder.
Of the caller's environment it gets only `PATH`, `TMPDIR`, library paths, the choice of GPU and `WSL_DISTRO_NAME`, so no other setting of yours changes a result.
The uncounted run leaves the binary, and weights that fit in memory, in the page cache, so this is not a first start after a reboot.

A server start reports these besides each phase as `<phase>_ms`:

| Metric | Meaning |
| --- | --- |
| `launch_ms` | From launching the process to seeing its ready record |
| `ready_ms` | `ready_ns` from that record |
| `before_main_ms` | The difference: loading the process, and up to a few milliseconds of the gate noticing the record |
| `other_ms` | `unattributed_ns` from that record |
| `ready_rss_mb`, `peak_rss_mb` | Resident memory at ready, and the most before it stopped |

MB is 1,000,000 bytes.
On Linux the kernel counts the gate's own memory in a child's peak, so a peak below that cannot be seen there.

### Setting them

A ceiling has a `max`, a `note` saying where the number is from, and a `basis`: `measured`, or `target` for one chosen before any run.
Profiles are named for the platform, such as `darwin-arm64` or `linux-x86_64`; `--profile` picks another.
A server's ceilings fit one checkpoint on one kind of machine, so give each its own profile.
They must include `ready_ms`, `ready_rss_mb` and `peak_rss_mb`.

`--propose` prints ceilings that far above the run, and at least 2 ms or 2 MB, instead of judging it:

```sh
python3 tools/bench_startup_gate.py zig-out/native/bin/tensorfold-native --model "$MODEL" --propose 20
```

Review them and commit them to the file.
The gate never changes the file itself.

## Host checks

Neither needs a GPU or a model:

```sh
zig build test-boot-profile-host
python3 -m unittest discover -s tools/tests -p "test_bench_startup_gate.py"
```
