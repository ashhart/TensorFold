# Boot trace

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

Work without a phase of its own counts as `other`: formats that map their own files (GGUF, TFQ3 to TFQ6, EXLR8 and SIOQ), uploads to a CUDA device, precompiled Metal libraries, and CUDA, HIP, XPU and Vulkan kernels.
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

## Host checks

This needs no GPU and no model:

```sh
zig build test-boot-profile-host
```
