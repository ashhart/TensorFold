# Early startup health

`tensorfold serve MODEL --early-health` binds the configured HTTP socket before
the main checkpoint discovery, any download and loading. One check comes first: a
build without native DeepSeek V4.1 support looks for a local copy of the model and,
if it recognizes DeepSeek V4.1 there, hands off to the separate backend before this
listener opens. Without the flag, startup keeps its existing behavior. TCP, Unix
sockets and inherited listeners use the same socket for startup and normal serving;
follower ranks and `--check-request` open no early listener.

Ordinary serving, and `--early-health` invocations that start the listener, pull a
valid repository absent from the local cache through the native downloader before
loading, unless `--no-pull` or `--confidential` is set. `--check-request` and follower
ranks disable the early-health listener, so under `--early-health` they do not trigger
this auto-pull and need the checkpoint to be present locally. A pull can use the
network and existing hub credentials. Use a local checkpoint directory or `--no-pull`
to keep startup local. With `--early-health`, the listener reports the download's
progress.

During startup:

| Request | Status | Body |
| --- | --- | --- |
| `GET /health` | 503 | Numeric boot progress |
| `GET /health?allow_loading=1` | 200 | Numeric boot progress |
| `GET /v1/boot/progress` | 200 | Numeric boot progress |
| `GET /v1/status` | 200 | Numeric boot progress |
| OpenAI inference requests | 503 | OpenAI error with `model_loading` and `percent` |
| Anthropic message/count-token aliases | 503 | `type: error`, `overloaded_error`, and `percent` |

503 replies include `Retry-After: 1`. A terminal startup failure returns 503 even
with `allow_loading=1`. The process still exits on startup failure; it does not
remain running as an error dashboard. Error codes are fixed enum values and
never include checkpoint paths, names, credentials or underlying error text.
Authentication, key scopes, Host and Origin checks apply during startup.
`/health` remains public; progress and status require a read or admin key when
keys are configured. Startup connections close after one response and have
bounded read and write deadlines. Bodies are not read before an inference 503.

SIGTERM and SIGINT are handled before the early bind. A stop cancels startup I/O,
joins the listener and download workers, and removes an owned Unix socket path.
The parallel text loader is cancelled and joined too. A pending stop survives
handoff into the normal server drain. Non-cancellable backend work must return
before its resources can unwind; it is never forcibly terminated mid-operation.

At readiness, `/health` uses its existing ready payload, including its existing
minimal authenticated form. The opt-in progress endpoints report `ready: true`
and `percent: 100`. They remain absent without the flag.

Shard counts and byte totals describe successfully indexed safetensors files,
including immutable snapshots and lazy indexes, deduplicated by planned path.
They measure checkpoint mapping/indexing, not device upload or page residency.
Other checkpoint formats and loaders that bypass these readers have unknown
counts. Warm-up/server setup reports 99%; only readiness reports 100%.
Download bytes come from the native downloader's progress notifications and can
exclude small metadata files and already-cached bytes. Percent is a bounded,
monotonic indication, not a time estimate.

Run `zig build test-boot-progress-host -Dfixed-cpu -j2` for the dedicated Debug and
ReleaseSafe state and raw HTTP tests. `test-boot-progress-socket-host` additionally
checks listener handoff, signal cleanup and restart over Unix sockets; it needs
permission to bind. Host tests also exercise signal cleanup with pipe descriptors
and an owned inode fixture when local socket creation is unavailable.
