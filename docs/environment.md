# Native environment validation

Malformed numeric settings are refused at startup with the variable, supplied value and accepted forms.
The same parser is used by direct CUDA entry points. An unset variable keeps its existing default.
A valid value keeps its existing meaning, including documented caps and clamping.
Diagnostics quote and escape the supplied text so it cannot create another terminal line.
[Environment variable names](environment-names.md) lists every name the source reads, tagged by what it can write, log or load.

| Variable | Accepted explicit value |
| --- | --- |
| `TF_CUDA_PEER_FORCE_HOST` | Exactly `0` or `1`; default `0`. `1` disables NCCL P2P/NVLS/CollNet/multi-node NVLink and selects the Socket network transport before loading NCCL, selects host mailbox inboxes and keeps custom CUDA RoCE routes on NCCL. The selected path must still pass [peer-fabric admission](cuda-peer-fabric.md). |
| `TF_CUDA_PEER_TIMEOUT_MS` | Whole milliseconds from `1000` through `300000`; default `120000`. Bounds the entire admission attempt, including driver calls, GPU completion, agreement and cleanup. Empty or padded values are refused. |
| `TF_TP_HOST_SYNC` | Exactly `0` or `1`; default `0`. Both Flash Next Metal TP ranks must set `1` to complete producer command buffers, acquire peer flags on the CPU and publish shared events before consumer buffers. GPU completion and peer waits poll for at most 100 us or 4,096 checks before using 50 us sleeps. GPU completion has a 30 s deadline; peer handoff 10 s; idle rank-1 request wait 300 s. A timeout refuses the reply. An incomplete GPU or transport submission retains the engine backing until process exit; restart that process. FSR, local fake transport and multiple local prompt segments are refused in this mode. Arithmetic, reductions and token selection are unchanged. |
| `TF_FLASHNEXT_TP_HOST_NAP` | Exactly `0` or `1`, read when the Flash Next Metal TP pair starts; default `0`. `1` makes rank 1's wait for the next request and rank 0's wait for its answer sleep 50 us, then twice as long each time up to 1 ms, after the same 100 us spin, and makes the step both ranks take spin through 1 ms of skew instead of 50 ms before its 50 us sleeps. Handoffs inside a step are unchanged. Only when a host wakes changes: tokens and timeouts are unchanged, and a request or step that arrives during a sleep is seen up to 1 ms or 50 us later |
| `TF_FLASHNEXT_TP_SHARED_DRAWS` | Exactly `0` or `1`, default `0`; blank and other text are refused at startup. Flash Next on CUDA with `--tp 2` and MTP drafting: unset or `0` keeps each drafted window's own draw after a shared verify pass. `1` makes rank 0 draw the group's rows in one call from the pass's scores, as one rank already does, which saves a host round trip per window. Rank 0's scores hold the same bytes each window's logits copy, so the drawn tokens are expected to match; this is host-tested only and not yet checked on a GPU. Penalties are never offered on ranks. |
| `TF_INK2_GPU_TOKENS` | Exactly `0` or `1`; default `0` keeps Inkling 2 Mini Metal plain decode on host token draws. `1` opts into GPU token flights and queues a step ahead. Tap-backed drafters, grammar masks and logprobs retain the synchronous host path. |
| `TF_INK2_PREFILL_1024` | Exactly `0` or `1`; default `0` keeps Inkling 2 Mini Metal prompt chunks and the prompt-cache grid at 256 rows, as before. `1` opts into 1024-row chunks and a 1024-row grid; tokens against the 256-row default are not yet confirmed on a device. |
| `TF_BF16_MATVEC_OUTPUTS` | `1`, `2`, `4` or `8`; default `4`. One-row BF16 Metal projections compute that many adjacent output columns per SIMD group. `1` keeps the previous kernel and grid; other values are refused at model startup |
| `GLM_BOUNDARY_TRACE` | Exactly `0` or `1`; default 0. GLM Metal logs cached-state restore, final release flush and completed idle keepalive submits, with residency adds/removes/commits since the previous trace line, host commit timestamp, GPU start/end and existing completion-wait duration. Idle records use a completion notification without a new wait (`waited false`). No token or state content is logged. |
| `GLM_ROUTE` | Exactly `0` or `1`; default `1`. GLM-5.3-Flash on Metal fuses the family's cast, router and top-k launches; a `0`-valued setting runs them separately. Token output is unchanged. |
| `GLM_POOL` | Exactly `0` or `1`; default `1`. GLM-5.3-Flash on Metal, one Mac (not a pair, not a follower): streams share one latent pool; `0` gives each stream its own. |
| `GLM_COPY` | Whole number 0 through 8; default `0` (off). GLM-5.3-Flash on Metal: a round copies what followed the reply's last N+1 tokens earlier as drafted rows; copied drafts still verify. |
| `GLM_DRY` | Presence only. GLM-5.3-Flash on Metal: the load stops with `DryRun` before weights map — a load probe with no serving output. |
| `GLM_LAYERS` | Whole layer count. GLM-5.3-Flash on Metal: load only the first N layers; a bad count fails the load. Fixture and depth probes. |
| `GLM_MTP` | Exactly `0` or `1`; default `1`. GLM-5.3-Flash on Metal: a `0`-valued setting loads without the MTP head — no drafts, and its memory stays on disk. Drafts still verify, so a `0` value changes speed, not output. |
| `GLM_PROMPT` | Exactly `0` or `1`; default `1`. GLM-5.3-Flash on Metal: prompt rows run in chunks; a `0`-valued setting runs the prompt unchunked. |
| `GLM_RESIDENCY` | Exactly `0` or `1`; default `1`. GLM-5.3-Flash on Metal: `0` keeps eligible buffers out of the shared residency policy; every other value refuses the load. |
| `GLM_RESIDENCY_REQUEST_ONLY` | Exactly `0`, `1` or `2`; unset means `0`. GLM-5.3-Flash on Metal, experimental: with the residency set held, `0` keeps its parts attached to every submission; `1` keeps them requested but detached from submissions, so the idle keepalive probes without them; `2` also probes each part in turn and waits for it. Blank, padded and every other value refuse the load before Metal allocations. No effect with `GLM_RESIDENCY=0`. |
| `GLM_SPARSE_NAX` | Exactly `0` or `1`; default `1`. GLM-5.3-Flash on Metal: the prompt's sparse MLA runs on the tensor units; a `0`-valued setting takes the row kernel and keeps its output beside its queries. |
| `GLM_RANKS` | Exactly `0` or `1`; default `0`. GLM-5.3-Flash on Metal: `1` logs the expert-parallel rank table at load; forced off under TP2. |
| `GLM_EP_TRACE` | Presence only. GLM-5.3-Flash on Metal, paired ranks: traces the expert-parallel link. |
| `GLM_WINDOWS` | Presence only. GLM-5.3-Flash on Metal: logs the decode windows' rows and picks. |
| `GLM_NO_WARMUP` | Presence only. GLM-5.3-Flash on Metal: skips the load-time warmup prefill. |
| `TF_CACHE_EVICT` | `main` (default) or `decayed_resume`. The opt-in gives recently resumed RAM snapshots bounded recency credit, within the same cache budget. It changes victim choice, not stored state or token arithmetic. Paged stores keep their own policy. Blank keeps `main`; other values are refused at server startup. |
| `TENSORFOLD_MAX_PDF_PAGES` | Whole count 1 through 4294967295, capped by `--vision-max-images`; default min(16, image limit) |
| `TENSORFOLD_REQUEST_LOG_REPLIES` | Exactly `0` or `1`; default 0. With `1` each request line becomes `{"type":"request","id":…,"body":…}`, so it pairs with its reply. `1` also appends one reply record (text, reasoning, finish reason, usage, timings, or a refusal's message) after each finished reply, beside its request in the `TENSORFOLD_REQUEST_LOG` file, under the same owner-only rules; records are bounded (8 MiB a record, 4 KiB a refusal's message), a request record past 8 MiB is refused, and its reply is still recorded, writers serialize on a `.lock` file beside the log, the log rotates to a `.1` file at 64 MiB, an archive larger than the limit is cut to the limit, so the two files never hold more than `2 × limit`, and it is POSIX-only because Windows would inherit the file's access (`TENSORFOLD_REQUEST_LOG` alone writes no file there either); background requests write neither, and off keeps the file request lines only |
| `TENSORFOLD_PARALLEL` | Whole count 1 through 4096, or `auto` (`auto` = 64); default: what `--parallel` says. Read only when `--parallel` is not on the command line, so the flag wins; blank keeps the default; other values are refused at server startup |
| `TENSORFOLD_ADMISSION_SPF` | Exactly `0` or `1`; default `0`. `1` orders eligible queued requests by shortest prefill with aging. After 32 competing admissions, an eligible request gains priority and can let occupied lanes drain until it fits. Requests held for prefixes, reads, or cancellation do not age. This applies to the ordinary lane scheduler on chunk-invariant backends with the optional memory governor disabled. Fill and decode order still use their own settings. |
| `TENSORFOLD_PREFILL_POLICY` | `fcfs`, `adaptive`, `interactive` or `unified`; unset or blank keeps the stock order. `fcfs` fills the oldest prompt at the token cap. `adaptive` uses measured decode/prefill time on chunk-invariant backends. `interactive` may defer an indivisible prompt step while short active replies finish, within a 3.2-second decision window and 96 hold visits; an in-flight device operation can exceed that window. `unified` gives each round one budget of `TENSORFOLD_PREFILL_TOKENS` rows (default 2048). The next decode round's tokens and held drafts come out of it first, then short prompts that ran together at admission, then prompt steps in the stock order. Those steps get at least a quarter of it (never under 64 rows), and none starts with less than that left. It counts rows and reads no clock. A prompt step the model family cannot cut runs whole, and the rounds after it pay for the extra rows. While nothing decodes, prompts take the engine's own steps. `unified` does not use `TENSORFOLD_PREFILL_SHARE`, `_BUDGET` or `_BETWEEN`, or `--decode-share`. Malformed values stop startup |
| `TENSORFOLD_PRESSURE_CACHE_PERCENT` | Whole percentage 0 through 100; default 50 |
| `TENSORFOLD_ROWS_SYNC` | Exactly `0` or `1`; default `0`. `1` selects the previous synchronous writer for kept prompt states, for comparisons; refused with `TF_ACTIVE_KV_SSD_SPILL=1` |
| `TENSORFOLD_PREFIX_WAIT_MS` | Whole milliseconds 0 through 4294967295; zero disables waiting; default 60000 |
| `TENSORFOLD_PRIORITY_AGE_MS` | Whole milliseconds 0 through 4294967295; default 0. Above 0, a background request queued for at least this long may be admitted before foreground requests. Eligibility, memory and lane limits still apply; 0 keeps foreground-first FIFO |
| `TENSORFOLD_PULL_CONNECT_SECONDS` | Whole seconds 1 through 4294967295; how long `pull` waits for a connection to the hub, the storage host or the proxy; default 30 |
| `TENSORFOLD_PULL_STALL_SECONDS` | Whole seconds 1 through 4294967295; how long `pull` waits for the next byte before it resumes the file with a range request (at most 3 times); default 60 |
| `TENSORFOLD_RESTORE_PREFETCH` | Whole unsigned 64-bit count, capped at 65536; zero disables reading ahead; default 2 |
| `TENSORFOLD_RESTORE_PREFETCH_GIB` | Whole unsigned 64-bit GiB count, capped at 16777216; default 16 |
| `TENSORFOLD_RESTORE_PREFETCH_MS` | Whole unsigned 64-bit milliseconds, capped at 1099511627776; default 30000 |
| `TF_IMPRINT_MIN_TOKENS` | Whole u32 token floor (`Entry.at`, 0 through 4294967295; default 0, off). Kept states below this position stay RAM-only (no disk write, no `skipped` bump, not flushed on drain or spill). Unset or blank keeps 0; malformed text is refused at startup |
| `TF_IMPRINT_MIN_NEW_TOKENS` | Whole u32 new-token delta (0 through 4294967295; default 0, off) required past a conversation's longest persisted, queued, or in-flight prefix before emitting another incremental imprint write. A cold conversation meeting `TF_IMPRINT_MIN_TOKENS` queues a seed write immediately (written behind under `--learn-conversations`, or at eviction or shutdown under `--spill-gib` alone); clean shutdown flushes maximal deferred tips. Unset or blank keeps 0; malformed text is refused at startup |
| `TF_IMPRINT_MIN_TURNS` | Whole u32 distinct request-turn count (0 through 4294967295; default 0, off) required past a conversation's longest persisted, queued, or in-flight prefix before emitting another incremental imprint write; multiple marks in one request pass and its post-reply warm pass count as one turn. Unset or blank keeps 0; malformed text is refused at startup |
| `TENSORFOLD_TOOL_ID_KEY_FILE` | The path of the file that holds the key for tool-call ids and cache salts ([API](api.md#messages-and-tools)). The file must be a regular file, not a link, that only its owner can read or write (`chmod 600`), with 32 to 4096 bytes in it, and the path must not contain control characters. When this is unset, each server process makes its own random key. If the file is wrong, the server does not start; the message names this setting but never shows the path or what the file holds |
| `TF_RANK_SECRET_FILE` | The path of the file that holds the key the ranks of a multi-GPU group prove to each other ([SECURITY.md](../SECURITY.md#ranks-on-more-than-one-host)). The file must be a regular file (a symbolic link to one is followed) that only its owner can read or write (`chmod 600`), with 32 to 4096 bytes in it, and the path must not contain control characters. When this is unset or blank, ranks meet only on one host and only under one account: they prove a key kept in `~/.tensorfold/rank-host.key`, an owner-only file made on first use. `serve --rank-secret FILE` sets it |
| `TF_CACHE_WHY` | Exactly `0` or `1`; default off. `1` adds `prompt_cache` to each reply's `tensorfold` block: why its prompt resumed no further ([API](api.md#prompt-cache-reasons)). Only for a single-user server: the reason reads other clients' kept prompts |
| `TF_CANONICAL_ROPE` | Exactly `0` or `1`; default off. `1` gives the remaining Gemma 4 and Qwen vision RoPE tables canonical FP32 words; off, they keep their existing words |
| `TF_LOAD_DIRECT` | On Metal, exactly `0` or `1`; default off. `1` reads copied checkpoint shards with the file-cache bypass (`F_NOCACHE`), falling back to cached reads where the file system refuses it; blank or other text stops a Metal start by name. Other backends keep the direct loader's reading: on unless exactly `0` |
| `TF_STARTUP_RECEIPT` | Exactly `0` or `1`; default off. `1` writes the startup and first completion receipts |
| `TF_EXPLAIN` | Exactly `0` or `1`; default off. `1` logs each selected Qwen3.5 CUDA/Metal or Inkling2 Metal kernel/path and why the available faster alternatives were rejected, once per operation group and shape class. It logs diagnostics only; selection, arithmetic and token choices are unchanged. Other values are refused at startup |
| `TF_VULKAN_BF16_ADD_FIX` | Exactly `0` or `1`; default `0`. Unset or `0` keeps the Vulkan engine's bf16 residual add exactly as before: its shader code is main's add, unchanged. Main's add is correctly rounded except where a device flushes subnormals: 2^-118 (`0x0480`, either sign) minus a subnormal of more than 64 ulps then returns `0x0480`, not `0x047f`. `1` selects the corrected add, which returns the correctly rounded sum there too; it uses no hardware add where flush-to-zero could change the result. Read once when the Vulkan engine builds its pipelines. Blank and other values are refused at startup |
| `TF_VULKAN_FINITE_LOGITS_SG` | Exactly `0` or `1`; default `0`. Unset or `0` keeps the greedy finite-logits scan on the shared-memory tree on every device, exactly as before. `1` publishes the subgroup-fold image, so a device reporting compute-stage subgroup basic and arithmetic operations scans with one register reduction per subgroup and skips the L2 atomics on clean subgroups; a device without those capabilities still takes the tree. Read once when the shader bundle is built. Blank and other values are refused at startup |
| `TF_VULKAN_ARGREDUCE_SG` | Exactly `0` or `1`; default `0`. Unset or `0` keeps `argreduce_chunk` and `argreduce_combine` on their 8-barrier shared-memory trees on every device. `1` publishes the `-DSUBGROUP_FOLD` images, so a device reporting compute-stage subgroup basic and arithmetic operations folds each 256-lane workgroup with 1 barrier via `subgroupMax` and lowest-index `subgroupMin` tie-breaking across any subgroup width; a device without those capabilities still takes the trees. Read once when the shader bundle is built. Blank and other values are refused at startup |
| `TF_VULKAN_PLE_SHUFFLE` | Exactly `0` or `1`; default `0`. Unset or `0` keeps the Qwen4 Vulkan PLE gate's shared-memory sum tree exactly as before. `1` selects a subgroup-shuffle version of the same 32-lane tree, with 16 floats of shared memory and 2 barriers per sum instead of 7. It runs only where the device has compute-stage BASIC and SHUFFLE subgroup operations and runs the 512-wide gate with 32 or more lanes per subgroup; elsewhere the default tree runs. Its sums equal the default tree's only when each block of 32 local invocations fills one subgroup's lanes in order. Vulkan does not promise that order, so it stays opt-in until a device comparison shows it. Read once when the Vulkan Qwen4 engine builds its pipelines. Blank and other values are refused at startup; the [shader bundle](vulkan-ple-shuffle.md) requires its 29th image at build time even when disabled |

| `TENSORFOLD_DEVICE_CHECK` | Exactly `0` or `1`; default 1. `0` skips serve's pre-load check against the saved [device profile](device.md) |
| `TF_SHARED_PRICE_LOG` | Exactly `0` or `1`; default off. `1` logs, at an engine's first priced shared round, the load-time shared forward costs and head steps, then one `shared price: round` line a priced shared round: its trial flag, rows, time, each stream's drafts and next depth, the plain and row prices and each stream's acceptance estimates |
| `TF_SHARED_VERIFY_MEASURED_RATE` | Exactly `0` or `1`; default off. With a timed fixed-block drafter using shared prices, select ordinary greedy verify prefixes by marginal accepted work against the measured committed tokens per millisecond of the same stream count and context bucket. Requires four completed observations. Target verification and verification caps stay in effect. Combine with `TF_SHARED_PRICE_LOG=1` for separate path evidence. |
| `TF_EDIT_CACHE` | 0 or 1, off by default. Move the interior checkpoint to a legal chunk boundary before a previous long-message edit. |
| `TF_SUFFIX_VOTE` | 0 or 1, off by default. Propose a short continuation when at least three recent matches agree. The target still verifies every row. |
| `TF_SERVE_AUTOTUNE` | 0 or 1, off by default. Opt into closed-loop serving canary autotuning (`LaneHost` prefill chunk and decode speculation horizon with exactness verification and automatic rollback, equivalent to `--autotune-serve`). |
| `TF_EDIT_COPY_DRAFT` | 0 or 1, off by default. Opt into single-occurrence edit-aware rolling suffix-copy drafting and adaptive copy/neural arbitration inside `lanes/proposer`; the target still verifies every drafted token. |
| `TF_ADAPTIVE_DEPTH` | Exactly `0` or `1`; default off. Use per-stream verified acceptance forecasts to choose draft depths within the existing measured-cost and row bounds. The target verifies every proposed row. |
| `TF_X3_COPY_CAP` | Whole native-size count, read once when lane configuration is created; unset is off. Set, copied continuations verify at most that many drafts; zero removes the copied continuation. Blank, negative and nonintegral values are refused. Unverified suffixes can be proposed on later rounds |
| `TF_RECALL_MIN_MATCH` | Integer from 8 to 64, default 16. Sets the minimum match length in token IDs. Values below 16 enable [short Recall matches](recall.md#short-matches). |
| `TF_RECALL_SHORT_MAX` | Integer from 2 to 15, default 8. Caps the number of draft tokens for matches of 12–15 IDs. Matches of 8–11 IDs cap at half this value (rounded down, with a minimum of two). |
| `TF_CUDA_DEVICE` | Whole ordinal 0 through 4294967295, or empty; default 0 |
| `TF_CUDA_SCHED` | `auto`, `spin`, `yield` or `blocking`: how a CUDA server's host thread waits for its GPU, set on the primary context before it starts. Unset or blank keeps the driver's `auto`, which spins when the machine has more cores than active contexts. `blocking` sleeps until the GPU signals; it changes host scheduling only, not launches or tokens. Other values are refused at server startup. |
| `TF_CUDA_SEGMENTS` | Whole count 1 through 4, or empty; default 1 |
| `TENSORFOLD_CUDA_KERNELS` | A path without control characters, used as given: a captured kernel set's folder, or `native` for the engine's own kernels. Unset uses the binary's bundled set for the GPU when it has one, else the engine's own kernels. A family that runs only on the engine's own kernels (Qwen3 among them) refuses any other value; Qwen3 reads a blank value as unset |
| `TF_CUDA_VMM_SLEEP_WAKE` | Exactly `0` or `1`; default off, and unset or `0` leaves every CUDA path unchanged. `1` asks for GPU sleep/wake: physical memory released while the reserved virtual addresses stay, so captured graphs replay after a wake that re-streams the checkpoint and checks each tensor's SHA-256. No server endpoint drives it yet, so CUDA startup and the direct CUDA CLI refuse `1` by name; other values are refused too |
| `TF_CUDA_VOLTA_FP16` | Exactly `0` or `1`; default off. On a Volta (`sm_70`) GPU, Qwen rounds activations and attention probabilities to FP16, so its tokens can differ from other GPUs; unset or `0` refuses to serve there, and `1` accepts that. Other GPUs ignore it |
| `TF_CUDA_CARVEOUT` | Exactly `0` or `1`; default off. `1` puts the KV caches in GB10's display reservation first |
| `TF_CUDA_CARVEOUT_SOURCE` | `drm` (default) or `daemon`: where the reservation comes from, a DRM dumb buffer or a display-memory daemon that lends it ([CUDA recipe](recipes/cuda.md)) |
| `TF_CUDA_CARVEOUT_SOCKET` | Socket path to the lending daemon without control characters, or empty for `/run/dispram/dispram.sock`; read only when the source is `daemon` |
| `TF_CUDA_CARVEOUT_KEY` | The daemon protocol's key, no control characters, or empty for `kindlingai_1`; read only when the source is `daemon` |
| `TF_CUDA_CARVEOUT_KEY_FILE` | A path without control characters to a file whose first line is the daemon's key, or empty for none; atticd keeps it at `/etc/spark-attic/key`. It is read only when the source is `daemon` and `TF_CUDA_CARVEOUT_KEY` is unset. A file that is missing, not a regular file, empty on its first line or 256 bytes or more on it stops the load; the message names this setting but never shows the path or what the file holds |
| `TF_CUDA_CARVEOUT_MIB` | Positive whole MiB count whose byte size fits the platform, or empty for 1792 MiB |
| `TENSORFOLD_KOLIBRI_COUNTERS` | Kolibri-1 and 1.1 on CUDA: exactly `0` or `1`; unset or blank is `0`. `1` counts each layer's launches and rows host side for the device checks (`kolibri-audit-counts`) and runs decode steps and rounds eager; tokens are the same either way |
| `TENSORFOLD_KOLIBRI_GRAPHS` | Kolibri-1 and 1.1 on CUDA: exactly `0` or `1`; unset or blank is `1`. `1` replays one-row decode steps and multi-row decode rounds from CUDA graphs captured once a shape; `0` runs both eager. Tokens are the same either way |
| `TF_ERNIE55_BATCH_FFN` | Defaults to `1`. Set `0` on both ranks to disable. With DSpark, two CUDA ranks and at least two available streams, two to four verify windows share feed-forward work (up to 32 rows) on release MXFP4 or all TFQ v6 A8 experts. Startup times shared widths separately. Each window keeps its own attention and head. A lone stream uses its own prices. Other configurations keep separate windows. Blank, padded and other values are refused |
| `TF_ERNIE55_CONFIDENCE` | ERNIE 5.5's DSpark draft on CUDA: exactly `0` or `1`; default `1` (on). Blank is refused. `1` (default) gives the depth rule each greedy hold's chances from the draft's confidence head (each draft's, the drafts before it included), so a greedy stream's verify rows go by them; a sampled stream's stay the depth rule's own, as does every stream's when the draft folder has no confidence head. `0` reads and allocates no confidence head and leaves a greedy stream's verify rows to the depth rule's own rates. Tokens are the same either way |
| `TF_ERNIE55_DRAFT_HALVES` | ERNIE 5.5's DSpark draft at two ranks on CUDA: exactly `0` or `1`; unset or blank is `1`. `1` runs each block's head and Markov picks on each rank's half of the vocabulary (the other rank holds the draft's Markov head) and joins each row's halves on the device, keeping the lower half's pick unless the upper half's output is greater; `0` runs them whole on rank 0. The drafts and tokens are the same either way |
| `TF_ERNIE55_HEAD_HALVES` | ERNIE 5.5 at two ranks on CUDA: exactly `0` or `1`; unset or blank is `1`. `1` runs a greedy verify window's head on each rank's half of the vocabulary and keeps the lower half's pick unless the upper half's top logit is greater; `0` runs the whole head on both ranks. Tokens are the same either way |
| `TF_ERNIE55_L2PF` | ERNIE 5.5 on CUDA accepts exactly `0` or `1`. Unset is `1` on a GB10 (sm_121) and `0` on other GPUs. `0` disables prefetch. Blank is refused. With `1` and a peer, each rank reads up to 12 MiB of its next weights into L2 on a side stream during selected gathers, paced at 150 GB/s. This applies to forward calls of up to 8 rows or the model's row capacity, whichever is smaller, including verify windows, short prompts and short cuts after cache restoration. Longer calls and single-rank serving do no prefetch. Tokens are unchanged. |
| `TF_ERNIE55_PDL` | ERNIE 5.5 on CUDA (sm_90 on): exactly `0` or `1`; unset or blank is `1`. `1` launches the decode qmmf linears dependent (each loads its weights while the kernel before ends, then waits for it); `0` launches them plain. Tokens are the same either way |
| `TF_CUDA_POOL_AFTER_WARMUP` | Dense Qwen 3.5/3.8 on CUDA: exactly `0` or `1`; default `0` (blank is refused). `1` sizes the still-empty KV page pool again after warm-up from the free memory then measured, under the same reserve and cap; it applies only to a one-rank paged serve with `--prompt-cache-gib 0` and without `--slide` or vision, and other modes keep their startup pool. A pool that cannot keep its pages and the reserve is refused by name; `/memory` reports the decision |
| `TF_DRM_CARD` | A device path without control characters to a DRM card, or empty for `/dev/dri/card0`; read only while the carveout is on and its source is `drm` |
| `TF_QWEN4_CUDA_EXL3` | Qwen4 on CUDA: exactly `0` or `1`; default `0` (off). `1` admits Qwen4 EXL3 checkpoints on native CUDA using BF16 activations and KV, whose logits may differ from FP16 ExLlamaV3; unset, blank or `0` refuses EXL3 checkpoints and leaves non-EXL3 Qwen4 paths untouched |
| `TF_QWEN4_CUDA_EXL3_ITEMS` | Qwen4 CUDA EXL3 expert dispatch. Set to `16` to group already-selected token/expert pairs for passes of at least 16 rows. Default `0` uses per-expert dispatch. Shorter passes retain the default path. |
| `TF_QWEN4_CUDA_EXL3_OVERLAP` | Qwen4 CUDA EXL3: exactly `0` or `1`; default `1` (on). Blank is refused. Overlaps routed and shared experts for compatible gate and up pairs at 1–16 rows; set `0` to keep serial execution. Tracing, profiling and grouped prompt dispatch stay serial. |
| `TF_QWEN4_EXPERT_BLOCKS` | Qwen4 TFP6 packs on Metal: exactly `0` or `1`; default `0`, also when blank. `0` keeps the batched expert kernels and the default load budget. Both modes use one 32-lane SIMD group per row for routing. `1` runs passes of up to 32 rows before M5 with one threadgroup per column block for the routed and shared experts. Not exact when on: before M5 the block kernels quantize each 128-column block of a row's activations to int8 (scale max/127, round to nearest) before the dot products, where the default batched kernels there multiply the int8 weights by fp32 activations. That is a different precision, so `1` can change output bits and tokens; it is not qualified to equal `0`, and `TF_QWEN4_EXPERT_BLOCKS_CHECK=1` only counts the words that differ, it never refuses. Unset, blank or `0` keeps the default kernels and their tokens. Before M5, `1` also reserves the block work buffers in the load budget |
| `TF_QWEN4_TFP6_PREFILL_ROWS` | Qwen4 TFQ Metal: exactly `0`, `32`, `64`, `128` or `256`, default `0`; blank and other text are refused when the checkpoint opens. Unset or `0` keeps every prompt pass at the 16-row serving window, as before. `32` to `256` let a prompt pass take that many rows on Metal 4 devices whose kernels keep only a pass's last state, within the TFQ expert kernels' 256-row limit; if the wider plan does not fit in memory the open falls back to 16 rows. Before M5, and wherever a pass keeps every row's state, prompt passes stay at 16 rows. Expert routing, A8 inputs and mixing are per row, but on Metal 4 devices with tensor units the BF16 projection, attention and GDN kernels switch to their wide-tile forms from 32 rows, so output is not bit-exact with the 16-row default there. EXL3 checkpoints keep their own Metal 4 ladder. |
| `TF_QWEN4_TFP6_TIGHT_TILES` | Qwen4 TFP6 Metal: exactly `0` or `1`, default `0`. `1` caps routed expert grids at rows times top-k for 1–16 rows, removing only guaranteed-empty padded tiles. Kernels, valid group IDs, arithmetic and buffers stay unchanged. Inactive when `TF_QWEN4_EXPERT_BLOCKS=1`; wider batches retain the original grid. Device byte comparisons remain required before qualification |
| `TF_QWEN4_EXPERT_BLOCKS_CHECK` | Qwen4 TFP6 packs on Metal: exactly `0` or `1`; default `0`. With `TF_QWEN4_EXPERT_BLOCKS=1`, `1` runs both expert paths on every pass and logs `QWEN4_EXPERT_BLOCKS_CHECK` lines with the 16-bit words that differ; a non-zero count means the two paths' bits differ on that pass, and the block path's result is still the one served. On devices that support the 1024-thread router, the check also compares its picks and weights with those from the 32-lane router. The 32-lane result feeds the experts. Diagnostic: every expert pass runs twice, and its 24 MiB comparison snapshot is reserved in the load budget |
| `TF_QWEN4_METAL_GPU_SAMPLE_VERIFY` | Qwen4 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at Metal startup by name. `1` runs a single fixed-FP32-order Metal sampling and coupled speculative verification pipeline (penalties including repetition, temperature, top-k, top-p, min-p, keyed Gumbel noise on `(seed, stream_id, position, vocab_id)`, and GPU-side acceptance check) so plain decode and DFlash2 drafted verify produce bit-identical tokens without per-round full-vocab CPU round-trips. |
| `TF_QWEN4_METAL_PACKED_WIDE` | Qwen4 on Metal without tensor units: exactly `0` or `1`; default `0`; blank and invalid values are refused at Metal startup. `1` shares one final Metal compute barrier across eligible one-row BF16 wide projections writing disjoint column ranges of the same output row, preserving the existing kernels and exact output bytes. |
| `TF_QWEN4_METAL_PROJECTION` | `scalar`, `wide`, `auto`, or unset. Native Metal Qwen4 defaults (unset or blank) to wide loads for aligned dense weight-only projections of 1–4 rows, and main's tiled body otherwise. Short tails of larger projections keep the tiled body. `auto` selects wide loads for aligned 1–4 row projections on Apple Silicon Ultra GPUs and main's tiled body on non-Ultra (Base, Pro, Max) and unknown GPUs. `wide` selects wide loads for aligned 1–4 row projections on any Metal GPU; `scalar` forces main's body at every row count. All retain the same row arithmetic; other values are refused at Metal startup. |
| `TF_QWEN4_HC_INT8` | Qwen4 on macOS 26+ Macs with Metal 4 tensor units (M5+; runs on either the default Metal 3 queue or a `TF_METAL4=1` queue, without enabling the general `metal4_kernels` set): exactly `0` or `1`; default `0` (off). `1` enables opt-in H128-rotated INT8 NAX hyper-connection prefill for passes of at least 64 rows (`hidden=2048`, `streams=4`, `lowrank=256`). Not bit-exact when on: activations and HC weights are quantized per-row to `int8` after a 128-element Hadamard rotation, which can change output bits and tokens compared with the default BF16 path; unset or `0` leaves the default BF16 path untouched, and blank/whitespace or any other value is refused at Metal startup. |
| `TF_QWEN4_HC_CACHE` | Qwen4 on Metal 4 with `TF_QWEN4_HC_INT8=1`: exactly `0` or `1`; default `1`. `1` lazily caches the H128-rotated INT8 HC down/inject and up weights in private GPU buffers across prompt chunks; `0` re-quantizes them into reusable scratch buffers on every boundary. Inactive when `TF_QWEN4_HC_INT8=0`; blank/whitespace or any other value is refused at Metal startup. |
| `TF_QWEN4_INT8_DENSE` | Qwen4 EXL3 on macOS 26+ Macs with Metal 4 tensor units (M5+; runs on either the default Metal 3 queue or a `TF_METAL4=1` queue, without enabling the general `metal4_kernels` set): exactly `0` or `1`; default `0` (off). `1` enables opt-in INT8 NAX dense EXL3 prefill for `mul1` 4/6/8-bpw projections at `rows >= 32` (`k` in `1024..4096` multiple of `1024`, `n` multiple of `128`). Not bit-exact when on: activations and decoded EXL3 weights are quantized to `int8` for `int8 x int8 -> int32` tensor-core matmuls, which can change output bits and tokens compared with the default BF16/FP16 path; unset or `0` leaves the default path untouched, and blank/whitespace or any other value is refused at Metal startup. |
| `TF_QWEN4_INT8_MOE` | Qwen4 EXL3 MoE on macOS 26+ Macs with Metal 4 tensor units (M5+; runs on either the default Metal 3 queue or a `TF_METAL4=1` queue, without enabling the general `metal4_kernels` set): exactly `0` or `1`; default `0` (off). `1` selects the NAX EXL3 expert loader and enables opt-in INT8 NAX routed EXL3 MoE prefill for pair-repacked `mul1` 4/8-bpw experts at `rows >= 32` (`hidden` and `intermediate` in `512..4096` multiples of `512`). Not bit-exact when on: routed activations and decoded EXL3 weights are quantized to `int8` before NAX tensor-core matmuls, and shorter passes use the NAX EXL3 expert path, which can change output bits and tokens compared with the default path; unset or `0` leaves the default path untouched, and blank/whitespace or any other value is refused at Metal startup. |
| `TF_QWEN4_PROFILE` | Whole u64 decode-token count; default `0` (off). Native Metal Qwen4 logs each layer part's GPU and host-encode time per decode token every N tokens; `1` means every 64. Diagnostic: it waits at each part, so tokens run slower, but the same kernels run in the same order |
| `TF_QWEN4_PROFILE` | Whole u64 decode-token count; default `0` (off). Native Metal and CUDA Qwen4 log each layer part's GPU and host-encode time per decode token every N tokens; `1` means every 64. Diagnostic: it waits at each part (CUDA times each part with stream events), so tokens run slower, but the same kernels run in the same order |
| `TF_PLE_READAHEAD` | Exactly `0` or `1`; default `1`. Native Qwen4 (Metal and CUDA) advises the OS of the pages of every PLE row a prefill window will read (`madvise(MADV_WILLNEED)`) before reading them, so page-ins of a table larger than the page cache overlap; the rows and tokens are the same either way. `0` reads the rows unadvised, for comparison. |
| `TF_Q27_COPY_ROWS` | Whole u32 count; zero disables copied rows; default 48 |
| `TF_Q27_INLINE_SUMS` | Metal: exactly `0` or `1`, default `0`. On tensor units, `1` folds the sums pass into eligible Qwen27 decode and DFlash2 Q4 projections that fit in 32 KiB of threadgroup memory. |
| `TF_Q27_DRAFT_TWINS` | Metal: exactly `0` or `1`, default `0`. Without tensor units, `1` lets Qwen27 DFlash2 Q4 linears use startup-verified scalar and paired matmul variants. |
| `TF_Q27_DRAFT_SLOTS` | Whole u32 count, clamped to 1 through the lane stream limit; default 8. DFlash2 and DSpine draft for at most the smaller of this count and the admitted streams, and none without a drafter. Under `--mtp-drafts` the MTP head drafts every stream and this does nothing. |
| `TF_Q27_DFLASH_ADAPTIVE_BLOCK` | Qwen3.8-27B on Metal: exactly `0` or `1`; default 0. `1` lets a lone stream's DFlash2 block narrow from 16 to 8 rows after 8 consecutive rounds landing at most 4 tree drafts, and return to 16 after a round landing 6 or more. Only the drafter's proposal changes. |
| `TF_Q27_DFLASH_ABSORB_BATCH` | Qwen3.8-27B on Metal: exactly `0` or `1`; default `1` (on). Absorbs a shared round's new DFlash2 taps for up to 128 rows across streams in one pass, each stream's results in its own caches; set `0` to run each stream separately. |
| `TF_Q27_PATH_AUDIT` | Qwen 4B with a tied head on one Mac: exactly `0` or `1`; default `0`. A diagnostic: `1` logs each one-row round's token id with digests of every layer's input, the logits and, at a stream's release, its GDN and KV state, and keeps rounds off the async queue. The logs carry token ids, so treat them as request content. Off its target, startup refuses it. |
| `TF_Q27_PATH_B` | Qwen 4B with a tied head on one Mac: a whole number `0` to `3`; default `0`. Bit 0 keeps block 0's one-row GDN projections for up to 512 token ids and copies a kept one back in place of recomputing it (refused with `--myelin`). Bit 1 drafts copy rows from the stream's own token history, each verified before it lands; it needs drafts and copy rows on. Off its target, startup refuses it. |
| `TF_Q27_PATH_BOUND` | Qwen 4B with a tied head on one Mac: exactly `0` or `1`; default `0`. `1` lets a lone unmasked sampled decode row with top-k at most 128 skip each 128-logit span whose magnitudes cannot enter its top-k; the token and refusals are those of the plain draw, and a span holding a non-finite logit is never skipped. Set on any other model, a pair, MTP or a drafter, startup refuses it. |
| `TF_Q27_PATH_ROWS` | Qwen 4B with a tied head on one Mac: a whole number `0` to `3`; default `0`. For one-row decode dispatches of the qk projection, bit 0 sums K slices for the live row only and bit 1 compiles the matrix's group count in; each adds its own pipeline, with the slices added in the same order. Prompt and multi-row dispatches keep the shared pipeline. Off its target, startup refuses it. |
| `TF_Q27_PATH_SHARE` | With `TF_Q27_PATH_B` bit 1 only: a whole number `0` to `64`; default `0`. In a shared round where history copies are a minority, they yield to the other streams; a copy whose match is at least this long keeps its rows. `0` never keeps them. Read once at startup. |
| `TF_Q27_GPU_SEEDED_DRAW` | Qwen3.8-27B on Metal: exactly `0` or `1`; default `0`. `1` also draws seeded next tokens (temperature above 0, top-k 1 to 64) on the GPU with a software binary64 sampler whose exp and log are polynomials, not the host's libm; its bit equality with the host draw rests on the device sampler test. Unset, blank or `0` keeps seeded draws on the host. Greedy draws run on the GPU either way |
| `TF_Q27_STACK_ROWS` | Exactly `0` or `1`; default `0`. `1` batches mixed-stack lane members over prompt rows and copies their output columns at the fused stride. Off preserves one lane product per row; separate from `TF_Q27_FIVE_BYTES`. |
| `TF_Q27_FIVE_BYTES` | Exactly `0` or `1`; default off. `1` uses byte-code prompt products for eligible 5-bit, group-64 matrices on tensor units. Other matrices keep their existing kernels |
| `TF_Q27_KV_GROW` | Qwen3.8-27B on Metal: `0` (the default: every slot holds the whole context) or a row count that is a multiple of 16, at most 4294967280; blank and other text are refused. A slot starts at that many rows, grows to a need rounded up to the step or a quarter more, at most the context, and gives the rows back when its stream ends; drafter tap rings grow the same way. Read when the K/V is not paged; checked at every Metal start |
| `TF_MTP_DRAFTS` | Whole u32 count, clamped to 1 through the drafter's window less one (`0` is clamped to `1` on SenseNova-Loop MTP); existing depth when unset (`3` on SenseNova-Loop MTP) |
| `TF_CUDA_PREFILL_TRACE` | Exactly `0` or `1`; default off. One Qwen CUDA prompt stage ledger on stderr; event polling only, no additional waits. Physical RSS peak is process lifetime including instrumentation. |
| `TF_TIMING` | Exactly `0` or `1`; default off (each call's wall time on stderr while set) |
| `TF_LORA_CACHE_MIB` | Positive whole MiB count whose byte size fits the platform, or empty for 4096 MiB: what MOSS-Image's cached runtime LoRAs may hold on the device ([recipe](recipes/moss-image-runtime-lora.md)); other values are refused at server startup |
| `TF_LORA_DIR` | A folder path without control characters, used as given: where MOSS-Image reads the runtime LoRAs a request's `loras` names ([recipe](recipes/moss-image-runtime-lora.md)). Unset or blank reads the checkpoint's `loras` folder; other values are refused at server startup |
| `TF_NO_TREES` | CUDA and HIP: exactly `0` or `1`; default off. `1` keeps the drafter's chains only, and retains precedence over `TF_DRAFT_NODES` |
| `TF_DFLASH_QL_SPAN` | Exactly `0` or `1`; default off. `1` drafts a ModelOpt NVFP4 or FP8 head over the DFlash2 vocabulary spans; other head formats stay whole |
| `TF_DFLASH_GRAPH` | Exactly `0` or `1`; default off. `1` replays DFlash2 holds and live absorbs from CUDA graphs, with the same kernels and arguments in the same order |
| `TF_X_DECODE_FEEDBACK` | CUDA: exactly `0` or `1`, default `0`; other text is refused at startup by name. `1` is refused by name on every CUDA open path, MOSS-Image included, and by the direct CLI: the device token feedback ring (zig/src/cuda/decode_feedback) is dormant until a CUDA family decodes through it |
| `TF_X_PROBE_CACHE` | Qwen CUDA startup: `0` (default/off), `1` (cache), `verify` (fresh probe and comparison). Cache identity binds the existing resolved kept-state key as well as code, checkpoint, device and process settings. |
| `TF_X_PROBE_CACHE_DIR` | Optional directory override for this cache; unset uses the user cache directory. |
| `TF_X_DRAFT_CACHE` | Qwen CUDA drafter startup: exactly `0` or `1`, default `0`. Reuses verified quantized affine-4 weight bytes for unchanged source and geometry; a miss or disagreement quantizes normally. |
| `TF_X_DRAFT_CACHE_DIR` | Optional directory override for this cache; unset uses the user cache directory. |
| `TF_X_DRAFT_ATTN_KV` | Qwen CUDA drafter: exactly `0` or `1`, default `0`; selects staged-key DFlash2 attention partials for four-to-one query/KV heads and blocks divisible by four. Device byte-equality and performance qualification are required before enabling. |
| `TF_X_DRAFT_GATHER` | Qwen CUDA drafter: exactly `0` or `1`, default `0`; selects 16-byte tap gathers when the concatenated width is divisible by eight; other widths keep the scalar gather. Device byte-equality and performance qualification are required before enabling. |
| `TF_QWEN_DRAFT_FULL_HEAD` | Exactly `0` or `1`; default on. Read once when a CUDA DFlash2 drafter starts. Every hold with a wide stream goes through one full head, one top-k and one word readback; `0` restores the split path, and all-narrow holds are unchanged |
| `TF_QWEN_GRAPH_STATS` | Exactly `0` or `1`; default off. Read once when a CUDA DFlash2 drafter starts. `1` prints per-stream-count, width-mode and width-mask hold counters at shutdown: captures, replays, eager frames, key misses, evictions and width-not-graphable frames. It changes no launches or tokens |
| `TF_MTP_TREES` | Exactly `0` or `1`; default off (1 turns the MTP drafter's trees on) |
| `TF_MTP_BATCH` | Exactly `0` or `1`; default on. `0` keeps one stream at a time |
| `TF_QWEN_KEEP_LATE` | Exactly `0` or `1`; default off |
| `TF_QWEN35_CUDA_TAIL` | Exactly `0` or `1`, read when a Qwen 3.5/3.8 CUDA prompt cache opens; default off. `1` keeps a raw prompt's last chunk start as a checkpoint on a single device (no `--slide`, drafter, MTP drafts or `--confidential-keep-seconds`); it marks only a start the pass already has and splits no chunk. |
| `TF_QWEN35_CUDA_FORK_PREFILL` | Exactly `0` or `1`, default off. `1` lets concurrent dense Qwen 3.5/3.8 CUDA text requests reuse a matched in-flight checkpoint without declaring a shared prefix. It requires a local prompt cache, one device, multiple lanes, and the stock 4,096-row grid. Discovery considers uncapped requests below 32K with no explicit chunk starts, remote prefill, drafter, sliding weights, or reduced-precision switches. |
| `TF_QWEN35_CUDA_ANCHOR` | Exactly `0` or `1`, read when a Qwen 3.5/3.8 CUDA server opens; default off. With `TF_QWEN_REQUEST_STARTS=1` and `TF_QWEN35_CUDA_TAIL=1`, `1` cuts a raw prompt of at least 1088 tokens once more at a 128-aligned start 64 to 191 tokens before its end, so prompts that differ only in their last tokens share that checkpoint. The extra cut can change prompt arithmetic |
| `TF_QWEN35_CUDA_INLINE` | Exactly `0` or `1`, read when a Qwen 3.5/3.8 CUDA engine loads; default off. With `TF_QWEN35_CUDA_ANCHOR`, `TF_QWEN_REQUEST_STARTS` and `TF_QWEN35_CUDA_TAIL` all `1`, an eligible ModelOpt prompt pass runs through the aligned cut in one pass and copies the recurrent state at the cut into borrowed workspace, instead of stopping there for a second pass |
| `TF_Q35_GROUP_PROJ` | Exactly `0` or `1`, read when a ModelOpt checkpoint loads on CUDA (sm_90 or newer); default off. `1` runs Qwen 3.5 same-input decode projections (MLP gate and up, GDN `in_proj_qkv` and `in_proj_z`, `in_proj_a` and `in_proj_b`, attention q, k and v) as one launch per group, each projection with its own tile and K slices, so outputs keep their bits |
| `TF_QWEN_KV_PAGE_TEST` | Whole page size from 1 to 2147483647; unset off. Each cache's own buffer reads through a table of n-position pages in reverse order (checks) |
| `TF_INKLING2_EXL3_DIR` | Optional directory path without control characters, selecting real Inkling 2 Small EXL3 pack headers for the opt-in host test; unset or blank skips that test. It changes no served behavior |
| `TF_QWEN_REQUEST_STARTS` | Qwen 3.5/3.8 on CUDA: exactly `1` turns it on; unset or any other text is off. Without `TF_QWEN_KV_SHARE`, prompt passes cut at each message start (the cuts can change prompt arithmetic). With `TF_QWEN_KV_SHARE=n`, the shared store keeps a state at the latest four message starts, each floored to the 4,096-row compute grid, so an edited earlier message resumes there |
| `TF_QWEN_KV_SNAPSHOT_GPU` | Qwen on CUDA: exactly `0` or `1`; unset, blank or `0` keeps shared-prefix snapshots in pinned host memory. `1` keeps up to `n` of them on the device under `TF_QWEN_KV_SHARE=n`, a failed device allocation falling back to the host. Other text, which older builds read as off, is refused at a CUDA start |
| `TF_QWEN_POOL_LOG` | Exactly `0` or `1`; default off (the pool's census after a prompt pass) |
| `TF_COST_KEY_TRACE` | Exactly `0` or `1`; default off (each cost key's parts on stderr) |
| `TF_Q27_POCKET_OFF` | `all`, or a list of `layer:neuron` pairs; default off (pocket diagnostics) |
| `TF_Q27_TAIL` | Exactly `off`; default off — each nudged sequence's tail rows are the backward's rows |
| `TF_Q27_GEMM` | Exactly `narrow`; default the 128x128 tiles |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | A finite GiB amount; the HIP admission's floor (0.5, or 2 on shared memory) and the memory's size still bound it |
| `TENSORFOLD_HIP_MEMORY_LIMIT_GB` | A positive finite GiB amount whose byte count fits a 64-bit size |
| `TF_HIP_ASYNC_PLE` | Exactly `0` or `1`; default off. `1` overlaps Flash Next HIP prompt PLE n-gram table hashing, gathering, and H2D upload on a double-buffered background worker and copy stream (`ple_pipe.zig`). It copies the exact same `local`, `words`, `scales`, and `biases` bytes as `gatherLater` (bit-exact with default serving) and falls back cleanly to `gatherLater` when a prompt segment exceeds the pipe's `max_rows` cap. Unset keeps the default; blank and other values are refused at server startup |
| `TF_HIP_GFX12_WMMA` | Exactly `0` or `1`; default off. `1` runs the prompt products of MLX affine weights on gfx12's (gfx1200, gfx1201) matrix-core tiles, which are faster. These tiles add up each group's products in another order than the default dot2 tiles, so some prompt values change by 1 fp32 ULP and **output tokens can differ** from the default, also at temperature 0. `--policy matrix=off` still keeps the dot2 tiles. Other GPUs ignore it; blank keeps the default; other values are refused at server startup |
| `TF_HIP_IDX_WMMA` | Exactly `0` or `1`; default off. `1` runs Flash Next sparse indexer block scores on gfx11/gfx12 BF16 WMMA tiles instead of the default fp32 scalar kernel; it is meant for long context and has no quality or timing receipt yet. WMMA sums the 128-dim dot product in 16-wide bf16 matrix steps rather than the default lane/xor fp32 order, so score bits are **not bit-exact** with default serving and selected blocks or output tokens can differ; within `TF_HIP_IDX_WMMA=1`, plain and tree decode share the exact same WMMA reduction order. A call takes WMMA only with BF16 pooled keys, 4 index heads of 128 dims, 16-byte aligned operands and, in tree decode, 1-16 rows; every other call, `--policy matrix=off`, `--policy fuse=reference` and GPUs without matrix units keep the fp32 kernel. Unset or empty keeps the default; text other than `0` or `1`, including spaces or padded values such as ` 1`, is refused at server startup |
| `TF_HIP_HEAD_SCREEN` | Exactly `0` or `1`; default off (also selectable via `--policy head_screen=on` or `TF_POLICY=head_screen=on`). `1` enables the certified-lossless 4-bit + 4-bit residual LM-head screen for single-rank gfx1200/gfx1201 EXL3 BF16 decode heads (`K <= 4096`, `N / 128 <= 2048`): Stage 1 scores all columns with provable Cauchy-Schwarz L2 upper bounds, rescores top candidate blocks with the exact EXL3 linear, refines surviving columns with Stage 2 residuals, and rescores every surviving block whose upper bound reaches the exact top-k threshold, certifying bit-exact greedy argmax and top-k candidate sets. Grammar masks, penalties, forced tokens, full-row keeps, `top_k == 0`, tensor parallelism, `--policy kernels=reference`, non-EXL3 heads, and non-gfx12 GPUs keep the full head. Unset or empty keeps the default; text other than `0` or `1` is refused at server startup |
| `TF_DSPINE_WINDOW` | Qwen3.8-27B on CUDA with a DSpine `--drafter`: whole row count 16 through 8192 that narrows the drafter's sliding window; it must be at least the block (16) and at most the checkpoint's own `sliding_window`, else the drafter is refused when it opens; unset or blank keeps the checkpoint's (8192 for tencent/Qwen3.8-27B-DSpine-b16) |
| `TF_DRAFT_NODES` | CUDA and HIP: whole native-size nonnegative count, capped by the drafter's window; zero disables trees |
| `TF_DRAFT_STATS` | Exactly `0` or `1`; default off. `1` logs the external drafter's offer/keep counters a round |
| `TF_DRAFT_DEBUG` | Exactly `0` or `1`; default off. `1` logs the external drafter's per-round decisions |
| `TF_ROUND_PROFILE` | Exactly `0` or `1`; default off. `1` prints the drafted round's phase timings a round |
| `TF_HOLD_PROFILE` | Exactly `0` or `1`; default off. `1` prints the drafter hold's phase timings a hold |
| `TF_TAP_DEBUG` | Exactly `0` or `1`; default off. `1` dumps the first absorbed tap rows for the drafter probe |
| `TF_STAGE_DUMP` | Exactly `0` or `1`; default off. `1` dumps the staged frame conditioning at the first staged rounds |
| `TF_SURGERY_DUMP` | Exactly `0` or `1`; default off. `1` dumps the drafter head's surgery buffers once |
| `TF_BODY_GATE_DUMP` | Exactly `0` or `1`; default off. `1` dumps the body fixture gate's A/B inputs and outputs |
| `TF_RING_POISON` | Exactly `0` or `1`; default off. `1` poisons the tap ring's free slots for the ring probe |
| `TF_VERIFY_SINK_AUDIT` | Every start: exactly `0` or `1`, read once; unset is `0`; blank and other text are refused at startup by name. `1` is a debug audit of padded verify rounds: each pool (full-attention KV, sliding-window KV, recurrent state, drafter KV) keeps a reserved sink slot that every padding row writes, the sinks and the rows a round commits are filled with NaN canaries, and every live page outside those rows is hashed (SHA-256) before and after each verify step. A changed page, a committed row left unwritten or one that read a canary fails the step with an error naming the pool and slot. No device engine runs the audit yet, so the server, the native CUDA start and the direct CUDA CLI refuse `1` by name; `0` adds no work and changes no bytes. The host reference step and its tests (`zig build test-verify-sink-host`) run it. |
| `TF_WORDS_DUMP` | Exactly `0` or `1`; default off. `1` dumps the target's staged words buffer once |
| `TF_DRAFT_F32ACC` | Exactly `0` or `1`; default off. `1` runs the drafter module staging's width-mate accumulator face |
| `TF_LILICORR_DEVICE` | Exactly `0` or `1`; default off. `1` runs the lilicorr hold's score chain on the device |
| `TF_LILICORR_FIXTURE` | A path without control characters: the LiLiCorr golden battery's fixture directory |
| `TF_BODY_FIXTURE` | A path without control characters: the body fixture gate's fixture directory |
| `TF_QMMF_HALF_BELOW` | Whole native-size nonnegative block count; zero disables half tiles; default 96, or two blocks per SM with `TF_QMMF_HALF_BN=1` |
| `TF_QMMF_PROMPT16_SMALLM` | Exactly `0` or `1`, read when CUDA prompt kernels load; default off. `0` keeps the classic FP8 tile; `1` opts in to the 16-row tile, which no served model family is qualified on yet. The 16-row tile is selected only for per-tensor FP8 with K=5120, N=1024 and 17≤M≤128 on SM120 with 82 physical SMs (RTX 5090 Mobile); other geometries keep the classic tile |
| `TF_QWEN35_CUDA_NVFP4_PREFILL_V2` | Exactly `0` or `1`, default off. Dense Qwen ModelOpt NVFP4 prompt calls from 128 rows on sm_121 use experimental two-stage tiles. Other paths keep their current launch. Compiler resources, GPU byte equality and performance remain pending; see [the experiment](recipes/qwen-nvfp4-prefill-v2.md). |
| `TF_THOR_UNION` | Exactly `0` or `1`, default off. Opts into the Thor (`sm_110`) exact 262K sparse block-union pre-pass (`tf_thor_union`, 10-row grouped page table and union bitmasks); unset or `0` keeps the default path. |
| `TF_QWEN35_CUDA_THOR_W4A16` | Exactly `0` or `1`, default off. Enables experimental cuBLASLt gate/up for 4,096-row dense Qwen3.8-27B NVFP4 prompt calls on a 20-SM Thor (sm_110). The engine reserves one shared 170 MiB BF16 weight buffer plus the selected cuBLASLt algorithm's workspace, capped at 32 MiB. Service-level qualification is pending. |
| `TF_QWEN_NVFP4_SK1` | Exactly `0` or `1`; default off, read when Qwen ModelOpt kernels load. On sm_120/sm_121, `1` runs N=6144/K=5120 QMMF tiles in one CTA while retaining both original K-slice sums and their final addition. Other shapes and prompt16 stay as before. Refuses combination with `TF_QMMF_HALF_BN=1` or `TF_Q35_GROUP_PROJ=1`. Device equality, compiler-resource and performance checks are pending; see [the experiment](recipes/qwen-nvfp4-sk1.md) |
| `TF_QMMF_HALF_BN` | Exactly `0` or `1`, read when a CUDA lane loads; default off. `1` also gives FP4, FP8 and FP8G decode calls of 16 rows or fewer the 32-column half tile, below `TF_QMMF_HALF_BELOW` blocks (default two per SM, so 340 on 170 SMs and 96 on 48). Columns split, never K, so every output keeps its bits |
| `TF_DENSE_DECODE_GRAPH` | Exactly `0` or `1`, read when the CUDA dense engine loads; default on. `1` replays each decode step as a captured CUDA graph with the same kernels and arguments; `0` launches the step's kernels one by one |
| `TF_QMMF_EXACT_TILE` | Exactly `0` or `1`; default off. Experimental NVFP4 MLP 16x128 tile on sm_120/121, at 1–16 rows for N17408/K5120 and N5120/K17408. Keeps the original K split and merge. Other shapes, formats, devices, grouped calls and explicit half-tile mode keep their existing path. Device byte-equality, compiler-resource and performance qualification remain pending. |
| `TF_DENSE_PROMPT_BF16` | Exactly `0` or `1`; default on |
| `TF_TFQ5_SHAPE_SPLIT` | Metal TFQ5 decode (1-8 rows): exactly `0` or `1`; default `0`. `0` keeps the split-K chosen from the shape and the row count. `1` chooses it from the shape alone, so each of 2-8 batched rows sums in the same order as a one-row run; batched tokens can then differ from the default |
| `TF_DENSE_ROWS_COLS` | CUDA `dense_rows`: exactly `0` or `1`; default off. `1` selects the column-batched unscaled and scaled variants when the fatbin carries them; a missing variant keeps the default dispatch. Output arithmetic is unchanged, and unset, blank or `0` keeps the default dispatch |
| `TF_HY4_MEM_FLOOR_GIB` | Whole GiB of MemAvailable below which `tf-hy4-cuda-generate`'s loader stops; default 10 |
| `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS` | Exactly `0` or `1`, checked when the CUDA backend starts; default off ([profiles](profiles.md)) |
| `TF_PROMPT_INTERMEDIATE` | Exactly `0` or `1`, checked when the CUDA backend starts; default off. `1` keeps Flash Next's ladder of intermediate prompt-cache checkpoints under a long prompt's history |
| `TF_Q35_DFLASH_CONTEXT_HOLD` | Exactly `0` or `1`, read when a CUDA DFlash2 adapter is constructed; default 0. Experimental N15 policy: an eight-row proposal pass only when every member has fewer than 16384 absorbed target-context tokens (`hold.position - 1`, independent of restored prompt-cache hits), requests at most 7 drafts and has no explicit lane shape; otherwise the original sixteen-row pass. The N15 node budget, depth controller and target verification/sampling are unchanged. Short passes use eager launches; long or mixed frames keep the original path. Existing `TF_TIMING=1` labels short passes `context_hold_rows8`; keep timing off for measurements. Not performance-qualified |
| `TF_Q35_DFLASH_ABSORB_BATCH` | Exactly `0` or `1`, checked when the CUDA backend starts; default `1` (on). Runs a shared round's live DFlash2 absorbs (two or more streams) as one pass over every stream's kept rows, each row's arithmetic unchanged; set `0` to absorb each stream separately |
| `TF_Q35_DFLASH_DIRECT_ABSORB` | Defaults to `0`. With `1`, eager CUDA DFlash2 on GB10 with dense Qwen3.8-27B MLX 4-bit reads aligned, contiguous kept taps directly from the device ring. Wrapped and sparse paths, prompts, CUDA graph absorbs and shared absorb batches retain their gathers. |
| `TENSORFOLD_LFM2_KV_PAGES` | Exactly `0` or `1`, checked when the CUDA backend starts; unset leases pool pages ([profiles](profiles.md)) |
| `TENSORFOLD_LFM3_KV_PAGES` | Exactly `0` or `1`, checked when the CUDA backend starts; unset leases pool pages ([profiles](profiles.md)) |
| `TENSORFOLD_UNIFIED_HOST_COUNTS` | Exactly `0` or `1`, checked when the CUDA backend starts. An integrated GPU on Linux admits against `/proc/meminfo` with `1` and against the CUDA pool with `0`; unset, it reads the pool under WSL2 (`WSL_DISTRO_NAME` set) and `/proc/meminfo` otherwise ([Windows](WINDOWS.md)) |
| `TF_HEAD_GEOMETRY` | Whole native-size nonnegative geometry count in the head benchmark |
| `TF_ROCE_GID_INDEX` | Whole index 0 through 2147483647; unset searches for a RoCE v2 IPv4 GID |
| `TF_ROCE_MAX_KB` | Whole KiB cap from `1` through `4194303` (default `4096`); largest per-rank gather carried by RoCE before falling back to NCCL |
| `TF_QWEN35_ATTN_ALL_ROWS` | Qwen3.8 on CUDA: exactly `0` or `1`; unset, empty or `0` keeps the current BF16 decode attention launches. `1` uses the existing rows kernel at every context length and skips the separate partial launch for decode windows wider than one row. The kernel contract compares output bytes against the original dual-launch path |
| `TF_QWEN35_GPU_ACCEPT` | Qwen3.5 on CUDA: exactly `0` or `1`, read once at engine start; default off. Unset, empty or `0` keeps the drafted verify's acceptance on the host, as before, and loads no tree-round kernel. `1` loads the shared tree-round kernel and accepts each verify segment in one GPU launch. A host test holds the round's contract to the host acceptance; the two have not been compared on a GPU yet |
| `TF_QWEN3_CUDA_ONE_ROW` | Qwen3 dense checkpoints on CUDA (embedding, reranker and the ASR text model): exactly `0` or `1`, read when the projections load; unset, empty or `0` keeps one cuBLASLt algorithm a projection at every row count and builds no 1-row probe. `1` also asks cuBLASLt for 1-row algorithms and lets a 1-row call run the first that keeps one K order and gives the batch algorithm's bits on 64 seeded probe rows; the probe samples inputs, it does not prove every input keeps its bits |
| `TF_QWEN_PDL` | Qwen3.8 on CUDA: exactly `0` or `1`, read once. Unset, the ModelOpt qmmf lanes and the glue kernels launch as programmatic dependent launches on sm_12x GPUs (GB10, RTX 50 series) and plainly on every other GPU; `1` makes them dependent on any sm_90 or newer GPU, `0` makes them plain everywhere. A dependent launch lets a kernel begin (the qmmf lanes load their weights) while the one before it finishes, and it waits for that kernel's output before reading it, so tokens keep their bits |
| `TF_QWEN_DECODE_W2` | Qwen3.8-27B on CUDA (sm_120 and newer) with `--kv-cache fp8`: exactly `0` or `1`, read once; unset is `0`. `1` sends a decode window of 6 to 10 rows of one stream over a whole (unpaged) cache of at least 139,264 tokens through `tf_q35_attn_rows8_w2_whole`, a warp a 16-row tile with the keys staged by `cp.async` and two blocks an SM, instead of `tf_q35_attn_rows8_whole`. Every partial bit equals the original kernel's, so tokens are unchanged; MT2's envelope, paged caches, other row counts and shorter caches keep their kernels. |
| `TF_QWEN_PROMPT_SPLITK` | Qwen3.8-27B on CUDA with `--kv-cache fp8`: exactly `0` or `1`, read once; unset is `0`. `1` runs a prompt chunk of 1 to 64 rows through split passes that spread the cached keys over every SM (tile maxima, a running-maximum scan, the weights, then the fold a head) instead of one block of the tile kernel a head pair, which leaves most SMs idle when a turn adds a few rows to a long conversation. Every output bit equals the tile kernel's, so tokens are unchanged; chunks of more rows, bf16 caches and other head layouts keep the tile kernel. The passes borrow the decode partials and logits scratch, so no memory is added. |
| `TF_QWEN_PROMPT_SPLITK_VERIFY` | With `TF_QWEN_PROMPT_SPLITK=1` or `TF_QWEN_PROMPT_COOP=1`: exactly `0` or `1`, read once; unset is `0`. `1` also runs the tile kernel on every chunk of those paths and stops the process when any output bit differs. A check for new GPUs and checkpoints, slower than either path alone. |
| `TF_QWEN_PROMPT_COOP` | Qwen3.8-27B on CUDA with `--kv-cache fp8`: exactly `0` or `1`, read once; unset is `0`. `1` runs a prompt chunk of 49 to 1,536 rows through a kernel that shares each 16-row fold of the tile kernel over 2 to 4 warps, so that a chunk too small to fill the card with the tile kernel's blocks uses more SMs. A block shape is chosen per chunk from the predicted waves, on a 170-SM card (the SM count the shapes' block times were measured on; a card of another SM count keeps the tile kernel); a chunk the tile kernel already runs in one or two nearly full waves keeps it. Every output bit equals the tile kernel's, so tokens are unchanged; bf16 caches and other head layouts keep the tile kernel. No memory is added. |
| `TF_QWEN_INT8_TILES` | Qwen3.8-27B on CUDA with `--prompt-precision int8`: exactly `0` or `1`, read once; unset is `0`. `1` lets a prompt projection take a 64 x 128, 32 x 128 or 16 x 64 tile of `tf_w4a8_prefill`'s body when that is predicted to run sooner, which is the case where the 128 x 128 grid leaves SMs idle (a chunk of a few rows or a short turn). The tile is chosen per projection from its shape, on a 170-SM card (the SM count the chooser's constants were measured on); a card of another SM count keeps the 128 x 128 tile. A tile changes only which outputs a block holds, so every output bit equals `tf_w4a8_prefill`'s and tokens are unchanged; larger chunks keep the 128 x 128 tile. |
| `TF_LOOP_ADAPTER` | The path of a Looped Qwen3.8-27B adapter's `.safetensors` file, with its `.json` beside it; read only when `--loop-adapter` is not given, and with `--loops N` (2 to the adapter's `T_max`) it runs layers 24 to 39 of a dense BF16 Qwen3.8-27B N times on CUDA. The path must not contain control characters; unset or blank reads no adapter, and the forward, the tokens and the saved-state keys are main's. An adapter file in the model folder never turns the loop on. Without `--loops`, or with `--loops 1`, the adapter is not used. |
| `TF_LOOP_GUARD_STRICT` | `0`, `1`, `true`, `false`, `on` or `off` (any case); unset, blank or `0` keeps the default thinking- and answer-phase loop-guard thresholds. `1` opts in to earlier cycle detection (thinking periods 1-32 after 32 warm-in tokens, answer periods 1-16 with at least 64 repeated tokens, and long-cycle minimum repeat 36). |
| `TF_QWEN_MERGE_WIDE` | Qwen 3.5/3.8 on CUDA: exactly `0` or `1`, read once; unset is `0`. `1` merges an attention layer's chunks with 256 threads a head and row, one for each of the head's 256 values, instead of one warp that walks 8 values a lane (`tf_q35_attn_merge_wide` in place of `tf_q35_attn_merge`). Each thread runs the warp kernel's loop over the chunks for its value, so every output has the same bits and tokens are unchanged. It covers every launch of that merge: decode windows over bf16 and fp8 caches, whole and paged, with the MT2, w2 and rows kernels, and prompt forwards that take the decode partials; the drafter's merge keeps its own kernel. |
| `TF_QWEN_MLP_SEG` | Qwen 3.5/3.8 dense on CUDA off GB10: exactly `0` or `1`, read once; unset is `0`. `1` runs the MLP gate and up projections of a decode window of 1 to 16 rows as one segmented launch instead of two launches, as the key and value projections already run. Each projection keeps the bits of its own launch, so replies do not change. |
| `TF_QWEN_LAZY_SAVE` | Qwen 3.5/3.8 on CUDA: exactly `0` or `1`, read once; unset is `0`. `1` leaves a kept prompt state's key/value rows in the whole (unpaged) cache that wrote them: a save copies only the recurrent state, and a restore into the same cache copies only that back. The rows reach the host, into one pinned buffer a conversation's states share as prefixes, before the cache rewrites them or the disk tier reads the state. A save leaves its rows only when a host buffer already has room for them (the cache's own, or a budgeted spare it then takes); otherwise it copies everything as with the switch unset, so no turn pins more than it does today. A conversation's buffer is freed with the last state that reads it. States are charged their full size against `--prompt-cache-gib`, as with the switch unset. Bytes are only moved, so tokens and output are unchanged; paged caches and device-memory saves keep today's path. |
| `TF_QWEN_LAZY_SAVE_VERIFY` | With `TF_QWEN_LAZY_SAVE=1`: exactly `0` or `1`, read once; unset is `0`. `1` also copies every lazy save's rows to the host and, at every restore that copied no rows, compares the cache's rows with them piece by piece, logging each difference as `VERIFY:`. A check, slower than either path alone. |
| `TF_QWEN_STARTS_MERGE` | Qwen 3.5/3.8 on CUDA with `TF_QWEN_REQUEST_STARTS=1`: exactly `0` or `1`, read once; unset is `0`. `1` runs neighbouring message-start chunks of a prompt pass as one forward of up to 4,096 rows (the `TF_QWEN35_CHUNK_SOLO` rows where a solo pass applies), so a conversation of short messages is read in full forwards instead of one small forward a message. The cuts, the kept states and the positions a later request resumes from stay where `TF_QWEN_REQUEST_STARTS` puts them; a chunk of 16 rows or fewer runs alone, a kept mark ends a merge, and an int8 projection that falls back does so chunk by chunk, so kept states keep their bytes and tokens are unchanged. Off on GB10, for prompts with images, for MTP suffix cuts, and for an int8 solo pass (`TF_QWEN35_CHUNK_SOLO` with `--prompt-precision int8`), whose fallback takes its whole forward. |
| `TF_QWEN4_AGG_PREFILL` | Qwen4 on CUDA: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` enables opt-in cross-session aggregate prefill scheduling for up to 16 concurrent text prompts (up to 8,192 tokens when idle and 512 tokens alongside active decode) when wide single-stream prefill is inactive (`prefill_window == 0`) and `--parallel > 1`. Each session keeps its solo chunk boundaries, per-session GDN/QSA/PLE state and final logits, skips LM-head projections on intermediate chunks, bounds async chunk drains, streams chunk taps to attached drafters without overflowing the feature ring, and falls back serially for saved prefixes, interior cuts, images, traces or cancellation. Unset or `0` leaves solo scheduling unchanged. |
| `TF_QWEN4_DFLASH_PRICES_MS` | CUDA Qwen4 DFlash2 with `--drafter` and one slot. Unset keeps the existing policy. Supply exactly nine comma-separated positive finite values in milliseconds, without spaces. Give verifier costs for widths 1 through 8 in order, then the cost of one full draft block. CUDA refuses malformed values, including blanks and trailing commas, by name. Pricing requires block size 8, at least 8 verifier rows and lone heads (`TF_QWEN4_DFLASH_SHARED_2` unset or `0`). Multiple slots stay unpriced. GB10 Qwen4-35B-A3B-FP8 [example](profiles.md#qwen4-dflash2-prices-on-cuda) `35.0107201,38.7893131,43.8333317,48.4093216,54.4279267,58.1307397,61.5319985,65.1658432,9.79382056`. |
| `TF_QWEN4_DFLASH_SHARED_2` | Qwen4 `--drafter` DFlash2 on Metal and CUDA: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` caps each reader at 3 drafts in a shared round whose head drafts go to exactly two readers, and drafts both in one pass of 8 rows (4 a reader). Rounds of one, three or more readers keep the stock paths. Replies are unchanged: the target verifies every draft. |
| `TF_QWEN4_FAST_PROJ` | Unset behaves as `1` for UTQ checkpoints on CUDA. Otherwise unset selects exact-order fast projection only for CUDA on NVIDIA GB10 (SM 12.1) with Qwen4-35B-A3B block-FP8 safetensors experts. Aligned BF16 projections with K ≥ 512 use the two one-row kernels and, during target verification only, the M2/M4/M8 kernels for 2–8 total rows and M16 for 9–16. If a kernel is missing or undersized, automatic selection stops before its group. The groups in order are both one-row kernels, M2/M4/M8, then M16. Other devices, formats and Metal retain scalar defaults. `0` keeps ordinary projection scalar; blank and invalid values are refused by name. `1` requires the full fast image and enables all supported fast formats and row counts; CUDA also has optional FP16 row tiles, BF16/FP16 wide and split prefill tiles and column packing (see [shapes, memory and qualification](recipes/qwen4-cuda-prefill-projections.md)). The separate wide-prefill and fused-argmax switches retain their own requirements. |
| `TF_QWEN4_WIDE_PREFILL` | Qwen4 on CUDA: `0` or `1`, default `0`. `1` selects a context-capped 2048-row prompt window for native block-FP8 MoE safetensors. Requires one untraced segment, final-only state, final or no logits, and no loop or cascade; unsupported formats and calls refuse by name. Verification rows and the default path remain unchanged |
| `TF_QWEN4_LAZY_MAPS` | Qwen4 plain safetensors folders: exactly `0` or `1`; default `0` (on iOS `1`). `1` opens the checkpoint with no shard mapped whole: each tensor's pages are mapped on its first use and unmapped once its placement has copied them, and an embedding or PLE row is read from its file instead of from a mapped table, so the process needs far less address space than the checkpoint's size. Rows, weights and tokens are the same either way; `TF_PLE_READAHEAD` has no pages to advise. `1` refuses an EXLR8 release folder, an EXL3 checkpoint and `--embedding-residency host` by name; a Windows build refuses `1` |
| `TF_QWEN4_PLE_HOST_MIB` | Qwen4 on CUDA (Linux): a whole MiB count from `0` to `1048576`; unset, blank or `0` is off and reads PLE rows exactly as before. A count caps the mapped PLE n-gram table pages that the engine's row reads keep resident in the process: each row's pages are accounted in 64 KiB runs before it is read, and once the next row would pass the cap every held run is given back (`madvise(MADV_DONTNEED)`), so a later read faults the same stored bytes in again. A run the host will not give back stays counted, and the row that needed its room is refused by name instead of read. `TF_PLE_READAHEAD` advice is limited to the cap's bytes a window. The rows, their order and the tokens are unchanged. On a host whose GPU shares its memory the cap leaves the device's admission room. The count must fit the host's available memory; with `TF_QWEN4_LAZY_MAPS=1`, an EXL3 checkpoint, an MLX or NVFP4 table, or outside Linux it is refused by name |
| `TF_Q4_ROWPAR_QKN` | Qwen4 Metal: exactly `0` or `1`; default `0`. `1` loads a staged attention prep for queues without the Metal 4 cache-write pipeline: each prompt or verifier row's QK RMSNorm and RoPE run as before, one threadgroup per (row, head), and the same dispatch writes the row's keys, values and index key into their cache slots, replacing one K copy and two copies per row. Output bits are unchanged. Not used with vision positions or a node trace. |
| `TF_QWEN4_FUSED_ARGMAX` | Qwen4 on Metal and CUDA: exactly `0` or `1`; default `0`. `1` fuses the BF16 LM head with exact greedy argmax (matching `fz_argmax` on Metal and `tf_argmax_rows_i32_kernel` on CUDA) on unmasked greedy decode/verify rounds so full logits are neither written nor re-read. |
| `TF_QWEN4_FUSED_ROUTER` | Qwen4 on Metal: exactly `0` or `1`; default `1` (on); blank and invalid values are refused at Metal startup by name. Fuses MoE routing, Top-K, FP32 softmax, and the shared gate while preserving the unfused GEMV/K-split reduction order; set `0` to keep the unfused path. Q8 and large-row NAX projections retain their existing path. |
| `TF_QWEN4_PREFILL_INVARIANT` | Qwen4 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` releases the prompt kernels chosen by a chunk's row count (flash and sparse tensor-unit attention, tensor-unit index scores, 64-row WY DeltaNet blocks), so every prompt chunk runs the per-row kernels a chunk under 16 rows runs today: a row's attention and DeltaNet bits then do not depend on where the prompt was cut. Wide EXL3 prompt windows on Metal 4 are capped by chip tier (2048 rows on base chips, 4096 on Pro, 8192 on Max and Ultra). Bits can differ from the default path's for chunks of 16 rows or more; unset or `0` leaves every path as before. |
| `TF_QWEN4_SSD_SPARSE_STATE` | Qwen4 exact SSD prompt cache images: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. Unset or `0` writes and reads byte-identical legacy prompt images with zero sparse-index section work. `1` enables the versioned, checksummed Qwen4 sparse-index state section in the host serializer/deserializer and is refused fail-closed by name at unwired live GPU serving boundaries until GPU persistence is wired. |
| `TF_QWEN4_MTP_GPU_CHAIN` | Qwen4 on Metal: exactly `0` or `1`; default `1` (on); blank and invalid values are refused at startup by name. For greedy chains of depth 1..15, wires the zero-sync GPU-resident MTP chain (`qwen4_mtp_chain_route`, `qwen4_mtp_chain_gu_swiglu`, `qwen4_mtp_moe_down_combine`, `qwen4_mtp_embed_indirect`) directly into the Metal MTP drafter (`hold`), running in one command buffer with zero intermediate host syncs, exact serial host-order RMSNorm, fail-closed atomic fault status, and one final 80-byte `VerifyResult` readback; sampled drafts stay on the host draw path, and `0` keeps the host path unchanged. |
| `TF_QWEN4_QSA_SPLITK_ADAPT` | Qwen4 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` allocates bounded 128-slot canonical PO/PM scratch in `metal_attention.sizes` and enables adaptive BF16-only QSA split-K (`32` or `64` threadgroup splits selected from the actual Metal device GPU core count via `AGXAccelerator` `gpu-core-count`, falling back to Apple Silicon chip tier when unavailable and staying at 16 parts on unknown devices, for 512-2048+ selected BF16 KV keys) preserving the exact fixed-16 `simd_sum` + `metal::exp` 16x8 SG-then-part FP32 reduction order and `metal::precise::exp` output gate (`0-ULP` bit-exact) with zero lossy KV quantization and fail-closed rejection of undersized scratch and non-BF16 KV formats; unset or `0` keeps fixed 16-part allocation, zero load-time profile queries, and dispatch unchanged. |
| `TF_QWEN35_CHUNK_SOLO` | Qwen 3.5/3.6/3.8 on CUDA: 4096 or 8192 rows a foreground prompt pass while no other stream decodes (a background warm pass keeps 4096); unset, empty or 4096 is off, with main's scratch. Checked when the model loads, with the family's own message |
| `TF_CUDA_HOST_WFE` | Exactly `0` or `1`, checked when the CUDA backend starts; default off. `1` on an aarch64 Linux host with FEAT_WFxT parks the RoCE proxy's idle polls and GLM's token readback waits (greedy pick, sampled draw, step broadcast) in WFET on the waited word's exclusive monitor, with a 1 ms counter deadline (after a long idle stretch the proxy naps as it does unset); any unexpected driver result hands the wait back to the existing synchronize. Tokens are unchanged |
| `TF_GEMMA4_FUSE_ROWS` | Gemma 4 on Metal with tensor units and 4-bit groups of 64: `1` fuses MLP glue and projections for windows of 2–16 rows. Default `0` |
| `TF_GEMMA4_FORK_PREFILL` | Gemma 4 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` enables in-flight shared-prefix prompt checkpoint discovery across concurrent streams on text-only servers without `--drafter` or `--vision` while preserving exact outputs |
| `GEMMA_DRAFT_TRACE` | Presence only. Gemma 4 on Metal: each draft hold's anchor, depth and drafts log to stderr |
| `TF_Q35_SKIP_XS` | Exactly `0` or `1`; default off. On a ModelOpt CUDA target, `1` suppresses norm and glue group-sum writes that its projections do not consume. Affine drafts and learning keep their required writes |
| `TF_Q35_ACTIVE_TABLES` | Exactly `0` or `1`; default off. `1` uploads only active recorded-verify table spans from stable pinned storage; prompts and default uploads are unchanged |
| `TF_Q35_CAPTURE` | Exactly `0` or `1`; default off. `1` captures uniform landing draws and immediate prefix keeps. Mixed draws, deferred keeps, rollback, one-row keeps and compaction stay eager |
| `TF_LING_RANK`, `TF_LING_WORLD` | Ling on CUDA: rank `0` or `1` of world `1` or `2`; set both or neither (one GPU) |
| `TF_MUSE_GLIMMER_CVEC`, `TF_MUSE_GLIMMER_CVEC_SCALE`, `TF_MUSE_GLIMMER_CVEC_LAYERS` | Muse-Glimmer on CUDA: optional GGUF v3 control-vector path (unset or blank keeps it off), finite scale multiplier (default `1.0`), and inclusive `FIRST:LAST` layer range (default `1:51`). |
| `TF_GEMMA4_CHUNK_SOLO` | Gemma 4 on CUDA: a multiple of 512 from 512 through 4096; unset, empty or 512 is off. Checked when the model loads, with the family's own message |
| `TF_GEMMA4_ARGMAX_GRAPH` | Gemma 4 on CUDA: exactly `0` or `1`; default on. On, it captures a greedy verify round's argmax (the same `tf_round_bf16_argmax` over the same logits) in the target forward's graph, skips the drawn-token download no greedy entry reads, and stages each forward's ids, positions and slots in pinned memory; target tokens keep their bits. `0` launches the argmax after the graph, one launch a window, as before |
| `TF_GEMMA4_V_ONLY` | Gemma 4 31B on CUDA (global layers with `attention_k_eq_v`): `1` keeps V alone in the global pages and makes each key from its value in attention, bit for bit; `0`, unset or empty is off. Refused with an assistant or DFlash drafter, `--learn-conversations`, `--prompt-cache-disk` or `--spill-gib` (disk images are K+V), `TF_KV_SHARE`, `TENSORFOLD_GEMMA4_KV_PAGES=0`, a checkpoint whose global layers have `v_proj`, or the 12B (one global key head, where V-only is slower). Opt-in: prompts take up to about 2 % longer, because each prompt pass makes the keys again |
| `TF_DRAMA_PREFILL_ROWS` | Drama 3 on CUDA: whole prompt rows a chunk, 1 through 1024; default 1. Checked when the checkpoint opens, with its own message |
| `TF_DRAMA_REFERENCE_CACHE` | Drama 3 on CUDA: kept reference states, 0 (off) through 16; default 0. Checked when the checkpoint opens, with its own message |
| `TF_GLM_HOST_CACHE` | Exactly `0` or `1`; default off (kept GLM states on the device) |
| `TF_GLM_STARTUP_WARMUP` | GLM on Metal: exactly `0` or `1`; default off. Set to `1` to drain residency through one waited probe and, when the checkpoint's MTP head is the drafter, exercise the served draft/ahead/verify path before readiness; startup only, with no request output |
| `TF_GLM_VISION_HOST` | Exactly `0` or `1`; default off (GLM vision weights on the device) |
| `TF_GLM_VISION_FUSED` | Exactly `0` or `1`; default off (the GLM vision tower's attention as cuBLASLt products around a softmax kernel) |
| `TF_GLM_PAIR_EXPERTS` | Exactly `0` or `1`; default off. On, GLM paired CUDA prompt chunks share 128-pair routed NVFP4 expert items, with separate per-chunk outputs and unchanged slot combines |
| `TF_GLM_PREFILL_OVERLAP` | GLM-5.3-Flash on CUDA with DFlash2 at TP=2: exactly `0` or `1`; unset, blank or `0` is off. `1` runs the final prompt tap exchange on the existing side stream beside the independent final norm and LM head, then joins it before DFlash reads the taps. Kernels, operands, exchange order and output bytes are unchanged |
| `TF_GLM_PREFILL_TRACE` | Path prefix without control characters; blank or unset is off. Records the first cold prompt on CUDA, without changing chunk selection or adding waits. Every rank must use the same prefix. Writes `PATH.rankN.json` after events become ready, or at orderly engine shutdown. Includes per-layer kinds, paired chunks, transport waits and rank-local wall gaps; nested GPU spans are inclusive and concurrent streams overlap. Fused HC/norm kernels stay one span. Pending or failed timings are unavailable, never zero. The v2 receipt retains inclusive rows and adds disjoint GPU and host timelines: concurrent streams enter one overlap bucket; parent self-time retains work and gaps outside child spans. Class totals plus overlap equal the request interval. Common-origin event offsets require no new wait. Joint expert runs carry their combined row range; preparation and exchanges retain separate chunk ranges. `tools/glm_prefill_trace.py` launches, measures, collects both rank files and rejects incomplete or nonconserving receipts. |
| `TF_GLM_PROF` | Exactly `0` or `1`; default off (no GLM section timing). On, all four prompt traces are created before readiness; startup, gate, final-draw, cache-admission and memory-counter records go to the log. A prompt step is one chunk, with no pair or solo steps, so its prompt timings are of that shape |
| `TF_GLM_LINK_WAIT` | Exactly `0` or `1`; default off (short GLM steps go to the other ranks unwaited) |
| `TF_GLM_METAL_EARLY_DRAFT` | Exactly `0` or `1`; default off. `1` commits built-in Metal MTP drafts ahead and reuses one-stream absorb outputs without their gather copies |
| `TF_GLM_COPY_SHARE` | Exactly `0` or `1`; default off. `1`, with `TF_GLM_COPIES=1`, lets copies in shared rounds grow on the lone ramp to their stream's share of the round's rows; refused without `TF_GLM_COPIES=1`; read at GLM's open |
| `TF_GLM_PDL` | Exactly `0` or `1`; default on (GLM's kernels and its qmmf linears use dependent launches) |
| `TF_GLM_ROUTED_NAX_WIDE` | GLM on Metal: exactly `0` or `1`; default off. `1` sends a prompt chunk's routed experts stored at 5, 6 or 8 bits in groups of 64 through the group-product kernels. They sum in a different order from the default row gather, so replies can differ; off, those widths run as before |
| `TF_GLM_INDEX_SPLIT` | A whole prompt position from `0` to `4294967295`; default `2048` (from that position on, rank 0 splits a prompt chunk's indexer rows at TP=2 or more; `0` never splits) |
| `TF_GLM_DSA_COLUMNS` | GLM-5.3-Flash and full GLM on CUDA: exactly `0` or `1`; default off. `1` shards backbone DSA weights by output columns in tiles of 64: Flash's 11 layers' BF16 or MXFP8 `q_a|kv_a` and BF16 `indexer.qb` over exactly two tiled ranks, full GLM's BF16 or MXFP8 `q_a|kv_a` over exactly three (896, 896 and 832 of 2,624). Every output still uses full K and the same K slices; ranks all-gather BF16 outputs. MTP and all other projections stay replicated. Other rank counts, untiled, TFQ3, other formats and non-target shapes refuse the opt-in |
| `TF_GLM_PROMPT_STEPS` | Exactly `0` or `1`; default on (GLM prompt passes in chunks); read on rank 0 |
| `TF_PACKED_PREFILL` | Exactly `0` or `1`, default `0`. Selects bounded cohorts for an existing native batched-prefill backend. For Qwen4 CUDA use `TF_QWEN4_AGG_PREFILL=1`. For stepped GLM CUDA use `TF_GLM_PROMPT_MANY=1` or `TF_GLM_MULTI_FILL=1`. A host without batch admission keeps ordinary prefill. The host records when its first cohort is accepted by the backend. |
| `TF_GLM_PROMPT_MANY` | Exactly `0` or `1`; default off (stepped GLM prompt passes take several short fresh prompts in one pass); used on rank 0 only when `TF_GLM_MULTI_FILL=0`, which hands the fresh-prompt batch to it; it is still read and validated on rank 0 whatever `TF_GLM_MULTI_FILL` holds |
| `TF_GLM_MULTI_FILL` | Exactly `0` or `1`; default on: stepped GLM prompt passes batch short fresh, marked and resumed prompts a pair at a time; `=0` turns it off, leaving the fresh-prompt batch to `TF_GLM_PROMPT_MANY`; read on rank 0. A shared prompt store (`TF_KV_SHARE`) keeps a pass alone: prompts fill one a time there whatever the switches say, and an explicit `TF_GLM_MULTI_FILL=1` or `TF_GLM_PROMPT_MANY=1` beside it logs that at startup. An untiled rank (`TF_GLM_MM=0`) or local shares (full GLM-5.3 at TP=1) keep the stepped fill the same way, with no batched pass |
| `TF_GLM_SHARED` | Exactly `0` or `1`; default on (GLM windows share a forward); read on rank 0 |
| `TF_GLM_DSEL` | Exactly `0` or `1`; default on (a GLM decode window's DSA select runs on many CTAs; 0 keeps one CTA a row) |
| `TF_GLM_GRAPHS` | Exactly `0` or `1`; default off (GLM verify windows replay as CUDA graphs); set on every rank |
| `TF_GLM_INDEX_SHARE` | Exactly `0` or `1`; default `1` (on unless `TF_GLM_GRAPHS=1`): a GLM shared verify window's streams over one kept prefix score its index pools once a run; set `0` to disable; match across every rank; explicit `1` is refused beside `TF_GLM_GRAPHS=1` |
| `TF_GLM_DSCORES` | Exactly `0` or `1`; default on (a GLM decode window's DSA index scores run on glm_index_scores; 0 keeps tf_glm_scores) |
| `TF_GLM_MOE_DIRECT` | Exactly `0` or `1`; default off. On, a GLM decode window's EXL3 experts read the top-k kernel's flat picks and leave their slot rows in place, summed with the shared expert's row by one kernel: no row copies and no slot write, the same bytes (#3570) |
| `TF_GLM_TFQ3_GROUPED_MOE` | GLM and Flash Next on CUDA: exactly `0` or `1`; default off (blank keeps default; malformed text is refused at open). `1` loads the separate `tfq3_grouped` image: grouped TFQ3 MoE prefill (`tf_tfq3_moe_grouped_{gateup,down}_{3,4,5}b`), fused dense SwiGLU prefill (`tf_tfq3_wmma_prefill64_swiglu_{3,4,5}b`) and PDL/L2-policy copies of the TFQ3 prefill kernels it launches (`tf_tfq3_pdl_*`), for GLM's MoE, dense, KDA and split projections and Flash Next's wide single-rank routed experts; default `0` loads no new image, and the shipped `tfq3` and `tfq3_moe` kernels and every GLM and Flash Next TFQ3 call run as before |
| `TF_GLM_OVN_MLA_FUSEMERGE` | GLM-5.3-Flash on CUDA: `0`, `1` or a whole row count from 2; default 0 keeps today's chunk programs and the chunk merge. `1` or any count up to 64 runs a launch of the prompt rows (64) or more on 32-head blocks as one kernel (glm_glue_attn_ovn.cuh): the chunk pass stops at the chunk's last live key tile and the merge walks the row's chunks in registers, the same bits; a larger count fuses from that many rows. Read once at load on rank 0 |
| `TF_GLM_DFLASH2_LOG` | Whole unsigned 64-bit count of DFlash2 rounds whose drafts are logged; default 0 |
| `TF_GLM_DFLASH_MAX_CTX` | Whole prompt length past which a Metal stream drafts with the MTP head instead of DFlash2; `0` drafts with DFlash2 at every length; default 32768 |
| `TF_GLM_DFLASH2_ONE_SYNC` | Exactly `0` or `1`; default off, with two waits. `1` makes rank 0 synchronize once before DFlash2 readback, then perform the same two downloads with identical read order and bytes |
| `TF_GLM_DRAFT_CONFIDENCE` | Finite number 0 through 1 where a DFlash2 chain's chance product stops it; default 0.7 on CUDA, 0.5 on Metal |
| `TF_GLM_DRAFT_NOISE` | GLM on CUDA, DFlash2: finite weight of at least 0 (no cap) for the target's own keyed draw in a sampled stream's draft pick; default `0`, off. Above 0, a stream that samples at a temperature above 0 picks each draft by the largest `score / T + weight * g`, `g` being the Gumbel draw of the sampler's own uniform at that token's sequence position, so drafts line up with the draws the target will make; greedy streams keep today's pick. Drafts only: replies are unchanged. Read once when the drafter loads, the same on every rank |
| `TF_GLM_DRAFT_EDGE` | GLM on CUDA, DFlash2: finite number, the weight of the codebook term in the selector's score; default `1` (today's score). `0` and negative values are legal. Read once at the drafter's load, the same on every rank |
| `TF_GLM_DRAFT_BETA` | GLM on CUDA, DFlash2: finite number above 0, the temperature of the drafts' chances; unset keeps the selector's 1.0. With the keyed pick on, the chance also carries the draw (`softmax((score / T + g) / beta)`). Chances only size windows and apply the chain cut; they never choose an accepted token. Read once at the drafter's load, the same on every rank |
| `TF_GLM_DRAFT_CUTS` | GLM on CUDA, DFlash2: one to 16 comma-separated `streams:cut` pairs (spaces around a pair or its colon are fine), `streams` a whole count of at least 1 and `cut` a finite chain cut from 0 to 1, no count twice, such as `1:0.3,4:0.5`. A pass drafting for N streams uses the cut of the largest listed count at most N, else `TF_GLM_DRAFT_CONFIDENCE`; unset keeps `TF_GLM_DRAFT_CONFIDENCE` for every pass. The text's shape is checked when GLM's CUDA family opens, the pairs when the drafter loads. Blank is refused |
| `TF_GLM_KV_SPLIT` | Exactly `0`, `off`, `1` or `on`; default off (each stream's GLM KV pages from one owner class; [profiles](profiles.md)) |
| `TF_GLM_CONTEXT_CEILING` | GLM-5.3-Flash on CUDA: whole token count 1 through 2147483616, the window `--context` may ask for and `--context 0` serves, in place of config.json's 1048576; read at GLM's open. Past that length the model's quality is the operator's to check. Unset keeps config.json's window |
| `TF_GLM_EXPERT_FORM` | `classic` or `factored`: the expert form GLM's CUDA decode windows use at every width (the same bits either way), also at a load that times nothing; unset or blank races the two at each timed width when a build first loads with drafts and scratch context and keeps each width's winner, else classic; read on rank 0, which chooses every rank's forms |
| `TF_GLM_WIDE_EXPERT_TILE` | GLM on CUDA: exactly `0` or `1`; default off. `1` runs a factored decode window's NVFP4 routed down projection (f32 out) wider than the decode tile on the factored 64-pair tile instead of the original waves. Read once before the expert modules load |
| `TF_GLM_INDEX_CUDA` | GLM on CUDA: exactly `1` (both DSA indexer kernels), `0` (neither) or `scores` (scores only); unset or blank is `both` |
| `TF_GLM_KV_HOST_GIB` | GLM on CUDA: a finite GiB amount of at least 0 for the DSA layers' pinned host pages; unset or blank uses one full window and 16 rows a page |
| `TF_GLM_RANK` | GLM-5.3-Flash on CUDA: a whole rank index from 0 through 4294967295, set with `TF_GLM_WORLD`; unset with it gives one rank |
| `TF_GLM_WORLD` | GLM-5.3-Flash on CUDA: a whole rank count from 1 through 4294967295, set with `TF_GLM_RANK`; unset with it gives one rank |
| `TF_GRAMMAR_HEAD_SUBSET` | Nemotron Bolt BF16 head on Metal: `0` or `1`, default `0`. Project only allowed vocabulary rows when the grammar is within the threshold. |
| `TF_GRAMMAR_HEAD_SUBSET_MAX` | Maximum legal tokens for the subset, default 512. Zero disables it. |
| `TF_NEMOTRON_RANK` | Nemotron 3.5 Super on CUDA: a whole rank index from 0 through 4294967295, set with `TF_NEMOTRON_WORLD`; unset with it gives one rank |
| `TF_NEMOTRON_WORLD` | Nemotron 3.5 Super on CUDA: a whole rank count from 1 through 4294967295, set with `TF_NEMOTRON_RANK`; unset with it gives one rank |
| `TF_NEMOTRON_WIDE_ROUNDS` | Exactly `0` or `1`, checked when the CUDA backend starts; default off. `1` lets Nemotron's shared rounds hold 16 streams and 32 rows on GB10 (one rank, non-latent, not Bolt, no `--precision checkpoint`, no bf16 experts, no Sliding Weights or saved lessons; refused with a log line naming why), each row's bits as in two 16-row rounds; a lone stream's window is unchanged |
| `TF_NEMOTRON_HEAD_FP8` | Nemotron 3.5 ModelOpt / Transcribe on CUDA: `0` or `1` (default `0`). Quantizes a BF16 `lm_head` (and SALM `draft_head`) to scalar-scaled F8_E4M3 on load; alters target verification logits vs default BF16 |
| `TF_NEMOTRON_SALM_DRAFT_COVERAGE` | Nemotron 3.5 Transcribe (SALM) on CUDA: `0` or `1` (default `0`). Builds the draft-ID coverage set so MTP falls back to the full `lm_head` when context tokens lie outside `draft_ids.txt` (draft-side only) |
| `TF_NEMOTRON_SALM_MTP_4BIT` | Nemotron 3.5 Transcribe (SALM) on CUDA: `0` or `1` (default `0`). Host-quantizes MTP draft projections and experts to group-64 affine-4 (draft-only; target backbone keeps checkpoint precision; required for HF FP8 MTP unless `--no-drafts`) |
| `TF_LORA_ZERO_SKIP` | Nemotron's learned-change output (Sliding Weights lessons on CUDA and Metal, pockets on Metal; served and trained): exactly `0` or `1`, checked at server startup and read once as the model's kernels load; default off, and any other value (blank included) refuses the load. Off runs the dense output kernel, which adds every rank's `xa * b` as before. `1` runs a kernel that skips ranks whose `xa` is zero, adding the remaining terms in the same order: a NaN or infinite learned weight at such a rank no longer makes that output NaN, so tokens can change. With every learned weight finite the bytes match the dense kernel's but for one sign corner: where the compiler fuses the multiply-add, a running sum that rounds to -0.0 stays -0.0 across a skipped rank where the dense sum becomes +0.0, so an output that was -0.0 can come out with the opposite sign bit to the dense kernel's |
| `TF_MINIMAX_RANK` | MiniMax-M3.1-Flash on CUDA: a whole rank index, 0 or 1 at two ranks, set with `TF_MINIMAX_WORLD`; unset with it gives one rank |
| `TF_MINIMAX_WORLD` | MiniMax-M3.1-Flash on CUDA: a whole rank count, 2 at CUDA, set with `TF_MINIMAX_RANK`; unset with it gives one rank |
| `TF_MINIMAX_GRAPHS` | MiniMax-M3.1-Flash on CUDA: exactly `0` or `1`, the same on every rank; default off. `1` records each one-stream decode verify window's launches as a CUDA graph and updates the held graph with that round's arguments before launching it (one graph per row count, sparse or dense attention, and taps); the same kernels with the same arguments in the same order, so tokens keep their bits. A refused capture or refresh on any rank sends every rank back to eager launches |
| `TF_GLM_KEEP_SEQS` | Exactly `0` or `1`; default off (a released stream's sequence stays allocated for the next request on its slot, as slot 0's always does, so a request starts with no allocation, fill or free) |
| `TF_GLM_KEPT_SLOT` | GLM on CUDA: exactly `0` or `1`; default `1`. `1` keeps a completed sequence's latent prefix in its finished slot and copies it out only when that slot is reassigned; if the newest cut does not fit, the largest earlier cut that fits is kept. `0` copies every kept state when its sequence finishes. Both modes restore the same bytes |
| `TF_MINIMAX_Q8_GROUPED` | MiniMax-M3.1-Flash on Metal: exactly `0` or `1`, read when the model loads; default `0`. `1` groups 8-bit decode experts by expert; `0` keeps indexed decode, and other widths keep their existing paths |
| `TF_PROMPT_ROWS` | Native serving: a multiple of 16 from 128 through 2048; unset keeps the chip/family default |
| `TF_Q27_METAL4` | Qwen3.8-27B on Metal: exactly `0` or `1`; default `0`. `1` opens a separate Metal 4 queue for eligible decode and verify passes of at most 64 rows while the primary queue is Metal 3. If `TF_METAL4` selects a Metal 4 primary, every pass uses that queue and no separate verify queue opens; `0` disables only that separate queue |
| `TF_STEP5_VERIFY_SHARED` | Step-5 on Metal: exactly `0` or `1`, read when the model loads; default `0`. `1` puts windows totalling at most 16 rows in one decode forward, with separate attention, indexer and residual segments for each stream's own cache; larger totals keep the existing per-window forwards |
| `TF_ANE_COLUMNS` | Whole u32 count; zero disables the experimental share; default zero. Not exact when on: a non-zero count runs that many prompt columns on the Neural Engine in fp16 (Qwen3.8-27B; on Flash Next, whole 64-column groups of the prompt shared expert's gate and up columns, with stock weights and no tensor-parallel peer). Those output bytes are not qualified to equal the GPU path's (`exact_output_qualified = false`), so replies and tokens can change. Unset or `0` keeps the GPU path and its tokens |
| `TF_LFM3_METAL_WARM_TURNS` | Exactly `0` or `1`; default off. Uses one-row LFM3 Metal prefill even with caching disabled. A prompt cache enables background warm turns. |
| `TF_METAL4` | Metal: exactly `0` or `1`; `1` sends a family's GPU work through Metal 4 (macOS 26 and later) where the family supports it: the same kernels in the same order, with Metal 4's command queue, allocators, argument tables and barriers, and bit-identical outputs; `0` keeps Metal 3. DeepSeek-V4.1 defaults to `1` where the Mac has Metal 4 (its device test rigs to `0`); the single-device Qwen3.8-27B server defaults to `0` and keeps Metal 3 when the Neural Engine prompt share is requested on a tensor-unit GPU. Macs without Metal 4 stay on Metal 3; Qwen4 keeps its Metal 3 kernels on the Metal 4 queue |
| `TF_LFM3_PARALLEL_REPAIR` | LFM3 on Metal: exactly `0` or `1`; `1` replaces serial range-repair replay with parallel key-part and chunk kernels using the same arithmetic and merge order, plus 16 MiB of scratch per 64-row slice; unset, blank or `0` keeps the original inline repair |
| `TF_DSV41_ROUND_PROF` | DeepSeek-V4.1 on Metal: exactly `0` or `1`, default 0. At 1 the row-count profiler logs every 1,024 rounds. The launch-shape profiler logs host phases, available GPU spans and drafter passes every 4,096 rounds and at close. Each launch-shape summary covers rounds since the previous summary. Malformed values fail at Metal startup. |
| `TF_METAL4_TIMELINE` | Metal 4: a whole round count, default 0; `n` puts a GPU timestamp at every stage (between barriers) of `n` rounds of each kind a family names, after 8 warm ones, and logs their time by kernel and the longest stages. DeepSeek-V4.1 names its decode rounds by rows. Stamps cost GPU time, so stamped rounds read a little long |
| `TF_FLASHNEXT_SCALE_INDEX` | Flash Next on Metal: exactly `0` or `1`; default 1, where the 4-bit expert kernels (decode, grouped and prompt gathers) read each group's scale and bias through a 16-bit index into its tensor's table of pairs, the same values from fewer weight bytes, and the routed experts' stored scales and biases are not kept in memory; `0` keeps and reads the stored arrays; ignored with `--ssd-experts` |
| `TF_FLASHNEXT_GROUPED_ROWS` | Flash Next on Metal without tensor units: `0`, or the rows (`1` through `32`) from which a decode window runs its 4-bit experts grouped by expert, with the same output bits; default 5; ignored with `--ssd-experts` and in speed-up mode |
| `TF_FN_GX_GATEUP_MB2` | Flash Next on Metal, grouped experts only: exactly `0` or `1`; `1` has gate/up decode an expert's 4-bit weights once for two rows, with each row's arithmetic and order unchanged; default 0 |
| `TF_FN_SSD_FORECAST` | Flash Next Metal SSD experts. Set before starting the server. `0` skips next-layer prediction and speculative reads, `1` uses the existing forecast policy (default), and `2` adapts the number of cold reservations to reader progress. |
| `TF_FN_GX_SHARED` | Flash Next: exactly `0` or `1`; default `1` only on M3-family Metal GPUs (`applegpu_g15`), and `0` on M4, M5 and every other GPU/backend, including unknown generations. `0` forces per-pair launches; `1` enables existing eligible shared-round grouped experts. On Metal without tensor units, 4-bit/group-32 eligibility and the existing row threshold still apply; output bits are unchanged |
| `FLASHNEXT_NO_LONE` | Presence only. Flash Next on Metal: the lone-stream lane stays off |
| `FLASHNEXT_NO_RESIDENCY` | Presence only. Flash Next on Metal: the model's memory is not held resident; the first request after an idle second waits for it |
| `TF_QWEN27_SHARED_PREFIX` | Qwen3.8-27B on Metal before M5: exactly `0` or `1`; `0` keeps cached keys on the tail attention kernel; unset or blank is `1` |
| `TF_PROMPT_MESSAGE_STARTS_HEAD` | Whole count `0` to `255`; unset or blank is `0`, preserving latest-only selection. Reserves up to this many of an enabled family's total message-start cap for the earliest eligible starts after the head/resume point; remaining places keep the latest starts. Starts remain deduplicated and subject to spacing, lookahead, legal resume positions, memory and slot budgets; this does not enable message-start caching on families where it is off. |
| `TF_FLASHNEXT_MESSAGE_STARTS` | Flash Next native CUDA: whole total message-start cap `0` to `255`; unset or blank is `4`, preserving the existing plan, and `0` disables message-start states. With `TF_PROMPT_MESSAGE_STARTS_HEAD=2` and the default total `4`, keeps up to two early starts and two latest starts, where eligible and affordable. Malformed, overflowing and out-of-range counts are refused at startup. |
| `TF_QWEN27_MESSAGE_STARTS` | Qwen3.8-27B on Metal (SenseNova-Loop keeps main's plan): exactly `0` or `1`; `1` keeps prompt states at up to 4 of a chat request's latest message starts (#3679) and moves the rewind state to the last user message's start, role header included; the starts take only room the cache can already promise, while for a prompt among the last 16 with a rewind state a full store evicts for the rewind state beside the endpoint (never for another conversation's rewind state), so a later request that edits or replaces one of those messages resumes from its start (same replies); unset or blank is `0` |
| `TF_QWEN27_SLOT_RESUME` | Qwen3.8-27B on Metal: exactly `0` or `1`; `0` stops slot 0 resuming a later prompt; unset or blank keeps it on |
| `TF_QWEN27_METAL_KV_PAGES` | Qwen3.8-27B on Metal: exactly `0` or `1`; `1` puts keys and values in core-pool pages (refused on Macs with tensor units); unset or blank is `0` |
| `TF_Q27_MTP_GPU_PICK` | Qwen3.8-27B with `--mtp-drafts` on Metal: exactly `0` or `1`; `1` runs each MTP absorb on one command buffer and picks drafts on the GPU; unset or blank is `0` |
| `TF_Q27_IDLE_RELEASE` | Qwen3.8-27B on Metal: whole seconds from 0 through 86400; default 0. After that quiet interval, target weights prepared by TensorFold are serialized once under `$HOME/.cache/tensorfold/qwen27/idle-*`, removed from wired residency and marked OS-purgeable; a request verifies and restores their exact bytes before admission. Checkpoint shards, KV, task state and MTP/ANE tensors stay resident; snapshot writes need disk space equal to the prepared extents |
| `TF_QWEN27_JOIN` | Qwen3.8-27B on Metal before M5: exactly `0` or `1`; `1` runs a window's rows in pairs over the keys below it in the decode tail attention (same replies); unset or blank is `1` |
| `TF_QWEN_BYTEHINGE_EMBED` | Dense Qwen3.8-27B ModelOpt NVFP4 on CUDA. Unset or `0` uses the original storage. `1` packs a device-resident untied BF16 input embedding at load and verifies every row on the GPU. For reproducible OFF/ON measurements, use `--embedding-residency device` in both arms. Explicit host residency is incompatible. |
| `TF_QWEN27_TIED_HEAD` | Dense Qwen on Metal: exactly `0` or `1`; `1` lets a checkpoint with a tied head load on the 27B engine, its head read from the embedding (one Mac, no draft head, qualified shapes only); unset or blank is `0` |
| `TF_MTP_PLAIN_GUARD` | SenseNova-Loop MTP on Metal: exactly `0` or `1`; `1` runs a plain-round fallback alongside MTP when verification rejects the drafted chain; unset or blank is `1` |
| `TF_MTP_BITS` | SenseNova-Loop MTP on Metal: exactly `4` or `16`; quantizes loaded `mtp.safetensors` projections (and a draft-only copy of `lm_head` when the target head is BF16) to AWQ 4-bit `g128` at boot (`4`) or keeps BF16 (`16`) for drafting while target verification always runs in checkpoint weights; unset or blank defaults to `4` |
| `TF_QWEN35_METAL_KV_PAGES` | Qwen 3.5 on Metal: exactly `0` or `1`; `1` puts the streams' keys and values in core-pool pages; unset or blank is `0` |
| `TF_QWEN35_CHUNK` | Qwen 3.5 on Metal: whole prompt rows a prefill pass, 1 through the served context window; default 128. Checked before the checkpoint loads, naming the setting |
| `TF_QWEN35_FORK_PREFILL` | Qwen 3.5 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` retains a raw prompt's last chunk start on the chunk grid in the planned prompt cache when `--slide` and paged KV (`TF_QWEN35_METAL_KV_PAGES`) are both off |
| `TF_QWEN35_HEAD_PAIR` | Qwen 3.5 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` loads `qwen35_head_pair` and pairs attention heads during long contiguous prompt prefill passes while keeping the default attention path unchanged when off |
| `TF_UOCR_GROUPED_PROMPT` | Unlimited-OCR-2 on Metal: exactly `0` or `1`; `1` makes one prompt dispatch per gate, up and down projection a layer over all nonempty experts, retaining each original expert tile and output byte; unset, empty or `0` keeps the per-expert calls |
| `GLM_EHPROJ_NAX` | GLM-5.3-Flash on Metal: exactly `0` or `1`; `0` serves the MTP head's prompt eh_proj on the scalar kernel; default 1, the tile kernel where it builds |
| `TF_GLM_MIXED_NAX` | GLM-5.3-Flash on Metal: exactly `0` or `1`; default `0`; blank and malformed text is refused before checkpoint or device work for every weight layout. `1` runs a prompt's routed experts on each projection's own `affine_mm` pipelines (tensor units on M5) when gate and up share a 2-, 4-, 5-, 6- or 8-bit width in groups of 64 and down has its own (for example 4-bit gate and up with a 5-bit down), instead of the sorted row gathers. Prompt arithmetic changes for those layers, so it is opt-in and starts its own persisted-state keys; uniform 4- and 2-bit layers, FP8, TFQ3, split stacks and other groups keep their kernels; read at load |
| `GLM_ROUND_PROF` | GLM-5.3-Flash on Metal: exactly `0` or `1`; `1` has the server log a summary of its verify windows when streams end (window GPU time, idle gap, drafts span and host phases by rows, streams and drafted or plain; partial accepts); default off |
| `GLM_POOL_TOKENS` | GLM-5.3-Flash on Metal, one Mac: a whole number of tokens from 1024 through 4294967231 for the shared latent pool; `--context` stays the most one stream may use, so `--parallel 3 --context 1048576 GLM_POOL_TOKENS=2000000` shares a 2M-token pool and a stream is cut to the pool when it is smaller; refused with the pair or `GLM_POOL=0`, and when the pool does not fit the load limit; unset or blank: the pool is the window, as before |
| `GLM_DRAFT_HEAD_Q4` | GLM-5.3-Flash on Metal: exactly `0` or `1`; `1` quantizes an 8-bit/64 `lm_head` into an in-memory 4-bit/64 MTP draft head at load when `--drafter` is not set and memory fits; unset or blank is `0` |
| `TF_GLM_KEYED_DRAFTS` | GLM-5.3-Flash on Metal: exactly `0` or `1`; default 1: a sampled stream's MTP drafts are drawn with the stream's own keyed rule (seed, top-k, top-p, min-p, at half its temperature) at the position each draft would fill, so a draft is often the token the target's draw there picks. `0` drafts the MTP head's argmax. Replies are the same either way |
| `TF_DSV41_SMALL` | DeepSeek-V4.1 on Metal: exactly `0` or `1`; `1` reads the checkpoint's config at its own small shapes (the served smoke test's tiny model); default 0 |
| `TF_DSV41_ASSETS` | DeepSeek-V4.1 on Metal: a directory path without control characters that holds the Engram token map; unset or blank reads it beside the checkpoint. On CUDA the folder with `rope.bin`, `engram-token-map.bin` and `aot/`. `serve --dsv41-assets DIR` sets it |
| `TF_DSV41_ENGRAM_DIR` | DeepSeek-V4.1 on Metal: a directory path without control characters that holds the packed Engram tables; unset or blank takes the checkpoint's `engram_table_dir`. On CUDA each rank's packed shards. `serve --dsv41-engram-dir DIR` sets it |
| `TF_DSV41_ENGRAM_VERIFY` | DeepSeek-V4.1 on Metal: exactly `sample` or `full`; `full` also checks every byte of the Engram tables against their manifest at boot; default `sample` |
| `TF_DSV41_POOL_TOKENS` | DeepSeek-V4.1 on Metal: a whole number of positions from 256 through `--parallel` x `--context` that every slot shares, so `--parallel 4 --context 1048576 TF_DSV41_POOL_TOKENS=1048576` holds one 1M request or four 256K reservations (each reservation includes reply and draft reserves; four literal 256K prompts need a larger pool once reply and draft reserves are added); `--context` stays the most one request uses and is cut to the pool when larger; a request takes its prompt, its reply limit and one window of drafts at once (the reply limit the server enforces: `max_tokens`, or `--max-tokens` when a client omits it, plus `--thinking-reserve` when thinking, cut to the window) and waits while too few positions are free; refused by name when it is out of range or does not fit the GPU working set; unset or blank: each slot holds `--context` positions, as before. On CUDA it sizes the paged pool |
| `TF_DSV41_ENGRAM_CACHE` | DeepSeek-V4.1 on Metal: whole u32 count of Engram records a layer kept cached; default 4194304 (about 1.2 GiB a layer) |
| `TF_DSV41_CHUNK_SOLO` | DeepSeek-V4.1 on Metal: `0`, `4096` or `8192` (default `0` keeps the hardware-selected base chunk); a value above that base widens prompt chunks while a single slot is active alone and returns to the base whenever another slot is busy; never narrows a larger base chunk |
| `TF_DSV41_CSA2_SGMM` | DeepSeek-V4.1 on Metal: `0` or `1`; `1` enables pure Metal 3.2 `simdgroup_matrix` sparse CSA2 attention (single-pass and Split-K, M1-M5 compatible), in which a row's output bytes depend on that row alone: its key segments follow its own key count, so a row equals itself in a launch of any row count or form; `0` keeps the default scalar CSA2 attention kernels unchanged; default `0` |
| `TF_DSV41_MARKOV_GPU` | DeepSeek-V4.1 on Metal: `1` draws DSpark drafts (greedy, and keyed ones whose sampling races the whole row) on the GPU right behind the drafter's head from the Markov-biased logits over the whole vocabulary, the release's rule; `0` draws them on the host from each row's 64 best logits; drafts only, replies are unchanged; default 1 |
| `TF_FLASHNEXT_HIP_EXL3` | 0 or 1 (default 0 refuses unqualified EXL3 HIP serving); blank/invalid values are refused. Experimental single-rank EXL3 bring-up only. The candidate uses FP16 intermediate expert activations; a pinned checkpoint must establish that arithmetic and full-model equality before serving qualification. |
| `TF_DFLASH2_PRUNED_VOCAB` | 0 or a positive vocabulary cap (default 0 preserves the legacy draft head); blank/invalid values are refused. Draft-only prefix selection for the maintained Metal DFlash2 runtime; full target weights/logits/verifier are unchanged. Whole 32-row tiles round down, unsupported/small caps keep the legacy policy. The existing 248320-vocabulary stock trimming remains the default. |
| `TF_METAL_IDLE_RESIDENCY_HOLD` | `0` (default, off) or a hold window in whole milliseconds from `1` to `600000`; blank and any other text are refused by name. A nonzero window asks to keep a served model's Metal weight residency sets resident across idle gaps shorter than the window, ending every idle hold at once below the memory watermark and never while a request holds the weights. Live Metal serving is not wired yet, so the server refuses a nonzero value by name before loading any model, and the native and direct CUDA starts refuse it as a Metal-only setting. |
| `TF_EXL3_FAST` | DeepSeek-V4.1 EXL3 on Metal: exactly `0` or `1`; default `1` on EXL3 packs. `1` enables pure Metal 3.2 unique-expert indirect-bucketed EXL3 MoE (ungrouped chunks keep 18 rows at topk=6 and 14 at topk=8; H=4 buckets retain the generic per-row arithmetic), fused MoE epilogues (`tf_exl3_rot_swiglu_prerotate` and `tf_exl3_rot_combine`), and vectorized multi-row router gate (`dsv41_gate_fast_r{1,2,4}`); `0` restores the exact serial-TwoSum EXL3 lane |
| `TF_EXL3_METAL_SMALL_M` | Shared native EXL3 Metal projections: exactly `0` or `1`, default `0`; blank and invalid values are refused. `1` forces the serial-order shared weight tiles for 2..32 unrouted, non-indexed rows, including a 32-row tile. Default library bytes, scratch and selection remain unchanged at `0`. Device equality, resources, model tokens and timing require qualification on M3 Ultra and M5 Ultra. |
| `TF_EXL3_ROW_SPLIT_K` | DeepSeek-V4.1 EXL3 on Metal: an integer from `0` to `32`, default `16`; `0` and `1` keep the single-pass row path and acquire no walk library or pipeline. Counts `2..32` request the eligible one-pass walk for unrouted launches of 1 to 16 rows, each row's bytes those of its own one-row walk launch, retaining split/reduce and default fallbacks. See [eligibility and qualification](#exl3-split-k-on-metal) |
| `TF_EXL3_FAST_MOE128` | DeepSeek-V4.1 EXL3 on Metal: exactly `0` or `1`; unset auto-dispatches by Apple Silicon GPU generation and Ultra die topology: single-die M5 / Apple10+ selects the 128-col coalesced MoE kernel (`512` threads/TG), while dual-die Ultra GPUs (M2/M3/M5 Ultra) and pre-M5 GPUs (M1-M4) select the 16-col `W=8` kernel (`256` threads/TG). Explicit `1` or `0` overrides auto-dispatch on any GPU |
| `TF_EXL3_PREFILL_TENSOROPS` | DeepSeek-V4.1 EXL3 on Metal: `0`/`false`/`off`, `1`/`true`/`on`/`twosum`, or `turbo`; default `0`; blank and invalid values are refused at startup by name. `off` keeps the default path, `twosum` runs the BK=16 TwoSum dense and routed-MoE prefill (bm32t), and `turbo` runs the Stage 3B-Plus bm64 dense and greedy 64/32/16 routed-MoE prefill |
| `TF_DSV41_EXL3_EXACT` | DeepSeek-V4.1 EXL3 on Metal, opt-in: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` is bit-exact to the default: replies and tokens do not change. It needs M5 tensor units and the default 16-slice walk (`TF_EXL3_ROW_SPLIT_K` unset or `16`); the load is refused otherwise. Load makes a second, K-contiguous copy and the column norms of every dense `mcg` trellis at 6 or 8 bits a weight (attention, shared expert, Engram projection, head, drafter), so those matrices are held twice: about 5.5 GiB more memory on the 2.5 bpw release pack. Decode launches of 1 to 16 rows that are faster there (the head at every row count, the other matrices of 2^25 weights and more from 2 or 3 rows, staged waves from 3 or 5, one mid-size matrix alone from 5) then form those sums from exact int8 products on the tensor units, and every sum whose rounding is not proven to be the walk's is recomputed by the walk's own additions in the same launch. With `TF_EXL3_PREFILL_TENSOROPS` on, 16-row launches keep the default lane. [The proof](dsv41-exl3-exact-proof.md) states what is proven and what is tested. Prompts, routed experts and other codebooks or widths keep the default kernels. Unset or `0` loads nothing and changes no launch |
| `TF_DSV41_EXL3_REGLEAN` | DeepSeek-V4.1 EXL3 on Metal: exactly `0` or `1`; default `0`; blank and invalid values are refused at startup by name. `1` loads register-lean routed-expert slot kernels on Apple10+ (M5 and newer) GPUs: each output keeps the default kernels' compensated chain, the 16-entry map table is made per step instead of held, and a slot takes 2 pairs a pass instead of 4. Older GPUs keep the default kernels. Unset or `0` loads the default kernels and library text unchanged. Device equality and timing are unqualified |
| `TF_DSV41_MARKOV_TOPK` | DeepSeek-V4.1 on Metal: whole number `0` to `256`; `1..256` extracts exact top-K candidates on the GPU and runs all DSpark Markov steps in one resident threadgroup for filtered `top_k`/`top_p`/`min_p` asks (and supplies GPU candidates for trees), while greedy and raced asks stay on the shared-`w2` full-vocab GPU chain; `0` disables top-K GPU Markov; drafts only, replies are unchanged; default `64` |
| `TF_DSV41_SPEC_NUCLEUS` | DeepSeek-V4.1: `0`, `1`, `on`, `off`, `true` or `false` in any case (blank is 0); `1` lets rounds whose rows ask top-p without top-k speculate too, `0` keeps them plain. Unset follows Early availability on Metal (on when the GPU filtered early picks are there, else off); an explicit value wins. Other text stops the start; drafts only, replies are unchanged |
| `TF_DSV41_DSPARK_BLOCK` | DeepSeek-V4.1 on Metal: drafts a whole-width DSpark pass makes, 1 to 15; `0` keeps the checkpoint's block of 5; default 7. Above the checkpoint's block each slot adapts between it (narrow) and this block (wide): a new request starts narrow; after a verified window with more rows than the narrow block the slot uses wide unless its last full-width pass had a drafts' confidence product below 0.10; at exactly the narrow block's row count it uses wide only when that product is at least 0.50; fewer rows keep it narrow (a window's rows include the pending token). A block under 5 applies to every pass. The depth may verify up to all of them; drafts only, replies are unchanged |
| `TF_INKLING2_PREFILL_CHUNKS` | Inkling 2 Metal: `0` or `1`, default `0`. Skip undrawn intermediate prompt logits and queue chunks with private host metadata; wait before feature/cache callbacks and final host reads. GPU equality and timing unmeasured. |
| `TF_INKLING2_PACK_VRAM` | Inkling 2 Mini on CUDA: `0` or `1`; unset, blank or `0` is off and keeps the default allocation path unchanged. `1` enables an opt-in boot and startup-reserve packer (`cuda.pack.Pack`) that places permanent target and drafter device buffers back to back (512-byte aligned) in one contiguous CUDA VMM mapping where available, falling back to `cuMemAlloc` segments (`cuda.arena.Plain`) when VMM is unavailable, without selecting alternate kernels or changing arithmetic; transient boot allocations, serving runtime allocations, and CUDA graph captures stay outside the pack. Windows builds use the `cuda.arena.Plain` fallback; its runtime and Windows execution remain unverified (`cuda.arena.Vmm.open` loads `libcuda.so.1` on POSIX). On this upstream branch, off/on token and logit equality, actual physical VRAM savings (VMM and plain fallback), startup reserve, graph capture/replay, DSpark/DFlash2 coverage, and teardown/failed-load cleanup remain unmeasured pending a device receipt; no zero-ULP or memory-saving claim is made without one. |
| `TF_INKLING2_PROMPT_ROWS` | Inkling 2 Mini on CUDA: whole number from `2048` to `8192`, 64-aligned; default `8192`. Caps prefill pass-row scratch allocation and chunk stride for 32 GB VRAM GPUs without altering default `8192` behavior when unset. |
| `TF_INKLING2_SLIDING_V2` | Inkling 2 Mini on CUDA: `0`, `1` or `2`; unset, blank or `0` is off and keeps `tf_ink2_attn` unchanged. `1` enables the 4-warp collaborative `tf_ink2_attn_slide_v2` decode kernel with 64-key split-KV chunks (different partial-reduction order from 256-key chunks; opt-in). `2` enables `tf_ink2_attn_slide_v2` with 256-key chunks (same chunk boundaries as `tf_ink2_attn`). |
| `TF_INKLING2_UNIT_SUMS` | Inkling 2 Mini on Metal: exactly `0` or `1`; unset, blank or `0` is off and keeps the earlier projection, sliding-layer attention, routed-expert and logits kernels on every GPU. `1` on an M5-class GPU (tensor units) takes a prompt's BF16 projections, sliding-layer prompt attention, routed experts and logits on the tensor units, each row's sum made of eight partial sums of consecutive columns added in order. That order differs from the default kernels', so output bytes may differ; equality with the default and timing are unmeasured. No effect on a GPU without tensor units. |
| `TF_INK2_PROF` | Inkling 2 Mini on Metal: exactly `0` or `1`; unset, blank or `0` is off. `1` logs one cumulative line every 64 completed decode steps: wall and GPU milliseconds per step, GPU milliseconds for embedding, each visit's convolution, attention, MoE/MLP and router work, final norm, head and sampling, plus command-buffer commits, completion waits and host reads per step. Enabled profiling splits command buffers and waits at stage boundaries; disabled serving keeps its original dispatch sequence |
| `TF_INK2_KV_SPLICE` | Inkling 2 Mini on Metal: exactly `0` or `1`; default `0` (off). `1` enables opt-in zero-RoPE delete-only copy-on-write KV splice for prompts with middle deletions leaving at least 1,027 surviving tail tokens, never mutating shared ancestors or writing spliced states to disk; `0` keeps default serving bit-exact |
| `TF_INK2_KV_SPLICE_ZERO` | Inkling 2 Mini on Metal: exactly `0` or `1`; default `0` (off). When `TF_INK2_KV_SPLICE=1`, `1` routes exact prefix hits through a 0-length hole copy-on-write splice (`[at/2, at/2)`) for bit-exact parity testing |
| `TF_INKLING2_DRAFT_HEAD_Q4` | Inkling 2 Mini on Metal: exactly `0` or `1`; default `0` (off). `1` quantizes the drafter's copy of the unembedding head to 4-bit affine groups of 64 at load when memory allows (~247 MiB), leaving target verification on unmodified BF16 weights so replies stay identical; unset or blank keeps BF16 |
| `TF_INKLING2_BATCH_RESET` | Inkling 2 Mini on Metal: exactly `0` or `1`, default `1` (on). Batches each reset visit's bank-0 row copies and all cached attention-reset `(role,row)` launches; BF16 values, FP32 reduction order, outputs and 256-row prompt chunks stay unchanged; set `0` to keep the scalar launches |
| `TF_INKLING2_COMMIT_VISITS` | Inkling 2 Mini on Metal: `0`, `4`, `8`, `16` or `48`; default `8`, committing each forward after every eight loop visits on the same queue, with the last piece also carrying the forward tail. `0` keeps one command buffer and one commit for the whole forward. `4`, `16` and `48` are measurement cadences. Command order and output bytes are unchanged; malformed or other values stop model load. This switch is temporary until device A/B evidence lands |
| `TF_INKLING2_FEWER_LAUNCHES` | Inkling 2 Mini on Metal: exactly `0` or `1`, default `0` (opt-in until device byte equality with main is shown). `1` keeps main's fused dense6 projections and additionally fuses six matrix-route projections through 32 rows (M3: 16-32; M5: 8-32) and the three decode role gates. `0` keeps main's projection routing and separate decode role gates. Unset or blank keeps the default; row arithmetic is preserved |
| `TF_INKLING2_METAL_SERIAL` | Inkling 2 Mini on Metal: exactly `0` or `1`; unset, blank or `0` uses two independent exact chains per thread for the one-row router and loop gates. `1` keeps the original `tf_inkling2_router` and `tf_inkling2_loop_gates` kernels. Both forms retain per-chain operation order and output bytes; split and simdgroup-matrix launches are unchanged |
| `TF_DSV41_PREFILL` | DeepSeek-V4.1 on CUDA: `cone` (served default when compatible: replay's encoder passes, then the decoder's exact suffix cone of a call of at least 2,672 rows), `replay` (CED bounded replay) or `full`; other letter cases are refused, malformed text stops the start naming it. Every rank of a pair must run the same mode: replay and cone join the bootstrap settings agreement, so a mixed pair is refused at start on every rank (full leaves the agreement's digest as upstream's default). `cone` supports wide 3,840-row auto encoder segments when the resolved context is at least 3,840 (zero new AOT variants, `RING=4096`, `TF_DSV41_PF_WS_SHARE=1` default, `TF_DSV41_GM_GU2=1` default for `gm_v2=one`) and explicit `TF_DSV41_PF_4K=1`, releasing the transient workspace before decoder passes; `cone` is refused with `TF_DSV41_PF_TBO`, `TF_DSV41_OWN_PREFILL=0` and `TF_DSV41_PROMPT_TAIL=prefill`; a front stage is refused (headless: the cone's decoder runs the head); sessions taken in one mode never resume in another |
| `TF_DSV41_PREFILL_PIECES` | DeepSeek-V4.1: exactly `0` or `1`. On CUDA, `1` lets the round planner run prompt pieces and decode rows in one pass (default 0); on Metal, `1` runs a prompt a chunk at a time between the other streams' rounds (as `--decode-share` above 0, `TENSORFOLD_PREFILL_ORDER=srpt` or a `TENSORFOLD_PREFILL_POLICY`, `_SHARE` or `_BUDGET` also do), replies taking `--decode-share`, else `TENSORFOLD_PREFILL_SHARE`, else 0.25 of wall time beside it. Unset or blank on Metal, prompts run in steps when more than one slot is served and whole with one; `0` or `--decode-share 0` keeps them whole. With steps on, a request that asks for `prompt_logprobs` (or `echo` with `logprobs` on `/v1/completions`) still runs its prompt whole, so prompt rows stay served. Malformed text stops the start naming it |
| `TF_DSV41_LANE_ALLOC` | DeepSeek-V4.1 CUDA serving: exactly `0` or `1`; default 0. `1` replaces the fixed DSpark row trim with the lane core's measured-width, shared-row and learned-copy allocation, prices and trims copy windows, and skips DSpark proposals for root copies. Rank 0 sends the selected windows to every rank; target verification and emitted token IDs are unchanged |
| `TF_DSV41_CALIB` | DeepSeek-V4.1 draft pricing, any case: `cached`, `default`, `real`, `measure` or `zig`; unset or blank is `cached` on CUDA, and on Metal reads `TF_DSV41_CALIB_FILE` when set or `default` otherwise. `default` prices rounds from the built-in table with nothing timed; `measure` times a table at start, reports it and prices the rounds from it; `zig` reads this engine's stored table for the same shape, and times and stores one when there is none; `cached` and `real` read a stored table. On Metal a stored table also matches the device and checkpoint that stored it. Checked at startup on Metal; on CUDA a malformed value is refused when the engine opens |
| `TF_DSV41_CALIB_DIR` | DeepSeek-V4.1 draft pricing: a directory path without control characters where stored tables are read and written; unset or blank is `~/.cache/tensorfold/dsv41-calib`. Checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_FILE` | DeepSeek-V4.1 draft pricing: a path without control characters to one cost table file (JSON: `verify`, `draft`, optional `slot`) read directly instead of searching the directory, including on Metal when `TF_DSV41_CALIB` is unset or blank; unset or blank searches (or keeps `default` on Metal when `TF_DSV41_CALIB` is unset or blank). Checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_SHAPE` | DeepSeek-V4.1 draft pricing, any case: `raw` or `fit`; naming it times every row from 1 to 16 as CUDA does (slow on Metal); unset times a sparse set on Metal and `raw` on CUDA |
| `TF_DSV41_CALIB_STAT` | DeepSeek-V4.1 draft pricing, any case: `median` or `min`, the statistic over a window's timed runs; unset is `min` on Metal and `median` on CUDA |
| `TF_DSV41_CALIB_REPS` | DeepSeek-V4.1 draft pricing: whole number 1 through 50 of timed runs per entry; unset is 3 passes on Metal (cut by the budget) and 5 on CUDA |
| `TF_DSV41_CALIB_WARM` | DeepSeek-V4.1 draft pricing: whole number 0 through 20 of untimed runs before an entry; unset is 3 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_RECHECK` | DeepSeek-V4.1 draft pricing: whole row count 0 through 8 retimed after the sweep; unset is 4 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_CYCLE` | DeepSeek-V4.1 draft pricing: whole row count 0 through 8 timed in interleaved cycles; unset is 4 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_DEEP_REPS` | DeepSeek-V4.1 draft pricing: whole number 1 through 50 of timed runs for rows past 8; unset is 5 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_BUDGET_MS` | DeepSeek-V4.1 draft pricing on Metal: whole milliseconds 0 through 600000 after which later passes of the start-up measurement are dropped, each entry keeping its first timed run (0: no limit); unset is 1000. Read and checked on CUDA but not used there |
| `TF_DSV41_LAYER_HASH` | DeepSeek-V4.1 on CUDA: optional path prefix without control characters; each rank exclusively creates `PREFIX.rankN.jsonl` and traced programs run eagerly; unset or blank is off |
| `XPU_HOST_CACHE` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` keeps prompt-cache snapshots in host RAM instead of GPU memory, up to `--prompt-cache-gib` in all (default 2), copied through a 32 MiB pinned buffer on each GPU; no GPU memory is held back for the cache, so more streams can fit. A restore copies the saved bytes back unchanged |
| `XPU_HOST_CACHE_FAST` | Flash Next on XPU: exactly `0` or `1`; default 0. When `XPU_HOST_CACHE=1`, `1` runs per-rank parallel double-buffered async DMA pipelines with adaptive 8/16/32 MiB staging chunks, non-timestamped host-visible events, multi-threaded host copies, and Linux `MADV_HUGEPAGE` on slabs of 2 MiB or more. Keeps the exact host slab layout of `XPU_HOST_CACHE=1` |
| `XPU_PLE_ASYNC` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` starts a persistent background worker with double-buffered pinned host PLE slabs so prefill chunks (`rows > 16`) overlap CPU PLE n-gram dequantization with GPU layer execution, producing bit-exact embeddings |
| `XPU_CTRL_FAST` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` loads the fast control kernels: past 512 complete QSA blocks the top-512 select runs as a single-launch SLM kernel (`fn_qsa_topk512_select`, no radix scratch), and router top-k, MoE combine and MoE compact up to 16 rows use new kernels. Host tests and live Xe2 GPU contracts hold the select to the stock one bit for bit. Unset or `0` loads none of them and runs main's kernels |
| `XPU_CTRL_FAST` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` loads the fast control kernels: past 512 complete QSA blocks the top-512 select runs as a four-launch radix select (16 parts by 2,048 bins, with its own scratch), and router top-k, MoE combine and MoE compact up to 16 rows use new kernels. Host tests hold the select to the stock one bit for bit; no device run is on record. Unset or `0` loads none of them, allocates no radix scratch and runs main's kernels |
| `XPU_TP_SPIN` | Flash Next on XPU at TP=2: exactly `0` or `1`; default 0. `1` enables device-side cross-GPU spin AllReduce for small `<= 16`-row transfers using atomic sequence flags |
| `XPU_TP_HC_FUSE` | Flash Next on XPU at TP=2: exactly `0` or `1`; default 0. `1` fuses the TP=2 spin AllReduce with hyper-connection writeback and RMSNorm on the decode/verify path (bit-exact with unfused) |
| `XPU_GDN_CHUNK` | Flash Next on XPU: exactly `0` or `1`; default 0. `1` runs Gated DeltaNet prefill of 64 rows or more on the chunked-WY DPAS3 kernels (`fn_gdn_chunk.cl`) paired with 128-GRF zero-SLM `fn_gdn_front_fast` and `fn_gdn_norm_fast` |
| `XPU_TP_SP_HC` | Flash Next on XPU at TP=2: exactly `0` or `1`; default 0. `1` runs sequence-parallel hyper-connection sublayers for `rows >= 64` (FP32 ReduceScatter + slice readout + BF16 AllGather of `mixed`, bit-exact with stock AllReduce) |
| `TF_PREFILL_MIN` | With `--prefill-from`: whole prompt-token count a pull must reach past the Mac's own prefix; default 4096 |
| `TF_PREFILL_CHUNK` | With `--prefill-from`: positive multiple of 16; a pulled prefix ends on this boundary; default 512 |
| `TF_PREFILL_KEEP` | With `--prefill-from`: exactly `0` or `1`; keeps states built on a pulled prefix, marked remote, so a chat's next turn resumes on the Mac; default 1 |
| `TF_PREFILL_AHEAD` | With `--prefill-from`: whole count from 1 of queued requests with a fill under way or landed; default 4 |
| `TF_PREFILL_API_KEY_FILE` | With `--prefill-from`: the path of a file only its owner can read, holding the GB10 server's API key, which the trigger sends as a Bearer token; unset sends none, and a GB10 started with `--api-key` then answers 401 |
| `TF_PRODUCE_HELD_GIB` | With `--mcdma-produce`: whole GiB 1 through 1024 of hand-off exports a GB10 holds at once; an export past it is refused by name and the Mac prefills that prompt itself; default 32 |
| `TF_PREFILL_TIMEOUT_S` | With `--prefill-from`: whole seconds 1 through 86400 for the trigger; default 60 plus 1 per 400 tokens sent |
| `XPU_A8_BITS` | Exactly `4` or `8`, for the XPU quantization study; unset keeps the study's existing setting |
| `XPU_DRAFTER` | A DFlash2 drafter folder path without control characters, read by the standalone `xpu-flashnext` runner (the server takes `--drafter`); set, Flash Next drafts with it instead of the MTP head (FP8 target only: a 4-bit target refuses the drafter); unset or blank keeps MTP drafts |
| `XPU_MTP` | Flash Next on XPU: exactly `0` or `1`; default on. `0` disables MTP drafting; unset or `1` leaves drafts to `--no-drafts` and `--drafter`. The target verifies every draft, so tokens are unchanged |
| `XPU_MTP_DEPTH` | Flash Next on XPU: whole draft depth from 1 to 15; default 6 |
| `XPU_MTP_CONF` | Flash Next on XPU: finite cumulative log-probability cut for drafts; default -0.4 |
| `TENSORFOLD_XPU_MTP` | Nemotron on XPU: only exact `0` keeps the `mtp-4bit.safetensors` head out; unset or any other text loads it when the checkpoint carries one |
| `TF_XPU_B70_FLASH_ATTN` | Nemotron on XPU: exactly `0` or `1`; default 0 keeps stock decode attention with zero extra loads or allocations. `1` opts into the strictly lossless Xe2/Arc Pro B70 F16/BF16 split-KV FlashAttention decode kernel (`b70_flash_attn_decode`) within the existing scratch budget, falling back cleanly on ineligible shapes |
| `XPU_DFLASH2_TAP_MODE` | Flash Next on XPU with a DFlash2 drafter: exactly `mean` or `mixed`; default `mixed` feeds the drafter the next layer's attention input, `mean` the mean of the four streams. It changes only what the drafter proposes; the target checks every draft |
| `XPU_DF2_SHORTLIST` | Flash Next on XPU with a DFlash2 drafter: exactly `0` or `1`; default 0. `1` narrows the drafter's `lm_head` to 16-aligned Qwen4 vocabulary slices (`[0, 98304)` and `[248000, 248320)`) with per-stream hysteresis widening back to full vocabulary on sustained outside tokens |
| `XPU_DF2_TP_TOPK` | Flash Next on XPU with a DFlash2 drafter at TP > 1: exactly `0` or `1`; default 0. `1` runs per-rank top-16 selection on each rank's vocabulary shard and merges `[nd, 16]` candidates on rank 0 instead of copying full-vocabulary logits over PCIe |
| `XPU_DF2_ASYNC` | Flash Next on XPU with a DFlash2 drafter: exactly `0` or `1`; default 0. `1` pipelines batched stream commit and DFlash2 draft proposals behind a single host synchronization with ping-pong TP events |
| `LFM3_FUSE` | Whole u32 fusion mask; default 7 |
| `TF_SLIDE_POCKET_KEY` | Exactly `auto`, `reply`, `subject` or `both`; default `auto` |
| `TF_SLIDE_FIT_GIB` | Whole native-size nonnegative GiB count; default 4 |
| `TF_SLIDE_TAKE_OUT_CHECK` | Exactly `0` or `1`, read once when the server starts with `--slide`; `1` takes every kept lesson out again to check that the facts before it come back as they were; default off |
| `TF_SLIDE_TAP_CHECK` | Exactly `0` or `1`; `1` checks a pass's tapped rows against a fresh run's; default off |
| `TF_SLIDE_TRACE` | `0`, `1`, `true` or `false`; `1` logs folded-memory routes, taught text and cues (raw text in logs); default off |
| `TF_SLIDE_LEGACY` | `0`, `1`, `true` or `false`; `1` serves `--slide` on Nemotron and Llama with the pocket learner instead of folded memory; default off |
| `TF_SLIDE_FAST_CUES` | `0`, `1`, `true` or `false`; `1` skips the model-written concept cues of a folded-memory lesson; default off |
| `TF_SLIDE_AUTO_ALL` | `0`, `1`, `true` or `false`; `1` lets automatic learning take every key's chat turns; by default only admin-scoped keys' (or every turn on a server without keys) |
| `TF_SLIDE_AUTO` | `0`, `1`, `true` or `false`; `0` turns off learning from chat turns under `--slide`; default on |
| `TF_SLIDE_POCKET_DUMP` | A directory path without control characters, used as given; each lesson's read rows are written there for offline study. Unset or blank writes none |
| `TF_SLIDE_FORGET_FAIL` | Whole u32 fact index, zero off; only checked in a slide-test-hooks build |
| `TF_DSV41_COPY_DRAFTER` | DeepSeek-V4.1 on CUDA: exactly `0` or `1`; enables the lookup planner (regardless of `TF_DSV41_LOOKUP_PLAN`) with continuation-ranked band matching, adaptive doubling (`8 -> 15`), and expected-yield gating; refused when `TF_DSV41_LOOKUP` is blank or off; default off |
| `TF_QWEN35_CPU_THREADS` | Whole count 1 through 255 of CPU worker threads beside the engine thread; unset: the logical CPUs less one. The three `TF_QWEN35_CPU_*` settings are checked only by the `zig build native-cpu` binary |
| `TF_QWEN35_CPU_WINDOWS` | `0` or `1`; `1` admits verify windows of up to 16 rows on the CPU engine once its exactness check passes |
| `TF_QWEN35_CPU_TRACE` | `0` or `1`; `1` prints each one-token draw's top two logits and their margin on stderr |
| `TF_CPU_AARCH64_SME2` | Strict `0` or `1`; unset/`0` preserves the existing Ling CPU projection selector without a capability probe. `1` admits only aarch64 Linux with OS HWCAP2 SME, SME2 and SME_F32F32; unsupported hosts refuse before GGUF opening. Simultaneous `TF_LING_AVX2=1` refuses. This selects an explicitly labelled contract scaffold using unchanged portable arithmetic, with no SME instructions or acceleration claim. F32 GGUF rows use the existing serial/persistent-worker interfaces; quantized rows stay unchanged. BF16 operator fixtures share the contract. macOS and other operating systems are not admitted |
| `TF_LING_AVX2` | Strict `0` or `1`; unset/`0` is off. Blank, whitespace and invalid text fail by name at Ling CPU GGUF setup, before file opening. Off selects the unchanged portable entry without an ISA probe; projection calls never read the flag. `1` requires x86_64 Linux, CPUID AVX2/FMA and OS XCR0 SSE+YMM state, otherwise setup warns and selects portable rows. Function target attributes admit AVX2/FMA even for a baseline binary. The four FMA chains reorder sums: this is approximate arithmetic, can change tokens, and has no model quality or speed qualification. The GGUF tool uses it for F32 dense rows; BF16 operators have host fixtures, while quantized dots retain their existing path |
| `TF_LING_SME2` | Exactly `0` or `1`, checked once at first Ling CPU row projection; default off. `1` on an aarch64 Linux host with FEAT_SME2 (probed through AT_HWCAP2) accumulates each dense row dot through four independent 8-lane accumulators instead of one, feeding the wider vector pipes; the reduction order differs from the default kernel's, so results are not bit-exact against the default path — the arm only exists when asked. On any other host `1` warns and rows keep the portable path |

The video-token reader has no fixed model-independent token ceiling. Its unsigned storage width is not a useful token budget.
The request geometry and model context decide whether a parsed budget fits; zero remains accepted as before.

u32 means 0 through 4294967295. Native-size counts use the platform's unsigned integer size.
Existing numeric spellings accepted by each reader, such as leading zeroes, remain valid.
Pressure, prefix-wait and restore-prefetch values retain trimming of spaces and tabs.
Prefix-wait and restore-prefetch still require the first remaining character to be a digit.
CUDA device/segments and the slide test hook retain their space trimming.
Other numeric readers do not gain whitespace aliases. Empty or whitespace-only text means unset for every variable, as it did before.
`TF_GEMMA4_CHUNK_SOLO` is the exception to "as before": its old reader refused blank text, and now reads it as off.
The table checks only that it is a whole number; the lane core's `solo_chunk.parse` judges it against the family's grid.
`TENSORFOLD_CUDA_KERNELS` is an exception to the blank rule: the main CUDA open takes a blank value as a folder name and refuses it (it holds no `aot.json`), and the Qwen4 and Drama 3 opens refuse a value of only whitespace; Qwen3 reads a blank value as unset.
The two `TF_DRAMA_*` settings are another: their old reader refused text of only tabs or line breaks, and now reads it as unset.

An explicit `--device` or `--segments` wins over its environment value, even if the ignored value is malformed.
`--carveout` likewise enables the carveout regardless of its enable variable.
The carveout size is checked only when the carveout is enabled, and still rounds to framebuffer rows.
`TF_NO_TREES` retains precedence over `TF_DRAFT_NODES`.
Backend-specific settings are checked when that backend starts; slide settings require learning to be enabled.
The `TF_GLM_*` rows are checked when GLM's CUDA family opens, on every rank, so they never stop another family; on Metal `TF_GLM_STARTUP_WARMUP` is read and validated when GLM opens, and `TF_GLM_DRAFT_CONFIDENCE` and `TF_GLM_DFLASH_MAX_CTX` are read and validated when GLM loads `--drafter`.
Common server settings are checked before checkpoint resolution, including when no request would use them yet.
Direct family readers also refuse malformed values when called without the server.

## Pull behind a proxy

`tensorfold pull` reads the proxy variables the Hugging Face CLI reads: `HTTPS_PROXY` for https requests,
`HTTP_PROXY` for http ones and `ALL_PROXY` for either. The lower-case spelling wins when both are set, as in curl.
Every request goes through the proxy, including the storage host a hub redirect names; each hop takes the proxy for its own scheme.
`NO_PROXY` sends a host direct: `*`, an exact host, a domain suffix (`.example.org`, `*.example.org` or `example.org`)
or any of those with `:port`. Address ranges (CIDR) are not matched.
Only `http://` proxies are supported; pull opens a CONNECT tunnel through them, so the proxy must allow CONNECT to the hub's port.
Credentials in the proxy URL (`http://user:password@host:port`) are sent to the proxy only; messages show `http://host:port`.
Pull waits `TENSORFOLD_PULL_CONNECT_SECONDS` for each connection and `TENSORFOLD_PULL_STALL_SECONDS` for each next byte.
A stalled file resumes from its `.incomplete` bytes with a range request at most 3 times, then pull stops and names the proxy in use.
Windows uses the same proxy routes and timeout settings through native asynchronous sockets.

## Flash Next

Flash Next checks these 58 settings when its engine loads, before any device or checkpoint work: a malformed value
stops the start with the variable, the supplied text and the accepted forms.

| Variable | Accepted explicit value |
| --- | --- |
| `TF_FLASHNEXT_PDL` | Exactly `0` or `1`; default off. Native CUDA sm90+ launches guarded HC, GDN, attention, router and qmmf entries dependently. Routed expert plans and kernels keep their existing launches. CUDA assembly and full-model exactness gates are required before enabling |
| `TF_FLASHNEXT_HIP_TAIL_GRAPH` | Exactly `0` or `1`; default off. HIP tail graphs on one admitted stream and one rank, with the normal graph policy enabled. Keeps draw-result waits and protects staging reuse; device exactness and timing qualification remain required |
| `TF_FLASHNEXT_PROMPT_BF16` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_WINDOW_GRAPH` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_WINDOW_GRAPH_PARITY` | Exactly `0` or `1`; default off. For one stream, `1` keeps CUDA graphs for both sequence-state/draft-spare pointer orientations, avoiding recapture after whole-window accepts |
| `TF_FLASHNEXT_LANE_PARTS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_KEEP_INPASS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_FIRST_EARLY` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_GPU_TOPK` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_BATCH_GDN_WIDE` | Exactly `0` or `1`; default off. Metal batch segments of 8 or 16 rows use non-replay GDN when enabled |
| `TF_FLASHNEXT_GDN_FUSED` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_GDN_VSPLIT` | Exactly `0` or `1`; default off. On CUDA `qwen4_moe` single-rank prefill (`rows >= 64`), `1` runs bit-exact parallel-V recurrence `fn_gdn_chain_v8` (grid `32x8`, `gdn_tpr::tree<2>` order) with in-pass snapshot cut support |
| `TF_FLASHNEXT_HEAD_MXFP8` | Exactly `0` or `1`; default off. `1` asks for the BF16 lm_head re-coded to MXFP8 (E4M3 codes, one UE8M0 scale per 32 inputs) at load; it is a host contract only, so every Flash Next backend refuses `1` by name at start-up, before the checkpoint or a device opens. Unset and `0` keep today's BF16 head |
| `TF_FLASHNEXT_GDN_CHAIN_TPR` | Exactly `0` or `1`; default off: opt into the two-thread reduction for ordinary recurrence rows below 64 |
| `TF_FLASHNEXT_GDN_LANES` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_BATCH_HEADS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_SAMPLED_HEADS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_SHARED_SIDE` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_HEAD_SCREEN` | Exactly `0` or `1`; default off (unset is off; set blank or whitespace is refused). `1` builds a group-64 affine 4-bit shadow copy of an unsplit BF16 output head at load alongside per-column conservative FP32 Cauchy-Schwarz residual/rounding bounds. Dispatches only on the typed unmasked, unpenalized greedy token-only shared verify path (`[rows, 4]` fp32 argmax via `GreedyBestOut`, never writing shadow logits to any logit buffer); all sampled, top-k, masked, penalized, single-stream, `.last`, draft-head and host-logit paths keep exact BF16 projection |
| `TF_FLASHNEXT_ROUTED_PLAN` | Exactly `0` or `1`; default off. On one-rank CUDA, `1` leaves the shared-only item out of routed expert plans, preserving selection, accumulation order, rounding and output bytes |
| `TF_FLASHNEXT_HC_FUSE` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_READOUT_FUSED` | Exactly `0` or `1`; default on. `0` restores the five-launch read-out; Metal, HIP and an MLX affine read-out refuse an explicit `1` |
| `TF_FLASHNEXT_KEEP_LATE` | Exactly `0` or `1`; unset or blank leaves the choice to the loader |
| `TF_FLASHNEXT_PENALTIES` | Exactly `0` or `1`; default on. The CUDA lanes serve `presence_penalty` and `frequency_penalty` (OpenAI semantics over the reply's tokens, prompt tokens not counted); `0` advertises `penalties: false` and refuses a nonzero penalty, as before. Ranked (TP=2) serving never offers them |
| `TF_FLASHNEXT_LOOP_GRAPHS` | Exactly `0` or `1`; default on. With `--loop-adapter` at two passes or more, verify windows, shared windows and rollback replays run as CUDA graphs whose keys add the adapter's scratch and each extra pass's saved rows; `0` runs them eagerly with the same tokens |
| `TF_FLASHNEXT_LOOP_LATE` | Exactly `0` or `1`; default on. With `--loop-adapter` at two passes or more, each extra pass's DeltaNet slot keeps its own pending-row log under `TF_FLASHNEXT_KEEP_LATE`; `0` replays a partial keep instead. Pending rows run on one GPU only |
| `TF_FLASHNEXT_DECODE_GRAPH` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_GRAPH_TAIL` | Exactly `0` or `1`; default off. `1` queues a lone drafted window's rollback copies (the n-gram tail before the pass, its rows after) and, for an unmasked greedy draw or one whose sampling is unusable, the row best over its scores, inside that window's CUDA graph when one exists, using the same arguments in the same order; an ineligible window runs them eagerly in that order, so tokens keep their bits |
| `TF_FLASHNEXT_SPLIT_DENSE` | Exactly `0` or `1`; default on: two ranks split the BF16 dense projections |
| `TF_FLASHNEXT_SHARD_HEAD` | Exactly `0` or `1`; default off: each rank keeps its half of the output head |
| `TF_FLASHNEXT_FUSED_SPLIT` | Exactly `0` or `1`; default `1` on CUDA (0 disables). Runs CUDA split-K lane calls of 2,048 columns or more on the fused form, with the same bits; Metal and HIP refuse explicit `1` |
| `TF_FLASHNEXT_ATTN_LANES` | Exactly `0` or `1`; default off |
| `TF_QWEN4_PLE_PREPARED_ROWS` | Experimental, default `0`. For Qwen4's Flash Next shape, the existing lone-pass decoded-row lookahead owns its next window and retains the longest matching suffix, checking the n-gram hash, table owner, starting history and tokens. It gathers only missing rows; the optional file-hint worker uses owned IDs on paths without that lookahead. Shared multi-lane passes keep the existing exact gather. Other Flash Next shapes keep the default path. |
| `TF_QWEN4_PLE_FUSED_TAIL` | Experimental, default `0`. CUDA Qwen4 may write saved history frames inside its convolution kernel, including the existing last-only layout. The default keeps the original convolution and ordered device copies. |
| `TF_FLASHNEXT_WARM_AHEAD` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_WARM_ASYNC` | Exactly `0` or `1`; default `1` (on). When `TF_FLASHNEXT_WARM_AHEAD=1`, runs file hints on a scoped helper thread joined before each prompt chunk returns; set `0` to run hints synchronously |
| `TF_FLASHNEXT_TABLE_WARM` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_GATHER_EARLY` | Exactly `0` or `1`; default `1` (on). Gathers a shared pass's n-gram rows for every stream in one pool call, so the pass shares one distinct-row read and one set of parked readers; the rows, their order and every reply are the per-stream call's; set `0` to disable |
| `TF_FLASHNEXT_PROFILE` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_ROUND_PROFILE` | Exactly `0` or `1`; default off. `1` records the time of a pass's parts (input, attention, read-out, MoE, head) on the stream's clock and prints one line a pass and a totals line at release; the graph paths stand down so the marks land on real launches. With it off no event is created and the pass is byte-identical |
| `TF_FLASHNEXT_LANE_PRICES` | Exactly `0` or `1`; default off. `1` times Flash Next's verify windows, shared passes and one chained draft step at load (with an MTP head, one rank) and lets those prices choose draft depths and shared budgets; off, scheduling is the node-chance rule and nothing is timed |
| `TF_FLASHNEXT_VERIFY_HOST_LOGITS` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_STATE_PAGES` | Exactly `0` or `1`; default off; `1` needs `TF_FLASHNEXT_KV_PAGES`; where a lane's pieces would take more pages than its run (late keep on, or no MTP head), the lanes keep the run and the load says so |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | Exactly `0` or `1`; default off on both the Flash Next and Qwen4-35B-A3B shapes until device equality and timing qualify a Qwen4-35B-A3B default. For eligible lane-free prompt-only MTP rounds, `1` keeps only the KV/indexer caches, skips unread proposal work and graph capture, and bounds each prompt piece by 3,072 rows and one quarter of the admitted scratch capacity; capacity permitting, pieces remain wider than the default 256 rows |
| `TF_FLASHNEXT_DRAFTS` | Whole draft count; default 6, then clamped to 1 through 15 |
| `TF_FLASHNEXT_DRAFTS_GREEDY` | Whole draft count; default 8, then clamped to 1 through 15 |
| `TF_FLASHNEXT_GREEDY_WIDE` | Whole round width; default 4 |
| `TF_FLASHNEXT_WINDOW_ROWS` | Whole row count; default the shared round's rows, capped by them |
| `TF_FLASHNEXT_WINDOW_CHECK` | Exactly `0` or `1`; default off. `1` measures, before the model serves, the widest verify window whose every row scores byte-equal to its one-token step, and widens a lone stream's copy window up to it, past the 32 rows served without it and at most the 48 rows a window's pending-row log holds; a check that cannot run, fails, or proves nothing past 32 rows leaves 32 |
| `TF_FLASHNEXT_READOUT_ROWS` | Whole row count; default 64; `0` never takes the tiles |
| `TF_FLASHNEXT_CHUNK` | Whole prompt rows a pass, 1 through 16384; default 3072 |
| `TF_FLASHNEXT_CHUNK_SOLO` | Whole prompt rows a pass with no stream decoding, from the chunk `TF_FLASHNEXT_CHUNK` resolves to through 16384; unset or blank is the larger of that chunk and 8192 on a server of one stream, and that chunk elsewhere |
| `TF_FLASHNEXT_FACT_ROWS` | Exactly `0`, `64` or `128`; default 64. `128` uses the opt-in 128-pair items; `0` never takes the tiles; any other value stops the start |
| `TF_FLASHNEXT_KV_PAGE_TEST` | Whole page size the kernels take: whole blocks of the indexer's ratio up to the window; unset or blank leaves the plain caches |
| `TF_FLASHNEXT_CONFIDENCE` | Finite number, negative values included; default -0.4, the chain's own stop |
| `TF_FLASHNEXT_PROMPT` | Exactly `rows` for the rows path; unset or blank keeps the plain path |
| `TF_FLASHNEXT_DRAFT_HEAD` | Exactly `bf16` or `affine4`; unset or blank is `affine4`, a bf16 language head's draft rows held as 4-bit affine groups of 32. `bf16` keeps the rows as stored. Drafts only, so replies are unchanged |
| `FZ_BATCH_MTP_CHAIN` | Exactly `0` or `1`; `1` chains a batch's MTP drafts; default 0 |
| `FZ_BATCH_MTP_SERIAL` | Exactly `0` or `1`; `1` gives each stream its own draft command buffers; default 0 |
| `FZ_VERIFY_OVERLAP` | Exactly `0` or `1`; `0` verifies on a serial encoder; default 1 |
| `FZ_SETTLE_SYNC` | Exactly `0` or `1`; set drops the cross-round fence; default unset |
| `TF_FLASHNEXT_PROMPT_EXPERT_TILE` | Exactly `0`, `1` or `2` (off, up, both up and down); default 0 |
| `TF_FLASHNEXT_LOAD_THREADS` | Whole load-thread count 1 through 32; default 8 |
| `TF_FLASHNEXT_TEMPERATURE` | Finite sampling temperature; default 1 |
| `TF_FLASHNEXT_TOP_P` | Finite nucleus probability; default 0.95 |
| `TF_FLASHNEXT_TOP_K` | Whole top-k count 0 through 4294967295; default 20 |
| `TF_FLASHNEXT_REPEAT` | Whole decode repeat count; default 1 |
| `TF_FLASHNEXT_SEED` | Whole unsigned 64-bit sampling seed; unset keeps sampling off |
| `TF_FLASHNEXT_PLE_IO` | Exactly `mmap` or `pread`; unset picks by platform |
| `TENSORFOLD_CHECKPOINT_SHA256` | 64 hex digits of the checkpoint digest; unset hashes the checkpoint |
| `TENSORFOLD_PREFILL_SHARE` | Finite share greater than 0 and at most 1 (the lane host takes 0.01 to 1); presence selects decode sharing |
| `TF_FLASHNEXT_MTP_WEIGHTS` | Exactly `checkpoint` or `mxfp8`; unset or blank is `checkpoint`, the MTP drafter's rows as the checkpoint stores them. `mxfp8` re-codes the drafter's BF16 linears to MXFP8 as they load, leaving its two fusion projections and its shared expert as stored, on CUDA only: on Metal, HIP or XPU, or where a drafter linear is stored as anything but BF16, it stops the start naming the setting |

An on-by-default switch keeps the same kernels and bits as off; only the launch count changes.
The two row counts and the two draft counts keep their existing clamps after parsing.
The two chunk settings keep their cross-setting rule in the family, which the table cannot state on its own: the family
checks a solo chunk reaches at least the chunk `TF_FLASHNEXT_CHUNK` resolves to, and its refusal names that setting and
the rows it must reach. An unset or blank solo chunk is the larger of that chunk and 8192 on a server of one stream
(`--parallel 1` on one rank), and that chunk elsewhere, where solo passes are off. An empty or whitespace-only value of
either setting takes the unset default above, like every other setting here.

## Inkling 2 Mini Metal EXL3

Inkling 2 Mini Metal EXL3 validates these 21 settings when the engine loads, before any device or checkpoint work:
a malformed value stops startup with the variable, the supplied text and the accepted forms.

| Name | Accepted values |
| --- | --- |
| `TF_EXL3_DISP` | 0 or 1 (1 logs EXL3 dispatch and barrier totals; default 0) |
| `TF_INK_AUTO_DRAFTER` | 0 or 1 (1 auto-loads a bundled Inkling 2 Mini drafter/ or dflash2/ DFlash2 sidecar when --drafter is omitted; default 1) |
| `TF_INK_DF2_CHANCES` | 0 or 1 (1 records DFlash2 draft token probabilities; default 0) |
| `TF_INK_DF2_CONF_LOG` | 0 or 1 (1 logs DFlash2 confidence; default 0) |
| `TF_INK_DF2_FLOOR` | a finite probability from 0 to 1 (DFlash2 verification floor; default 0.4 in fast profile) |
| `TF_INK_DF2_GUMBEL_ALPHA` | positive number <= 2 (Gumbel noise weight alpha for sampled Inkling 2 Mini DFlash2 drafting; default 0.85) |
| `TF_INK_DF2_GUMBEL_COUPLE` | 0 or 1 (1 couples Inkling 2 Mini DFlash2 drafts on sampled streams to target keyed Gumbel-Max noise; default 1) |
| `TF_INK_DF2_TREE` | 0 or 1 (1 enables fixed-budget calibrated best-first DFlash2 tree verify on Inkling 2 Mini; default 1 in fast profile, 0 in bare) |
| `TF_INK_DF2_TREE_BUDGET` | integer 2..16 (total verify rows for lone Inkling 2 Mini DFlash2 tree; default 8) |
| `TF_INK_DF2_TREE_SLOPE` | positive number <= 4 (initial logistic calibration slope for Inkling 2 Mini DFlash2 tree; default 0.85) |
| `TF_INK_DF2_VOCAB` | a path to a DFlash2 shortlist vocab table |
| `TF_INK_DRAFTER` | dspark or dflash2 (overrides drafter type auto-detection) |
| `TF_INK_DRAFT_CONF` | 0 or 1 (1 computes DSpark draft confidence; default 0) |
| `TF_INK_DRAFT_CONF_LOG` | 0 or 1 (1 logs DSpark draft confidence; default 0) |
| `TF_INK_DRAFT_FLOOR` | a finite probability from 0 to 1 (DSpark verification floor) |
| `TF_INK_DRAFT_MAX_LANES` | a whole lane count (0 drafts at every width; default 12 in fast profile, 0 in bare) |
| `TF_INK_FAST_PROFILE` | 0 or 1 (1 enables the proven Inkling 2 Mini Metal fast-path defaults when unset; set 0 to use bare defaults; default 1) |
| `TF_INK_PROMPT_ROWS` | 128, 512, 1024, 2048 or 4096 (Inkling 2 Mini Metal fast-profile prompt chunk rows; default from RAM: 4096 at 32 GB or more, 512 from 20 GB, else 128) |
| `TF_INK_SHARED_DRAFTS` | a whole draft cap per stream in a shared round (clamped to 1..7; default 7 in fast profile, 3 in bare) |
| `TF_INK_STAGE_MS` | 0 or 1 (1 splits pass stages into separate command buffers for stagems logging; default 0) |
| `TF_INK_STAGE_MS_PREFILL` | 0 or 1 (1 extends TF_INK_STAGE_MS per-stage GPU timing to prefill chunks past 16 rows; default 0) |
| `TF_INK_TAIL_HASH` | 0 or 1 (1 logs prefill tail hidden hash; default 0) |

## Existing lenient switches

These settings retain their existing boolean policies rather than gaining new aliases or refusals:

- `TF_GRAPH_CACHE`: exact `0` or case-insensitive `off` disables graphs; every other value leaves the family's settings unchanged.
  Inkling 2 Mini CUDA uses up to eight refreshing graphs for native decode and eligible chain verification rounds.
  Prompt forwards, TFQ3/TFQ5 experts and unsupported shapes keep direct launches. The graph refresh records each
  round's live arguments; capture/refresh refusal keeps the direct path. `0` provides the same-kernel eager A/B arm.
- Kolibri pages: exact `TENSORFOLD_KOLIBRI_KV_PAGES=0` disables requested pages; other text keeps the option unchanged.
- Dory pages: unset or exact `TENSORFOLD_DORY_KV_PAGES=0` uses windows; every other present value selects pages.
- Gemma 4 graph replay: exact `TENSORFOLD_GEMMA4_GRAPHS=0` runs CUDA decode forwards eagerly; unset, empty and every
  other value keeps graph replay.
- Spark2.5 graph replay: exact `TENSORFOLD_SPARK_GRAPHS=0` runs CUDA decode forwards eagerly; unset, empty and every
  other value keeps graph replay.
- Dory graph replay: exact `TENSORFOLD_DORY_GRAPHS=0` runs CUDA decode forwards eagerly; unset, empty and every other
  value keeps graph replay.
- `TF_SLIDE_EDIT`, `TF_SLIDE_PROBE` and `TF_SLIDE_ROUTED` select modes by presence, even empty or `0`; probe wins over edit.
- `TF_COOP_SPLIT` retains its first-character `0` disabling rule, `TF_NEMOTRON_TRACE` its first-character `1` trace rule,
  and `TF_SLIDE_FIT_REDUCE` its exact `tree` reduction selection. These developer switches keep their existing semantics.
- GLM: `GLM_EHPROJ_NAX` retains its first-character `0` disabling rule, `TF_GLM_DFLASH2_PROF` enables by presence,
  even empty or `0`, and `TF_KV_POISON` (also read by Nemotron) is on only for exact `1`.
- `TENSORFOLD_LOG_TIME`: after trimming surrounding spaces and tabs, `1` or case-insensitive `on` starts each server log line with
  its UTC time; every other value leaves it off.
- `TENSORFOLD_TOOL_GRAMMAR`: exact `1`, with spaces around it ignored, holds every auto tools request; every other value leaves it off.
- `TENSORFOLD_MEMORY_PRESSURE` selects the OS memory-pressure governor in a build whose `-Dmem-governor-budget` is 0, the default (a positive
  build budget takes precedence and this is not read). After trimming surrounding spaces and tabs, on macOS `0` or case-insensitive
  `off` disables it and every other value keeps it; on Linux only `1` or case-insensitive `on` enables it.
- `TENSORFOLD_XPU_MTP` keeps its row above: only exact `0` leaves the draft head out.
- `TENSORFOLD_HTTP_STRICT_INPUT_LIMITS`: exact `1` enables the server's strict input limits; unset and every other value leave them off.
- Flash Next keeps its lenient readers where they are: `TF_FLASHNEXT_TP` and `TF_FLASHNEXT_LOGITS` take a path,
  `TF_FLASHNEXT_OWNED` a list, and `TF_FLASHNEXT_DEPTH_LOG` and `TF_TP_TRACE`/`TF_TP_LOCAL`/`TF_TP_STATS` select by presence.
  In host-sync mode, `TF_TP_STATS` reports cumulative successful-handoff counts by kind every 4,096 cuts, with mean
  host microseconds for producer end/commit/completion, relay plus flush, peer acquire, and shared-event/consumer
  encoder creation, plus maximum total handoff time. GPU execution and scheduling are included in producer wall time;
  later layer encoding and final submission are outside those samples. Leave it unset for throughput measurements.
  The tool-only sampling settings of the MTP check and the `FZ_` developer switches are strict rows above.
The fabric/tp config helper keeps its runtime-name lookup instead of gaining a startup row: it carries the lenient switches above and transport names read only by tools, which no server would set.

The profile registry reports selected arithmetic/experimental overrides; it does not change their parsing or defaults.
See [profiles](profiles.md) for classes, scopes and grouped slide-learning names.
`capabilities --json` no longer advertises `TENSORFOLD_NO_UPDATE_CHECK` or `HF_HUB_OFFLINE`: the native binary reads neither.
The command-line `--no-update-check` remains an accepted no-op.


### NemoChonk runtime settings

Checked when a NemoChonk serve path opens, before checkpoint or GPU work. Values are exactly `0` or `1`; blank text
is invalid where the registry row does not admit it (same as other strict family tables).

| Setting | Accepted value | Default | Effect |
| --- | --- | --- | --- |
| `TF_NEMOCHONK_MTP` | Exactly `0` or `1` | `1` when Tree-MTP weights exist | Metal and CUDA: disable or keep multi-token prediction draft rounds. |
| `TF_NEMOCHONK_MOE_COMPACT` | Exactly `0` or `1` | `0` | Metal only: `1` enables experimental c4x2 expert storage compaction, which may change tokens. |
| `TF_NEMOCHONK_PRIVATE_EXPERTS` | Exactly `0` or `1` | `1` when host RAM ≥ 128 GiB | Metal only: keep routed experts in private host memory instead of sharing the global pool. |
| `TF_NEMOCHONK_GRAPHS` | Exactly `0` or `1` | `1` | CUDA only: capture replay graphs for steady decode; `0` forces eager launches. |
| `TF_NEMOCHONK_TP_GRAPHS` | Exactly `0` or `1` | `1` | CUDA only: capture and replay CUDA graphs when `--tp 2` is active (requires `TF_NEMOCHONK_GRAPHS=1`); `0` forces eager TP=2 launches (no effect at `--tp 1`). |
| `TF_NEMOCHONK_SHORTLIST` | Exactly `0` or `1` | `1` | CUDA only: use the 64K expert shortlist path; `0` keeps the full routed table. |
| `TF_NEMOCHONK_ADAPTIVE_TOPK` | Exactly `0` or `1` | `0` | CUDA only: `1` folds each routed row's tail beyond the fewest picks covering 90% of its normalized routed weight (at least 6) onto pick 0 at weight 0 for blocks after the first two and before the last; `0` keeps the full top-k route. |
| `TF_NEMOCHONK_DFLASH2_SHORTLIST` | Exactly `0` or `1` | `1` | Metal only: `1` uses the exact BF16 ASCII_64K shortlist inside the DFlash2 drafter; `0` keeps the full routed table there. |
| `TF_NEMOCHONK_DFLASH2_LBF11_NAX` | Exactly `0` or `1` | `1` | Metal only: `1` uses bit-exact Metal 4 LBF11 NAX for 6..16-row DFlash2 projections; `0` keeps the legacy path. |
| `TF_NEMOCHONK_DFLASH2_TREE` | Exactly `0` or `1` | `1` | Metal only: `1` enables Tree-DFlash2 speculative drafting; `0` forces linear chain DFlash2. |
| `TF_NEMOCHONK_DFLASH2_RAW_TAP` | Exactly `0` or `1` | Auto from drafter config | Metal only: `1` forces un-normalized `wide_residual_readout` taps for DFlash2 drafters; `0` uses normalized taps. |

See [NemoChonk 95B recipe](recipes/nemochonk-95b.md) for architecture context; CUDA kernels landed in #10647.

### Qwen mapped-host KV capacity mode

`TF_QWEN_KV_HOST=1` opts the dense and MoE CUDA hybrids into mapped pinned-host KV pages (#2637).
It requires `TF_QWEN_KV_PAGES` and `TF_QWEN_KV_PAGES_ALL=1`, `--parallel 1`, and a discrete GPU.
State and verify runs remain on the device. Spill, disk snapshots and `TF_QWEN_KV_SHARE` are refused by name.
The default path, with the switch unset, retains its existing plan, allocations and execution.

| Setting | Accepted value | Default | Effect |
|---|---|---|---|
| `TF_QWEN_KV_HOST_GIB` | Positive whole GiB, at most 17179869183 | Unset or blank | Optional upper limit; below a whole KV window including lookahead is refused. Runs are not charged to this cap. |

This is a capacity tradeoff, not a speed claim: attention reads mapped host KV over the device interconnect.
Set `--prompt-cache-gib` explicitly to bound the separate host prompt cache.
Host-on inference equality and performance on a discrete GPU remain device checks, not host-test results.

The CUDA prefill trace selects the first Qwen CUDA request after setup until stream release, including its target prompt and trailing
DFlash2/MTP final-row prompt absorb after first-token sampling. Only prompt callbacks are traced. Use one request per process for cold comparisons. It records nested intervals,
not additive phase totals. Prompt chunks run eager on this path; capture/replay counters report actual driver calls.
The records use `sequence` and `parent` because completion can arrive out of order. A pending event is polled at
existing waits and callbacks. Teardown emits unresolved times as null and marks the record incomplete; it adds no wait.
A captured tap gather has no separate event time; its executed graph is timed by the enclosing absorb interval.
`layers_run` includes a partially executed final layer; `unread_last_layer` and its skipped output rows name that cut.
Restored-token/KV/recurrent flags report a successful restore path, not a byte hash of the resulting state.
Linux RSS and VmHWM are physical process observations, including trace overhead; VmHWM is a lifetime high-water mark.
CUDA and pinned peaks are owned-buffer counters since their existing last reset, not a sum with RSS or driver-private memory.
The trace does not reset these counters. Null physical fields and incomplete/event-unavailable rows cannot qualify a run.

### DeepSeek V4.1 runtime settings

These settings are checked when the DeepSeek family opens, before assets or GPU resources.
The parser treats unset or blank text as absent, except the stall timeout, draft-graph maximum/group, graph cache maximum/growth controls and session residency/staging controls, whose current readers refuse blank; graph bucket/rows use the reader-specific rules below.
Readers retain their own defaults and presence checks: blank `TF_DSV41_LOOKUP` disables lookup, and presence readers see the original text.
`TF_DSV41_BOOT_MEASURED` retains its legacy fallback to automatic selection for unrecognized text.
Paths keep each reader's original trimming; control characters are refused without printing the path.
Tool controls for decode-TP gates, KV checks and the session-slots CLI stay local to those tools.

| Setting | Accepted values |
| --- | --- |
| `TF_DSV41_AOT_TRACE` | a path without control characters |
| `TF_DSV41_GRAMMAR_TOKENIZER` | a path without control characters |
| `TF_DSV41_ACCEPT_LOG` | a path without control characters |
| `TF_DSV41_PHASES_OUT` | a path without control characters |
| `TF_DSV41_PREPARED` | a path without control characters |
| `TF_DSV41_PROFILE` | a path without control characters |
| `TF_DSV41_TRACE_TOKENS` | a path without control characters |
| `TF_DSV41_CALIB_DIR` | a path without control characters; checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_FILE` | a path without control characters; checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_SESSION_DISK` | a path without control characters |
| `TF_DSV41_PF_DENSE_TABLE` | a path without control characters |
| `TF_TP_KERNEL_IMAGE` | a transport kernel image path without control characters |
| `TF_DSV41_BRANCHES` | 0 or off or serial or e4 or 1 or on or streams (case-insensitive) |
| `TF_DSV41_BRANCHES_ROWS` | a whole count 1..4096 (default 64) |
| `TF_DSV41_BRANCHES_PRIO` | main or side or equal |
| `TF_DSV41_DRAFT_GRAPHS` | 0 (host), 1 (device candidates and CUDA graphs), or device (eager device candidates); unset or blank: host |
| `TF_DSV41_DRAFT_GRAPHS_MAX` | a whole maximum draft graph count from 0 to 4294967295 (unset: 32; blank refused) |
| `TF_DSV41_GRAPH_FLOOR` | shed or hold (unset or blank: shed) |
| `TF_DSV41_DRAFT_CHAIN` | 0 or 1 (1 runs the draft chain on the device; unset or blank: host chain) |
| `TF_DSV41_DRAFT_OVERLAP` | 0 or 1 (1 overlaps device-started ingests with the window tail; unset or blank: serial) |
| `TF_DSV41_DRAFT_CAPTURE` | 0 or 1 (1 captures each new draft pass key; unset or blank: no captures) |
| `TF_DSV41_SAMP_BATCH` | 0 or 1 (1 batches keyed sampling segments; unset or blank: 0) |
| `TF_DSV41_DRAFT_BATCH_PROJ` | 0 (per slot), 1 (one batched projection), or check (batched plus per-slot comparison); unset or blank: 0 |
| `TF_DSV41_SLOT_DRAFT_GROUP` | a positive whole slot group no larger than the runtime group maximum (unset: that maximum; blank refused) |
| `TF_DSV41_ENGRAM_GATE` | 0 or 1 |
| `TF_DSV41_ENGRAM_GATE_ROWS` | a whole count 1..4294967295 (default 128) |
| `TF_DSV41_ENGRAM_GATE_TIMEOUT_S` | a finite number from 0 to 9223372036 (default 30) |
| `TF_DSV41_ENGRAM_WAIT_S` | a finite number from 0 to 18446744073 (default 300) |
| `TF_DSV41_GRAPHS_MAX` | a whole graph-cache maximum from 0 to 2147483647 (unset: 48; blank refused) |
| `TF_DSV41_GRAPH_BUCKET` | a whole count 1..4294967295 (default 2048); graph capture refuses blank and padded text, while draft pricing trims text and treats blank as unset |
| `TF_DSV41_GRAPH_BUCKET_GROW` | a finite graph bucket growth factor from 1 to 16 (unset: 1.25; blank refused) |
| `TF_DSV41_GRAPH_ROWS_MAX` | a whole count 0..18446744073709551615 (default 64); graph capture requires 1–64 and refuses blank and padded text, while draft pricing trims text, treats blank as unset and clamps to 1–64 |
| `TF_DSV41_LIN2` | 0 or off or 1 or on or lanes or linear (case-insensitive) |
| `TF_DSV41_LIN2_PF` | 0 or 1 |
| `TF_DSV41_LIN2_CLUSTER` | 0 or 1 |
| `TF_DSV41_LIN2_WK` | a whole count 4 / 8 (default both) |
| `TF_DSV41_L2PF` | 0 or off or none or false or 1 or on or true or bulk (case-insensitive) |
| `TF_DSV41_L2PF_ROWS` | a whole count 0..4294967295 (default 16) |
| `TF_DSV41_L2PF_MB` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_CHUNK_KB` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_PACE_GBPS` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_PACE_CTAS` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_DELAY_US` | any finite number (default emitter value) |
| `TF_DSV41_L2PF_SITES` | comma-separated x, o or f, three entries (case-insensitive) |
| `TF_DSV41_L2PF_PACE_SITES` | comma-separated x or f, two entries (case-insensitive) |
| `TF_DSV41_L2PF_AT` | one comma-separated before entry (any case) (case-insensitive) |
| `TF_DSV41_PROMPT_PROF` | 0 or 1 |
| `TF_DSV41_PHASES` | 0 (off), 1 (wall phases), or sync (synchronized phases); unset or blank: off |
| `TF_DSV41_PREPARED_WRITE` | 0 or 1 |
| `TF_DSV41_PREPARED_VERIFY` | 0 or 1 |
| `TF_DSV41_ROUND_GRAPH` | 0, 1 or split and gate separated by comma or space |
| `TF_DSV41_ROUND_GRAPH_HEAD` | a whole count 1..4294967295 (default existing head) |
| `TF_DSV41_SAMP_STATS` | split (statistics over every SM) or row (one CTA a row); unset or blank: split |
| `TF_DSV41_PIECES_FLOOR` | 0 or 1 |
| `TF_DSV41_SESSION_DISK_MIN` | a whole count 0..18446744073709551615 (default existing minimum) |
| `TF_DSV41_SESSION_RESIDENT` | a whole idle-chat residency count from 0 to 4294967295 (unset: unlimited; 0: none idle; blank refused) |
| `TF_DSV41_SESSION_RAM_MIB` | a whole count 0..18446744073709551615 (default existing budget) |
| `TF_DSV41_SESSION_STAGING_MIB` | a whole session staging MiB count from 0 to 4294967295 (unset: 128; blank refused) |
| `TF_DSV41_SESSION_DISK_GIB` | a finite number from 0 to 17179869183 (default existing budget) |
| `TF_DSV41_SESSION_RESIDENT_GIB` | a finite nonnegative idle-resident byte budget in GiB up to 17179869183 (unset: unlimited; 0: none idle; blank refused) |
| `TF_SESSIONS_DISK_URING` | 0 or 1 (0 keeps the sequential chunk preads; unset or blank: batched reads on one io_uring) |
| `TF_DSV41_ENGRAM_WARM` | 0 or 1 |
| `TF_DSV41_STALL_EXIT_S` | whole watchdog seconds from 0 to 18446744073 (unset: no stall watchdog; blank refused) |
| `TF_DSV41_GM_GU2` | 0 or 1 |
| `TF_DSV41_PF_4K` | 0 or 1 |
| `TF_DSV41_PF_4K_MEMORY_OK` | 0 or 1 |
| `TF_DSV41_PF_OVERLAP_SITE` | 0 or 1 |
| `TF_DSV41_PF_TBO` | 0 or 1 |
| `TF_DSV41_INDEX_BOUND` | 0 or 1 |
| `TF_DSV41_INDEX_TP_SHARD` | 0 or 1 (default `1` when TP `world > 1`: shards streamed long-context index top-k rows across TP ranks and all-gathers `[h, topk]` int32 bit-exactly; `0` duplicates every row on every rank; every rank must agree) |
| `TF_DSV41_EMBED_MMAP` | 0 or 1 (default automatic on Linux unified-memory ATS GPUs: maps this rank's BF16 `embed.weight` shard read-only from the checkpoint file as reclaimable page-cache memory instead of device allocation; `0` restores `cuMemAlloc` upload) |
| `TF_DSV41_X3LD_EPI` | 0 or 1 |
| `TF_DSV41_PF_DENSE` | off or 0 or no or false or fused (case-insensitive) |
| `TF_DSV41_GM_V2` | 0 or 1 or split |
| `TF_DSV41_PF_DENSE_CFG` | configuration id 0-7, optionally followed by group 1-1024 (default 8) |
| `TF_DSV41_PF_OVERLAP` | a whole count 0..8 (default 0) |
| `TF_DSV41_MHC_SITE_ROWS` | a whole count 0 or 256..4096, a multiple of 16 (default 0) |
| `TF_DSV41_PF_TBO_GM_SMS` | a whole count 0 or 8..48 (default 0) |
| `TF_DSV41_STREAM_RB` | a whole count 0 / 1 / 2 / 4 (default 0) |
| `TF_DSV41_MHC_PFDEC` | a whole count 0..64 (default 0) |
| `TF_DSV41_PREFILL` | `full` (default, exact), `replay` (opt-in bounded 128-row decoder suffix replay on CUDA and Metal; replay is not exact and changes output tokens on prompts longer than the kept suffix; Metal refuses prompts shorter than the kept suffix), or `cone` (opt-in CUDA replay encoder passes then exact decoder suffix cone; matches `full` token-for-token) |
| `TF_DSV41_PROMPT_TAIL` | verify or prefill |
| `TF_DSV41_MHC_DEFER_AT` | 0 or off or exchange (case-insensitive) |
| `TF_DSV41_MHC_DEFER_AT_ROWS` | a whole count 0..64 (default 0) |
| `TF_DSV41_ATTN_SPLIT` | a whole count 0..18446744073709551615 (default 0) |
| `TF_DSV41_ATTN_ROPE` | 0 or 1 |
| `TF_DSV41_MHC_TAIL` | 0 or 1 |
| `TF_DSV41_MOE_BF16` | 0 or 1 |
| `TF_DSV41_PRUNE_KIT` | 0 or 1 |
| `TF_DSV41_RG_PRUNE` | 0 or 1 |
| `TF_DSV41_RMS_FOLD` | 0 or 1 |
| `TF_DSV41_CALIB` | cached or default or real or measure or zig (case-insensitive) |
| `TF_DSV41_CALIB_SHAPE` | raw or fit (case-insensitive) |
| `TF_DSV41_CALIB_STAT` | median or min (case-insensitive) |
| `TF_DSV41_CALIB_REPS` | a whole count 1..50 (default 5) |
| `TF_DSV41_CALIB_WARM` | a whole count 0..20 (default 3 raw / 2 fit) |
| `TF_DSV41_CALIB_RECHECK` | a whole count 0..8 (default 4 raw / 2 fit) |
| `TF_DSV41_CALIB_CYCLE` | a whole count 0..8 (default 4 raw / 0 fit) |
| `TF_DSV41_CALIB_DEEP_REPS` | a whole count 1..50 (default 5 raw / 3 fit) |
| `TF_DSV41_CODE_ACCEPT` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_DRAFT_SKIP` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_FORESPARK` | Exactly `0` or `1`; unset: `0`. Blank, whitespace, padded values and word aliases are refused. At `1`, bucket-aware throughput budgeting applies only to all-DSpark joint rounds. Its zero-floor relaxation requires draft skipping and a known first token. This branch replaces mode-2 fairness weighting; mixed rounds retain baseline floors, fairness and expansion, and single/static/joint-0 paths stay unchanged |
| `TF_DSV41_SAMPLED_CAL` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_DRAFT_TEMP_SCALE` | a finite draft temperature scale of at least 0 (1 = unchanged, 0 = greedy draft) |
| `TF_DSV41_DRAFT_TEMP_ADAPT` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_HYBRID_SPARK` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_HYBRID_MAX_ROWS` | a whole count 16..64 (default 32 when enabled, 16 when off) |
| `TF_DSV41_C1_CONCAVE_COPY` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_COPY_LOGISTIC` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_HYBRID_CONTAINS` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_SPEC_DRAFT` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_SPEC_NUCLEUS` | 0, 1, on, off, true or false (any case) |
| `TF_DSV41_DEPTH` | cost or static (case-insensitive) |
| `TF_DSV41_DRAFT_DEPTH` | 0..15; enabled Hybrid Spark: 0..max_rows-1 (up to 63) |
| `TF_DSV41_DEPTH_JOINT` | 0 or off or false or 1 or on or true or 2 (case-insensitive) |
| `TF_DSV41_DEPTH_FAIR` | a finite number from 0 to 4 (default existing fair term) |
| `TF_DSV41_DEPTH_HOST_MS` | a finite number from 0 to 100 (default existing host term) |
| `TF_DSV41_DRAFT_PLAIN_STREAMS` | a whole count 0..16 (default 0) |
| `TF_DSV41_LOOKUP_MIN` | a whole count 1..64 (default 4) |
| `TF_DSV41_MAX_ROWS` | a whole count 2..16 (default 16) |
| `TF_DSV41_TREE` | a whole count 0 / 2 / 3 / 4 (default 0) |
| `TF_DSV41_TREE_DUP_MS` | a finite number from 0 (default 0.4) |
| `TF_DSV41_TREE_ROWS` | a whole count 1..15 (default 4) |
| `TF_DSV41_TREE_PC` | 0 or off or false |
| `TF_DSV41_POST_BOOT_GIB` | a finite number from 0 (default existing budget) |
| `TF_DSV41_BOOT_GROWTH_GIB` | a finite number from 0 (default existing budget) |
| `TF_DSV41_SERVE_DIP_GIB` | a finite number from 0 (default existing budget) |
| `TF_DSV41_BOOT_MEASURED` | auto or 1 or on or yes or true or 0 or off or no or false (case-insensitive) |
| `TF_DSV41_KV_PLAN_PREVIEW` | 0 or 1, default 0. `1` prices the automatic single-slot CUDA paged KV pool from a host preview of the boot buffer plan plus a fixed 1 GiB allowance instead of the measured growth constants; `0` or unset keeps the measured constants. Opt-in until device cold-boot measurements qualify the preview |
| `TF_DSV41_KV_SPLIT_COMPACT` | 0 or off or no or false or 1 or on or yes or true or force (case-insensitive). On a negotiated variable-length transport, `1` also omits padding from host-planned CUDA prefill unions whose selections fit the shared scratch and match exactly across ranks. Larger unions use the padded exchange. History exchanges retain their existing layout. The CUDA KV gate reports `union_padding_saved` as avoided logical receive payload bytes. |
| `TF_DSV41_PREFILL_CHUNK` | a whole count 32..4096, a multiple of 16 (default automatic) |
| `TF_DSV41_FRONT_STAGE` | 0 or 1; `1` opens a CUDA DeepSeek-V4.1 TP rank as a headless front stage (layers 0..31, no LM head or DSpark) for disaggregated 3-node serving |
| `TF_DSV41_FRONT_ONCE` | 0 or 1; `1` stops `tf-dsv41 front-serve` after one client disconnect or connect timeout instead of re-entering the accept loop |
| `TF_DSV41_FRONT_TIMING` | 0 or 1; `1` logs per-RPC front-stage prefill and window timings on stderr |
| `TF_DSV41_3NODE_TIMING` | 0 or 1; `1` logs per-round front RDMA and Metal tail GPU timings on stderr |
| `TF_DSV41_STAGE_PEER` | a whole fabric peer rank from 0 to 4294967295 overriding the default peer selected from the MCDMA stage link descriptor JSON |
| `TF_DSV41_STAGE_LINK` | a path without control characters to the MCDMA stage link descriptor JSON; enables 3-node disaggregated Metal tail mode (layers 32..39 + LM head + DSpark) |

`TF_DSV41_GRAPH_ROWS_MAX` keeps both readers: graph capture requires 1–64, while draft pricing clamps to its window.
`TF_DSV41_PF_4K=1` still requires `TF_DSV41_PF_4K_MEMORY_OK=1`; configured prompt rows must then equal 4096.
Without PF_4K, prompt chunks and rows use multiples of 16 in 32–2048; the lower configured size wins.
L2 prefetch numeric overrides must match the active emitter; its site lists keep their original fixed entry counts.
Accept logging and prompt profiling retain presence semantics: a present `0` still enables the marker.


## Prompt states shared between servers

`TF_KV_PAGE_SHM=n` on every rank, with `TF_KV_SHARE`, lets GLM CUDA servers on one machine resume each other's prompts.
Each server keeps up to `n` GiB of its prompt pages and recurrence states in `/dev/shm`, in files that only it writes.
The others map them read-only and use the pages in place, so they keep no copy of their own in host memory;
only the CUDA upload passes each page through a temporary buffer. A system prompt that one server has read is
not read again by the next. It is off by default pending device replay.

Two servers share only if checkpoint content, serving code, kernels, device model, driver, arithmetic settings, chunk
schedule and exact optional cache salt all agree, and if the same user runs them. Every size, offset and checksum is
checked before use; whatever fails is a miss, and the server reads the prompt itself.

- At its limit a server drops the cut it used longest ago. It also stops adding cuts while less than 1 GiB of `/dev/shm` is free.
- Containers often get 64 MiB of `/dev/shm`. Servers in different containers share only if they mount the same one.
- `POST /v1/prompt_cache/flush` also withdraws what that server shows, but not what others show: flush each of them.
  Forgetting a single conversation answers 501.
- A server removes its files when it stops. After a crash they stay until the next server with this setting starts.
- `--confidential` refuses the setting, and Windows does not have it.

## Paged prompt states on disk

`TF_KV_PAGE_DISK=1` on every rank opts GLM CUDA into a per-page disk tier when `TF_KV_SHARE=n`
and `--prompt-cache-disk DIR` are enabled. It is off by default pending device replay.
The tier saves each rank's exact KV pages and recurrence state. It reads queued
requests ahead, extends the available prefix, and recomputes any cut with a missing
or invalid file. Checkpoint content, serving code, kernels, device and driver,
arithmetic settings, chunk schedule and exact optional cache salt separate files.

File writes run on a background thread. Disk cap, daily-write cap and free-space
floor use the existing learned-cache budgets. Incomplete staging yields to request
memory pressure. The prompt-cache log counts restored cuts and misses from missing
pages, key mismatch, budget, corrupt files and I/O errors. Host KV pages remain
unsupported by this opt-in. The whole-state disk image path and other families'
existing disk caches retain their own rules. Like the paged backend cache itself,
this tier is outside the shared cache-flush endpoint; that endpoint returns 501. Stop serving before removing this tier's files.

### GLM-Flash index nonfinite scores

`TF_GLM_INDEX_NAN=1` preserves a NaN index dot in both CUDA score implementations.
The default (`0` or unset) retains the existing `fmaxf(x, 0)` arithmetic and kernel symbols.
Finite scores keep their operation order. The opt-in intentionally changes nonfinite results.


## EXL3 split-K on Metal

`TF_EXL3_ROW_SPLIT_K` defaults to `16` for the DeepSeek server; `0` and `1` retain the literal legacy row/gate-up library sources and acquire no walk library, walk pipeline or split-partials buffer. The optional walk source is separate from those default libraries. Selected split counts above one request it only after the existing split/reduce pipelines are available; optional library or pipeline failure retains the existing fallback.

The walk is eligible per projection call: one unrouted, unindexed row, N divisible by 16, split count 2–32, and a selected pipeline supporting at least `32 * split_count` threads. Aligned mul1 widths 4/6/8/10/12 halves may use the lean kernel; otherwise the general walk is considered. Missing or insufficient walk capacity retains two-pass split/reduce when its partials buffer and column capacity fit, then the default row path otherwise. A one-row prompt tail can meet the same predicate; this is not a request-level decode-only switch.

A call of 2 to 16 unrouted, unindexed rows (a draft-verify window, several streams' decode rows, a short prompt tail; the shared expert's gate/up pair and the vocab head included) takes the multi-row walk `tf_exl3_matmul_rows_walk{2,4,8}` under the same predicate: N divisible by 16, split count 2–32 and a pipeline supporting `32 * split_count` threads. Rows go through `tf_exl3_rotate_in` first, then one threadgroup per 16-column tile and per tile of 2, 4 or 8 rows (9 to 16 rows take two tiles of 8) decodes each trellis block once and applies it to every row of its tile. Each row keeps the one-row walk's products, compensated chain order, floor-balanced K-slice boundaries, lane merge and fixed-order slice merge, and the rows take the one-row partials tile in turn, so a row's sums do not depend on the rows launched beside it. The cap of 16 rows is `walk_rows.max_rows` in `zig/src/core/exl3_walk_rows.zig`, the span the existing `tf_exl3_matmul_rows` kernels and the vocab head's scratch already cover; 17 rows and more, routed or indexed rows, and a device whose pipeline cannot hold the threads keep the kernels they had (`tf_exl3_matmul_rows`, `tf_exl3_matmul_hoisted` or the prefill kernel). The three kernels load together or not at all, and only with the walk library, so `0` and `1` acquire none of them.

The DeepSeek loader keeps the existing selected split-partials allocation for the two-pass fallback. With the setting at `0` or `1`, the loader's library and pipeline inventory matches the single-pass row path's. All resources remain owned by the existing projection/lane lifetime.

The one-pass and two-pass algorithms do not have universally identical arithmetic: the walk balances K blocks with floor boundaries, the two-pass arm uses ceil-sized chunks, and their local reductions differ. The retained source claims require exact byte tests on each qualified cell; the default does not waive equality. The paired fixture covers general/mcg and lean/mul1 kernels at 7 (uneven), 16 and 24 slices, BF16 and FP32 final output, and every raw FP32 sum. It requires an observed walk dispatch, observed split/reduce fallback and a rejected changed-store control in each cell. Insufficient-thread fallback is a separate case and cannot pass as a walk cell. The boundary matrix captures the literal split-disabled baseline before checking all counts. The multi-row fixture launches 2, 3, 4, 5, 8 and 16 rows at once and requires every row's final bytes and raw FP32 sums to equal that row's own one-row launch (the fused rotate_in walk at K ≤ 8192, the pre-rotated walk above it), for mcg at 5/6/12/16 halves, mul1 at 4/5/6/8/10/12 and 3inst at 12, at 7, 16 and 24 slices, with 32-bit and 16-bit trellis loads, through the gate/up pair, with an observed walk dispatch and a rejected changed-store control in each cell.

New host-only fixtures and source checks do not qualify device arithmetic, served tokens or speed. Qualification requires the named M3 Ultra and M5 Ultra device cells, exact sums/final bytes and token IDs, concurrent/solo and fresh/resumed equality, cached-token counts, and mirrored per-workload timings. Keep the existing external-drafter refusal for this EXL3 setup. No universal bit-equality or speed claim is made for unmeasured shapes, devices or settings.

### Shared Gemma text snapshot capacity

`TENSORFOLD_GEMMA_CACHE_POOL` is off when unset, empty or whitespace-only. A nonempty value selects an initialized
absolute directory on a local filesystem supporting process file locks. See [cache-pool.md](cache-pool.md) for setup.
Each participating Gemma Metal text server retains its own disk store, checkpoint/variant identity and prompt state.
The common files hold local capacity credits only; no weights, KV payloads or state cross the pool or a machine boundary.

Startup refuses a relative/unavailable path, malformed or incomplete layout, symlink/nonregular/hard-linked pool file,
a local snapshot ceiling below the minimum, unavailable minimum credits, disabled conversation store or spill mode.
Files open with independent no-follow and nonblocking flags, then descriptor validation; errors close acquired handles.
Stop all participants before replacing the directory or layout. Keep its parent private to one trusted operator.

Only an idle eligible host sheds a snapshot with complete matching backing and no borrowers, spill pins, pending writes,
reservation or confidential/keep-other guard. It drops that snapshot before returning its credits. Exit releases locks.
The budget covers accounted prompt snapshots only, excluding weights, live KV, scratch, staging, disk and total RSS.
Vision, drafter and assistant restrictions of the text restart adapter remain. This adds no permission to admit media.

## Metal weight-only opt-in kernels (`TF_WO_*`)

Seven settings choose extra Metal kernels for weight-only projections. Each is exactly `0` or `1`. A blank value or any
other text is refused by name when the projection kernels load. All seven are read once, before the projection library
is compiled, and stay fixed for the life of the loaded kernels.

| Setting | Default | Acts when |
| --- | --- | --- |
| `TF_WO_BF16_FAST` | `0` | Parent for BF16 projections. |
| `TF_WO_BF16_TILED` | `1` | Only with `TF_WO_BF16_FAST=1`. `0` keeps one row a threadgroup. |
| `TF_WO_BF16_SG` | `0` | Only with `TF_WO_BF16_FAST=1`. Can change tokens. |
| `TF_WO_MLX8_FAST` | `0` | Parent for 8-bit and 4-bit affine projections (mlx8 and mlx4). |
| `TF_WO_MLX8_TILED` | `1` | Only with `TF_WO_MLX8_FAST=1`. `0` keeps one row a threadgroup. |
| `TF_WO_MLX8_SG` | `0` | Only with `TF_WO_MLX8_FAST=1`. Can change tokens. |
| `TF_WO_MLX8_SG64` | `0` | Only with `TF_WO_MLX8_FAST=1` and `TF_WO_MLX8_SG=1`. Can change tokens. |

The MLX8-named settings also select the mlx4 kernels.

**Default path.** With both FAST parents unset or `0`, the projection library is compiled from main's four sources and
no `TF_WO_*` pipeline is created. A child setting without its parent changes nothing. A set parent appends
`weight_only_gemv.metal`, `weight_only_sg.metal`, `weight_only_gemv4.metal` and `weight_only_sg4.metal`, and creates
only the pipelines its settings can select: `TILED=0` skips the 4-row kernels, SG off skips the SG kernels and
`SG64` off skips the 64-row kernels. A missing pipeline, or one that allows too few threads, is not an error.

**Which projections.** A production projection with group 64 and K a multiple of 64; BF16 needs 2-byte-aligned weights,
affine needs BF16 scales and biases at 2-byte-aligned offsets. Other routes come first. Qwen4 selects EXL3, then
eligible Metal 4 BF16, then Q8 before the shared projection. `TF_QWEN4_FAST_PROJ=1` sends every non-F16 projection to
its own kernels before any `TF_WO_*` kernel is considered. The fused head argmax (`TF_QWEN4_FUSED_ARGMAX`) is separate.

**Order.** Each step is taken only if its pipeline exists; otherwise the next one is tried.

- BF16: SG at 16 rows or more (32-row tiles from 32 rows, else 16-row tiles); then, for K from 1024 to 16384 and N at
  most 512, deep-K 4-row tiles (TILED, more than one row, N at least 64) or deep-K one row a threadgroup; then wide
  4-row tiles (TILED, more than one row); then wide one row a threadgroup; then the maintained
  `tf_weight_only_projection`.
- Affine: deep-K for one row with K from 1024 to 16384 and N at most 512; then SG at 16 rows or more (64-row tiles
  from 64 rows with `SG64`, 32-row tiles from 32 rows, else 16-row tiles); then wide 4-row tiles (TILED, more than one
  row); then wide one row a threadgroup; then `tf_weight_only_projection`.

**Exactness.** The FAST and TILED kernels keep the maintained kernel's per-lane FP32 FMA order, shuffle tree and
group-sum order in source. They are exact candidates. Byte equality on M3 Ultra and M5 Ultra is still to be run.
The SG kernels are not exact. They convert BF16 activations, BF16 weights and dequantized affine weights to half before
the `simdgroup_matrix` multiply, with FP32 accumulators. Half narrows the range: values above 65504 in magnitude become
infinite, and values below 2^-14 lose precision or flush to zero below 2^-24. Dequantized affine weights are rounded to
half's 10-bit mantissa. The additions also run in another order. The SG settings have no quality receipt yet and are
not qualified for serving.

## Diffusion image serving (CUDA)

- `TF_IDEOGRAM46_PRECISION`: Ideogram 4.6 dev DiT precision (`bf16` default, or Blackwell `sm_120+` quantized modes `nvfp4-sel`, `nvfp4-hybrid`, `nvfp4`).
- `TF_QWEN_IMAGE_PRECISION`: Qwen-Image-2.1 DiT precision (`bf16` default, or Blackwell `sm_120+` quantized modes `nvfp4-sel`, `nvfp4-hybrid`, `nvfp4`).
- `TF_QWEN_IMAGE_LORA`: Optional safetensors LoRA file path merged into Qwen-Image-2.1 DiT weights at startup.
- `TF_QWEN_IMAGE_LORA_SCALE`: Finite signed LoRA merge scale for `TF_QWEN_IMAGE_LORA` (default `1.0`).
