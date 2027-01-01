# Environment variable names

Every environment variable the engine's Zig source reads, where it is read, and what setting it can do.
[Environment validation](environment.md) documents each validated setting's accepted values; this page lists every name, validated or not, and is what to read when auditing what a build can be told to do from its environment.

`TF_DSV41_FORESPARK` uses a strict `0`/`1` contract in the DeepSeek draft-settings reader. Unset is off; blank, padded and word values are refused. Its joint-round scope is described in [Environment validation](environment.md).

`TF_ERNIE55_BATCH_FFN` defaults to `1` for supported two-rank DSpark verification. Set `0` on both ranks to disable it. See [Environment validation](environment.md) for the hardware and weight requirements.

[Linux OOM victim preference](linux-oom-score-adj.md) documents `TF_OOM_SCORE_ADJ` and its default-off startup policy.

## How the list stays complete

`python3 tools/zig/env_names.py` rebuilds the list from the source and fails when this page disagrees with it. It finds
reads by the lookup call, not by the name's spelling, in the non-test sources under `zig/src` (test files, `test` blocks and comments skipped):

- `getenv` under any receiver (the C library's, `sys.getenv`, a family's own), the test runner's `testing.environ`,
  and `get` on an environment map (a value typed `Environ.Map` or `environment.Process`, or one unwrapped from it);
- calls through a parameter typed as a function from a name to its value, such as `get: *const fn ([:0]const u8) ?[]const u8`;
- the wrappers and validators `tools/zig/env_lookups.py` lists: each reads the variable one argument names, so its
  callers' names are reads too, including calls through a constant that aliases the wrapper function itself.

The name argument must be written out: a string, an array of strings, or a constant naming one. Any other lookup is a
computed one, and the check fails unless `env_lookups.py` lists it, either as a listed wrapper's read of its own name
parameter (the parameter whole, its `.ptr`, or `buf[0..name.len :0]`) or with the names it reads; any other computed
lookup inside a wrapper still fails. A listed array constant must hold only strings, or the check fails. As a
cross-check, every literal shaped like a variable name (capitals, digits and an underscore) that no lookup reads must
be explained in `env_lookups.py` (an error code, a kernel constant, a name set only for a child process). A name
assembled at run time from pieces, or read only by a library the engine loads (NCCL, MCDMA), is not found.

`--write` adds new reads as `untagged` and drops names nothing reads any more, keeping every other row's tags; the check
then fails until each new row is tagged. When the scan itself has errors, `--write` leaves the page as it is. An
allowlist entry nothing matches only warns, so a branch and the main it will be rebased onto can both pass.

## Scope

A row's scope lists the programs whose build reaches a read of it. `zig build -Denv-graph=FILE` writes every compile
step's modules and imports without building anything, and the check follows `@import`s from each step's root, test
blocks counting only for tests. It configures `dist` (with a placeholder version, SDK path and host-only CUDA
archives), so every host sees the same three release servers. It configures a second time with the opt-in backends
(`-Dhip=true`), whose `native-hip` server and tools only that graph has; that graph adds tool and test scopes only:

| Scope | Meaning |
| --- | --- |
| `release` | A `tensorfold-native` server the `dist` archives ship: macOS arm64 and both Linux CUDA builds. |
| `tool` | Another executable: the `tf-*` developer programs and runners, and any server no archive ships. |
| `test` | Only test builds: test steps, the test runner's environment, or a function only a test build option calls (`forgetFail`, behind `-Dslide-test-hooks`). |

A read in a file no step reaches on the host running the check counts as `tool` when the file has `main`, else `test`.
The validation table's startup sweep and the profile report read every row they list; they set a name's scope only when
nothing else reads it. The check requires `release` exactly where a release build reaches a read, which every host sees
alike, and `tool` and `test` wherever the host's own build graph finds them; some tool and test steps are configured
on one host only, so `--write` keeps the `tool` and `test` scopes a row already has.

## Tags

| Tag | Meaning |
| --- | --- |
| `writes-content` | Writes request or reply text, token ids, or model state computed from a request (logits, hidden rows, KV) to files: the value is where, or turns the writer on. |
| `writes` | Writes other files: timings, kernel traces, caches of weights or downloads. |
| `logs-content` | Adds lines to standard error or output that can carry request text or token ids. |
| `logs` | Adds lines to standard error or output with counts, sizes, timings or settings only. |
| `loads` | Opens a library, kernel image, directory, socket or other file the value names, or found under it. |
| `learns` | Turns learning from chat turns on or widens it (with `--slide`). |
| `other` | Changes sizes, limits, schedules, credentials or choices without writing, logging, loading a path or learning. |

Every row was tagged by reading its reads and what the value then does. A line that only refuses a malformed value, or
reports the setting's own value, does not count as logging.

## Settings that can change tokens

A tag says what a setting writes, logs or loads. It does not say whether replies keep their bytes. Each setting here
is off by default, and unset it leaves the default path and its tokens as they are. Set, its output is not qualified to
equal the default path's, so replies and tokens can change. [Environment validation](environment.md) has each row.

- `TF_ANE_COLUMNS` (a non-zero count): Qwen3.8-27B and Flash Next on Metal run that many prompt columns on the Neural
  Engine in fp16. On Flash Next these are whole 64-column groups of the prompt shared expert's gate and up columns.
  The load line reports `exact_output_qualified=false`.
- `TF_FLASHNEXT_PLE_NF4` (`1`): Flash Next on CUDA caches the FP8 n-gram table shards as packed NF4 rows beside
  the model and serves gathers from them; the NF4 rows are lossy against the FP8 table, so tokens can change.

- `TF_NEMOCHONK_MOE_COMPACT` (`1`): experimental Metal expert compaction changes W2 reductions and may change tokens.
  Unset is off. See [the compaction scope and pending device checks](recipes/nemochonk-compaction.md).

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `ALL_PROXY` | release, tool, test | other |
| `ARC_STOP_FILE` | tool, test | loads |
| `BRAVE_SEARCH_API_KEY` | release, tool, test | other |
| `COLUMNS` | release, tool, test | other |
| `COUNT` | tool | other |
| `CUDA_VISIBLE_DEVICES` | release, tool, test | other |
| `DRAMA_LOAD_LIMIT_GB` | release, tool, test | other |
| `DYLD_FALLBACK_LIBRARY_PATH` | release, tool, test | loads |
| `DYLD_LIBRARY_PATH` | release, tool, test | loads |
| `FLASHNEXT_LOAD_LIMIT_GB` | release, tool, test | other |
| `FLASHNEXT_NO_LONE` | release, tool, test | other |
| `FLASHNEXT_NO_RESIDENCY` | release, tool, test | other |
| `FLASHNEXT_SLOT_CONTEXTS` | release, tool, test | other |
| `FLASHNEXT_SLOT_GROW` | release, tool, test | other |
| `FLINT_LOAD_LIMIT_GB` | release, tool, test | other |
| `FN_ANSWER` | tool | other |
| `FN_LAYERS` | tool | other |
| `FN_ONLY` | tool | other |
| `FN_TRACE` | tool | logs |
| `FN_WINDOWS` | tool | other |
| `FZ_ATTN2` | release, tool, test | other |
| `FZ_BATCH_LOG` | release, tool, test | logs |
| `FZ_BATCH_MTP_CHAIN` | release, tool, test | other |
| `FZ_BATCH_MTP_ROWS` | release, tool, test | other |
| `FZ_BATCH_MTP_SERIAL` | release, tool, test | other |
| `FZ_BATCH_UNPRICED` | release, tool, test | other |
| `FZ_BUSY` | release, tool, test | logs |
| `FZ_CALL_LOG` | release, tool, test | logs |
| `FZ_DRAFT_N` | release, tool, test | other |
| `FZ_FEED` | release, tool, test | loads |
| `FZ_GATE` | release, tool, test | other |
| `FZ_GATE_FIX` | release, tool, test | other |
| `FZ_GATE_ROWS` | release, tool, test | other |
| `FZ_GATE_STEPS` | release, tool, test | other |
| `FZ_GDN` | release, tool, test | other |
| `FZ_KEYED_DRAFTS` | release, tool, test | other |
| `FZ_LANE` | release, tool, test | other |
| `FZ_LONE_UNPRICED` | release, tool, test | other |
| `FZ_M3_LANES` | release, tool, test | other |
| `FZ_PAIR_MIN` | release, tool, test | other |
| `FZ_PRICE_BATCHED` | release, tool, test | other |
| `FZ_ROUND_LOG` | release, tool, test | logs |
| `FZ_ROUND_TIMES` | release, tool, test | logs |
| `FZ_SETTLE_SYNC` | release, tool, test | other |
| `FZ_SKIP` | release, tool, test | other |
| `FZ_TFQ3_SERIAL_ROUTE` | release, tool, test | other |
| `FZ_TREE` | release, tool, test | other |
| `FZ_VERIFY_OVERLAP` | release, tool, test | other |
| `GEMMA_DRAFT_BF16` | release, tool, test | other |
| `GEMMA_DRAFT_TRACE` | release, tool, test | logs-content |
| `GLM_BOUNDARY_TRACE` | release, tool, test | logs |
| `GLM_CHUNK` | release, tool, test | other |
| `GLM_COPY` | release, tool, test | other |
| `GLM_CUTS` | release, tool, test | other |
| `GLM_DRAFT_HEAD_Q4` | release, tool, test | other |
| `GLM_DRAFT_VOCAB` | release, tool, test | other |
| `GLM_DRY` | release, tool, test | other |
| `GLM_EHPROJ_NAX` | release, tool, test | other |
| `GLM_EP` | release, tool, test | loads |
| `GLM_EP_DELAY_US` | release, tool, test | other |
| `GLM_EP_SPLIT` | release, tool, test | other |
| `GLM_EP_TRACE` | release, tool, test | logs |
| `GLM_LAYERS` | release, tool, test | other |
| `GLM_LOAD_LIMIT_GB` | release, tool, test | other |
| `GLM_MTP` | release, tool, test | other |
| `GLM_NO_WARMUP` | release, tool, test | other |
| `GLM_POOL` | release, tool, test | other |
| `GLM_POOL_TOKENS` | release, tool, test | other |
| `GLM_PROFILE_AT` | release, tool, test | logs |
| `GLM_PROFILE_ROWS` | release, tool, test | logs |
| `GLM_PROFILE_TAPE` | release, tool, test | logs |
| `GLM_PROMPT` | release, tool, test | other |
| `GLM_RANKS` | release, tool, test | logs |
| `GLM_RESIDENCY` | release, tool, test | other |
| `GLM_RESIDENCY_REQUEST_ONLY` | release, tool, test | other |
| `GLM_ROUND_PROF` | release, tool, test | logs |
| `GLM_ROUTE` | release, tool, test | other |
| `GLM_SAMPLING` | release, tool, test | other |
| `GLM_SPARSE_NAX` | release, tool, test | other |
| `GLM_TP` | release, tool, test | other |
| `GLM_WINDOWS` | release, tool, test | logs |
| `HF_ENDPOINT` | release, tool, test | other |
| `HF_HOME` | release, tool, test | writes, loads |
| `HF_HUB_CACHE` | release, tool, test | writes, loads |
| `HF_TOKEN` | release, tool, test | other |
| `HF_TOKEN_PATH` | release, tool, test | loads |
| `HIP_PATH` | release, tool, test | loads |
| `HIP_VISIBLE_DEVICES` | release, tool, test | other |
| `HOME` | release, tool, test | writes-content, loads |
| `HTTPS_PROXY` | release, tool, test | other |
| `HTTP_PROXY` | release, tool, test | other |
| `HUGGING_FACE_HUB_TOKEN` | release, tool, test | other |
| `INKLING2_LOAD_LIMIT_GB` | release, tool, test | other |
| `LFM3_FUSE` | tool, test | other |
| `LLAMA_LOAD_LIMIT_GB` | release, tool, test | other |
| `MCDMA_RPCD_SOCKET` | release, tool, test | loads |
| `MCDMA_RPC_BOX_DIR` | release, tool, test | writes-content, loads |
| `MCDMA_RPC_LIBRARY` | release, tool, test | loads |
| `MINIMAX_DRAFTER` | release, tool, test | other |
| `MINIMAX_LOAD_LIMIT_GB` | release, tool, test | other |
| `MUSE_CAPTURE` | tool | writes-content |
| `MUSE_CONTEXT` | tool, test | other |
| `MUSE_DRAFTER` | tool, test | loads |
| `MUSE_DRAFT_TAPS` | tool, test | other |
| `MUSE_DUMP_TAPS` | tool | writes-content |
| `MUSE_GRAPHS` | tool | other |
| `MUSE_GREEDY` | tool, test | other |
| `MUSE_LAYERS` | tool, test | other |
| `MUSE_PAIR` | tool | other |
| `MUSE_PROMPT_PLANS` | tool, test | other |
| `MUSE_ROWS` | tool | other |
| `MUSE_SLOTS` | tool | other |
| `MUSE_TEACHER` | tool | other |
| `NCCL_ALGO` | release, tool, test | other |
| `NCCL_COMM_ID` | release, tool, test | other |
| `NCCL_CUMEM_ENABLE` | release, tool, test | other |
| `NCCL_CUMEM_HOST_ENABLE` | release, tool, test | other |
| `NCCL_DEBUG` | release, tool, test | logs |
| `NCCL_DEBUG_FILE` | release, tool, test | writes |
| `NCCL_DEBUG_SUBSYS` | release, tool, test | logs |
| `NCCL_GRAPH_FILE` | release, tool, test | other |
| `NCCL_IB_HCA` | release, tool, test | other |
| `NCCL_IB_TC` | release, tool, test | other |
| `NCCL_MAX_NCHANNELS` | release, tool, test | other |
| `NCCL_MIN_NCHANNELS` | release, tool, test | other |
| `NCCL_P2P_DISABLE` | release, tool, test | other |
| `NCCL_P2P_LEVEL` | release, tool, test | other |
| `NCCL_P2P_READ_ENABLE` | release, tool, test | other |
| `NCCL_PROTO` | release, tool, test | other |
| `NCCL_RUNTIME_CONNECT` | release, tool, test | other |
| `NCCL_SHM_DISABLE` | release, tool, test | other |
| `NCCL_SOCKET_IFNAME` | release, tool, test | other |
| `NO_PROXY` | release, tool, test | other |
| `PATH` | release, tool, test | loads |
| `PLE_LAYERS` | tool, test | logs |
| `PROCESSOR_IDENTIFIER` | tool, test | other |
| `ROCM_PATH` | release, tool, test | loads |
| `SPARK_LOAD_LIMIT_GB` | release, tool, test | other |
| `STEP5_LOAD_LIMIT_GB` | release, tool, test | other |
| `TEMP` | release, tool, test | writes |
| `TENSORFOLD_AOTRITON` | release, tool, test | loads |
| `TENSORFOLD_ADMISSION_SPF` | release, tool, test | other |
| `TENSORFOLD_API_KEY` | release, tool, test | other |
| `TENSORFOLD_BENCHMARK_TOKEN` | release, tool, test | other |
| `TENSORFOLD_CHECKPOINT_SHA256` | release, tool, test | other |
| `TENSORFOLD_CUDA_KERNELS` | release, tool, test | loads |
| `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` | release, tool, test | other |
| `TENSORFOLD_DEVICE_CHECK` | release, tool | other |
| `TENSORFOLD_DORY_GRAPHS` | release, tool, test | other |
| `TENSORFOLD_DORY_KV_PAGES` | release, tool, test | other |
| `TENSORFOLD_GEMMA4_GRAPHS` | release, tool, test | other |
| `TENSORFOLD_GEMMA4_KV_PAGES` | release, tool, test | other |
| `TENSORFOLD_GEMMA_CACHE_POOL` | release, tool, test | loads |
| `TENSORFOLD_HIP` | tool, test | loads |
| `TENSORFOLD_HIP_MEMORY_LIMIT_GB` | tool, test | other |
| `TENSORFOLD_HTTP_STRICT_INPUT_LIMITS` | release, tool, test | other |
| `TENSORFOLD_KOLIBRI_COUNTERS` | release, tool, test | other |
| `TENSORFOLD_KOLIBRI_GRAPHS` | release, tool, test | other |
| `TENSORFOLD_KOLIBRI_KV_PAGES` | release, tool, test | other |
| `TENSORFOLD_LAUNCH_URL` | release, tool, test | other |
| `TENSORFOLD_LEARN_RECLAIM_OTHERS` | release, tool, test | learns |
| `TENSORFOLD_LFM2_KV_PAGES` | release, tool, test | other |
| `TENSORFOLD_LFM3_KV_PAGES` | release, tool, test | other |
| `TENSORFOLD_LIBFDKAAC` | release, tool, test | loads |
| `TENSORFOLD_LIBMP3LAME` | release, tool, test | loads |
| `TENSORFOLD_LIBOPUS` | release, tool, test | loads |
| `TENSORFOLD_LIBPDFIUM` | release, tool, test | loads |
| `TENSORFOLD_LIBTURBOJPEG` | release, tool, test | loads |
| `TENSORFOLD_LIBWEBP` | release, tool, test | loads |
| `TENSORFOLD_LIBZYPHRA_TEXTNORM` | release, tool, test | loads |
| `TENSORFOLD_LOG_TIME` | release, tool, test | logs |
| `TENSORFOLD_MAX_PDF_PAGES` | release, tool, test | other |
| `TENSORFOLD_MEMORY_PRESSURE` | release, tool, test | other |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | release, tool, test | other |
| `TENSORFOLD_NO_LIVE` | release, tool, test | other |
| `TENSORFOLD_P2P_DIAGNOSTICS` | release, tool, test | logs |
| `TENSORFOLD_P2P_PROBE` | release, tool, test | logs |
| `TENSORFOLD_PARALLEL` | release, tool, test | other |
| `TENSORFOLD_PHASE_METRICS` | release, tool, test | other |
| `TENSORFOLD_PREFILL_BETWEEN` | release, tool, test | other |
| `TENSORFOLD_PREFILL_BUDGET` | release, tool, test | other |
| `TENSORFOLD_PREFILL_ORDER` | release, tool, test | other |
| `TENSORFOLD_PREFILL_POLICY` | release, tool, test | other |
| `TENSORFOLD_PREFILL_SHARE` | release, tool, test | other |
| `TENSORFOLD_PREFILL_TOKENS` | release, tool, test | other |
| `TENSORFOLD_PREFIX_TREE` | release, tool, test | other |
| `TENSORFOLD_PREFIX_TREE_PAGES` | release, tool, test | other |
| `TENSORFOLD_PREFIX_WAIT_MS` | release, tool, test | other |
| `TENSORFOLD_PRESSURE_CACHE_PERCENT` | release, tool, test | other |
| `TENSORFOLD_PRIORITY_AGE_MS` | release, tool, test | other |
| `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS` | release, tool, test | other |
| `TENSORFOLD_PULL_CONNECT_SECONDS` | release, tool, test | other |
| `TENSORFOLD_PULL_STALL_SECONDS` | release, tool, test | other |
| `TENSORFOLD_REQUEST_JOURNAL` | release, tool, test | writes-content |
| `TENSORFOLD_REQUEST_LOG` | release, tool, test | writes-content |
| `TENSORFOLD_REQUEST_LOG_REPLIES` | release, tool, test | writes-content |
| `TENSORFOLD_RESTORE_PREFETCH` | release, tool, test | other |
| `TENSORFOLD_RESTORE_PREFETCH_GIB` | release, tool, test | other |
| `TENSORFOLD_RESTORE_PREFETCH_MS` | release, tool, test | other |
| `TENSORFOLD_ROUTER_CALLER_KEY` | release, tool, test | other |
| `TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB` | release, tool, test | other |
| `TENSORFOLD_ROWS_SECOND_SIGHT` | release, tool, test | other |
| `TENSORFOLD_ROWS_SYNC` | release, tool, test | other |
| `TENSORFOLD_SEED_SALT` | release, tool, test | other |
| `TENSORFOLD_SPARK25_KV_PAGES` | release, tool, test | other |
| `TENSORFOLD_SPARK_GRAPHS` | release, tool, test | other |
| `TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S` | release, tool, test | other |
| `TENSORFOLD_TOOL_GRAMMAR` | release, tool, test | other |
| `TENSORFOLD_TOOL_ID_KEY_FILE` | release, tool, test | loads |
| `TENSORFOLD_UNIFIED_HOST_COUNTS` | release, tool, test | other |
| `TENSORFOLD_WEB_NO_PROMPT` | release, tool, test | other |
| `TENSORFOLD_WIRE` | release, tool, test | other |
| `TENSORFOLD_XPU_MTP` | tool, test | other |
| `TF_ACTIVE_KV_SSD_SPILL` | release, tool, test | other |
| `TF_ADAPTIVE_DEPTH` | release, tool, test | other |
| `TF_ANE_COLUMNS` | release, tool, test | other |
| `TF_ATTENTION_PV_FP32` | release, tool, test | other |
| `TF_BF16_MATVEC_OUTPUTS` | release, tool, test | other |
| `TF_BODY_FIXTURE` | release, tool, test | loads |
| `TF_BODY_GATE_DUMP` | release, tool, test | logs-content |
| `TF_BOOT_TRACE` | release, tool | logs |
| `TF_CACHE_EVICT` | release, tool, test | other |
| `TF_CACHE_WHY` | release, tool, test | other |
| `TF_CANONICAL_ROPE` | release, tool, test | other |
| `TF_CHECKPOINT_REVISION` | release, tool, test | other |
| `TF_COMM_BACKEND` | release, tool, test | other |
| `TF_CONTEXT_LENGTH_HTTP` | release, tool, test | other |
| `TF_COOP_SPLIT` | release, tool, test | other |
| `TF_COST_KEY_TRACE` | release, tool, test | logs |
| `TF_CPU_AARCH64_SME2` | tool, test | other |
| `TF_CUDA_CARVEOUT` | release, tool, test | other |
| `TF_CUDA_CARVEOUT_KEY` | release, tool, test | other |
| `TF_CUDA_CARVEOUT_KEY_FILE` | release, tool, test | loads |
| `TF_CUDA_CARVEOUT_MIB` | release, tool, test | other |
| `TF_CUDA_CARVEOUT_SOCKET` | release, tool, test | loads |
| `TF_CUDA_CARVEOUT_SOURCE` | release, tool, test | other |
| `TF_CUDA_DEVICE` | release, tool, test | other |
| `TF_CUDA_HOST_WFE` | release, tool, test | other |
| `TF_CUDA_MEMORY_RECEIPTS` | release, tool, test | logs |
| `TF_CUDA_PEER_FORCE_HOST` | release, tool, test | other, logs |
| `TF_CUDA_PEER_RING` | release, tool, test | other, logs |
| `TF_CUDA_PEER_TIMEOUT_MS` | release, tool, test | other, logs |
| `TF_CUDA_POOL_AFTER_WARMUP` | release, tool, test | other |
| `TF_CUDA_PREFILL_TRACE` | release, tool, test | logs |
| `TF_CUDA_QWEN_PROMPT_STAGES2` | release, tool, test | other |
| `TF_CUDA_ROUND_CONDITIONS` | release, tool, test | logs-content |
| `TF_CUDA_ROUND_HEALTH_NONCE` | release, tool, test | other |
| `TF_CUDA_ROUND_POLICY_RECORD` | release, tool, test | logs |
| `TF_CUDA_ROUND_POLICY_REPLAY` | release, tool, test | loads |
| `TF_CUDA_ROUND_TRACE` | release, tool, test | logs-content |
| `TF_CUDA_SCHED` | release, tool, test | other |
| `TF_CUDA_SEGMENTS` | release, tool, test | other |
| `TF_CUDA_TEST_ATTN_MT2` | release, tool, test | other |
| `TF_CUDA_TEST_MLP128` | release, tool, test | other |
| `TF_CUDA_VMM_SLEEP_WAKE` | release, tool, test | other |
| `TF_CUDA_VOLTA_FP16` | release, tool, test | other |
| `TF_DENSE_DECODE_GRAPH` | release, tool, test | other |
| `TF_DENSE_PROMPT_BF16` | release, tool, test | other |
| `TF_DENSE_ROWS_COLS` | release, tool, test | other |
| `TF_DFLASH2_PRUNED_VOCAB` | release, tool, test | other |
| `TF_DFLASH_GRAPH` | release, tool, test | other |
| `TF_DFLASH_QL_SPAN` | release, tool, test | other |
| `TF_DORY_COPIES` | release, tool, test | other |
| `TF_DRAFT_DEBUG` | release, tool, test | logs-content |
| `TF_DRAFT_F32ACC` | release, tool, test | other |
| `TF_DRAFT_NODES` | release, tool, test | other |
| `TF_DRAFT_STATS` | release, tool, test | logs |
| `TF_DRAIN_S` | release, tool, test | other |
| `TF_DRAMA_PREFILL_ROWS` | release, tool, test | other |
| `TF_DRAMA_REFERENCE_CACHE` | release, tool, test | other |
| `TF_DRM_CARD` | release, tool, test | loads |
| `TF_DSPINE_WINDOW` | release, tool, test | other |
| `TF_DSV41_3NODE_TIMING` | tool, test | logs |
| `TF_DSV41_ACCEPT_LOG` | tool, test | writes |
| `TF_DSV41_ADMIT_CACHE_KEEP_GB` | tool, test | other |
| `TF_DSV41_ADMIT_FREE_FLOOR_GIB` | tool, test | other |
| `TF_DSV41_AOT_GUARD` | tool, test | other |
| `TF_DSV41_AOT_TRACE` | tool, test | writes |
| `TF_DSV41_ARENA` | tool, test | other |
| `TF_DSV41_ASSETS` | tool, test | loads |
| `TF_DSV41_ATTN_ROPE` | tool, test | other |
| `TF_DSV41_ATTN_SPLIT` | tool, test | other |
| `TF_DSV41_BATCH_SHORT` | tool, test | other |
| `TF_DSV41_BIAS_VL` | tool, test | other |
| `TF_DSV41_BOOT_GROWTH_GIB` | tool, test | other |
| `TF_DSV41_BOOT_MEASURED` | tool, test | other |
| `TF_DSV41_BOOT_TRACE` | tool, test | logs |
| `TF_DSV41_BRANCHES` | tool, test | other |
| `TF_DSV41_BRANCHES_PRIO` | tool, test | other |
| `TF_DSV41_BRANCHES_ROWS` | tool, test | other |
| `TF_DSV41_C1_CONCAVE_COPY` | tool, test | other |
| `TF_DSV41_CALIB` | tool, test | writes |
| `TF_DSV41_CALIB_BUDGET_MS` | tool, test | other |
| `TF_DSV41_CALIB_CYCLE` | tool, test | other |
| `TF_DSV41_CALIB_DEEP_REPS` | tool, test | other |
| `TF_DSV41_CALIB_DIR` | tool, test | writes, loads |
| `TF_DSV41_CALIB_FILE` | tool, test | loads |
| `TF_DSV41_CALIB_RECHECK` | tool, test | other |
| `TF_DSV41_CALIB_REPS` | tool, test | other |
| `TF_DSV41_CALIB_SHAPE` | tool, test | other |
| `TF_DSV41_CALIB_STAT` | tool, test | other |
| `TF_DSV41_CALIB_WARM` | tool, test | other |
| `TF_DSV41_CODE_ACCEPT` | tool, test | other |
| `TF_DSV41_COEF_LATE` | tool, test | other |
| `TF_DSV41_CONTEXT` | tool, test | other |
| `TF_DSV41_COPY_DRAFTER` | tool, test | other |
| `TF_DSV41_COPY_LOGISTIC` | tool, test | other |
| `TF_DSV41_CSA2_NAX` | release, tool, test | other |
| `TF_DSV41_CSA2_SGMM` | release, tool, test | other |
| `TF_DSV41_DECODE_TP_LANES` | tool | other |
| `TF_DSV41_DECODE_TP_PREFILL` | tool | other |
| `TF_DSV41_DECODE_TP_PROF_ROWS` | tool, test | other |
| `TF_DSV41_DECODE_TP_TOPP` | tool | other |
| `TF_DSV41_DENSE_MXFP4` | tool, test | other |
| `TF_DSV41_DEPTH` | tool, test | other |
| `TF_DSV41_DEPTH_FAIR` | tool, test | other |
| `TF_DSV41_DEPTH_HOST_MS` | tool, test | other |
| `TF_DSV41_DEPTH_JOINT` | tool, test | other |
| `TF_DSV41_DRAFTS` | tool, test | other |
| `TF_DSV41_DRAFT_AUTOSKIP` | tool, test | other |
| `TF_DSV41_DRAFT_BATCH_PROJ` | tool, test | other |
| `TF_DSV41_DRAFT_CAPTURE` | tool, test | other |
| `TF_DSV41_DRAFT_CHAIN` | tool, test | other |
| `TF_DSV41_DRAFT_DEPTH` | tool, test | other |
| `TF_DSV41_DRAFT_GRAPHS` | tool, test | other |
| `TF_DSV41_DRAFT_GRAPHS_MAX` | tool, test | other |
| `TF_DSV41_DRAFT_OVERLAP` | tool, test | other |
| `TF_DSV41_DRAFT_PLAIN_STREAMS` | tool, test | other |
| `TF_DSV41_DRAFT_SKIP` | tool, test | other |
| `TF_DSV41_DRAFT_TEMP_ADAPT` | tool, test | other |
| `TF_DSV41_DRAFT_TEMP_SCALE` | tool, test | other |
| `TF_DSV41_DRAFT_TIMED` | tool, test | other |
| `TF_DSV41_DSPARK_BLOCK` | tool, test | other |
| `TF_DSV41_EMBED_MMAP` | tool, test | other |
| `TF_DSV41_ENGRAM_AIO` | tool, test | other |
| `TF_DSV41_CHUNK_SOLO` | tool, test | other |
| `TF_DSV41_ENGRAM_CACHE` | tool, test | other |
| `TF_DSV41_ENGRAM_DIR` | tool, test | loads |
| `TF_DSV41_ENGRAM_GATE` | tool, test | other |
| `TF_DSV41_ENGRAM_GATE_ROWS` | tool, test | other |
| `TF_DSV41_ENGRAM_GATE_TIMEOUT_S` | tool, test | other |
| `TF_DSV41_ENGRAM_POLL` | tool, test | other |
| `TF_DSV41_ENGRAM_PREFETCH` | tool, test | other |
| `TF_DSV41_ENGRAM_QD` | tool, test | other |
| `TF_DSV41_ENGRAM_READERS` | tool, test | other |
| `TF_DSV41_ENGRAM_REAP_BATCH` | tool, test | other |
| `TF_DSV41_ENGRAM_URING` | tool, test | other |
| `TF_DSV41_ENGRAM_VERIFY` | tool, test | other |
| `TF_DSV41_ENGRAM_WAIT_S` | tool, test | other |
| `TF_DSV41_ENGRAM_WARM` | tool, test | other |
| `TF_DSV41_EXL3_EXACT` | release, tool, test | other |
| `TF_DSV41_EXL3_REGLEAN` | tool, test | other |
| `TF_DSV41_EXL3_ROUND` | release, tool, test | other |
| `TF_DSV41_EXPERT_TOPP` | tool, test | other |
| `TF_DSV41_EX_STACKS` | tool, test | other |
| `TF_DSV41_FLOAT_LINEAR` | tool, test | other |
| `TF_DSV41_FLOOR_GIB` | tool, test | other |
| `TF_DSV41_FLOOR_HARD_GIB` | tool, test | other |
| `TF_DSV41_FLOOR_PF_CHUNK_GIB` | tool, test | other |
| `TF_DSV41_FLOOR_PF_HOST_GIB` | tool, test | other |
| `TF_DSV41_FLOOR_PF_INDEX_GIB` | tool, test | other |
| `TF_DSV41_FLOOR_PF_OTHER_GIB` | tool, test | other |
| `TF_DSV41_FLOOR_PRICE` | tool, test | other |
| `TF_DSV41_FLOOR_REFUSE_S` | tool, test | other |
| `TF_DSV41_FORESPARK` | tool, test | other |
| `TF_DSV41_FORMS_INPLACE` | tool, test | other |
| `TF_DSV41_FRONT_ONCE` | tool, test | other |
| `TF_DSV41_FRONT_STAGE` | tool, test | other |
| `TF_DSV41_FRONT_TIMING` | tool, test | logs |
| `TF_DSV41_GEN_STREAMS` | tool, test | other |
| `TF_DSV41_GM_GU2` | tool, test | other |
| `TF_DSV41_GM_V2` | tool, test | other |
| `TF_DSV41_GM_V3` | release, tool, test | other |
| `TF_DSV41_GRAMMAR_TOKENIZER` | tool, test | loads |
| `TF_DSV41_GRAPHS` | tool, test | other |
| `TF_DSV41_GRAPHS_MAX` | tool, test | other |
| `TF_DSV41_GRAPH_BUCKET` | tool, test | other |
| `TF_DSV41_GRAPH_BUCKET_GROW` | tool, test | other |
| `TF_DSV41_GRAPH_COST_MIB` | tool, test | other |
| `TF_DSV41_GRAPH_FLOOR` | tool, test | other |
| `TF_DSV41_GRAPH_FLOOR_GIB` | tool, test | other |
| `TF_DSV41_GRAPH_LOG` | tool, test | logs |
| `TF_DSV41_GRAPH_MARKS` | tool, test | logs |
| `TF_DSV41_GRAPH_ROWS_MAX` | tool, test | other |
| `TF_DSV41_GREEDY_GPU` | tool, test | other |
| `TF_DSV41_HEAD_FP8` | tool, test | other |
| `TF_DSV41_HYBRID_CONTAINS` | tool, test | other |
| `TF_DSV41_HYBRID_MAX_ROWS` | tool, test | other |
| `TF_DSV41_HYBRID_SPARK` | tool, test | other |
| `TF_DSV41_IMAGES` | tool, test | other |
| `TF_DSV41_INDEX_BOUND` | tool, test | other |
| `TF_DSV41_INDEX_BUDGET_MIB` | tool, test | other |
| `TF_DSV41_INDEX_TP_SHARD` | tool, test | other |
| `TF_DSV41_JOIN_DRAFTS` | tool, test | other |
| `TF_DSV41_KV_CHECK_PARK` | tool | other |
| `TF_DSV41_KV_CHECK_POOL_TOKENS` | tool | other |
| `TF_DSV41_KV_CHECK_TOPP` | tool | other |
| `TF_DSV41_KV_NORM_STORE` | tool, test | other |
| `TF_DSV41_KV_PLAN_PREVIEW` | tool, test | other |
| `TF_DSV41_KV_SKIP_CLEAN_SYNC` | tool, test | other |
| `TF_DSV41_KV_SPLIT` | tool, test | other |
| `TF_DSV41_KV_SPLIT_COMPACT` | tool, test | other |
| `TF_DSV41_KV_SPLIT_DEDUP` | tool, test | other |
| `TF_DSV41_KV_SPLIT_EARLY` | tool, test | other |
| `TF_DSV41_KV_SPLIT_HISTORY` | tool, test | other |
| `TF_DSV41_KV_SPLIT_UNION_MIB` | tool, test | other |
| `TF_DSV41_L2PF` | tool, test | other |
| `TF_DSV41_L2PF_AT` | tool, test | other |
| `TF_DSV41_L2PF_CHUNK_KB` | tool, test | other |
| `TF_DSV41_L2PF_DELAY_US` | tool, test | other |
| `TF_DSV41_L2PF_MB` | tool, test | other |
| `TF_DSV41_L2PF_PACE_CTAS` | tool, test | other |
| `TF_DSV41_L2PF_PACE_GBPS` | tool, test | other |
| `TF_DSV41_L2PF_PACE_SITES` | tool, test | other |
| `TF_DSV41_L2PF_ROWS` | tool, test | other |
| `TF_DSV41_L2PF_SITES` | tool, test | other |
| `TF_DSV41_LANE_ALLOC` | tool, test | other |
| `TF_DSV41_LAYERS` | tool, test | other |
| `TF_DSV41_LAYER_HASH` | tool, test | writes-content |
| `TF_DSV41_LIN2` | release, tool, test | other |
| `TF_DSV41_LIN2_CLUSTER` | release, tool, test | other |
| `TF_DSV41_LIN2_PF` | release, tool, test | other |
| `TF_DSV41_LIN2_WK` | release, tool, test | other |
| `TF_DSV41_LONG_PROMPT` | tool, test | other |
| `TF_DSV41_LOOKUP` | tool, test | other |
| `TF_DSV41_LOOKUP_MIN` | tool, test | other |
| `TF_DSV41_LOOKUP_PLAN` | tool, test | other |
| `TF_DSV41_MARKOV_GPU` | tool, test | other |
| `TF_DSV41_MARKOV_TOPK` | tool, test | other |
| `TF_DSV41_MAX_ROWS` | tool, test | other |
| `TF_DSV41_MHC_DEFER` | tool, test | other |
| `TF_DSV41_MHC_DEFER_AT` | tool, test | other |
| `TF_DSV41_MHC_DEFER_AT_ROWS` | tool, test | other |
| `TF_DSV41_MHC_PFDEC` | tool, test | other |
| `TF_DSV41_MHC_SITE_ROWS` | tool, test | other |
| `TF_DSV41_MHC_TAIL` | tool, test | other |
| `TF_DSV41_MOE_BF16` | tool, test | other |
| `TF_DSV41_NAX_TURBO` | release, tool, test | other |
| `TF_DSV41_NEEDS_POOL` | tool, test | other |
| `TF_DSV41_NUCLEUS` | tool, test | other |
| `TF_DSV41_OWN_PREFILL` | tool, test | other |
| `TF_DSV41_PF_4K` | tool, test | other |
| `TF_DSV41_PF_4K_MEMORY_OK` | tool, test | other |
| `TF_DSV41_PF_DENSE` | tool, test | other |
| `TF_DSV41_PF_DENSE_CFG` | tool, test | other |
| `TF_DSV41_PF_DENSE_TABLE` | tool, test | loads |
| `TF_DSV41_PF_OVERLAP` | tool, test | other |
| `TF_DSV41_PF_OVERLAP_SITE` | tool, test | other |
| `TF_DSV41_PF_TBO` | tool, test | other |
| `TF_DSV41_PF_TBO_GM_SMS` | tool, test | other |
| `TF_DSV41_PF_WS_FLOOR_GIB` | tool, test | other |
| `TF_DSV41_PF_WS_SHARE` | tool, test | other |
| `TF_DSV41_PHASES` | tool, test | logs |
| `TF_DSV41_PHASES_OUT` | tool, test | writes |
| `TF_DSV41_PIECES_FLOOR` | tool, test | other |
| `TF_DSV41_PIECE_RUNS` | tool, test | other |
| `TF_DSV41_POOL_TOKENS` | tool, test | other |
| `TF_DSV41_POST_BOOT_GIB` | tool, test | other |
| `TF_DSV41_PREFETCH_AHEAD` | tool, test | other |
| `TF_DSV41_PREFILL` | tool, test | other |
| `TF_DSV41_PREFILL_ADAPT` | tool, test | other |
| `TF_DSV41_PREFILL_ADAPT_GIB` | tool, test | other |
| `TF_DSV41_PREFILL_ADAPT_MIN` | tool, test | other |
| `TF_DSV41_PREFILL_ADAPT_UP_GIB` | tool, test | other |
| `TF_DSV41_PREFILL_CHUNK` | tool, test | other |
| `TF_DSV41_PREFILL_CONCURRENT` | tool, test | other |
| `TF_DSV41_PREFILL_PIECES` | tool, test | other |
| `TF_DSV41_PREFILL_ROWS` | tool, test | other |
| `TF_DSV41_PREFILL_SHARE` | tool, test | other |
| `TF_DSV41_PREPARED_ONLY` | tool, test | other |
| `TF_DSV41_PREPARED_KEY` | tool, test | loads |
| `TF_DSV41_PREPARED` | tool, test | loads |
| `TF_DSV41_PREPARED_VERIFY` | tool, test | other |
| `TF_DSV41_PREPARED_WRITE` | tool, test | writes |
| `TF_DSV41_PROFILE` | tool, test | writes |
| `TF_DSV41_PROMPT_PROF` | tool, test | logs |
| `TF_DSV41_PROMPT_TAIL` | tool, test | other |
| `TF_DSV41_PRUNE_KIT` | tool, test | other |
| `TF_DSV41_R1` | tool, test | other |
| `TF_DSV41_RELEASE_PREVIEW` | tool, test | other |
| `TF_DSV41_REPLAY_RUNS` | tool, test | other |
| `TF_DSV41_RG_PRUNE` | tool, test | other |
| `TF_DSV41_RMS_FOLD` | tool, test | other |
| `TF_DSV41_ROUND_GRAPH` | tool, test | other |
| `TF_DSV41_ROUND_GRAPH_HEAD` | tool, test | other |
| `TF_DSV41_ROUND_PROF` | tool, test | logs |
| `TF_DSV41_ROUTER_GROUP_ROT` | tool, test | other |
| `TF_KV_COMPRESS_LOSSLESS` | release, tool, test | other |
| `TF_NEMOCHONK_MOE_COMPACT` | release, tool | other |
| `TF_OOM_SCORE_ADJ` | release, tool, test | writes |
| `TF_PASS_UNOFFERED_TOOLS` | release, tool, test | other |
| `TF_SESSION_AUTO_PARK_MS` | release, tool, test | other |

`TF_DSV41_PREPARED_ONLY=1` boots CUDA from verified prepared images and stored checkpoint metadata.
It defaults to `0`. `TF_DSV41_PREPARED_KEY` selects one 64-digit hexadecimal folder key; without it exactly one
key for this rank must exist. See [prepared-only boot](recipes/deepseek-v41-cuda.md#prepared-only-boot).

The inventory continues in [runtime A](environment-names/runtime-a.md) and
[runtime B](environment-names/runtime-b.md).
