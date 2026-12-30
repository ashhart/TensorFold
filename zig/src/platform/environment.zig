//! Named environment validation before model, driver and transport work; successful values keep their old semantics.
const std = @import("std");
pub const valid_cases = @import("environment_valid_cases.zig");
const sys = @import("sys.zig");
const words = @import("environment_words.zig");
pub const dflashPrices = words.dflashPrices;
pub const Error = error{InvalidEnvironment};
pub const Scope = enum { common, cuda, hip, metal, xpu, cpu, slide, hooks, dsv41, gemma4, drama3, glm, flashnext, nemotron, minimax_m3, chat, hub, model_switch, stage };
pub const Kind = @import("environment_kind.zig").Kind;
/// The release from which the server refuses the rank aliases: the one after the release that first ships the flags.
pub const alias_retire = "1.4.0";
pub const Rule = struct {
    name: [:0]const u8,
    scope: Scope,
    also: ?Scope = null,
    kind: Kind,
    forms: []const u8,
    trim: []const u8 = "",
    first_digit: bool = false,
    blank_default: bool = true,
    /// True where only exact empty defaults; other whitespace-only text is malformed.
    empty_default_only: bool = false,
    /// A whole number's own bounds inside its kind's; a real kind applies `max` too when it is set.
    min: u64 = 0,
    max: u64 = std.math.maxInt(u64),
    base: u8 = 10,
    /// When nonempty, the only whole numbers accepted.
    only: []const u64 = &.{},
    /// A whole number must be a multiple of this (0 included).
    multiple: u64 = 1,
    /// A `.word` setting matches its texts in any case.
    ignore_case: bool = false,
    /// A `.word` setting's accepted texts; the parsed value is the matching index.
    words: []const []const u8 = &.{},
    /// A legacy name that is ignored, and so never refused, while its canonical name is set.
    alias_of: ?[:0]const u8 = null,
    /// False where the old reader took only 0, false and off as off: "no" is refused, not read as off.
    no_word: bool = true,
    /// A rank variable kept as an alias of this server flag (fabric/mesh/launch.zig resolves it).
    flag: ?[]const u8 = null,
    /// The release from which the server refuses this alias, naming `flag`.
    retire: ?[]const u8 = null,
    yes_word: bool = true,
    fold: bool = false,
    word_values: []const u64 = &.{},
    word_fallback: ?u64 = null,
    split: []const u8 = ", ",
    items: usize = 0,
    set_switch: bool = false,
    pair_default: u32 = 8,
    zero_ok: bool = false,
    step: u64 = 1,
    pub fn matches(r: Rule, scope: Scope) bool {
        return r.scope == scope or r.also == scope;
    }
};
pub fn isReal(kind: Kind) bool {
    return kind == .real or kind == .positive_real or kind == .signed_real;
}
const stock_rules = @import("environment_wo_fast_rules.zig").rules ++ [_]Rule{
    .{ .name = "TF_X_PROBE_CACHE", .scope = .cuda, .kind = .word, .words = &.{ "0", "1", "verify" }, .forms = "0 (off), 1 (use a kept identity probe) or verify (run the probe again and compare it with the record)" },
    .{ .name = "TF_X_PROBE_CACHE_DIR", .scope = .cuda, .kind = .path, .forms = "a path without control characters to the folder the probe records are kept in (default ~/.cache/tensorfold/x-start-probe)" },
    .{ .name = "TF_X_DRAFT_CACHE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_X_DRAFT_CACHE_DIR", .scope = .cuda, .kind = .path, .forms = "cache directory path without control characters" },
    .{ .name = "TF_X_DRAFT_ATTN_KV", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_X3_COPY_CAP", .scope = .common, .kind = .size, .first_digit = true, .blank_default = false, .forms = "a whole native-size copy draft cap (unset is off; zero removes the copied continuation)" },
    .{ .name = "TF_X_DRAFT_GATHER", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_INDEX_NAN", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 0; preserve NaN in GLM-Flash index scores)" },
    .{ .name = "TF_TP_HOST_SYNC", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; both Flash Next TP ranks use CPU publication and shared-event command buffers)" },
    .{ .name = "TF_INK2_GPU_TOKENS", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 enables Inkling plain decode GPU token flights)" },
    .{ .name = "TF_INK2_PREFILL_1024", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0 keeps 256-row Inkling 2 Mini Metal prompt chunks; 1 takes 1024-row chunks)" },
    .{ .name = "TF_CUDA_PREFILL_TRACE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; one CUDA Qwen prompt stage ledger)" },
    .{ .name = "TF_INK2_ROUND_TRACE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; one exact accepted-path receipt per Inkling lane round)" },
    .{ .name = "TENSORFOLD_KOLIBRI_GRAPHS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs Kolibri-1's one-row decode steps and multi-row decode rounds eager, with the same tokens)" },
    .{ .name = "TENSORFOLD_KOLIBRI_COUNTERS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 counts Kolibri's launches per layer, host side, and runs steps and rounds eager)" },
    .{ .name = "TF_CUDA_POOL_AFTER_WARMUP", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; size an idle Qwen DFlash2 device pool after warm-up)" },
    .{ .name = "TF_GRAMMAR_HEAD_SUBSET", .scope = .nemotron, .kind = .flag, .forms = "0 or 1 (default 0; Metal Bolt grammar head)" },
    .{ .name = "TF_GRAMMAR_HEAD_SUBSET_MAX", .scope = .nemotron, .kind = .u32, .forms = "maximum legal tokens (default 512; 0 disables the subset)" },
    .{ .name = "TF_QWEN_KV_HOST_GIB", .scope = .cuda, .kind = .u64, .min = 1, .max = std.math.maxInt(u64) >> 30, .forms = "positive whole GiB fitting an unsigned 64-bit byte count; blank or unset: one full KV window" },
    .{ .name = "TF_Q27_METAL4", .scope = .metal, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_Q27_FLAT_GLUE", .scope = .metal, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_Q27_QK", .scope = .metal, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_Q27_GPU_SEEDED_DRAW", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 arms the GPU seeded sampler's binary64 polynomials over host libm; default 0 keeps seeded sampling on the host)" },
    .{ .name = "TF_CACHE_EVICT", .scope = .common, .kind = .word, .words = &.{ "main", "decayed_resume" }, .forms = "main or decayed_resume (default main)" },
    .{ .name = "TF_RECALL_MIN_MATCH", .scope = .common, .kind = .u32, .min = 8, .max = 64, .forms = "a whole number from 8 to 64 (default 16; 8-15 enables conservative short-match Recall)" },
    .{ .name = "TF_RECALL_SHORT_MAX", .scope = .common, .kind = .u32, .min = 2, .max = 15, .forms = "a whole number from 2 to 15 (default 8; max drafts for 12-15 Recall matches, half for 8-11)" },
    .{ .name = "TF_FLASHNEXT_BATCH_DRAWS", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (0 restores per-stream Flash Next row draws; default 1)" },
    .{ .name = "TF_QWEN35_ATTN_ALL_ROWS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs exact all-length BF16 rows for multi-row Qwen decode windows)" },
    .{ .name = "TF_QWEN35_GPU_ACCEPT", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 accepts Qwen drafted verify windows on the GPU tree round)" },
    .{ .name = "TF_CUDA_VOLTA_FP16", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0 refuses Qwen on sm_70; 1 accepts its FP16 target math)" },
    .{ .name = "TF_CUDA_QWEN_PROMPT_STAGES2", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (unset: on for GB10, off elsewhere; exact two-stage Qwen affine-4 prompt tiles at N5120 K17408 or K6144)" },
    .{ .name = "TF_QWEN3_CUDA_ONE_ROW", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 lets a Qwen3 CUDA 1-row projection take a probed second cuBLASLt algorithm)" },
    .{ .name = "TF_CACHE_WHY", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 adds tensorfold.prompt_cache to each reply: why its prompt resumed no further)" },
    .{ .name = "TF_PASS_UNOFFERED_TOOLS", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0; 1 passes well-formed unoffered tool-call envelopes through as tool_calls instead of keeping raw markup as text)" },
    .{ .name = "TF_CONTEXT_LENGTH_HTTP", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 answers a streamed request's pre-stream context_length_exceeded with HTTP 400 JSON; default 0 keeps the SSE error event)" },
    .{ .name = "TF_EXPLAIN", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0; one chosen kernel/path line per operation group and shape class)" },
    .{ .name = "TF_VULKAN_BF16_ADD_FIX", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0 keeps main's Vulkan bf16 add; 1 selects the corrected add for small and subnormal operands)" },
    .{ .name = "TF_STARTUP_RECEIPT", .scope = .common, .kind = .flag, .forms = "0 or 1 (opt-in startup and first completion receipts)" },
    .{ .name = "TF_SHARED_PRICE_LOG", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 logs the shared plain price, a line a round)" },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .scope = .common, .kind = .flag, .forms = "0 or 1 (0 skips serve's device-profile check; default 1)" },
    .{ .name = "TENSORFOLD_REQUEST_LOG_REPLIES", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 also records each finished reply in TENSORFOLD_REQUEST_LOG's file; default 0)" },
    .{ .name = "TENSORFOLD_MAX_PDF_PAGES", .scope = .common, .kind = .positive, .forms = "a whole number from 1 to 4294967295 (capped by --vision-max-images)" },
    .{ .name = "TENSORFOLD_PARALLEL", .scope = .common, .kind = .parallel, .trim = " \t", .min = 1, .max = 4096, .forms = "a whole number from 1 to 4096, or auto (up to 8 lanes; the --parallel flag wins when present)" },
    .{ .name = "TENSORFOLD_PRESSURE_CACHE_PERCENT", .scope = .common, .kind = .percent, .trim = " \t", .forms = "a whole percentage from 0 to 100" },
    .{ .name = "TENSORFOLD_PREFIX_WAIT_MS", .scope = .common, .kind = .u32, .trim = " \t", .first_digit = true, .forms = "whole milliseconds from 0 to 4294967295 (0 disables waiting)" },
    .{ .name = "TENSORFOLD_PRIORITY_AGE_MS", .scope = .common, .kind = .u32, .trim = " \t", .first_digit = true, .forms = "whole milliseconds from 0 to 4294967295 (0 keeps foreground-first FIFO)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "a whole unsigned 64-bit read count (0 disables reading ahead; capped at 65536)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_GIB", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "a whole unsigned 64-bit GiB count (capped at 16777216)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_MS", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "whole unsigned 64-bit milliseconds (capped at 1099511627776)" },
    .{ .name = "TENSORFOLD_PULL_CONNECT_SECONDS", .scope = .common, .kind = .positive, .trim = " \t", .forms = "whole seconds from 1 to 4294967295 (pull's connect timeout; default 30)" },
    .{ .name = "TENSORFOLD_PULL_STALL_SECONDS", .scope = .common, .kind = .positive, .trim = " \t", .forms = "whole seconds from 1 to 4294967295 (pull's no-progress timeout; default 60)" },
    .{ .name = "TENSORFOLD_TOOL_ID_KEY_FILE", .scope = .common, .kind = .path, .forms = "a path without control characters to a file only its owner can read, holding at least 32 key bytes" },
    .{ .name = "TF_RANK_SECRET_FILE", .scope = .common, .kind = .path, .forms = "a path without control characters to a file only its owner can read, holding 32 bytes to 4 KiB of key" },
    .{ .name = "TENSORFOLD_CUDA_KERNELS", .scope = .cuda, .kind = .path, .forms = "a captured kernel set's folder without control characters, or native for the engine's own kernels" },
    .{ .name = "TF_NCCL_LIB", .scope = .cuda, .kind = .path, .forms = "an NCCL library path without control characters, or blank for libnccl.so.2" },
    .{ .name = "TF_QWEN35_CPU_THREADS", .scope = .cpu, .kind = .positive, .max = 255, .forms = "a whole number from 1 to 255 (CPU worker threads beside the engine thread; unset: the logical CPUs less one)" },
    .{ .name = "TF_QWEN35_CPU_WINDOWS", .scope = .cpu, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_QWEN35_CPU_TRACE", .scope = .cpu, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_CUDA_DEVICE", .scope = .cuda, .kind = .device, .trim = " ", .forms = "a whole GPU ordinal from 0 to 4294967295, or empty for the default" },
    .{ .name = "TF_CUDA_SCHED", .scope = .cuda, .kind = .word, .trim = " \t", .words = &.{ "auto", "spin", "yield", "blocking" }, .forms = "auto, spin, yield or blocking (how the host waits for the GPU; unset keeps the driver's auto)" },
    .{ .name = "TF_CUDA_SEGMENTS", .scope = .cuda, .kind = .segments, .trim = " ", .forms = "a whole number from 1 to 4, or empty for the default" },
    .{ .name = "TF_CUDA_CARVEOUT", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 puts the KV caches in GB10's display memory first)" },
    .{ .name = "TF_CUDA_CARVEOUT_SOURCE", .scope = .cuda, .kind = .word, .words = &.{ "drm", "daemon" }, .forms = "drm or daemon, or empty for drm: where the reservation comes from" },
    .{ .name = "TF_CUDA_CARVEOUT_SOCKET", .scope = .cuda, .kind = .path, .forms = "a socket path without control characters to the daemon; empty for /run/dispram/dispram.sock" },
    .{ .name = "TF_CUDA_CARVEOUT_KEY", .scope = .cuda, .kind = .path, .forms = "the daemon protocol key without control characters; empty for kindlingai_1" },
    .{ .name = "TF_CUDA_CARVEOUT_KEY_FILE", .scope = .cuda, .kind = .path, .forms = "a path without control characters to a file whose first line is the daemon's key; empty for none" },
    .{ .name = "TF_CUDA_CARVEOUT_MIB", .scope = .cuda, .kind = .mib, .forms = "a positive whole MiB count fitting a native byte size, or empty for 1792 MiB" },
    .{ .name = "TF_DENSE_PROMPT_BF16", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_DRM_CARD", .scope = .cuda, .kind = .path, .forms = "a device path without control characters to a DRM card; empty for /dev/dri/card0" },
    .{ .name = "TF_MTP_DRAFTS", .scope = .cuda, .also = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (clamped to the drafter's window)" },
    .{ .name = "TF_DSPINE_WINDOW", .scope = .cuda, .kind = .size, .min = 16, .max = 8192, .forms = "a whole row count from 16 to 8192, at most the DSpine drafter's own sliding_window" },
    .{ .name = "TF_DRAFT_NODES", .scope = .cuda, .also = .hip, .kind = .size, .forms = "a whole nonnegative native-size node count (capped by the drafter's window)" },
    .{ .name = "TF_QMMF_HALF_BELOW", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size block count (0 disables half tiles)" },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 enables decode step CUDA graphs in cuda_dense; default 1)" },
    .{ .name = "TF_QWEN35_CUDA_NVFP4_PREFILL_V2", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; experimental dense sm_121 NVFP4 prompt tile)" },
    .{ .name = "TF_QWEN35_CUDA_THOR_W4A16", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; experimental Thor NVFP4 gate/up prefill)" },
    .{ .name = "TF_QWEN_NVFP4_SK1", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; one CTA keeps both NVFP4 K slices at N6144/K5120 on sm_12x)" },
    .{ .name = "TF_QMMF_HALF_BN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 adds FP4, FP8 and FP8G half tiles below two blocks an SM; default 0)" },
    .{ .name = "TF_QMMF_PROMPT16_SMALLM", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0 keeps the classic FP8 prompt tile; 1 enables the 16-row tile only on SM120 with 82 physical SMs and admitted shapes)" },
    .{ .name = "TF_DENSE_ROWS_COLS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 opts in to column-batched dense_rows variants when available; default 0)" },
    .{ .name = "TF_QMMF_EXACT_TILE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; experimental fixed-split NVFP4 MLP 16x128 tile on sm_120/121)" },
    .{ .name = "NCCL_GRAPH_FILE", .scope = .cuda, .kind = .path, .forms = "a path without control characters to an NCCL topology graph XML file" },
    .{ .name = "TENSORFOLD_MEMORY_RESERVE_GIB", .scope = .cuda, .kind = .real, .forms = "a finite GiB amount (the HIP admission's floor and the memory's size still bound it)" },
    .{ .name = "TENSORFOLD_HIP_MEMORY_LIMIT_GB", .scope = .cuda, .kind = .real, .forms = "a finite GiB amount (the HIP admission still fits its byte count in a 64-bit size)" },
    .{ .name = "TF_QWEN_KEEP_LATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q35_GROUP_PROJ", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 groups same-input ModelOpt decode projections in one launch; default 0)" },
    .{ .name = "TF_QWEN_KV_PAGE_TEST", .scope = .cuda, .kind = .size, .min = 1, .max = 2147483647, .forms = "a whole page size from 1 to 2147483647 (unset: off)" },
    .{ .name = "TF_QWEN_KV_SNAPSHOT_GPU", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps shared-prefix snapshots on the device)" },
    .{ .name = "TF_COST_KEY_TRACE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_TIMING", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_LORA_CACHE_MIB", .scope = .cuda, .kind = .mib, .forms = "a positive whole MiB count fitting a native byte size, or empty for 4096 MiB: what MOSS-Image's cached runtime LoRAs may hold on the device" },
    .{ .name = "TF_LORA_DIR", .scope = .cuda, .kind = .path, .forms = "a folder without control characters holding MOSS-Image's runtime LoRAs (default: the checkpoint's loras folder)" },
    .{ .name = "TF_NO_TREES", .scope = .cuda, .also = .hip, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps the CUDA or HIP drafter's chains only)" },
    .{ .name = "TF_DFLASH_QL_SPAN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 drafts a ModelOpt NVFP4 or FP8 head over the DFlash2 spans)" },
    .{ .name = "TF_DFLASH_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 replays DFlash2 holds and live absorbs from CUDA graphs)" },
    .{ .name = "TF_QWEN_DRAFT_FULL_HEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 restores the split head for a mixed-width DFlash2 hold)" },
    .{ .name = "TF_QWEN_GRAPH_STATS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 prints per-width DFlash2 hold graph counters at shutdown)" },
    .{ .name = "TF_MTP_TREES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; opt in to sampled MTP tree drafting)" },
    .{ .name = "TF_MTP_BATCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 keeps one stream at a time)" },
    .{ .name = "TF_QWEN_POOL_LOG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q27_POCKET_OFF", .scope = .cuda, .kind = .path, .forms = "all, or a list of layer:neuron pairs without control characters (default off)" },
    .{ .name = "TF_Q27_TAIL", .scope = .cuda, .kind = .word, .words = &.{"off"}, .forms = "off (default: each nudged sequence's tail rows)" },
    .{ .name = "TF_QWEN_BYTEHINGE_EMBED", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; lossless device embedding for dense Qwen3.8-27B ModelOpt NVFP4)" },
    .{ .name = "TF_Q27_GEMM", .scope = .cuda, .kind = .word, .words = &.{"narrow"}, .forms = "narrow (default: 128x128 tiles)" },
    .{ .name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", .scope = .cuda, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TENSORFOLD_ROWS_SECOND_SIGHT", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 writes a chained page only after its second keep; default 0)" },
    .{ .name = "TENSORFOLD_LEARN_RECLAIM_OTHERS", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 counts every learned identity under the root against the cap and reclaims the least recently opened; default 0)" },
    .{ .name = "TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB", .scope = .common, .kind = .size, .min = 1, .max = std.math.maxInt(u64) / (1024 * 1024), .forms = "whole MiB of free memory required to retain checked SSD payloads in RAM (unset: cache off)" },
    .{ .name = "TF_IMPRINT_MIN_TOKENS", .scope = .common, .kind = .u32, .first_digit = true, .forms = "a whole minimum persisted token position from 0 to 4294967295 (0 disables the floor)" },
    .{ .name = "TF_IMPRINT_MIN_NEW_TOKENS", .scope = .common, .kind = .u32, .first_digit = true, .forms = "a whole minimum new token delta from 0 to 4294967295 between incremental imprint writes (0 disables)" },
    .{ .name = "TF_IMPRINT_MIN_TURNS", .scope = .common, .kind = .u32, .first_digit = true, .forms = "a whole minimum request turn count from 0 to 4294967295 between incremental imprint writes (0 disables)" },
    .{ .name = "TF_PROMPT_INTERMEDIATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q35_DFLASH_CONTEXT_HOLD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; short-context N15 proposal duration experiment)" },
    .{ .name = "TF_Q35_DFLASH_ABSORB_BATCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_Q35_DFLASH_TRACE", .scope = .cuda, .kind = .path, .forms = "a JSONL output path without control characters (unset or blank: no DFlash proposal trace)" },
    .{ .name = "TENSORFOLD_LFM2_KV_PAGES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (unset leases pool pages)" },
    .{ .name = "TENSORFOLD_LFM3_KV_PAGES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (unset leases pool pages)" },
    .{ .name = "TENSORFOLD_UNIFIED_HOST_COUNTS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (an integrated GPU on Linux: 1 counts /proc/meminfo, 0 the CUDA pool)" },
    .{ .name = "TF_CUDA_HOST_WFE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1: the RoCE proxy and GLM's token readback waits park the core in aarch64 WFET instead of polling; needs FEAT_WFxT)" },
    .{ .name = "TF_ROCE_GID_INDEX", .scope = .cuda, .kind = .u32, .forms = "a whole GID index from 0 to 2147483647" },
    .{ .name = "TF_QWEN35_CHUNK_SOLO", .scope = .cuda, .kind = .size, .forms = "a solo prompt pass's rows, 4096 (off) or 8192" },
    .{ .name = "TF_ROCE_HCA", .scope = .cuda, .kind = .names, .max = 2, .forms = "one or two RDMA device names, comma-separated (the RoCE all-gather stripes over at most two)" },
    .{ .name = "TF_GEMMA4_FUSE_ROWS", .scope = .gemma4, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_CANONICAL_ROPE", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0; 1 opts remaining Gemma 4 and Qwen vision tables into canonical rotary words)" },
    .{ .name = "TF_DRAMA_PREFILL_ROWS", .scope = .drama3, .kind = .u32, .trim = " ", .forms = "whole prompt rows a chunk, 1 through 1024 (checked when a Drama 3 checkpoint opens)" },
    .{ .name = "TF_DRAMA_REFERENCE_CACHE", .scope = .drama3, .kind = .u32, .trim = " ", .forms = "kept reference states, 0 (off) through 16 (checked when a Drama 3 checkpoint opens)" },
    .{ .name = "TF_QWEN4_CUDA_EXL3", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 admits Qwen4 EXL3 checkpoints on native CUDA using BF16 activations and KV)" },
    .{ .name = "TF_QWEN4_EXPERT_BLOCKS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs Qwen4 TFP6 passes of up to 32 rows on the expert blocks, the NAX kernels' bits; refused before M5)" },
    .{ .name = "TF_QWEN4_EXPERT_BLOCKS_CHECK", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; with TF_QWEN4_EXPERT_BLOCKS=1, 1 runs both Qwen4 TFP6 expert paths and logs the words that differ)" },
    .{ .name = "TF_QWEN4_TFP6_TIGHT_TILES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; cull only padded empty TFP6 expert groups at 1-16 rows, with unchanged kernels; inactive with EXPERT_BLOCKS)" },
    .{ .name = "TF_QWEN4_PROFILE", .scope = .metal, .also = .cuda, .kind = .u64, .forms = "a whole decode-token count (default 0, off; 1 reports every 64 tokens)" },
    .{ .name = "TF_QWEN4_MTP_QSA_REUSE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; experimental exact QSA reuse for Qwen4-35B-A3B MTP only)" },
    .{ .name = "TF_QWEN4_MTP_QSA_REUSE_POLICY", .scope = .cuda, .kind = .u32, .max = 3, .forms = "0 exact (default), 1 step-zero, 2 periodic-2, or 3 adaptive; requires TF_QWEN4_MTP_QSA_REUSE=1" },
    .{ .name = "TF_QWEN4_MTP_QSA_REUSE_OVERLAP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; diagnostic fresh-selector shadow and selected-block overlap logging; disables MTP head graphs and is not a throughput mode)" },
    .{ .name = "TF_PLE_READAHEAD", .scope = .metal, .also = .cuda, .kind = .flag, .forms = "0 or 1 (0 stops advising Qwen4 PLE rows' pages ahead of the reads; default 1)" },
    .{ .name = "TF_Q27_COPY_ROWS", .scope = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (0 disables copied rows)" },
    .{ .name = "TF_Q27_KV_GROW", .scope = .metal, .kind = .u32, .multiple = 16, .blank_default = false, .forms = "0 (off, the default) or a row count that is a multiple of 16, at most 4294967280" },
    .{ .name = "TF_Q27_DRAFT_SLOTS", .scope = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (clamped to the current stream bounds)" },
    .{ .name = "TF_Q27_PHASE_TRACE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs drafted-round GPU/host timestamps; default 0)" },
    .{ .name = "TF_Q27_DFLASH_ADAPTIVE_BLOCK", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 lets a lone Qwen3.8-27B stream's DFlash2 block take 8 or 16 rows from its landed depth; default 0)" },
    .{ .name = "TF_Q27_DFLASH_ABSORB_BATCH", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs each stream's DFlash2 absorb separately)" },
    .{ .name = "TF_Q27_STACK_ROWS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 batches mixed-stack prompt rows; default 1)" },
    .{ .name = "TF_Q27_FIVE_BYTES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 uses 5-bit byte-code prompt products; default 0)" },
    .{ .name = "TF_HEAD_GEOMETRY", .scope = .metal, .kind = .size, .forms = "a whole nonnegative native-size geometry count" },
    .{ .name = "TF_PROMPT_ROWS", .scope = .metal, .kind = .prompt, .forms = "a multiple of 16 from 128 to 2048 for native serving" },
    .{ .name = "TF_ANE_COLUMNS", .scope = .metal, .kind = .u32, .forms = "a whole column count from 0 to 4294967295 (0 disables the share)" },
    .{ .name = "TF_LFM3_METAL_WARM_TURNS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_METAL4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 keeps Metal 3; 1 sends the work of a family that supports it through Metal 4 on macOS 26 and later, the default for DeepSeek-V4.1 there)" },
    .{ .name = "TF_LFM3_PARALLEL_REPAIR", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 replaces LFM3's inline range replay with parallel exact repair; unset or blank is 0)" },
    .{ .name = "TF_METAL4_TIMELINE", .scope = .metal, .kind = .u32, .forms = "a whole round count from 0 to 4294967295 (0, the default, stamps nothing; n stamps every stage of n rounds of each kind on a Metal 4 queue and logs them)" },
    .{ .name = "TF_FLASHNEXT_SCALE_INDEX", .scope = .metal, .also = .flashnext, .kind = .flag, .forms = "0 or 1 (0: Flash Next's 4-bit expert kernels read the stored scales and biases, not their 16-bit index)" },
} ++ @import("environment_glm_rules.zig").rules ++ [_]Rule{
    .{ .name = "TF_FLASHNEXT_GROUPED_ROWS", .scope = .metal, .kind = .size, .forms = "0 (never) or the rows, 1 to 32, from which a window's experts run grouped", .max = 32 },
    .{ .name = "TF_FN_GX_GATEUP_MB2", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1: Flash Next's grouped gate/up decodes an expert's weights once for two rows; same output bits)" },
    .{ .name = "TF_FN_SSD_FORECAST", .scope = .metal, .kind = .u32, .max = 2, .forms = "0 disables Flash Next SSD forecasts, 1 forecasts normally (default), 2 adapts to reader progress" },
    .{ .name = "TF_FN_GX_SHARED", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1 on M3-family Metal, 0 elsewhere; eligible Flash Next shared rounds keep the per-row kernels' bits)" },
    .{ .name = "GLM_POOL_TOKENS", .scope = .metal, .kind = .u32, .trim = " \t", .first_digit = true, .min = 1024, .max = 4294967231, .forms = "a whole number of tokens from 1024 to 4294967231 (unset or blank: the --context window)" },
    .{ .name = "TF_QWEN27_MESSAGE_STARTS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 keeps prompt states at a chat request's latest message starts; unset or blank is 0)" },
    .{ .name = "TF_QWEN27_SLOT_RESUME", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 stops slot 0 resuming a later prompt; unset or blank keeps it on)" },
    .{ .name = "TF_QWEN27_SHARED_PREFIX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 keeps the 27B's cached keys on the tail kernel before M5; unset or blank is 1)" },
    .{ .name = "TF_QWEN27_METAL_KV_PAGES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 puts the 27B's keys and values in core-pool pages; unset or blank is 0)" },
    .{ .name = "TF_Q27_MTP_GPU_PICK", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 fuses the 27B MTP absorb and picks drafts on the GPU; unset or blank is 0)" },
    .{ .name = "TF_QWEN27_JOIN", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs a window's rows in pairs in the 27B's decode tail before M5; unset or blank is 1)" },
    .{ .name = "TF_Q27_IDLE_RELEASE", .scope = .metal, .kind = .u32, .first_digit = true, .max = 86400, .forms = "whole quiet seconds from 0 through 86400 (default 0; weights stay wired)" },
    .{ .name = "TF_QWEN27_TIED_HEAD", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 lets a dense Qwen with a tied head load, its head read from the embedding; unset or blank is 0)" },
    .{ .name = "TF_BF16_MATVEC_OUTPUTS", .scope = .metal, .kind = .u32, .only = &.{ 1, 2, 4, 8 }, .first_digit = true, .forms = "1, 2, 4 or 8 adjacent outputs per one-row BF16 matvec SIMD group (unset or blank defaults to 4; 1 keeps the previous kernel)" },
    .{ .name = "TF_MTP_PLAIN_GUARD", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables plain-round guard alongside MTP; unset or blank is 1)" },
    .{ .name = "TF_MTP_BITS", .scope = .metal, .kind = .u32, .only = &.{ 4, 16 }, .first_digit = true, .forms = "4 or 16 (MTP weight bits; unset or blank defaults to 4)" },
    .{ .name = "TF_QWEN35_METAL_SERIAL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 keeps serial dispatch, separate projections and host greedy draws; unset or blank is 0)" },
    .{ .name = "TF_TFQ5_SHAPE_SPLIT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 picks TFQ5 decode Split-K from the projection shape alone, one sum order at any batch; default 0 keeps main's row-aware selection)" },
    .{ .name = "TF_QWEN35_METAL_KV_PAGES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 puts the streams' keys and values in core-pool pages; unset or blank is 0)" },
    .{ .name = "TF_INKLING2_PREFILL_CHUNKS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; skip undrawn prompt logits and defer waits to host-read boundaries)" },
    .{ .name = "TF_INK2_PROF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs Inkling 2 Mini Metal decode GPU stage timings and host counts every 64 steps; default 0)" },
    .{ .name = "TF_INKLING2_DRAFT_HEAD_Q4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 quantizes Inkling 2 Mini's draft head to 4-bit affine groups of 64 at load when memory allows; target verification keeps BF16; default 0)" },
    .{ .name = "TF_INKLING2_BATCH_RESET", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; 0 keeps scalar Inkling 2 Mini reset bank copies and cached attention-reset launches)" },
    .{ .name = "TF_INKLING2_FEWER_LAUNCHES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; 1 fuses Inkling 2 visit projections and decode role gates into fewer launches)" },
    .{ .name = "TF_INKLING2_METAL_SERIAL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 keeps Inkling 2 Mini's original one-row router and loop-gate kernels; unset or blank is 0)" },
    .{ .name = "TF_QWEN35_CHUNK", .scope = .metal, .kind = .size, .min = 1, .forms = "whole prompt rows a prefill pass, 1 to the served context window (default 128)" },
    .{ .name = "TF_UOCR_GROUPED_PROMPT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 groups Unlimited-OCR-2 prompt projections by expert with unchanged output bytes; default 0)" },
    .{ .name = "TF_Q35_SKIP_XS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 skips unread ModelOpt norm and glue group-sum writes)" },
    .{ .name = "TF_Q35_ACTIVE_TABLES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 uploads only active text-forward table spans)" },
    .{ .name = "TF_Q35_CAPTURE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 captures safe uniform land and prefix keep kernels)" },
    .{ .name = "TF_GLM_RANK", .scope = .glm, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_GLM_WORLD", .scope = .glm, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_RANK", .scope = .minimax_m3, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_WORLD", .scope = .minimax_m3, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_RANK", .scope = .nemotron, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_WORLD", .scope = .nemotron, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_LORA_ZERO_SKIP", .scope = .cuda, .also = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 skips zero ranks in Nemotron's learned-change output)" },
    .{ .name = "TF_GLM_HOST_CACHE", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_STARTUP_WARMUP", .scope = .glm, .kind = .flag, .forms = "0 or 1 (GLM on Metal drains residency and warms served MTP before readiness; default 0)" },
    .{ .name = "TF_GLM_VISION_HOST", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_VISION_FUSED", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PREFILL_TRACE", .scope = .glm, .kind = .path, .forms = "a ledger path prefix without control characters; blank or unset disables cold-prefill timing" },
    .{ .name = "TF_GLM_PROF", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_LINK_WAIT", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PDL", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_QWEN_PDL", .scope = .common, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_QWEN_DECODE_W2", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_MERGE_WIDE", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_MLP_SEG", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_PROMPT_SPLITK", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_PROMPT_SPLITK_VERIFY", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_PROMPT_COOP", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_INT8_TILES", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_LAZY_SAVE", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_LAZY_SAVE_VERIFY", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_STARTS_MERGE", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN4_FAST_PROJ", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (unset is 1 for Qwen4 UTQ on CUDA and enables eligible GB10 FP8 Qwen4 BF16 one-row and 2-16 row verifier projections, 0 keeps scalar, blank refused, 1 requires fast projection)" },
    .{ .name = "TF_QWEN4_FUSED_ARGMAX", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0; 1 enables exact fused BF16 LM-head greedy argmax on Metal and CUDA)" },
    .{ .name = "TF_GLM_PROMPT_STEPS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_SHARED", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_WIDE_EXPERT_TILE", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_PRICED_WINDOWS", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_DSEL", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_GRAPHS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_INDEX_SHARE", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 1 unless TF_GLM_GRAPHS=1)" },
    .{ .name = "TF_GLM_DSCORES", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_GATHER_POST", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_GLM_SHARED_EXPERT", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_GLM_MOE_DIRECT", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_OVN_MLA_FUSEMERGE", .scope = .glm, .kind = .u64, .forms = "0 or 1 or a whole row count from 2 (1 or any count up to 64 fuses from the prompt rows, 64; a larger count fuses from that many rows; default 0 keeps today's chunk programs and merge)" },
    .{ .name = "TF_GLM_DFLASH2_LOG", .scope = .glm, .kind = .u64, .forms = "a whole unsigned 64-bit round count (0 logs no drafts)" },
    .{ .name = "TF_GLM_DFLASH_MAX_CTX", .scope = .glm, .kind = .u64, .forms = "a whole prompt length past which Metal streams draft with the MTP head (default 32768; 0: DFlash2 at every length)" },
    .{ .name = "TF_GLM_DRAFT_CONFIDENCE", .scope = .glm, .kind = .real, .max = 1, .forms = "a finite chain-chance cut from 0 to 1 (default 0.7 on CUDA, 0.5 on Metal)" },
    .{ .name = "TF_GLM_DRAFT_NOISE", .scope = .glm, .kind = .real, .forms = "a finite weight of at least 0 for the target's keyed draw in a sampled stream's DFlash2 pick (default 0, off)" },
    .{ .name = "TF_GLM_DRAFT_EDGE", .scope = .glm, .kind = .signed_real, .forms = "a finite weight for the codebook term in DFlash2's selector score (default 1; 0 and negative values are legal)" },
    .{ .name = "TF_GLM_DRAFT_BETA", .scope = .glm, .kind = .positive_real, .forms = "a finite chance temperature above 0 for DFlash2's drafts (default unset, the selector's 1.0)" },
    .{ .name = "TF_GLM_DRAFT_CUTS", .scope = .glm, .kind = .pairs, .max = 16, .blank_default = false, .forms = "one to 16 comma-separated streams:cut pairs, each a whole stream count of at least 1 and a chain cut from 0 to 1, such as 1:0.3,4:0.5 (default unset: TF_GLM_DRAFT_CONFIDENCE for every pass)" },
    // 2^31 - 32: GLM's slots, the window and its 32 verify rows (glm/cuda_native.zig's capacity), keep i32 positions
    .{ .name = "TF_GLM_CONTEXT_CEILING", .scope = .glm, .kind = .u64, .first_digit = true, .min = 1, .max = 2147483616, .forms = "a whole token count from 1 to 2147483616 (the window GLM-5.3-Flash may serve in place of config.json's)" },
    .{ .name = "TF_GLM_EXPERT_FORM", .scope = .glm, .kind = .word, .words = &.{ "classic", "factored" }, .forms = "classic or factored at every width (unset races the two at each width when a build first loads)" },
    .{ .name = "TF_GLM_KEEP_SEQS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_KV_SPLIT", .scope = .glm, .kind = .word, .words = &.{ "0", "off", "1", "on" }, .forms = "0, off, 1 or on" },
    .{ .name = "TF_FLASHNEXT_PDL", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; CUDA sm_90 or later)" },
    .{ .name = "TF_FLASHNEXT_HIP_TAIL_GRAPH", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; HIP one stream and rank with graphs enabled)" },
    .{ .name = "TF_FLASHNEXT_PROMPT_BF16", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_GRAPH", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_GRAPH_PARITY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_LANE_PARTS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_KEEP_INPASS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_FIRST_EARLY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_GPU_TOPK", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_BATCH_GDN_WIDE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GDN_FUSED", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_GDN_CHAIN_TPR", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GDN_LANES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_BATCH_HEADS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SAMPLED_HEADS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SHARED_SIDE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_ROUTED_PLAN", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 excludes the shared-only item from one-rank CUDA routed plans)" },
    .{ .name = "TF_FLASHNEXT_HC_FUSE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_READOUT_FUSED", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_KEEP_LATE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (unset or blank leaves it unset)" },
    .{ .name = "TF_FLASHNEXT_DECODE_GRAPH", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GRAPH_TAIL", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (1 runs a lone verify's tail copies and greedy row best in its window graph; default 0)" },
    .{ .name = "TF_FLASHNEXT_SPLIT_DENSE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SHARD_HEAD", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_FUSED_SPLIT", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1 on CUDA; 0 disables; Metal and HIP refuse 1)" },
    .{ .name = "TF_FLASHNEXT_PENALTIES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1; CUDA lanes: presence_penalty and frequency_penalty served; 0 refuses them as before)" },
    .{ .name = "TF_FLASHNEXT_LOOP_GRAPHS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1; --loop-adapter at two passes or more: verify, shared-window and rollback graphs)" },
    .{ .name = "TF_FLASHNEXT_LOOP_LATE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1; --loop-adapter at two passes or more: pending DeltaNet rows a slot, TF_FLASHNEXT_KEEP_LATE)" },
    .{ .name = "TF_FLASHNEXT_ATTN_LANES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_WARM_AHEAD", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_WARM_ASYNC", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs TF_FLASHNEXT_WARM_AHEAD file hints synchronously)" },
    .{ .name = "TF_FLASHNEXT_TABLE_WARM", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GATHER_EARLY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1; 0 gathers each lane's n-gram rows separately)" },
    .{ .name = "TF_FLASHNEXT_PROFILE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_ROUND_PROFILE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_LANE_PRICES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 times lane prices at load and lets them schedule draft depths and budgets)" },
    .{ .name = "TF_FLASHNEXT_VERIFY_HOST_LOGITS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_PREFILL_MTP_LEAN", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps only MTP KV/indexer caches during prefill)" },
    .{ .name = "TF_FLASHNEXT_TFQ3_MMA", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 uses grouped FP16 Tensor-Core MMA kernels for TFQ3 routed MoE prefill)" },
    .{ .name = "TF_FLASHNEXT_TFQ5_MMA", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 uses grouped FP16 Tensor-Core MMA kernels for every TFQ5 routed MoE pass)" },
    .{ .name = "TF_FLASHNEXT_DRAFTS", .scope = .flashnext, .kind = .size, .forms = "a whole draft count from 0 to the native size maximum (default 6; clamped to 1 through 15)" },
    .{ .name = "TF_FLASHNEXT_DRAFTS_GREEDY", .scope = .flashnext, .kind = .size, .forms = "a whole draft count from 0 to the native size maximum (default 8; clamped to 1 through 15)" },
    .{ .name = "TF_FLASHNEXT_GREEDY_WIDE", .scope = .flashnext, .kind = .size, .forms = "a whole round width from 0 to the native size maximum (default 4)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default the shared round's rows; capped by them)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_CHECK", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (1 runs the boot copy-window self-check; default 0)" },
    .{ .name = "TF_FLASHNEXT_READOUT_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)" },
    .{ .name = "TF_FLASHNEXT_CHUNK", .scope = .flashnext, .kind = .size, .min = 1, .max = 16384, .forms = "whole prompt rows a pass, 1 to 16384 (default 3072)" },
    .{ .name = "TF_FLASHNEXT_CHUNK_SOLO", .scope = .flashnext, .kind = .size, .max = 16384, .forms = "whole prompt rows a pass with no stream decoding, TF_FLASHNEXT_CHUNK to 16384 (unset: 8192 alone at --parallel 1, else off)" },
    .{ .name = "TF_FLASHNEXT_FACT_ROWS", .scope = .flashnext, .kind = .size, .only = &.{ 0, 64, 128 }, .forms = "0, 64 or 128 (default 64; 128 uses 128-pair items; 0 never takes the tiles)" },
    .{ .name = "TF_FLASHNEXT_KV_PAGE_TEST", .scope = .flashnext, .kind = .size, .forms = "a page size the kernels take, whole blocks of the indexer's ratio up to the window (unset: off)" },
    .{ .name = "TF_FLASHNEXT_CONFIDENCE", .scope = .flashnext, .kind = .signed_real, .forms = "a finite number (default -0.4)" },
    .{ .name = "TF_FLASHNEXT_PROMPT", .scope = .flashnext, .kind = .word, .words = &.{"rows"}, .forms = "rows for the rows path (unset or blank keeps the plain path)" },
    .{ .name = "TENSORFOLD_API_KEY", .scope = .chat, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "API keys split by commas, without control characters (checked here by tensorfold chat --url)" },
    .{ .name = "TF_FLASHNEXT_DRAFT_HEAD", .scope = .flashnext, .kind = .word, .words = &.{ "bf16", "affine4" }, .forms = "bf16 or affine4 (unset or blank keeps affine4, a bf16 language head's draft rows as 4-bit groups of 32; bf16 keeps the rows as stored)" },
    // Family rank and prompt settings below are read through their own family's startup scope.
    .{ .name = "TF_GLM_INDEX_CUDA", .scope = .glm, .kind = .word, .words = &.{ "1", "0", "scores" }, .forms = "1 (both kernels), 0 (neither) or scores (scores only; unset or blank is both)" },
    .{ .name = "TF_GLM_KV_HOST_GIB", .scope = .glm, .kind = .real, .forms = "a finite GiB amount of at least 0 (unset or blank uses one full window and 16 rows a page)" },
    .{ .name = "TF_GLM_INDEX_SPLIT", .scope = .glm, .kind = .u32, .forms = "a whole prompt position from 0 to 4294967295 (split from that position; 0 never splits; default 2048)" },
    .{ .name = "TF_FLASHNEXT_TEMPERATURE", .scope = .flashnext, .kind = .signed_real, .forms = "a finite sampling temperature (default 1)" },
    .{ .name = "TF_FLASHNEXT_TOP_P", .scope = .flashnext, .kind = .signed_real, .forms = "a finite nucleus probability (default 0.95)" },
    .{ .name = "TF_FLASHNEXT_TOP_K", .scope = .flashnext, .kind = .u32, .forms = "a whole top-k count from 0 to 4294967295 (default 20)" },
    .{ .name = "TF_FLASHNEXT_REPEAT", .scope = .flashnext, .kind = .size, .forms = "a whole decode repeat count (default 1)" },
    .{ .name = "TF_FLASHNEXT_SEED", .scope = .flashnext, .kind = .u64, .blank_default = false, .forms = "a whole unsigned 64-bit sampling seed (unset keeps sampling off)" },
} ++ @import("environment_deepseek.zig").rules(Rule) ++ @import("environment_nemotron_rules.zig").rules ++ @import("environment_remote.zig").rules(Rule) ++ @import("environment_qwen4_lazy.zig").rules(Rule) ++ @import("environment_qwen4_speed.zig").rules(Rule) ++ @import("environment_tp_nap.zig").rules(Rule);
pub const rules = stock_rules ++ @import("environment_load_direct.zig").rules(Rule) ++ @import("environment_safe_rules.zig").rules ++ @import("environment_dsv41_rules.zig").rules ++ @import("environment_inkling2_rules.zig").rules(Rule) ++ @import("environment_stage_rules.zig").rules ++ @import("environment_flashnext_rules.zig").rules ++ @import("environment_loop_rules.zig").rules ++ @import("environment_ernie5_5_rules.zig").rules ++ @import("environment_adaptive.zig").rules ++ @import("environment_qwen4_exl3_rules.zig").rules ++ @import("environment_path_b_rules.zig").rules ++ @import("environment_vulkan_rules.zig").rules ++ @import("environment_nemochonk.zig").rules ++ @import("environment_active_kv.zig").rules ++ @import("environment_qwen4_int8_prefill.zig").rules(Rule) ++ @import("environment_hip_head_rules.zig").rules ++ @import("environment_prefix_tree_rules.zig").rules ++ @import("environment_sioq_rules.zig").rules;
/// An alias the server refuses at `version` (semantic versions; a pre-release is before its release), else null.
pub fn retired(name: []const u8, version: []const u8) ?Rule {
    for (rules) |r| if (std.mem.eql(u8, name, r.name)) {
        const at = std.SemanticVersion.parse(r.retire orelse return null) catch return null;
        const now = std.SemanticVersion.parse(version) catch return null;
        return if (now.order(at) != .lt) r else null;
    };
    return null;
}
pub fn rule(name: []const u8) Rule {
    for (rules) |r| if (std.mem.eql(u8, name, r.name)) return r;
    @panic("unregistered strict environment parser");
}
/// A compile error unless `name` has a row, so a strict read can never reach `rule`'s panic at run time.
pub fn registered(comptime name: []const u8) void {
    @setEvalBranchQuota(20 * rules.len * 64);
    for (rules) |r| if (std.mem.eql(u8, r.name, name)) return;
    @compileError(name ++ " has no row in platform/environment.zig");
}
/// Null means unset, or blank when the row preserves a legacy blank default, never malformed.
pub fn parse(name: []const u8, raw: ?[]const u8) Error!?u64 {
    const r = rule(name);
    const raw_text = raw orelse return null;
    if (std.mem.trim(u8, raw_text, " \t\r\n").len == 0) {
        if (!r.blank_default or (r.empty_default_only and raw_text.len != 0)) return error.InvalidEnvironment;
        return null;
    }
    const text = std.mem.trim(u8, raw_text, r.trim);
    if (r.first_digit and (text[0] < '0' or text[0] > '9')) return error.InvalidEnvironment;
    if (r.kind == .oom_score) {
        const n = @import("oom_score.zig").parse(text) catch return error.InvalidEnvironment;
        return @bitCast(@as(i64, n));
    }
    if (r.kind == .word) {
        for (r.words, 0..) |v, i| if (words.equal(r, text, v)) return if (r.word_values.len == 0) i else r.word_values[i];
        return r.word_fallback orelse error.InvalidEnvironment;
    }
    if (r.kind == .word_set) return try words.wordSet(r, text);
    if (r.kind == .pair) {
        var it = std.mem.tokenizeScalar(u8, text, ',');
        const id = std.fmt.parseInt(u32, std.mem.trim(u8, it.next() orelse "", " "), 10) catch return error.InvalidEnvironment;
        const g = if (it.next()) |v| std.fmt.parseInt(u32, std.mem.trim(u8, v, " "), 10) catch return error.InvalidEnvironment else r.pair_default;
        if (it.next() != null or id > r.max or g < 1 or g > 1024) return error.InvalidEnvironment;
        return @as(u64, id) << 32 | g;
    }
    // "auto" travels as 0: the caller reads it back through `parallel`, never the raw number
    if (r.kind == .parallel) {
        if (std.ascii.eqlIgnoreCase(text, "auto")) return 0;
        const n = std.fmt.parseInt(u64, text, 10) catch return error.InvalidEnvironment;
        if (n < r.min or n > r.max) return error.InvalidEnvironment;
        return n;
    }
    if (r.kind == .toggle) return toggle(r, text) orelse error.InvalidEnvironment;
    if (r.kind == .names) return try words.nameCount(r, text);
    if (r.kind == .dflash_prices) return (try dflashPrices(text)).len;
    if (r.kind == .pairs) return try words.pairCount(r, text);
    // a path travels as 0, its text read by `path`; the file itself is its reader's to check
    if (r.kind == .path) return if (for (text) |ch| {
        if (ch < 0x20 or ch == 0x7f) break true;
    } else false) error.InvalidEnvironment else 0;
    if (r.kind == .peers or r.kind == .layout) return try words.listed(r.kind, text);
    // a real travels as its f64 bits and a range as lo above hi; `value` and `range` decode them
    if (isReal(r.kind)) return @bitCast(try real(r, text));
    if (r.kind == .range) {
        var it = std.mem.splitScalar(u8, text, '-');
        const lo = std.fmt.parseInt(u32, it.next().?, 10) catch return error.InvalidEnvironment;
        const hi = std.fmt.parseInt(u32, it.next() orelse "", 10) catch return error.InvalidEnvironment;
        if (it.next() != null or hi < lo) return error.InvalidEnvironment;
        return @as(u64, lo) << 32 | hi;
    }
    if (r.kind == .flag or r.kind == .bit_width) {
        const a: []const u8 = if (r.kind == .flag) "0" else "4";
        const b: []const u8 = if (r.kind == .flag) "1" else "8";
        if (!std.mem.eql(u8, text, a) and !std.mem.eql(u8, text, b)) return error.InvalidEnvironment;
    }
    const n = std.fmt.parseInt(u64, text, r.base) catch return error.InvalidEnvironment;
    const max: u64 = switch (r.kind) {
        .u32, .positive, .device => std.math.maxInt(u32),
        .percent => 100,
        .size, .mib => std.math.maxInt(usize),
        .segments => 4,
        else => std.math.maxInt(u64),
    };
    if (n > max or (n < r.min and !(r.zero_ok and n == 0)) or n > r.max or n % r.step != 0) return error.InvalidEnvironment;
    if (r.only.len > 0 and std.mem.indexOfScalar(u64, r.only, n) == null) return error.InvalidEnvironment;
    if (n % r.multiple != 0) return error.InvalidEnvironment;
    if ((r.kind == .positive or r.kind == .segments or r.kind == .mib) and n == 0) return error.InvalidEnvironment;
    if (r.kind == .mib and n > std.math.maxInt(usize) / (1 << 20)) return error.InvalidEnvironment;
    if (r.kind == .prompt and (n < 128 or n > 2048 or n % 16 != 0)) return error.InvalidEnvironment;
    if (std.mem.eql(u8, name, "TF_ROCE_GID_INDEX") and n > std.math.maxInt(c_int)) return error.InvalidEnvironment;
    if (std.mem.eql(u8, name, "TF_PREFILL_CHUNK") and n % 16 != 0) return error.InvalidEnvironment; // whole page rows
    return n;
}
/// A switch: 0 or 1, or the word forms older readers took, in any case; 0 is off.
fn toggle(r: Rule, text: []const u8) ?u64 {
    if (!r.yes_word and std.ascii.eqlIgnoreCase(text, "yes")) return null;
    if (!r.no_word and std.ascii.eqlIgnoreCase(text, "no")) return null;
    for ([_][]const u8{ "0", "false", "off", "no", "1", "true", "on", "yes" }, 0..) |v, i|
        if (std.ascii.eqlIgnoreCase(text, v)) return i / 4;
    return null;
}

/// Finite only; `.real` is at least 0, `.positive_real` above 0, and a set `max` caps either.
fn real(r: Rule, text: []const u8) Error!f64 {
    const x = std.fmt.parseFloat(f64, text) catch return error.InvalidEnvironment;
    const low = switch (r.kind) {
        .real => x >= 0,
        .positive_real => x > 0,
        else => true,
    };
    if (!std.math.isFinite(x) or !low) return error.InvalidEnvironment;
    if (r.min != 0 and x < @as(f64, @floatFromInt(r.min))) return error.InvalidEnvironment;
    if (r.max != std.math.maxInt(u64) and x > @as(f64, @floatFromInt(r.max))) return error.InvalidEnvironment;
    return x;
}

/// A `.path` setting's text is never shown: a key pasted into it by mistake would reach the log.
pub fn describe(a: std.mem.Allocator, name: []const u8, raw: []const u8) ![]const u8 {
    if (rule(name).kind == .path) return std.fmt.allocPrint(a, "{s}: expected {s}", .{ name, rule(name).forms });
    return std.fmt.allocPrint(a, "{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw), rule(name).forms });
}

/// A registered setting's raw text, for readers that parse it against runtime bounds the table cannot name.
pub fn rawText(name: [:0]const u8) ?[]const u8 {
    return sys.getenv(name);
}

/// A direct family/tool entry point gets the same refusal even when it has no server problem buffer.
fn checked(name: [:0]const u8, raw: ?[]const u8) Error!?u64 {
    return parse(name, raw) catch {
        if (!@import("builtin").is_test) if (rule(name).kind == .path) std.log.err("{s}: expected {s}", .{ name, rule(name).forms }) else std.log.err("{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw.?), rule(name).forms });
        return error.InvalidEnvironment;
    };
}

pub fn check(name: [:0]const u8, raw: ?[]const u8) Error!void {
    _ = try checked(name, raw);
}

/// One setting in its reader's type: a switch as bool, a real as a float, any other kind as its whole number.
pub fn value(comptime T: type, name: [:0]const u8, raw: ?[]const u8, default: T) Error!T {
    std.debug.assert(isReal(rule(name).kind) == (@typeInfo(Plain(T)) == .float) and rule(name).kind != .range and rule(name).kind != .path and rule(name).kind != .pair);
    const n = (try checked(name, raw)) orelse return default;
    if (rule(name).kind == .oom_score) return decode.score(T, n);
    return decode.number(T, n);
}

fn Plain(comptime T: type) type {
    return if (@typeInfo(T) == .optional) @typeInfo(T).optional.child else T;
}

const decode = @import("environment_decode.zig");

pub fn canonicalRope() bool {
    return read(bool, "TF_CANONICAL_ROPE", false) catch @panic("TF_CANONICAL_ROPE must be 0 or 1");
}

pub fn read(comptime T: type, name: [:0]const u8, default: T) Error!T {
    return value(T, name, sys.getenv(name), default);
}

/// A `.range` setting's lo and hi, or null when unset or blank.
pub fn range(name: [:0]const u8, raw: ?[]const u8) Error!?[2]u32 {
    const n = (try checked(name, raw)) orelse return null;
    return .{ @intCast(n >> 32), @truncate(n) };
}

pub fn pair(name: [:0]const u8, raw: ?[]const u8) Error!?[2]u32 {
    std.debug.assert(rule(name).kind == .pair);
    return range(name, raw);
}

/// A `.path` setting's text, or null when unset or blank; nothing is logged, so the caller words the refusal.
pub fn path(name: [:0]const u8, raw: ?[]const u8) Error!?[]const u8 {
    std.debug.assert(rule(name).kind == .path);
    _ = (try parse(name, raw)) orelse return null;
    return std.mem.trim(u8, raw.?, rule(name).trim);
}

/// A `.names` setting's text from the process, or null when unset or blank; a malformed list is logged and refused.
pub fn list(name: [:0]const u8) Error!?[:0]const u8 {
    std.debug.assert(rule(name).kind == .names);
    const raw = sys.getenv(name) orelse return null;
    _ = (try checked(name, raw)) orelse return null;
    return raw;
}

/// One scope's rules in table order, without allocating: the first malformed value is logged and refused.
pub fn checkScope(scope: Scope, environment: anytype) Error!void {
    for (rules) |r| if (r.matches(scope) and !masked(r, environment)) {
        _ = try checked(r.name, environment.get(r.name));
    };
}
fn masked(r: Rule, environment: anytype) bool {
    return if (r.alias_of) |canonical| environment.get(canonical) != null else false;
}

/// Every CUDA entry point shares flag precedence, accepted text and diagnostics.
pub fn device(flag: ?u32, raw: ?[]const u8) Error!u32 {
    if (flag) |n| return n;
    return @intCast((try checked("TF_CUDA_DEVICE", raw)) orelse 0);
}

/// TENSORFOLD_PARALLEL's text: the flag wins, else the trimmed setting, else null; bad values are refused by name.
pub fn parallel(flag: ?[]const u8, raw: ?[]const u8) Error!?[]const u8 {
    if (flag) |f| return f;
    _ = try checked("TENSORFOLD_PARALLEL", raw);
    const text = std.mem.trim(u8, raw orelse return null, rule("TENSORFOLD_PARALLEL").trim);
    return if (text.len == 0) null else text;
}
pub const Flags = @import("environment_flags.zig").Flags;
/// The environment is injectable so the actual startup validator runs against host fixtures without a GPU.
pub fn refusal(a: std.mem.Allocator, environment: anytype, flags: Flags) !?[]const u8 {
    const carve_on = flags.carveout or std.mem.eql(u8, environment.get("TF_CUDA_CARVEOUT") orelse "0", "1");
    const lend = std.mem.eql(u8, environment.get("TF_CUDA_CARVEOUT_SOURCE") orelse "drm", "daemon");
    for (rules) |r| {
        if (!flags.includesRule(r) or masked(r, environment)) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_DEVICE") and flags.device != null) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_SEGMENTS") and flags.segments != null) continue;
        if (std.mem.eql(u8, r.name, "TENSORFOLD_PARALLEL") and flags.parallel_named) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT") and flags.carveout) continue;
        if (!carve_on and std.mem.startsWith(u8, r.name, "TF_CUDA_CARVEOUT_")) continue;
        if (!lend and (std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT_SOCKET") or std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT_KEY") or std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT_KEY_FILE"))) continue;
        if (std.mem.eql(u8, r.name, "TF_DRM_CARD") and (!carve_on or lend)) continue;
        if (std.mem.eql(u8, r.name, "TF_DRAFT_NODES") and environment.get("TF_NO_TREES") != null) continue;
        const raw = environment.get(r.name) orelse continue;
        _ = parse(r.name, raw) catch return try describe(a, r.name, raw);
    }
    return null;
}
pub const loadDirect = @import("environment_load_direct.zig").legacy;
pub const loadDirectMetal = @import("environment_load_direct.zig").metal;
pub const Process = struct {
    pub fn get(_: Process, name: [:0]const u8) ?[:0]const u8 {
        return sys.getenv(name);
    }
};
test {
    _ = .{ @import("environment_test.zig"), @import("environment_qwen4_dflash_shared_test.zig"), @import("environment_deepseek_test.zig"), @import("environment_flashnext_test.zig"), @import("environment_kv_test.zig"), @import("environment_kolibri_test.zig"), @import("environment_nemochonk_test.zig"), @import("environment_prefill_test.zig"), @import("environment_inkling2_test.zig") };
    _ = .{ @import("environment_load_direct.zig"), @import("environment_pair_test.zig"), @import("environment_exl3_small_m_test.zig"), @import("environment_qwen4_fast_test.zig"), @import("environment_qwen4_exl3_strict_test.zig"), @import("environment_hip_exl3_test.zig"), @import("environment_draft_vocab_test.zig"), @import("environment_qwen4_int8_prefill.zig"), @import("environment_hip_head_test.zig") };
}
