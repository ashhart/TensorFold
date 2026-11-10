//! Named environment validation before model, driver and transport work; successful values keep their old semantics.
const std = @import("std");
pub const valid_cases = @import("environment_valid_cases.zig");
const sys = @import("sys.zig");

pub const Error = error{InvalidEnvironment};
pub const Scope = enum { common, cuda, metal, xpu, slide, hooks, dsv41, gemma4, drama3, glm, flashnext, nemotron, minimax_m3, chat, hub };
pub const Kind = enum { u32, u64, size, percent, positive, device, segments, mib, bit_width, word, prompt, flag, toggle, real, positive_real, signed_real, range, path, parallel, names, pairs };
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

    pub fn matches(r: Rule, scope: Scope) bool {
        return r.scope == scope or r.also == scope;
    }
};

pub fn isReal(kind: Kind) bool {
    return kind == .real or kind == .positive_real or kind == .signed_real;
}

const stock_rules = [_]Rule{
    .{ .name = "TF_TP_HOST_SYNC", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; both Flash Next TP ranks use CPU publication and shared-event command buffers)" },
    .{ .name = "TF_INK2_GPU_TOKENS", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 enables Inkling plain decode GPU token flights)" },
    .{ .name = "TF_CUDA_PREFILL_TRACE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; one CUDA Qwen prompt stage ledger)" },
    .{ .name = "TF_INK2_ROUND_TRACE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; one exact accepted-path receipt per Inkling lane round)" },
    .{ .name = "TENSORFOLD_KOLIBRI_GRAPHS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 runs Kolibri-1's one-row decode steps and multi-row decode rounds eager, with the same tokens)" },
    .{ .name = "TENSORFOLD_KOLIBRI_COUNTERS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 counts Kolibri's launches per layer, host side, and runs steps and rounds eager)" },
    .{ .name = "TF_CUDA_POOL_AFTER_WARMUP", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; size an idle Qwen DFlash2 device pool after warm-up)" },
    .{ .name = "TF_QWEN_KV_HOST_GIB", .scope = .cuda, .kind = .u64, .min = 1, .max = std.math.maxInt(u64) >> 30, .forms = "positive whole GiB fitting an unsigned 64-bit byte count; blank or unset: one full KV window" },
    .{ .name = "TF_Q27_METAL4", .scope = .metal, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_Q27_FLAT_GLUE", .scope = .metal, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_Q27_QK", .scope = .metal, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_CACHE_EVICT", .scope = .common, .kind = .word, .words = &.{ "main", "decayed_resume" }, .forms = "main or decayed_resume (default main)" },
    .{ .name = "TF_FLASHNEXT_BATCH_DRAWS", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (0 restores per-stream Flash Next row draws; default 1)" },
    .{ .name = "TF_QWEN35_ATTN_ALL_ROWS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 runs exact all-length BF16 rows for multi-row Qwen decode windows)" },
    .{ .name = "TF_CUDA_QWEN_PROMPT_STAGES2", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; exact two-stage GB10 Qwen affine-4 prompt tiles at N5120 K17408 or K6144)" },
    .{ .name = "TF_CACHE_WHY", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 adds tensorfold.prompt_cache to each reply: why its prompt resumed no further)" },
    .{ .name = "TF_EXPLAIN", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0; one chosen kernel/path line per operation group and shape class)" },
    .{ .name = "TF_STARTUP_RECEIPT", .scope = .common, .kind = .flag, .forms = "0 or 1 (opt-in startup and first completion receipts)" },
    .{ .name = "TF_SHARED_PRICE_LOG", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 logs the shared plain price, a line a round)" },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .scope = .common, .kind = .flag, .forms = "0 or 1 (0 skips serve's device-profile check; default 1)" },
    .{ .name = "TENSORFOLD_REQUEST_LOG_REPLIES", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 also records each finished reply in TENSORFOLD_REQUEST_LOG's file; default 0)" },
    .{ .name = "TENSORFOLD_VIDEO_TOKENS", .scope = .common, .kind = .u64, .forms = "a nonnegative whole video-token budget (default 16384; unsigned 64-bit count)" },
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
    .{ .name = "TF_CUDA_DEVICE", .scope = .cuda, .kind = .device, .trim = " ", .forms = "a whole GPU ordinal from 0 to 4294967295, or empty for the default" },
    .{ .name = "TF_CUDA_SCHED", .scope = .cuda, .kind = .word, .trim = " \t", .words = &.{ "auto", "spin", "yield", "blocking" }, .forms = "auto, spin, yield or blocking (how the host waits for the GPU; unset keeps the driver's auto)" },
    .{ .name = "TF_CUDA_SEGMENTS", .scope = .cuda, .kind = .segments, .trim = " ", .forms = "a whole number from 1 to 4, or empty for the default" },
    .{ .name = "TF_CUDA_CARVEOUT", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 puts the KV caches in GB10's display memory first)" },
    .{ .name = "TF_CUDA_CARVEOUT_SOURCE", .scope = .cuda, .kind = .word, .words = &.{ "drm", "daemon" }, .forms = "drm or daemon, or empty for drm: where the reservation comes from" },
    .{ .name = "TF_CUDA_CARVEOUT_SOCKET", .scope = .cuda, .kind = .path, .forms = "a socket path without control characters to the daemon; empty for /run/dispram/dispram.sock" },
    .{ .name = "TF_CUDA_CARVEOUT_KEY", .scope = .cuda, .kind = .path, .forms = "the daemon protocol key without control characters; empty for kindlingai_1" },
    .{ .name = "TF_CUDA_CARVEOUT_KEY_FILE", .scope = .cuda, .kind = .path, .forms = "a path without control characters to a file whose first line is the daemon's key; empty for none" },
    .{ .name = "TF_CUDA_CARVEOUT_MIB", .scope = .cuda, .kind = .mib, .forms = "a positive whole MiB count fitting a native byte size, or empty for 1792 MiB" },
    .{ .name = "TF_FLASHNEXT_EXL3_MTP_RESIDENT", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 keeps the EXL3 MTP experts on device)" },
    .{ .name = "TF_DRM_CARD", .scope = .cuda, .kind = .path, .forms = "a device path without control characters to a DRM card; empty for /dev/dri/card0" },
    .{ .name = "TF_MTP_DRAFTS", .scope = .cuda, .also = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (clamped to the drafter's window)" },
    .{ .name = "TF_DSPINE_WINDOW", .scope = .cuda, .kind = .size, .min = 16, .max = 8192, .forms = "a whole row count from 16 to 8192, at most the DSpine drafter's own sliding_window" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_ROWS", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative row count; unset uses 8192 for general prefill and 4096 for serving, an explicit count applies to both" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_REDUCED_BRANCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_TWO_CHUNK", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_RING", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_RING_AHEAD", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative ring lookahead count (default 1)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_SNAP_GRID", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; grid removal still requires off-grid resume parity)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PREFILL_OVERLAP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_DRAFT_NODES", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size node count (capped by the drafter's window)" },
    .{ .name = "TF_QMMF_HALF_BELOW", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size block count (0 disables half tiles)" },
    .{ .name = "TF_QMMF_HALF_BN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 adds FP4, FP8 and FP8G half tiles below two blocks an SM; default 0)" },
    .{ .name = "TF_HY4_MEM_FLOOR_GIB", .scope = .cuda, .kind = .size, .forms = "whole GiB of MemAvailable below which the Hy4-flash CUDA loader stops (default 10)" },
    .{ .name = "TF_HY4_ENGRAM_DIR", .scope = .cuda, .kind = .path, .forms = "a directory path without control characters holding packed Hy4-flash Engram files" },
    .{ .name = "TF_HY4_ENGRAM_MODE", .scope = .cuda, .kind = .word, .words = &.{ "nvme", "resident" }, .forms = "nvme or resident (where Hy4-flash's CUDA Engram tables live; default nvme)" },
    .{ .name = "TF_HY4_ENGRAM_CACHE", .scope = .cuda, .kind = .u32, .forms = "a whole number of cached Hy4-flash Engram rows per layer from 0 to 4294967295" },
    .{ .name = "TF_HY4_LAYERS", .scope = .cuda, .kind = .size, .forms = "a whole layer count for Hy4-flash (unset: all layers)" },
    .{ .name = "TF_HY4_DFLY", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (built-in 5-layer DFly2 speculative drafting on Hy4-flash CUDA; default 1)" },
    .{ .name = "TF_HY4_DFLY_FP8_HEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 packs DFly2's draft-only lm_head as 1x64 FP8G while verification keeps bf16; default 1)" },
    .{ .name = "TF_HY4_DFLY_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (CUDA Graph replay for DFly2 draft steps on Hy4-flash CUDA; default 1)" },
    .{ .name = "TF_HY4_SWA_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (CUDA Graph replay for sliding-window decode layers on Hy4-flash CUDA; default 1)" },
    .{ .name = "TF_HY4_SHARD_REP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 shards replicated qkv_a and latent_down decode rows across ranks; default 1)" },
    .{ .name = "TF_HY4_KV_PAGES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (paged BF16 KV cache on Hy4-flash CUDA; default 1)" },
    .{ .name = "TF_HY4_PROF", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (CUDA-event and wall-clock profiler on Hy4-flash CUDA rank 0; default 0)" },
    .{ .name = "TF_HY4_COPIES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (verified root/context copy drafting on Hy4-flash CUDA; default follows --no-drafts)" },
    .{ .name = "NCCL_GRAPH_FILE", .scope = .cuda, .kind = .path, .forms = "a path without control characters to an NCCL topology graph XML file" },
    // Qwen 3.5 CUDA and HIP settings, read through this table:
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
    .{ .name = "TF_NO_TREES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps the CUDA drafter's chains only)" },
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
    .{ .name = "TENSORFOLD_ROWS_RAM_CACHE_FLOOR_MIB", .scope = .common, .kind = .size, .min = 1, .max = std.math.maxInt(u64) / (1024 * 1024), .forms = "whole MiB of free memory required to retain checked SSD payloads in RAM (unset: cache off)" },
    .{ .name = "TF_PROMPT_INTERMEDIATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q35_DFLASH_ABSORB_BATCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_Q35_DFLASH_TRACE", .scope = .cuda, .kind = .path, .forms = "a JSONL output path without control characters (unset or blank: no DFlash proposal trace)" },
    .{ .name = "TENSORFOLD_LFM2_KV_PAGES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (unset leases pool pages)" },
    .{ .name = "TENSORFOLD_LFM3_KV_PAGES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (unset leases pool pages)" },
    .{ .name = "TENSORFOLD_UNIFIED_HOST_COUNTS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (an integrated GPU on Linux: 1 counts /proc/meminfo, 0 the CUDA pool)" },
    .{ .name = "TF_ROCE_GID_INDEX", .scope = .cuda, .kind = .u32, .forms = "a whole GID index from 0 to 2147483647" },
    .{ .name = "TF_QWEN35_CHUNK_SOLO", .scope = .cuda, .kind = .size, .forms = "a solo prompt pass's rows, 4096 (off) or 8192" },
    .{ .name = "TF_ROCE_HCA", .scope = .cuda, .kind = .names, .max = 2, .forms = "one or two RDMA device names, comma-separated (the RoCE all-gather stripes over at most two)" },
    .{ .name = "TF_FLASHNEXT_CACHE_TELEMETRY", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 logs EXL3-CACHE expert-cache counters, with a sync at each boundary)" },
    .{ .name = "TF_FLASHNEXT_EXL3_LAYER_TELEMETRY", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 adds per-layer counters when TF_FLASHNEXT_CACHE_TELEMETRY is 1)" },
    .{ .name = "TF_FLASHNEXT_SNAP_HOST", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (kept prompt-cache states in pinned host memory; unset: 1 above 32768 tokens of context on an EXL3 pack, else 0)" },
    .{ .name = "TF_FLASHNEXT_EXL3_ARCH", .scope = .cuda, .kind = .word, .words = &.{"unqualified"}, .forms = "unqualified (serves an EXL3 pack on a device that is not sm_120, without a claim)" },
    .{ .name = "TENSORFOLD_MEMORY_RESERVE_GIB", .scope = .cuda, .kind = .real, .trim = " ", .forms = "a finite GiB count of at least 0.5 (2 on unified memory) and at most the memory's size" },
    .{ .name = "TF_FLASHNEXT_EXL3_LINE_DELTAS", .scope = .cuda, .kind = .path, .forms = "POOL:+N,POOL:-N entries without control characters that move expert lines between decoder pools, as many added as removed" },
    .{ .name = "TF_FLASHNEXT_EXL3_PROFILE_SIZING", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 sizes the expert pools from the stored profile)" },
    .{ .name = "TF_FLASHNEXT_EXL3_STREAMS", .scope = .cuda, .kind = .size, .min = 1, .forms = "a positive whole stream count the expert pools leave room for (default 1; --parallel wins)" },
    .{ .name = "TF_FLASHNEXT_EXPERT_LINES", .scope = .cuda, .kind = .size, .forms = "a whole count of expert lines a layer keeps on the device (the pool refuses fewer than 10)" },
    .{ .name = "TF_FLASHNEXT_EXPERT_RESERVE_MB", .scope = .cuda, .kind = .u64, .max = std.math.maxInt(u64) >> 20, .forms = "a whole MiB count from 0 to 17592186044415 left free after the expert pools" },
    .{ .name = "TF_FLASHNEXT_PLE_READ", .scope = .cuda, .kind = .word, .words = &.{ "map", "pread" }, .forms = "map or pread (default map; pread reads the n-gram rows by positional read)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PROFILE_DIR", .scope = .cuda, .kind = .path, .forms = "a directory path without control characters where expert-use profiles persist" },
    .{ .name = "TF_FLASHNEXT_EXL3_ROUTED", .scope = .cuda, .kind = .word, .words = &.{ "host", "device" }, .forms = "host or device (default host; device keeps every routed expert on the device)" },
    .{ .name = "TF_GEMMA4_CHUNK_SOLO", .scope = .gemma4, .kind = .size, .forms = "a solo prompt pass's rows, a multiple of 512 up to 4096" },
    .{ .name = "TF_GEMMA4_ARGMAX_GRAPH", .scope = .gemma4, .kind = .flag, .forms = "0 or 1 (1 puts a greedy round's argmax in the target graph; default 0)" },
    .{ .name = "TF_DRAMA_PREFILL_ROWS", .scope = .drama3, .kind = .u32, .trim = " ", .forms = "whole prompt rows a chunk, 1 through 1024 (checked when a Drama 3 checkpoint opens)" },
    .{ .name = "TF_DRAMA_REFERENCE_CACHE", .scope = .drama3, .kind = .u32, .trim = " ", .forms = "kept reference states, 0 (off) through 16 (checked when a Drama 3 checkpoint opens)" },
    .{ .name = "TF_QWEN4_PROFILE", .scope = .metal, .kind = .u64, .forms = "a whole decode-token count (default 0, off; 1 reports every 64 tokens)" },
    .{ .name = "TF_Q27_COPY_ROWS", .scope = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (0 disables copied rows)" },
    .{ .name = "TF_Q27_KV_GROW", .scope = .metal, .kind = .u32, .multiple = 16, .blank_default = false, .forms = "0 (off, the default) or a row count that is a multiple of 16, at most 4294967280" },
    .{ .name = "TF_Q27_DRAFT_SLOTS", .scope = .metal, .kind = .u32, .forms = "a whole number from 0 to 4294967295 (clamped to the current stream bounds)" },
    .{ .name = "TF_Q27_PHASE_TRACE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs drafted-round GPU/host timestamps; default 0)" },
    .{ .name = "TF_Q27_DFLASH_ADAPTIVE_BLOCK", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 lets a lone Qwen3.8-27B stream's DFlash2 block take 8 or 16 rows from its landed depth; default 0)" },
    .{ .name = "TF_Q27_DFLASH_ABSORB_BATCH", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; 1 absorbs a shared round's DFlash2 taps for all streams in one pass)" },
    .{ .name = "TF_HEAD_GEOMETRY", .scope = .metal, .kind = .size, .forms = "a whole nonnegative native-size geometry count" },
    .{ .name = "TF_PROMPT_ROWS", .scope = .metal, .kind = .prompt, .forms = "a multiple of 16 from 128 to 2048 for native serving" },
    .{ .name = "TF_ANE_COLUMNS", .scope = .metal, .kind = .u32, .forms = "a whole column count from 0 to 4294967295 (0 disables the share)" },
    .{ .name = "TF_LFM3_METAL_WARM_TURNS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_METAL4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 keeps Metal 3; 1 sends the work of a family that supports it through Metal 4 on macOS 26 and later, the default for DeepSeek-V4.1 there)" },
    .{ .name = "TF_METAL4_TIMELINE", .scope = .metal, .kind = .u32, .forms = "a whole round count from 0 to 4294967295 (0, the default, stamps nothing; n stamps every stage of n rounds of each kind on a Metal 4 queue and logs them)" },
    .{ .name = "TF_DSV41_ROUND_PROF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs DeepSeek-V4.1 Metal decode rounds' host and GPU milliseconds by rows)" },
    .{ .name = "TF_FLASHNEXT_SCALE_INDEX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0: Flash Next's 4-bit expert kernels read the stored scales and biases, not their 16-bit index)" },
    .{ .name = "GLM_EHPROJ_NAX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 serves GLM's MTP eh_proj on the scalar kernel)" },
    .{ .name = "GLM_ROUND_PROF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1: GLM-5.3-Flash's server logs a window and host-phase summary when streams end)" },
    .{ .name = "GLM_DRAFT_HEAD_Q4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 quantizes an 8-bit/64 GLM lm_head into an in-memory 4-bit/64 MTP draft head at load)" },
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
    .{ .name = "TF_MTP_PLAIN_GUARD", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables plain-round guard alongside MTP; unset or blank is 1)" },
    .{ .name = "TF_MTP_BITS", .scope = .metal, .kind = .u32, .only = &.{ 4, 16 }, .first_digit = true, .forms = "4 or 16 (MTP weight bits; unset or blank defaults to 4)" },
    .{ .name = "TF_QWEN35_METAL_SERIAL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 keeps serial dispatch, separate projections and host greedy draws; unset or blank is 0)" },
    .{ .name = "TF_QWEN35_METAL_KV_PAGES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 puts the streams' keys and values in core-pool pages; unset or blank is 0)" },
    .{ .name = "TF_INKLING2_PREFILL_CHUNKS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; skip undrawn prompt logits and defer waits to host-read boundaries)" },
    .{ .name = "TF_INK2_PROF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs Inkling 2 Mini Metal decode GPU stage timings and host counts every 64 steps; default 0)" },
    .{ .name = "TF_INKLING2_DRAFT_HEAD_Q4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 quantizes Inkling 2 Mini's draft head to 4-bit affine groups of 64 at load when memory allows; target verification keeps BF16; default 0)" },
    .{ .name = "TF_INKLING2_BATCH_RESET", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 batches Inkling 2 Mini's reset bank copies and cached attention-reset rows without changing their arithmetic; default 0)" },
    .{ .name = "TF_QWEN35_CHUNK", .scope = .metal, .kind = .size, .min = 1, .forms = "whole prompt rows a prefill pass, 1 to the served context window (default 128)" },
    .{ .name = "TF_DSV41_SMALL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 reads a DeepSeek-V4.1 Metal checkpoint's config at its own small shapes)" },
    .{ .name = "TF_DSV41_ASSETS", .scope = .metal, .kind = .path, .forms = "a directory path without control characters holding DeepSeek-V4.1's Engram token map" },
    .{ .name = "TF_DSV41_ENGRAM_DIR", .scope = .metal, .kind = .path, .forms = "a directory path without control characters holding DeepSeek-V4.1's packed Engram tables" },
    .{ .name = "TF_DSV41_ENGRAM_VERIFY", .scope = .metal, .kind = .word, .words = &.{ "sample", "full" }, .forms = "sample or full (full also checks every byte of the Engram tables at boot)" },
    .{ .name = "TF_DSV41_ENGRAM_CACHE", .scope = .metal, .kind = .u32, .forms = "a whole Engram record count a layer from 0 to 4294967295 (default 4194304)" },
    .{ .name = "TF_DSV41_MARKOV_GPU", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 draws DSpark drafts on the host from each row's 64 best logits; default 1)" },
    .{ .name = "TF_DSV41_DSPARK_BLOCK", .scope = .metal, .kind = .u32, .forms = "a whole DSpark block of 1 to 15 drafts, 0 for the checkpoint's (default 7)" },
    .{ .name = "TF_DSV41_CALIB", .scope = .metal, .kind = .word, .trim = " \t\r\n", .ignore_case = true, .words = &.{ "cached", "default", "real", "measure", "zig" }, .forms = "cached, default, real, measure or zig, in any case (unset or blank: default on Metal)" },
    .{ .name = "TF_DSV41_CALIB_DIR", .scope = .metal, .kind = .path, .forms = "a directory path without control characters holding stored cost tables" },
    .{ .name = "TF_DSV41_CALIB_FILE", .scope = .metal, .kind = .path, .forms = "a path without control characters to one stored cost table" },
    .{ .name = "TF_DSV41_CALIB_SHAPE", .scope = .metal, .kind = .word, .trim = " \t\r\n", .ignore_case = true, .words = &.{ "raw", "fit" }, .forms = "raw or fit, in any case (naming it times every row 1 to 16)" },
    .{ .name = "TF_DSV41_CALIB_STAT", .scope = .metal, .kind = .word, .trim = " \t\r\n", .ignore_case = true, .words = &.{ "median", "min" }, .forms = "median or min, in any case" },
    .{ .name = "TF_DSV41_CALIB_REPS", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .min = 1, .max = 50, .forms = "a whole number of timed runs from 1 to 50" },
    .{ .name = "TF_DSV41_CALIB_WARM", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 20, .forms = "a whole number of untimed runs from 0 to 20" },
    .{ .name = "TF_DSV41_CALIB_RECHECK", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 8, .forms = "a whole row count from 0 to 8" },
    .{ .name = "TF_DSV41_CALIB_CYCLE", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 8, .forms = "a whole row count from 0 to 8" },
    .{ .name = "TF_DSV41_CALIB_DEEP_REPS", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .min = 1, .max = 50, .forms = "a whole number of timed runs from 1 to 50" },
    .{ .name = "TF_DSV41_CALIB_BUDGET_MS", .scope = .metal, .kind = .u32, .trim = " \t\r\n", .max = 600000, .forms = "whole milliseconds from 0 to 600000 (0: no limit)" },
    .{ .name = "XPU_A8_BITS", .scope = .xpu, .kind = .bit_width, .forms = "4 or 8" },
    .{ .name = "XPU_TP", .scope = .xpu, .kind = .u32, .only = &.{ 1, 2, 4 }, .forms = "1, 2 or 4" },
    .{ .name = "XPU_DUMP_H", .scope = .xpu, .kind = .path, .forms = "a file path without control characters" },
    .{ .name = "XPU_CTX", .scope = .xpu, .kind = .positive, .min = 1, .max = 262144, .forms = "a whole context length from 1 to 262144" },
    .{ .name = "XPU_MTP", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (0 disables MTP drafting; default 1)" },
    .{ .name = "XPU_MTP_DEPTH", .scope = .xpu, .kind = .u32, .min = 1, .max = 15, .forms = "a whole draft depth from 1 to 15 (default 6)" },
    .{ .name = "XPU_MTP_CONF", .scope = .xpu, .kind = .signed_real, .forms = "a finite cumulative log-probability cut (default -0.4)" },
    .{ .name = "XPU_CHUNK", .scope = .xpu, .kind = .u32, .min = 1, .max = 2048, .forms = "a whole busy prompt row count from 1 to 2048 (default 64)" },
    .{ .name = "XPU_CHUNK_SOLO", .scope = .xpu, .kind = .u32, .min = 1, .max = 2048, .forms = "a whole solo prompt row count from busy to 2048 (default 2048)" },
    .{ .name = "XPU_VERIFY_TEST", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (1 runs stand-in verify checks)" },
    .{ .name = "XPU_FLASHNEXT_WARM", .scope = .xpu, .kind = .flag, .forms = "0 or 1 (0 skips host PLE warmup; 1 forces it)" },
    .{ .name = "XPU_DEVICE_ID", .scope = .xpu, .kind = .positive, .base = 0, .forms = "a nonzero PCI device id in decimal or 0x hex" },
    .{ .name = "LFM3_FUSE", .scope = .xpu, .kind = .u32, .forms = "a whole fusion mask from 0 to 4294967295" },
    .{ .name = "TF_SLIDE_POCKET_KEY", .scope = .slide, .kind = .word, .words = &.{ "auto", "reply", "subject", "both" }, .forms = "auto, reply, subject or both" },
    .{ .name = "TF_SLIDE_FIT_GIB", .scope = .slide, .kind = .size, .forms = "a whole nonnegative native-size GiB count" },
    .{ .name = "TF_SLIDE_POCKET_DUMP", .scope = .slide, .kind = .path, .forms = "a directory path without control characters, where each lesson's read rows are written" },
    .{ .name = "TF_SLIDE_TAKE_OUT_CHECK", .scope = .slide, .kind = .flag, .forms = "0 or 1 (1 takes every kept lesson out again to check the facts before it come back)" },
    .{ .name = "TF_SLIDE_TAP_CHECK", .scope = .slide, .kind = .flag, .forms = "0 or 1 (1 checks tapped rows against a fresh run's)" },
    .{ .name = "TF_SLIDE_TRACE", .scope = .slide, .kind = .toggle, .forms = "0, 1, true or false (1 logs folded-memory routes, taught text and cues)" },
    .{ .name = "TF_SLIDE_LEGACY", .scope = .slide, .kind = .toggle, .forms = "0, 1, true or false (1 serves --slide with the pocket learner, not folded memory)" },
    .{ .name = "TF_SLIDE_FAST_CUES", .scope = .slide, .kind = .toggle, .forms = "0, 1, true or false (1 skips the model-written concept cues of a lesson)" },
    .{ .name = "TF_SLIDE_AUTO_ALL", .scope = .slide, .kind = .toggle, .forms = "0, 1, true or false (1 learns from every key's chat turns, not only admin keys')" },
    .{ .name = "TF_SLIDE_AUTO", .scope = .slide, .kind = .toggle, .forms = "0, 1, true or false (0 turns off learning from chat turns; default on)" },
    .{ .name = "TF_SLIDE_FORGET_FAIL", .scope = .hooks, .kind = .u32, .trim = " ", .forms = "a whole fact index from 0 to 4294967295 (0 disables the planted failure)" },
    .{ .name = "TF_GLM_RANK", .scope = .glm, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_GLM_WORLD", .scope = .glm, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_RANK", .scope = .minimax_m3, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_WORLD", .scope = .minimax_m3, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_MINIMAX_GRAPHS", .scope = .minimax_m3, .kind = .flag, .forms = "0 or 1 (1 records one-stream decode verify windows as CUDA graphs; default 0)" },
    .{ .name = "TF_NEMOTRON_RANK", .scope = .nemotron, .kind = .u32, .forms = "a whole rank from 0", .flag = "--rank", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_WORLD", .scope = .nemotron, .kind = .u32, .forms = "a whole world size from 1", .flag = "--tp", .retire = alias_retire },
    .{ .name = "TF_NEMOTRON_WIDE_ROUNDS", .scope = .nemotron, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_HOST_CACHE", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_VISION_HOST", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_VISION_FUSED", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PROF", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_LINK_WAIT", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_PDL", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_QWEN_PDL", .scope = .common, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_QWEN_DECODE_W2", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_PROMPT_SPLITK", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_PROMPT_SPLITK_VERIFY", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_PROMPT_COOP", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_INT8_TILES", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_LAZY_SAVE", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_QWEN_LAZY_SAVE_VERIFY", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_PROMPT_STEPS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_SHARED", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_WIDE_EXPERT_TILE", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_GLM_DSEL", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_GRAPHS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_DSCORES", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_GATHER_POST", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_GLM_SHARED_EXPERT", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_GLM_MOE_DIRECT", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_GLM_DFLASH2_LOG", .scope = .glm, .kind = .u64, .forms = "a whole unsigned 64-bit round count (0 logs no drafts)" },
    .{ .name = "TF_GLM_DRAFT_CONFIDENCE", .scope = .glm, .kind = .real, .max = 1, .forms = "a finite chain-chance cut from 0 to 1 (default 0.7 on CUDA, 0.5 on Metal)" },
    .{ .name = "TF_GLM_DRAFT_NOISE", .scope = .glm, .kind = .real, .forms = "a finite weight of at least 0 for the target's keyed draw in a sampled stream's DFlash2 pick (default 0, off)" },
    .{ .name = "TF_GLM_DRAFT_EDGE", .scope = .glm, .kind = .signed_real, .forms = "a finite weight for the codebook term in DFlash2's selector score (default 1; 0 and negative values are legal)" },
    .{ .name = "TF_GLM_DRAFT_BETA", .scope = .glm, .kind = .positive_real, .forms = "a finite chance temperature above 0 for DFlash2's drafts (default unset, the selector's 1.0)" },
    .{ .name = "TF_GLM_DRAFT_CUTS", .scope = .glm, .kind = .pairs, .max = 16, .blank_default = false, .forms = "one to 16 comma-separated streams:cut pairs, each a whole stream count of at least 1 and a chain cut from 0 to 1, such as 1:0.3,4:0.5 (default unset: TF_GLM_DRAFT_CONFIDENCE for every pass)" },
    // 2^31 - 32: GLM's slots, the window and its 32 verify rows (glm/cuda_native.zig's capacity), keep i32 positions
    .{ .name = "TF_GLM_CONTEXT_CEILING", .scope = .glm, .kind = .u64, .first_digit = true, .min = 1, .max = 2147483616, .forms = "a whole token count from 1 to 2147483616 (the window GLM-5.3-Flash may serve in place of config.json's)" },
    .{ .name = "TF_GLM_EXPERT_FORM", .scope = .glm, .kind = .word, .words = &.{ "classic", "factored" }, .forms = "classic or factored at every width (unset races the two at each width when a build first loads)" },
    .{ .name = "TF_GLM_KEEP_SEQS", .scope = .glm, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_HY4_ENGRAM", .scope = .metal, .kind = .word, .words = &.{ "nvme", "ram", "gpu" }, .forms = "nvme, ram or gpu (where Hy4-flash's Engram tables live; default nvme)" },
    .{ .name = "TF_HY4_DRAFT_BITS", .scope = .metal, .kind = .u32, .only = &.{ 4, 8, 16 }, .forms = "4, 8 or 16 (Hy4-flash's DFly2 linears quantized at load; default 16, BF16)" },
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
    .{ .name = "TF_FLASHNEXT_HC_FUSE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_READOUT_FUSED", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_KEEP_LATE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (unset or blank leaves it unset)" },
    .{ .name = "TF_FLASHNEXT_DECODE_GRAPH", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GRAPH_TAIL", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (1 runs a lone verify's tail copies and greedy row best in its window graph; default 0)" },
    .{ .name = "TF_FLASHNEXT_SPLIT_DENSE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_SHARD_HEAD", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_FUSED_SPLIT", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_ATTN_LANES", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_WARM_AHEAD", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_TABLE_WARM", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_GATHER_EARLY", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (1: one pooled n-gram gather a shared pass; default 0)" },
    .{ .name = "TF_FLASHNEXT_PROFILE", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_VERIFY_HOST_LOGITS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_FLASHNEXT_PREFILL_MTP_LEAN", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; 1 keeps only MTP KV/indexer caches during prefill)" },
    .{ .name = "TF_FLASHNEXT_DRAFTS", .scope = .flashnext, .kind = .size, .forms = "a whole draft count from 0 to the native size maximum (default 6; clamped to 1 through 15)" },
    .{ .name = "TF_FLASHNEXT_DRAFTS_GREEDY", .scope = .flashnext, .kind = .size, .forms = "a whole draft count from 0 to the native size maximum (default 8; clamped to 1 through 15)" },
    .{ .name = "TF_FLASHNEXT_GREEDY_WIDE", .scope = .flashnext, .kind = .size, .forms = "a whole round width from 0 to the native size maximum (default 4)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default the shared round's rows; capped by them)" },
    .{ .name = "TF_FLASHNEXT_WINDOW_CHECK", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (1 runs the boot copy-window self-check; default 0)" },
    .{ .name = "TF_FLASHNEXT_READOUT_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)" },
    .{ .name = "TF_FLASHNEXT_CHUNK", .scope = .flashnext, .kind = .size, .min = 1, .max = 16384, .forms = "whole prompt rows a pass, 1 to 16384 (default 3072)" },
    .{ .name = "TF_FLASHNEXT_CHUNK_SOLO", .scope = .flashnext, .kind = .size, .max = 16384, .forms = "whole prompt rows a pass with no stream decoding, TF_FLASHNEXT_CHUNK to 16384 (unset: 8192 alone at --parallel 1, else off)" },
    .{ .name = "TF_FLASHNEXT_FACT_ROWS", .scope = .flashnext, .kind = .size, .forms = "a whole row count from 0 to the native size maximum (default 64; 0 never takes the tiles)" },
    .{ .name = "TF_FLASHNEXT_KV_PAGE_TEST", .scope = .flashnext, .kind = .size, .forms = "a page size the kernels take, whole blocks of the indexer's ratio up to the window (unset: off)" },
    .{ .name = "TF_FLASHNEXT_CONFIDENCE", .scope = .flashnext, .kind = .signed_real, .forms = "a finite number (default -0.4)" },
    .{ .name = "TF_FLASHNEXT_PROMPT", .scope = .flashnext, .kind = .word, .words = &.{"rows"}, .forms = "rows for the rows path (unset or blank keeps the plain path)" },
    .{ .name = "TENSORFOLD_API_KEY", .scope = .chat, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "API keys split by commas, without control characters (checked here by tensorfold chat --url)" },
    .{ .name = "HF_TOKEN", .scope = .hub, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "a Hugging Face token without control characters (pull only)" },
    .{ .name = "HUGGING_FACE_HUB_TOKEN", .scope = .hub, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "a Hugging Face token without control characters (pull only)" },
    .{ .name = "HF_TOKEN_PATH", .scope = .hub, .kind = .path, .forms = "a path without control characters to the Hugging Face token file (pull only)" },
    .{ .name = "TF_FLASHNEXT_DRAFT_HEAD", .scope = .flashnext, .kind = .word, .words = &.{ "bf16", "affine4" }, .forms = "bf16 or affine4 (unset or blank keeps affine4, a bf16 language head's draft rows as 4-bit groups of 32; bf16 keeps the rows as stored)" },
    // Family rank and prompt settings below are read through their own family's startup scope.
    .{ .name = "TF_GLM_INDEX_CUDA", .scope = .glm, .kind = .word, .words = &.{ "1", "0", "scores" }, .forms = "1 (both kernels), 0 (neither) or scores (scores only; unset or blank is both)" },
    .{ .name = "TF_GLM_KV_HOST_GIB", .scope = .glm, .kind = .real, .forms = "a finite GiB amount of at least 0 (unset or blank uses one full window and 16 rows a page)" },
    .{ .name = "TF_GLM_INDEX_SPLIT", .scope = .glm, .kind = .u32, .forms = "a whole prompt position from 0 to 4294967295 (split from that position; 0 never splits; default 2048)" },
    .{ .name = "FZ_BATCH_MTP_CHAIN", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 chains a batch's MTP drafts; default 0)" },
    .{ .name = "FZ_BATCH_MTP_SERIAL", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 gives each stream its own draft buffers; default 0)" },
    .{ .name = "FZ_VERIFY_OVERLAP", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (0 verifies on a serial encoder; default 1)" },
    .{ .name = "FZ_SETTLE_SYNC", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (set drops the cross-round fence; default unset)" },
    .{ .name = "TF_FLASHNEXT_TEMPERATURE", .scope = .flashnext, .kind = .signed_real, .forms = "a finite sampling temperature (default 1)" },
    .{ .name = "TF_FLASHNEXT_TOP_P", .scope = .flashnext, .kind = .signed_real, .forms = "a finite nucleus probability (default 0.95)" },
    .{ .name = "TF_FLASHNEXT_TOP_K", .scope = .flashnext, .kind = .u32, .forms = "a whole top-k count from 0 to 4294967295 (default 20)" },
    .{ .name = "TF_FLASHNEXT_REPEAT", .scope = .flashnext, .kind = .size, .forms = "a whole decode repeat count (default 1)" },
    .{ .name = "TF_FLASHNEXT_SEED", .scope = .flashnext, .kind = .u64, .blank_default = false, .forms = "a whole unsigned 64-bit sampling seed (unset keeps sampling off)" },
};

pub const rules = stock_rules ++ @import("environment_safe_rules.zig").rules ++ @import("environment_dsv41_rules.zig").rules ++ @import("environment_inkling2_rules.zig").rules(Rule);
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
    if (std.mem.trim(u8, raw orelse return null, " \t\r\n").len == 0) return if (r.blank_default) null else error.InvalidEnvironment;
    const text = std.mem.trim(u8, raw.?, r.trim);
    if (r.first_digit and (text[0] < '0' or text[0] > '9')) return error.InvalidEnvironment;
    if (r.kind == .word) {
        for (r.words, 0..) |v, i| if (if (r.ignore_case) std.ascii.eqlIgnoreCase(text, v) else std.mem.eql(u8, text, v)) return i;
        return error.InvalidEnvironment;
    }
    // "auto" travels as 0: the caller reads it back through `parallel`, never the raw number
    if (r.kind == .parallel) {
        if (std.ascii.eqlIgnoreCase(text, "auto")) return 0;
        const n = std.fmt.parseInt(u64, text, 10) catch return error.InvalidEnvironment;
        if (n < r.min or n > r.max) return error.InvalidEnvironment;
        return n;
    }
    if (r.kind == .toggle) return toggle(r, text) orelse error.InvalidEnvironment;
    if (r.kind == .names) return try nameCount(r, text);
    if (r.kind == .pairs) return try pairCount(r, text);
    // a path travels as 0, its text read by `path`; the file itself is its reader's to check
    if (r.kind == .path) return if (for (text) |ch| {
        if (ch < 0x20 or ch == 0x7f) break true;
    } else false) error.InvalidEnvironment else 0;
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
    if (n > max or n < r.min or n > r.max) return error.InvalidEnvironment;
    if (r.only.len > 0 and std.mem.indexOfScalar(u64, r.only, n) == null) return error.InvalidEnvironment;
    if (n % r.multiple != 0) return error.InvalidEnvironment;
    if ((r.kind == .positive or r.kind == .segments or r.kind == .mib) and n == 0) return error.InvalidEnvironment;
    if (r.kind == .mib and n > std.math.maxInt(usize) / (1 << 20)) return error.InvalidEnvironment;
    if (r.kind == .prompt and (n < 128 or n > 2048 or n % 16 != 0)) return error.InvalidEnvironment;
    if (std.mem.eql(u8, name, "TF_ROCE_GID_INDEX") and n > std.math.maxInt(c_int)) return error.InvalidEnvironment;
    return n;
}

/// A comma-separated list's nonblank entries, from one to the row's `max`, without control characters: their count.
fn nameCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |w| n += @intFromBool(std.mem.trim(u8, w, " ").len != 0);
    return if (n == 0 or n > r.max) error.InvalidEnvironment else n;
}

/// A comma-separated `a:b` list's shape: one to `max` entries, each a colon between nonblank sides.
fn pairCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |w| {
        n += 1;
        const at = std.mem.indexOfScalar(u8, w, ':') orelse return error.InvalidEnvironment;
        if (std.mem.indexOfScalarPos(u8, w, at + 1, ':') != null) return error.InvalidEnvironment;
        if (std.mem.trim(u8, w[0..at], " ").len == 0 or std.mem.trim(u8, w[at + 1 ..], " ").len == 0) return error.InvalidEnvironment;
    }
    return if (n > r.max) error.InvalidEnvironment else n;
}

/// A switch: 0 or 1, or the word forms older readers took, in any case; 0 is off.
fn toggle(r: Rule, text: []const u8) ?u64 {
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
    std.debug.assert(isReal(rule(name).kind) == (@typeInfo(Plain(T)) == .float) and rule(name).kind != .range and rule(name).kind != .path);
    return decode(T, (try checked(name, raw)) orelse return default);
}

fn Plain(comptime T: type) type {
    return if (@typeInfo(T) == .optional) @typeInfo(T).optional.child else T;
}

fn decode(comptime T: type, n: u64) T {
    return switch (@typeInfo(T)) {
        .optional => |o| decode(o.child, n),
        .bool => n != 0,
        .float => @floatCast(@as(f64, @bitCast(n))),
        else => @intCast(n),
    };
}

pub fn read(comptime T: type, name: [:0]const u8, default: T) Error!T {
    return value(T, name, sys.getenv(name), default);
}

/// A `.range` setting's lo and hi, or null when unset or blank.
pub fn range(name: [:0]const u8, raw: ?[]const u8) Error!?[2]u32 {
    const n = (try checked(name, raw)) orelse return null;
    return .{ @intCast(n >> 32), @truncate(n) };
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

/// A `.path` setting from the process environment, or null when unset or blank; a refusal is logged without its text.
pub fn readPath(name: [:0]const u8) Error!?[]const u8 {
    std.debug.assert(rule(name).kind == .path);
    const raw = sys.getenv(name);
    _ = (try checked(name, raw)) orelse return null;
    return std.mem.trim(u8, raw.?, rule(name).trim);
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

pub const Process = struct {
    pub fn get(_: Process, name: [:0]const u8) ?[]const u8 {
        return sys.getenv(name);
    }
};

test {
    _ = .{ @import("environment_test.zig"), @import("environment_flashnext_test.zig") };
    _ = .{ @import("environment_kv_test.zig"), @import("environment_kolibri_test.zig") };
    _ = .{ @import("environment_prefill_test.zig"), @import("environment_inkling2_test.zig") };
}
