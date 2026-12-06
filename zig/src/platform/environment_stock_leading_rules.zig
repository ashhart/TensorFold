//! Leading stock settings, kept in registry order.
const std = @import("std");
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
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
};
