const std = @import("std");
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_EXL3_MTP_RESIDENT", .scope = .flashnext, .also = .cuda, .kind = .flag, .forms = "0 or 1 (1 keeps the EXL3 MTP experts on device)" },
    .{ .name = "TF_FLASHNEXT_CACHE_TELEMETRY", .scope = .flashnext, .also = .cuda, .kind = .flag, .forms = "0 or 1 (1 logs EXL3-CACHE expert-cache counters, with a sync at each boundary)" },
    .{ .name = "TF_FLASHNEXT_EXL3_LAYER_TELEMETRY", .scope = .flashnext, .also = .cuda, .kind = .flag, .forms = "0 or 1 (1 adds per-layer counters when TF_FLASHNEXT_CACHE_TELEMETRY is 1)" },
    .{ .name = "TF_FLASHNEXT_SNAP_HOST", .scope = .flashnext, .also = .cuda, .kind = .flag, .forms = "0 or 1 (kept prompt-cache states in pinned host memory, with TF_FLASHNEXT_EXL3_FULL_PACK=1 only; unset: 1 above 32768 tokens of context)" },
    .{ .name = "TF_FLASHNEXT_EXL3_ARCH", .scope = .flashnext, .also = .cuda, .kind = .word, .words = &.{"unqualified"}, .forms = "unqualified (serves an EXL3 pack on a device that is not sm_120, without a claim)" },
    .{ .name = "TF_FLASHNEXT_EXL3_LINE_DELTAS", .scope = .flashnext, .also = .cuda, .kind = .path, .forms = "POOL:+N,POOL:-N entries without control characters that move expert lines between decoder pools, as many added as removed" },
    .{ .name = "TF_FLASHNEXT_EXL3_PROFILE_SIZING", .scope = .flashnext, .also = .cuda, .kind = .flag, .forms = "0 or 1 (1 sizes the expert pools from the stored profile)" },
    .{ .name = "TF_FLASHNEXT_EXL3_STREAMS", .scope = .flashnext, .also = .cuda, .kind = .size, .min = 1, .forms = "a positive whole stream count the expert pools leave room for (default 1; --parallel wins)" },
    .{ .name = "TF_FLASHNEXT_EXPERT_LINES", .scope = .flashnext, .also = .cuda, .kind = .size, .forms = "a whole count of expert lines a layer keeps on the device (the pool refuses fewer than 10)" },
    .{ .name = "TF_FLASHNEXT_EXPERT_RESERVE_MB", .scope = .flashnext, .also = .cuda, .kind = .u64, .max = std.math.maxInt(u64) >> 20, .forms = "a whole MiB count from 0 to 17592186044415 left free after the expert pools" },
    .{ .name = "TF_FLASHNEXT_PLE_READ", .scope = .flashnext, .also = .cuda, .kind = .word, .words = &.{ "map", "pread" }, .forms = "map or pread (default map; pread reads the n-gram rows by positional read)" },
    .{ .name = "TF_FLASHNEXT_EXL3_PROFILE_DIR", .scope = .flashnext, .also = .cuda, .kind = .path, .forms = "a directory path without control characters where expert-use profiles persist" },
    .{ .name = "TF_FLASHNEXT_EXL3_ROUTED", .scope = .flashnext, .also = .cuda, .kind = .word, .words = &.{ "host", "device" }, .forms = "host or device (default host; device keeps every routed expert on the device)" },
    .{ .name = "TF_FLASHNEXT_SHARED_DRAFTS", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_FLASHNEXT_EXL3_FULL_PACK", .scope = .flashnext, .kind = .flag, .forms = "0 or 1 (default 0; select the full-pack EXL3 loader and its opt-in execution paths)" },
};
