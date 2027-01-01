//! Canonical served launch choices in the TP bootstrap agreement, before ranks enter different schedules.
const std = @import("std");
const pk = @import("serve_knobs.zig");
const environment = @import("sys").environment;

/// Preserve the existing digest with default choices; explicit off and aliases resolve like the served readers.
pub fn append(a: std.mem.Allocator, previous: []const u8, get: pk.Get) ![]const u8 {
    const branches = try environment.value(bool, "TF_DSV41_BRANCHES", get("TF_DSV41_BRANCHES"), false);
    const draft_full_markov = try environment.value(bool, "TF_DSV41_DRAFT_FULL_MARKOV", get("TF_DSV41_DRAFT_FULL_MARKOV"), false);
    const Entry = struct { name: []const u8, value: i64, default: i64 = 0 };
    const entries = [_]Entry{
        .{ .name = "TF_DSV41_PF_4K", .value = if (get("TF_DSV41_PF_4K") != null) @intFromBool(try pk.pf4k(get)) else -1, .default = -1 },
        .{ .name = "TF_DSV41_PREFILL_ROWS", .value = (try pk.prefillRows(get)) orelse 0 },
        .{ .name = "TF_DSV41_PF_OVERLAP", .value = try pk.pfOverlap(get) },
        .{ .name = "TF_DSV41_PF_OVERLAP_SITE", .value = @intFromBool(try pk.pfOverlapSite(get)) },
        .{ .name = "TF_DSV41_PF_TBO", .value = @intFromBool(try pk.pfTbo(get)) },
        .{ .name = "TF_DSV41_BRANCHES", .value = @intFromBool(branches) },
        .{ .name = "TF_DSV41_MHC_SITE_ROWS", .value = try pk.mhcSiteRows(get) },
        .{ .name = "TF_DSV41_STREAM_RB", .value = try pk.streamRb(get) },
        .{ .name = "TF_DSV41_KV_NORM_STORE", .value = @intFromBool(try pk.kvNormStore(get)) },
        .{ .name = "TF_DSV41_ROUTER_GROUP_ROT", .value = @intFromBool(try pk.routerGroupRot(get)) },
        .{ .name = "TF_DSV41_R1", .value = @intFromBool(try pk.r1(get)) },
        .{ .name = "TF_DSV41_X3LD_EPI", .value = @intFromBool(try pk.x3ldEpi(get)) },
        .{ .name = "TF_DSV41_CUDA_FUSE_DEC", .value = @intFromBool(try pk.cudaFuseDec(get)) },
        .{ .name = "TF_DSV41_INDEX_BOUND", .value = @intFromBool(try pk.indexBound(get)) },
        .{ .name = "TF_DSV41_MHC_PFDEC", .value = try pk.mhcPfRows(get) },
        .{ .name = "TF_DSV41_DRAFT_FULL_MARKOV", .value = @intFromBool(draft_full_markov) },
    };
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try out.writer.writeAll(previous);
    for (entries) |entry| if (entry.value != entry.default) {
        try out.writer.print("{s}{s}={d}", .{ if (out.written().len == 0) "" else ";", entry.name, entry.value });
    };
    return out.toOwnedSlice();
}
