//! Weight-only projections, scalar and wide, reserve 128 threads on Metal; CUDA nvcc 13.0 is measured only on sm_121.
const std = @import("std");
const registry = @import("registry.zig");
const receipts = @import("measurements/qwen4_130_sm121.zig");
const limits = @import("limits.zig");
const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
pub const cuda = blk: {
    var records: [suffixes.len + 8]registry.CudaRecord = undefined;
    for (suffixes, 0..) |suffix, i| {
        const symbol = "tf_qwen4_projection" ++ suffix;
        records[i] = .{ .launch = .{ .name = "qwen4_projection " ++ symbol, .symbol = symbol, .image = "qwen4_projection", .threads = 128 }, .usage = receipts.usage("qwen4_projection " ++ symbol), .later_pending = true };
    }
    records[suffixes.len] = .{ .launch = .{ .name = "qwen4_gdn qwen4_gdn_chain", .symbol = "qwen4_gdn_chain", .image = "qwen4_gdn", .threads = 1024 }, .usage = receipts.usage("qwen4_gdn qwen4_gdn_chain"), .later_pending = true };
    const upmix = "tf_qwen4_hcn_upmix_k256";
    records[suffixes.len + 1] = .{ .launch = .{ .name = "qwen4_projection " ++ upmix, .symbol = upmix, .image = "qwen4_projection", .threads = 256 }, .usage = receipts.usage("qwen4_projection " ++ upmix), .later_pending = true };
    const upmix_raw = "tf_qwen4_hcn_upmix_k256_raw";
    records[suffixes.len + 2] = .{ .launch = .{ .name = "qwen4_projection " ++ upmix_raw, .symbol = upmix_raw, .image = "qwen4_projection", .threads = 256 }, .usage = receipts.usage("qwen4_projection " ++ upmix_raw), .later_pending = true };
    const downact = "tf_qwen4_hcn_downact_k256";
    records[suffixes.len + 3] = .{ .launch = .{ .name = "qwen4_hc " ++ downact, .symbol = downact, .image = "qwen4_hc", .threads = 256 }, .usage = receipts.usage("qwen4_hc " ++ downact), .later_pending = true };
    const downact_bad = "tf_qwen4_hcn_downact_k256_bad_sums";
    records[suffixes.len + 4] = .{ .launch = .{ .name = "qwen4_hc " ++ downact_bad, .symbol = downact_bad, .image = "qwen4_hc", .threads = 256 }, .usage = receipts.usage("qwen4_hc " ++ downact_bad), .later_pending = true };
    const downinj = "tf_qwen4_hcn_down_inject_k256";
    records[suffixes.len + 5] = .{ .launch = .{ .name = "qwen4_hc " ++ downinj, .symbol = downinj, .image = "qwen4_hc", .threads = 256 }, .usage = receipts.usage("qwen4_hc " ++ downinj), .later_pending = true };
    const downinj_bad = "tf_qwen4_hcn_down_inject_k256_bad_sums";
    records[suffixes.len + 6] = .{ .launch = .{ .name = "qwen4_hc " ++ downinj_bad, .symbol = downinj_bad, .image = "qwen4_hc", .threads = 256 }, .usage = receipts.usage("qwen4_hc " ++ downinj_bad), .later_pending = true };
    var dense = registry.none;
    for (limits.sms, 0..) |sm, i| if (sm.sm == 121) {
        dense[i] = .{ .regs = 255, .static = 49152, .bound = 256 };
    };
    records[suffixes.len + 7] = .{
        .launch = .{ .name = "q4wide_dense tf_q4wide_dense", .symbol = "tf_q4wide_dense", .image = "q4wide_dense", .threads = 256, .min_sm = 80 },
        .usage = dense,
        .later_pending = true,
    };
    break :blk records;
};
pub const metal = blk: {
    var records: [2 * suffixes.len + 8]limits.MetalLaunch = undefined;
    for (suffixes, 0..) |suffix, i| {
        records[i] = .{ .name = "weight-only tf_weight_only_projection" ++ suffix, .threads = 128, .tg_memory = 0, .reserved = 128 };
        records[suffixes.len + i] = .{ .name = "weight-only-wide tf_weight_only_wide" ++ suffix, .threads = 128, .tg_memory = 0, .reserved = 128 };
    }
    // TF_WO_SPLIT's kernels and controls: 256 threads; split's part[4096], the tiles' xs and ws, the parts sum none.
    const tiles = 1024 * 16 + 1024 * 8;
    for ([_][]const u8{ "", "_bad_groups" }, 0..) |suffix, i| {
        const at = 2 * suffixes.len + 4 * i;
        records[at] = .{ .name = "weight-only tf_weight_only_split" ++ suffix, .threads = 256, .tg_memory = 4096 * 4, .reserved = 256 };
        records[at + 1] = .{ .name = "weight-only tf_weight_only_tile" ++ suffix, .threads = 256, .tg_memory = tiles, .reserved = 256 };
        records[at + 2] = .{ .name = "weight-only tf_weight_only_tile_parts" ++ suffix, .threads = 256, .tg_memory = tiles, .reserved = 256 };
        records[at + 3] = .{ .name = "weight-only tf_weight_only_parts_sum" ++ suffix, .threads = 256, .tg_memory = 0, .reserved = 256 };
    }
    break :blk records;
};
test "weight-only limits: unmeasured CUDA compiles never count as a pass" {
    for (cuda) |record| {
        try std.testing.expectEqual(limits.sms.len - 1, try registry.checkCuda(std.testing.allocator, &.{record}, true));
        var missing = record;
        missing.usage = registry.none;
        try std.testing.expectEqual(limits.sms.len, try registry.checkCuda(std.testing.allocator, &.{missing}, true));
    }
    try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &metal, false));
}
