//! Fast projection launches; native compiler usage receipts have not been supplied.
const std = @import("std");
const wo = @import("../weight_only.zig");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
const count = wo.fast_kind_count * suffixes.len + wo.argmax_kind_count + 1;
pub const cuda = blk: {
    @setEvalBranchQuota(20000);
    var records: [count]registry.CudaRecord = undefined;
    var i = 0;
    for (suffixes) |suffix| for (std.enums.values(wo.FastKind)) |kind| {
        const symbol = "tf_qwen4_fast_" ++ @tagName(kind) ++ suffix;
        records[i] = .{ .launch = .{ .name = "qwen4_projection " ++ symbol, .symbol = symbol, .image = "qwen4_projection", .threads = 128 }, .usage = registry.none, .later_pending = true };
        i += 1;
    };
    for (std.enums.values(wo.ArgmaxKind)) |kind| {
        const symbol = "tf_qwen4_bf16_argmax_part_" ++ @tagName(kind);
        records[i] = .{ .launch = .{ .name = "qwen4_projection " ++ symbol, .symbol = symbol, .image = "qwen4_projection", .threads = 128 }, .usage = registry.none, .later_pending = true };
        i += 1;
    }
    const symbol = "tf_qwen4_bf16_argmax_join";
    records[i] = .{ .launch = .{ .name = "qwen4_projection " ++ symbol, .symbol = symbol, .image = "qwen4_projection", .threads = 128 }, .usage = registry.none, .later_pending = true };
    break :blk records;
};
pub const metal = blk: {
    @setEvalBranchQuota(20000);
    var records: [count]limits.MetalLaunch = undefined;
    var i = 0;
    for (suffixes) |suffix| for (std.enums.values(wo.FastKind)) |kind| {
        records[i] = .{ .name = "weight-only tf_wo_fast_" ++ @tagName(kind) ++ suffix, .threads = 128, .tg_memory = 0, .reserved = 128 };
        i += 1;
    };
    for (std.enums.values(wo.ArgmaxKind), [_]u32{ 1, 2, 4, 8, 16 }) |kind, rm| {
        records[i] = .{ .name = "weight-only tf_wo_bf16_argmax_part_" ++ @tagName(kind), .threads = 128, .tg_memory = 32 * rm, .reserved = 128 };
        i += 1;
    }
    records[i] = .{ .name = "weight-only tf_wo_bf16_argmax_join", .threads = 128, .tg_memory = 32, .reserved = 128 };
    break :blk records;
};
test "weight-only fast limits: absent compiler receipts stay missing" {
    for (cuda) |record| try std.testing.expectEqual(limits.sms.len, try registry.checkCuda(std.testing.allocator, &.{record}, true));
    try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &metal, false));
}
