//! Fast projection launches; native compiler usage receipts have not been supplied.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
pub const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
/// weight_only.zig's FastKind and ArgmaxKind by name; that file is the engine module's, so a host test pins them.
pub const fast_kinds = [_][]const u8{
    "bf16_k512_m1_n2", "bf16_k512_m1",  "bf16_k512_m2",
    "bf16_k512_m4",    "bf16_k512_m8",  "bf16_k512_m16",
    "bf16_k256_m1",    "bf16_k256_m2",  "bf16_k256_m4",
    "bf16_k256_m8",    "bf16_k256_m16", "bf16_gen_m1",
    "bf16_gen_m4",     "fp8_m1",        "fp8_m4",
    "nvfp4_m1",        "nvfp4_m4",      "mlx4_m1",
    "mlx4_m4",         "mlx8_m1",       "mlx8_m4",
};
pub const argmax_kinds = [_][]const u8{ "m1", "m2", "m4", "m8", "m16" };
const count = fast_kinds.len * suffixes.len + argmax_kinds.len + 1;
pub const cuda = blk: {
    @setEvalBranchQuota(20000);
    var records: [count]registry.CudaRecord = undefined;
    var i = 0;
    for (suffixes) |suffix| for (fast_kinds) |kind| {
        const symbol = "tf_qwen4_fast_" ++ kind ++ suffix;
        records[i] = .{ .launch = .{ .name = "qwen4_projection " ++ symbol, .symbol = symbol, .image = "qwen4_projection", .threads = 128 }, .usage = registry.none, .later_pending = true };
        i += 1;
    };
    for (argmax_kinds) |kind| {
        const symbol = "tf_qwen4_bf16_argmax_part_" ++ kind;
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
    for (suffixes) |suffix| for (fast_kinds) |kind| {
        const name = "weight-only tf_wo_fast_" ++ kind ++ suffix;
        records[i] = .{ .name = name, .threads = 128, .tg_memory = 0, .reserved = 128 };
        i += 1;
    };
    for (argmax_kinds, [_]u32{ 1, 2, 4, 8, 16 }) |kind, rm| {
        const name = "weight-only tf_wo_bf16_argmax_part_" ++ kind;
        records[i] = .{ .name = name, .threads = 128, .tg_memory = 32 * rm, .reserved = 128 };
        i += 1;
    }
    records[i] = .{ .name = "weight-only tf_wo_bf16_argmax_join", .threads = 128, .tg_memory = 32, .reserved = 128 };
    break :blk records;
};
test "weight-only fast limits: absent compiler receipts stay missing" {
    for (cuda) |record| try std.testing.expectEqual(limits.sms.len, try registry.checkCuda(std.testing.allocator, &.{record}, true));
    try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &metal, false));
}
