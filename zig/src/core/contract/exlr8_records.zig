//! EXLR8 v4 launch geometry. Compiler-specific register and pipeline limits remain unmeasured.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const R = registry.CudaRecord;
fn cudaRecord(comptime image: []const u8, comptime symbol: []const u8, threads: u32) R {
    return .{ .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads }, .usage = registry.none, .later_pending = true };
}
fn metalRecord(comptime symbol: []const u8, threads: u32, shared: u32, adapts: bool) limits.MetalLaunch {
    return .{ .name = "EXLR8 " ++ symbol, .threads = threads, .tg_memory = shared, .adapts = adapts };
}
const capacities = [_]u32{ 1, 2, 4, 8, 16 };
const splits = [_][2]u32{ .{ 1, 2 }, .{ 1, 4 }, .{ 2, 2 }, .{ 2, 4 }, .{ 4, 2 } };
pub const cuda = blk: {
    var result: [16]R = undefined;
    for (capacities, 0..) |rows, i| {
        result[i] = cudaRecord("exlr8", std.fmt.comptimePrint("tf_exlr8_project_{d}", .{rows}), 256);
        result[i + 5] = cudaRecord("exlr8_dense", std.fmt.comptimePrint("tf_exlr8_dense_{d}", .{rows}), 256);
    }
    for (splits, 0..) |split, i| result[i + 10] = cudaRecord("exlr8", std.fmt.comptimePrint("tf_exlr8_split_{d}_{d}", .{ split[0], split[1] }), 256 * split[1]);
    result[15] = cudaRecord("exlr8_dense", "tf_exlr8_dense_decode", 32);
    break :blk result;
};
pub const metal = blk: {
    var result: [21]limits.MetalLaunch = undefined;
    for (capacities, 0..) |rows, i| {
        result[i] = metalRecord(std.fmt.comptimePrint("tf_exlr8_project_{d}", .{rows}), 256, rows * 128 * 8, false);
        result[i + 5] = metalRecord(std.fmt.comptimePrint("tf_exlr8_dense_{d}", .{rows}), 256, rows * 128 * 4, false);
    }
    for (splits, 0..) |split, i| result[i + 10] = metalRecord(std.fmt.comptimePrint("tf_exlr8_split_{d}_{d}", .{ split[0], split[1] }), 256 * split[1], split[0] * (640 * split[1] - 384) * 4, true);
    result[15] = metalRecord("tf_exlr8_dense_decode", 32, 0, false);
    result[16] = metalRecord("tf_exlr8_prompt", 256, 31232, false);
    result[17] = metalRecord("tf_exlr8_dense_prompt", 64, 10240, false);
    for ([_]u32{ 1, 2, 4 }, 0..) |rows, i| result[18 + i] = metalRecord(std.fmt.comptimePrint("tf_exlr8_dense_narrow_{d}", .{rows}), 256, rows * 128 * 4, false);
    break :blk result;
};
test "EXLR8 launch geometry retains all capacities and splits, without invented compiler measurements" {
    try std.testing.expectEqual(@as(usize, 16), cuda.len);
    for (cuda) |record| for (record.usage) |usage| try std.testing.expectEqual(@as(u32, 0), usage.regs);
    for (metal) |record| try std.testing.expect(record.tg_memory <= 32768 and record.threads <= 1024);
}
