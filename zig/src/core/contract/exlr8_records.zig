//! EXLR8 v4 launch geometry. Metal M1/M2 pipeline limits are measured; CUDA register use remains unmeasured.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const R = registry.CudaRecord;
fn cudaRecord(comptime image: []const u8, comptime symbol: []const u8, threads: u32) R {
    return .{ .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads }, .usage = registry.none, .later_pending = true };
}
/// Threads an M1 and an M2 pipeline take (the same for both here), as metal-tt compiles it (contract --offline).
fn metalRecord(comptime symbol: []const u8, threads: u32, shared: u32, m12: u32) limits.MetalLaunch {
    return .{ .name = "EXLR8 " ++ symbol, .threads = threads, .tg_memory = shared, .m1 = m12, .m2 = m12 };
}
const project_m12 = [_]u32{ 704, 640, 576, 448 };
const dense_m12 = [_]u32{ 576, 576, 512, 448, 576 };
const narrow_m12 = [_]u32{ 640, 576, 576 };
/// Threadgroup bytes of a dense or narrow kernel's `xs` in exlr8_dense.metal: 512 floats a row up to 8 rows, then 256.
pub fn denseShared(rows: u32) u32 {
    return (if (rows <= 8) rows * 512 else rows * 256) * 4;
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
        const project = std.fmt.comptimePrint("tf_exlr8_project_{d}", .{rows});
        // 16 rows: a plain M1/M2 build matches no thread count, so the source reserves its 256 threads.
        result[i] = if (rows == 16)
            .{ .name = "EXLR8 " ++ project, .threads = 256, .tg_memory = rows * 128 * 8, .reserved = 256 }
        else
            metalRecord(project, 256, rows * 128 * 8, project_m12[i]);
        const dense = std.fmt.comptimePrint("tf_exlr8_dense_{d}", .{rows});
        result[i + 5] = metalRecord(dense, 256, denseShared(rows), dense_m12[i]);
    }
    for (splits, 0..) |split, i| {
        const symbol = std.fmt.comptimePrint("tf_exlr8_split_{d}_{d}", .{ split[0], split[1] });
        const shared = split[0] * (640 * split[1] - 384) * 4;
        result[i + 10] = .{
            .name = "EXLR8 " ++ symbol,
            .threads = 256 * split[1],
            .tg_memory = shared,
            .adapts = true,
        };
    }
    result[15] = metalRecord("tf_exlr8_dense_decode", 32, 0, 1024);
    // Tensor-unit (Metal 4) kernels: Xcode cannot build them for M1/M2 ahead of time.
    result[16] = .{ .name = "EXLR8 tf_exlr8_prompt", .threads = 256, .tg_memory = 31232, .offline = false };
    result[17] = .{ .name = "EXLR8 tf_exlr8_dense_prompt", .threads = 64, .tg_memory = 10240, .offline = false };
    for ([_]u32{ 1, 2, 4 }, 0..) |rows, i| {
        const narrow = std.fmt.comptimePrint("tf_exlr8_dense_narrow_{d}", .{rows});
        result[18 + i] = metalRecord(narrow, 256, denseShared(rows), narrow_m12[i]);
    }
    break :blk result;
};
test "EXLR8 launch geometry retains all capacities and splits, without invented CUDA register counts" {
    try std.testing.expectEqual(@as(usize, 16), cuda.len);
    for (cuda) |record| for (record.usage) |usage| try std.testing.expectEqual(@as(u32, 0), usage.regs);
    for (metal) |record| try std.testing.expect(record.tg_memory <= 32768 and record.threads <= 1024);
}
test "every EXLR8 Metal launch fits M1 and M2" {
    // A recorded limit, its reserved threads, groups sized to the pipeline, or tensor units (no M1/M2 build at all).
    for (metal) |record| {
        const recorded = record.m1 >= record.threads and record.m2 >= record.threads;
        const tensor_units = !record.offline and record.threads <= 256;
        try std.testing.expect(recorded or record.reserved >= record.threads or record.adapts or tensor_units);
    }
}
