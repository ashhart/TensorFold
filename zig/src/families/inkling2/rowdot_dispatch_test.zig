//! The real rowdot dispatcher on a recording driver: thresholds, independent base alignment, geometry and ABI.
const std = @import("std");
const cuda = @import("cuda");
const ops = @import("ops.zig");

const Fake = struct {
    var function: usize = 0;
    var grid: [3]u32 = undefined;
    var block: [3]u32 = undefined;
    var args: [8]u64 = undefined;
    var shared_bytes: c_uint = 0;
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, stream: cuda.abi.Stream, params: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) i32 {
        shared_bytes = shared;
        _ = stream;
        _ = extra;
        function = @intFromPtr(f);
        grid = .{ gx, gy, gz };
        block = .{ bx, by, bz };
        for (0..8) |i| args[i] = if (i < 3) @as(*align(1) const u64, @ptrCast(params.?[i])).* else if (i < 7 or function == 15) @as(*align(1) const u32, @ptrCast(params.?[i])).* else 0;
        return 0;
    }
};

test "rowdot dispatch keeps decode and unsupported staging shapes on their original kernels" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var k: ops.Kernels = undefined;
    k.prompt_64x16 = .{ .d = &d, .handle = @ptrFromInt(16) };
    k.prompt_64x16_served = true;
    k.rowdot = .{ .d = &d, .handle = @ptrFromInt(11) };
    k.rowdot_tiles = .{ .d = &d, .handle = @ptrFromInt(12) };
    k.rowdot_tiles_bf16 = .{ .d = &d, .handle = @ptrFromInt(13) };
    k.rowdot_tiles_bf16_reference = .{ .d = &d, .handle = @ptrFromInt(14) };
    k.rowdot_stream = .{ .d = &d, .handle = @ptrFromInt(15) };
    k.rowdot_rows16 = .{ .d = &d, .handle = @ptrFromInt(23) };
    k.rowdot_rows16_bf16 = .{ .d = &d, .handle = @ptrFromInt(26) };
    // tile: 0 keeps tf_ink2_rowdot, 32 takes the 32-row tiles, 16 the staged decode tile.
    const Case = struct { rows: usize, outs: usize = 384, cols: usize = 2304, x: u64 = 0x1000, w: u64 = 0x2000, bf16: bool = true, symbol: usize, tile: usize };
    const cases = [_]Case{
        .{ .rows = 1, .symbol = 11, .tile = 0 },                                          .{ .rows = 8, .symbol = 11, .tile = 0 },
        .{ .rows = 16, .symbol = 11, .tile = 0 },                                         .{ .rows = 128, .symbol = 11, .tile = 0 },
        .{ .rows = 129, .symbol = 13, .tile = 32 },                                       .{ .rows = 2048, .symbol = 13, .tile = 32 },
        .{ .rows = 159, .outs = 33, .cols = 256, .symbol = 13, .tile = 32 },              .{ .rows = 129, .outs = 31, .symbol = 11, .tile = 0 },
        .{ .rows = 129, .outs = 32, .symbol = 13, .tile = 32 },                           .{ .rows = 16, .cols = 127, .symbol = 11, .tile = 0 },
        .{ .rows = 129, .cols = 127, .symbol = 11, .tile = 0 },                           .{ .rows = 129, .cols = 129, .symbol = 11, .tile = 0 },
        .{ .rows = 16, .x = 0x1002, .symbol = 11, .tile = 0 },                            .{ .rows = 16, .w = 0x2002, .symbol = 11, .tile = 0 },
        .{ .rows = 129, .x = 0x1002, .symbol = 11, .tile = 0 },                           .{ .rows = 129, .w = 0x2002, .symbol = 11, .tile = 0 },
        .{ .rows = 32, .bf16 = false, .symbol = 12, .tile = 32 },                         .{ .rows = 31, .bf16 = false, .symbol = 11, .tile = 0 },
        .{ .rows = 17, .bf16 = false, .symbol = 11, .tile = 0 },
        // rows 9..16 of an 8 MiB+ weight take the 16-row decode tile
                                 .{ .rows = 9, .outs = 2304, .cols = 2304, .symbol = 26, .tile = 16 },
        .{ .rows = 16, .outs = 2304, .cols = 2304, .symbol = 26, .tile = 16 },            .{ .rows = 16, .outs = 2304, .cols = 2304, .bf16 = false, .symbol = 23, .tile = 16 },
        .{ .rows = 9, .outs = 2304, .cols = 2304, .x = 0x1002, .symbol = 11, .tile = 0 }, .{ .rows = 16, .outs = 2304, .cols = 2312, .symbol = 15, .tile = 0 },
    };
    for ([_][2]usize{ .{ 3072, 2304 }, .{ 2304, 3072 } }) |shape| {
        try ops.rowdot(&k, stream, 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], true, false);
        try std.testing.expectEqual(@as(usize, 16), Fake.function);
        try std.testing.expectEqual([3]u32{ 32, @intCast(shape[0] / 16), 1 }, Fake.grid);
        try ops.rowdot(&k, stream, 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], true, true);
        try std.testing.expectEqual(@as(usize, 13), Fake.function);
    }
    for (cases) |c| for ([_]bool{ false, true }) |sigmoid| {
        try ops.rowdot(&k, stream, c.x, c.w, 0x3000, c.rows, c.outs, c.cols, c.bf16, sigmoid);
        try std.testing.expectEqual(c.symbol, Fake.function);
        try std.testing.expectEqual([3]u32{ if (c.symbol == 15) 128 else 256, 1, 1 }, Fake.block);
        try std.testing.expectEqualSlices(u64, &.{ c.x, c.w, 0x3000 }, Fake.args[0..3]);
        if (c.symbol == 11) {
            try std.testing.expectEqual([3]u32{ @intCast(c.rows), @intCast((c.outs + 7) / 8), 1 }, Fake.grid);
            try std.testing.expectEqualSlices(u64, &.{ c.outs, c.cols, @intFromBool(c.bf16), @intFromBool(sigmoid) }, Fake.args[3..7]);
        } else if (c.symbol == 15) {
            try std.testing.expectEqual([3]u32{ @intCast((c.rows + 7) / 8), @intCast((c.outs + 7) / 8), 1 }, Fake.grid);
            try std.testing.expectEqualSlices(u64, &.{ c.rows, c.outs, c.cols, @intFromBool(c.bf16), @intFromBool(sigmoid) }, Fake.args[3..8]);
        } else {
            try std.testing.expectEqual([3]u32{ @intCast((c.rows + c.tile - 1) / c.tile), @intCast((c.outs + 15) / 16), 1 }, Fake.grid);
            try std.testing.expectEqualSlices(u64, &.{ c.rows, c.outs, c.cols, @intFromBool(sigmoid) }, Fake.args[3..7]);
        }
    };
    // SM121 (DGX Spark GB10): serving dispatches the 64x16 kernel for both served 2048-row prompt shapes
    k.prompt_64x16_served = ops.servesPrompt64x16(121);
    for ([_][2]usize{ .{ 3072, 2304 }, .{ 2304, 3072 } }) |shape| {
        try ops.rowdot(&k, stream, 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], true, false);
        try std.testing.expectEqual(@as(usize, 16), Fake.function);
        try std.testing.expectEqual([3]u32{ 32, @intCast(shape[0] / 16), 1 }, Fake.grid);
        try std.testing.expectEqualSlices(u64, &.{ 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], 0 }, Fake.args[0..7]);
    }
    // non-SM12x (sm_90 here): the image holds the kernel, serving keeps the staged 32x16 kernel and its grid
    k.prompt_64x16_served = ops.servesPrompt64x16(90);
    for ([_][2]usize{ .{ 3072, 2304 }, .{ 2304, 3072 } }) |shape| {
        try ops.rowdot(&k, stream, 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], true, false);
        try std.testing.expectEqual(@as(usize, 13), Fake.function);
        try std.testing.expectEqual([3]u32{ 64, @intCast(shape[0] / 16), 1 }, Fake.grid);
        try std.testing.expectEqualSlices(u64, &.{ 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], 0 }, Fake.args[0..7]);
        // the contract still runs the 64x16 kernel there, so its served shapes are checked, not refused
        const checked = ops.contractKernels(&k);
        try ops.rowdot(&checked, stream, 0x1000, 0x2000, 0x3000, 2048, shape[0], shape[1], true, false);
        try std.testing.expectEqual(@as(usize, 16), Fake.function);
        try std.testing.expectEqual([3]u32{ 32, @intCast(shape[0] / 16), 1 }, Fake.grid);
    }
    k.prompt_64x16 = null; // an image without the kernel: serving and the contract both take the staged kernel
    const bare = ops.contractKernels(&k);
    try ops.rowdot(&bare, stream, 0x1000, 0x2000, 0x3000, 2048, 3072, 2304, true, false);
    try std.testing.expectEqual(@as(usize, 13), Fake.function);
    for ([_]u32{ 80, 86, 89, 90, 100, 110 }) |cap| try std.testing.expect(!ops.servesPrompt64x16(cap));
    try std.testing.expect(ops.servesPrompt64x16(120));
    try std.testing.expect(ops.servesPrompt64x16(121));
}

test "rowdot dispatch streams 8 MiB+ weights, the 16-row tile past a stream block's 8 rows" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var k: ops.Kernels = undefined;
    k.rowdot = .{ .d = &d, .handle = @ptrFromInt(11) };
    k.rowdot_tiles_bf16 = .{ .d = &d, .handle = @ptrFromInt(13) };
    k.rowdot_stream = .{ .d = &d, .handle = @ptrFromInt(15) };
    k.rowdot_rows16_bf16 = .{ .d = &d, .handle = @ptrFromInt(26) };
    k.rowdot_rows16 = .{ .d = &d, .handle = @ptrFromInt(23) };
    const Case = struct { rows: usize, outs: usize = 3072, cols: usize = 2304, x: u64 = 0x1000, w: u64 = 0x2000, bf16: bool = true, symbol: usize = 15 };
    const cases = [_]Case{
        // rows 9..16 of an 8 MiB+ weight take the staged tile; StreamDot keeps the rest
        .{ .rows = 1 },                                              .{ .rows = 8, .outs = 2304, .cols = 3072 },
        .{ .rows = 9, .symbol = 26 },                                .{ .rows = 16, .outs = 2304, .cols = 3072, .symbol = 26 },
        .{ .rows = 9, .outs = 200058, .bf16 = false, .symbol = 23 }, .{ .rows = 128 },
        .{ .rows = 129, .symbol = 13 },                              .{ .rows = 9, .x = 0x1002, .symbol = 11 },
        .{ .rows = 16, .w = 0x2002, .symbol = 11 },                  .{ .rows = 1, .x = 0x1002, .symbol = 11 },
        .{ .rows = 1, .w = 0x2002, .symbol = 11 },                   .{ .rows = 1, .cols = 2300 + 1, .symbol = 11 },
        .{ .rows = 1, .outs = 384, .symbol = 11 },
        .{ .rows = 16, .outs = 384, .symbol = 11 }, // under StreamDot's floor the fallback's re-reads win
    };
    for (cases) |c| for ([_]bool{ false, true }) |sigmoid| {
        try ops.rowdot(&k, stream, c.x, c.w, 0x3000, c.rows, c.outs, c.cols, c.bf16, sigmoid);
        try std.testing.expectEqual(c.symbol, Fake.function);
        if (c.symbol != 15) continue;
        try std.testing.expectEqual([3]u32{ 128, 1, 1 }, Fake.block);
        try std.testing.expectEqual([3]u32{ @intCast((c.rows + 7) / 8), @intCast((c.outs + 7) / 8), 1 }, Fake.grid);
        try std.testing.expectEqualSlices(u64, &.{ c.x, c.w, 0x3000, c.rows, c.outs, c.cols, @intFromBool(c.bf16), @intFromBool(sigmoid) }, &Fake.args);
    };
}

test "mixKernel: the register mix up to 2560 columns and 16 rows, the staged mix past the width, mix_rows past 16" {
    const t = std.testing;
    try t.expectEqual(ops.MixKernel.reg, ops.mixKernel(1, 2304));
    try t.expectEqual(ops.MixKernel.reg, ops.mixKernel(16, 2560));
    try t.expectEqual(ops.MixKernel.staged, ops.mixKernel(16, 2688));
    try t.expectEqual(ops.MixKernel.staged, ops.mixKernel(1, 4608));
    try t.expectEqual(ops.MixKernel.rows, ops.mixKernel(17, 2304));
}

test "topkThreads: 64 threads up to 512 experts (8 a thread), 512 past" {
    try std.testing.expectEqual(@as(u32, 64), ops.topkThreads(128));
    try std.testing.expectEqual(@as(u32, 64), ops.topkThreads(512));
    try std.testing.expectEqual(@as(u32, 512), ops.topkThreads(513));
}

test "rowdot dispatch stages decode rows over weights under 1 MiB, tf_ink2_rowdot's arguments" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Fake.launch;
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var k: ops.Kernels = undefined;
    k.rowdot = .{ .d = &d, .handle = @ptrFromInt(11) };
    k.rowdot_tiles = .{ .d = &d, .handle = @ptrFromInt(12) };
    k.rowdot_small = .{ .d = &d, .handle = @ptrFromInt(17) };
    const Case = struct { rows: usize = 1, outs: usize = 128, cols: usize = 2304, x: u64 = 0x1000, w: u64 = 0x2000, symbol: usize = 17 };
    const cases = [_]Case{
        .{},                             .{ .rows = 4 },                 .{ .rows = 5, .symbol = 11 },               .{ .rows = 16, .symbol = 11 },
        .{ .rows = 2 },                  .{ .outs = 24 },                .{ .outs = 16, .rows = 3 },                 .{ .outs = 227 },
        .{ .outs = 228, .symbol = 11 },  .{ .outs = 384, .symbol = 11 }, .{ .x = 0x1002, .symbol = 11 },             .{ .w = 0x2008, .symbol = 11 },
        .{ .cols = 2300, .symbol = 11 }, .{ .outs = 8, .cols = 8192 },   .{ .outs = 8, .cols = 8200, .symbol = 11 },
    };
    for (cases) |c| for ([_]bool{ false, true }) |bf16| {
        try ops.rowdot(&k, stream, c.x, c.w, 0x3000, c.rows, c.outs, c.cols, bf16, !bf16);
        try std.testing.expectEqual(c.symbol, Fake.function);
        try std.testing.expectEqualSlices(u64, &.{ c.x, c.w, 0x3000, c.outs, c.cols, @intFromBool(bf16), @intFromBool(!bf16) }, Fake.args[0..7]);
        if (c.symbol != 17) continue;
        try std.testing.expectEqual([3]u32{ 64, 1, 1 }, Fake.block);
        try std.testing.expectEqual([3]u32{ @intCast(c.rows), @intCast((c.outs + 1) / 2), 1 }, Fake.grid);
        try std.testing.expectEqual(@as(c_uint, @intCast(3 * c.cols * 2)), Fake.shared_bytes);
    };
}
