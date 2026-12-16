//! nvfp4_round.cu for every CUDA family: bf16 rows rounded to NVFP4 in place (core/nvfp4_round.zig), and cache rows.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

const threads = 128;

pub const Nvfp4Round = struct {
    mod: Module,
    kv_fn: Function,

    pub fn load(d: *const Driver) !Nvfp4Round {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.nvfp4_round);
        errdefer mod.unload();
        return .{ .mod = mod, .kv_fn = try mod.function("tf_nvfp4_round_kv") };
    }

    pub fn unload(g: *Nvfp4Round) void {
        g.mod.unload();
    }

    /// k and v bf16 rows [n, width] as NVFP4 in place; kc, vc (or 0): caches [slots, ctx, width], at slot * ctx + pos.
    pub fn kv(g: *const Nvfp4Round, s: Stream, k: u64, v: u64, n: usize, width: usize, kc: u64, vc: u64, slots: u64, pos: u64, ctx: usize) !void {
        if (width == 0 or width % 16 != 0 or width > std.math.maxInt(i32)) return error.Nvfp4Width;
        if (n == 0) return;
        const blocks = try grid(n, width);
        // ctx travels as an i64, and a cache row lands at slot * ctx + pos: with no context no row is in bounds
        if (ctx > std.math.maxInt(i64) or ((kc != 0 or vc != 0) and ctx == 0)) return error.Nvfp4Context;
        var a: launch_.Args = .{};
        for ([_]u64{ k, v }) |p| a.add(p);
        a.add(@as(i64, @intCast(n)));
        a.add(@as(i32, @intCast(width)));
        for ([_]u64{ kc, vc, slots, pos }) |p| a.add(p);
        a.add(@as(i64, @intCast(ctx)));
        try launch_.launch(g.kv_fn, .{ .grid = .{ .x = blocks, .y = 2, .z = 1 }, .block = .{ .x = threads } }, s, &a);
    }
};

/// Blocks of `threads` for n rows of `width`, one thread per 16 values; refused past CUDA's grid x limit (2^31 - 1).
pub fn grid(n: usize, width: usize) error{Nvfp4Rows}!u32 {
    const values = std.math.mul(usize, n, width) catch return error.Nvfp4Rows;
    const blocks = values / 16 / threads + @intFromBool(values / 16 % threads != 0);
    if (blocks > std.math.maxInt(i32)) return error.Nvfp4Rows;
    return @intCast(blocks);
}

test "nvfp4 round: rows whose grid passes CUDA's x limit and caches without a context are refused before any launch" {
    const t = std.testing;
    const g: Nvfp4Round = undefined;
    const s: Stream = undefined;
    const max: usize = std.math.maxInt(i32);
    try t.expectError(error.Nvfp4Rows, g.kv(s, 1, 2, (max + 1) * 2 * threads, 16, 0, 0, 0, 0, 0));
    try t.expectError(error.Nvfp4Rows, g.kv(s, 1, 2, max * threads + 1, 16, 0, 0, 0, 0, 0));
    try t.expectError(error.Nvfp4Rows, g.kv(s, 1, 2, std.math.maxInt(usize) / 16, 32, 0, 0, 0, 0, 0));
    try t.expectEqual(@as(u32, max), try grid(max * threads, 16));
    try t.expectEqual(@as(u32, max), try grid(max * threads / 4, 64));
    try t.expectEqual(@as(u32, 1), try grid(1, 16));
    try t.expectEqual(@as(u32, 2), try grid(9, 256));
    try t.expectError(error.Nvfp4Context, g.kv(s, 1, 2, 4, 16, 3, 0, 5, 6, 0));
    try t.expectError(error.Nvfp4Context, g.kv(s, 1, 2, 4, 16, 0, 4, 5, 6, 0));
    try t.expectError(error.Nvfp4Context, g.kv(s, 1, 2, 4, 16, 3, 4, 5, 6, @as(usize, std.math.maxInt(i64)) + 1));
    try t.expectError(error.Nvfp4Context, g.kv(s, 1, 2, 4, 16, 0, 0, 0, 0, @as(usize, std.math.maxInt(i64)) + 1));
    try t.expectError(error.Nvfp4Width, g.kv(s, 1, 2, 4, 24, 3, 4, 5, 6, 8));
}
