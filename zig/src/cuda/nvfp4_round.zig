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
        const blocks = try kvBlocks(n, width, kc, vc, slots, pos, ctx);
        if (blocks == 0) return;
        var a: launch_.Args = .{};
        for ([_]u64{ k, v }) |p| a.add(p);
        a.add(@as(i64, @intCast(n)));
        a.add(@as(i32, @intCast(width)));
        for ([_]u64{ kc, vc, slots, pos }) |p| a.add(p);
        a.add(@as(i64, @intCast(ctx)));
        try launch_.launch(g.kv_fn, .{ .grid = .{ .x = blocks, .y = 2, .z = 1 }, .block = .{ .x = threads } }, s, &a);
    }
};

/// kv's checks before any launch: its grid's x blocks, 0 for no rows. A cache (kc or vc) needs slots, pos and ctx.
pub fn kvBlocks(n: usize, width: usize, kc: u64, vc: u64, slots: u64, pos: u64, ctx: usize) !u32 {
    if (width == 0 or width % 16 != 0 or width > std.math.maxInt(i32)) return error.Nvfp4Width;
    if (n == 0) return 0;
    if ((kc != 0 or vc != 0) and (slots == 0 or pos == 0 or ctx == 0 or ctx > std.math.maxInt(i32))) return error.Nvfp4Cache;
    const groups = std.math.mul(usize, n, width / 16) catch return error.Nvfp4Rows;
    const blocks = groups / threads + @intFromBool(groups % threads != 0);
    if (blocks > std.math.maxInt(i32)) return error.Nvfp4Rows; // CUDA's grid x limit, 2^31 - 1
    return @intCast(blocks);
}

test "NVFP4 round kv: widths, empty rows and the grid are checked before a launch" {
    const t = std.testing;
    for ([_]usize{ 0, 8, 24, @as(usize, std.math.maxInt(i32)) + 1 }) |w| try t.expectError(error.Nvfp4Width, kvBlocks(1, w, 0, 0, 0, 0, 0));
    try t.expectEqual(@as(u32, 0), try kvBlocks(0, 512, 0, 0, 0, 0, 0));
    // the unchanged grid: ceil(n * width / 16 / 128), a Kolibri 1.1 layer's 97 rows of 4 heads x 128
    try t.expectEqual(@as(u32, 25), try kvBlocks(97, 512, 0, 0, 0, 0, 0));
    try t.expectEqual(@as(u32, 1), try kvBlocks(1, 16, 0, 0, 0, 0, 0));
    try t.expectEqual(@as(u32, std.math.maxInt(i32)), try kvBlocks(@as(usize, std.math.maxInt(i32)) * 128, 16, 0, 0, 0, 0, 0));
    try t.expectError(error.Nvfp4Rows, kvBlocks(@as(usize, std.math.maxInt(i32)) * 128 + 1, 16, 0, 0, 0, 0, 0));
    // products past usize are refused, not wrapped: 2^62 rows x 4 groups is 0 (and + 1 row is 4) modulo 2^64
    for ([_]usize{ std.math.maxInt(usize) / 2, @as(usize, 1) << 62, (@as(usize, 1) << 62) + 1 }) |n| try t.expectError(error.Nvfp4Rows, kvBlocks(n, 64, 0, 0, 0, 0, 0));
}

test "NVFP4 round kv: cache rows need their slots, positions and a context; rows alone need none" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 25), try kvBlocks(97, 512, 0x1000, 0x2000, 0x3000, 0x4000, 4096));
    try t.expectEqual(@as(u32, 25), try kvBlocks(97, 512, 0x1000, 0, 0x3000, 0x4000, 1)); // one cache alone
    for ([_][4]u64{ .{ 0x1000, 0, 0x4000, 4096 }, .{ 0x1000, 0x3000, 0, 4096 }, .{ 0, 0x3000, 0x4000, 0 } }) |c| {
        try t.expectError(error.Nvfp4Cache, kvBlocks(97, 512, c[0], 0x2000, c[1], c[2], @intCast(c[3])));
    }
    try t.expectError(error.Nvfp4Cache, kvBlocks(97, 512, 0x1000, 0x2000, 0x3000, 0x4000, @as(usize, std.math.maxInt(i32)) + 1));
}
