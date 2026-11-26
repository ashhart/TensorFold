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
        var a: launch_.Args = .{};
        for ([_]u64{ k, v }) |p| a.add(p);
        a.add(@as(i64, @intCast(n)));
        a.add(@as(i32, @intCast(width)));
        for ([_]u64{ kc, vc, slots, pos }) |p| a.add(p);
        a.add(@as(i64, @intCast(ctx)));
        const groups = n * width / 16;
        try launch_.launch(g.kv_fn, .{ .grid = .{ .x = @intCast((groups + threads - 1) / threads), .y = 2, .z = 1 }, .block = .{ .x = threads } }, s, &a);
    }
};
