//! nvfp4_round.cu for every CUDA family: bf16 rows rounded to NVFP4 in place (core/nvfp4_round.zig), and cache rows.
const std = @import("std");
const abi = @import("abi.zig");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

const threads = 128;

/// Whether the current context's device supports Hopper+ programmatic dependent launches (sm_90+).
pub fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

pub const Nvfp4Round = struct {
    mod: Module,
    kv_fn: Function,
    pdl: bool = false,

    pub fn load(d: *const Driver) !Nvfp4Round {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.nvfp4_round);
        errdefer mod.unload();
        return .{ .mod = mod, .kv_fn = try mod.function("tf_nvfp4_round_kv"), .pdl = dependentLaunches(d) };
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
        try launch_.launch(g.kv_fn, .{ .grid = .{ .x = blocks, .y = 2, .z = 1 }, .block = .{ .x = threads }, .pdl = g.pdl }, s, &a);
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

test "nvfp4 round: PDL gates on sm_90+ and emits programmatic launch attribute when enabled" {
    const Mock = struct {
        var ctx_res: abi.Result = abi.success;
        var major: c_int = 12;
        var plain: usize = 0;
        var pdl: usize = 0;
        fn ctxDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev.* = 0;
            return ctx_res;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) major else 0;
            return abi.success;
        }
        fn plainFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn exFn(cfg: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg.attrs) |attrs| for (attrs[0..cfg.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl += 1;
            };
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plainFn;
    d.api.cuLaunchKernelEx = Mock.exFn;
    try std.testing.expect(dependentLaunches(&d));
    Mock.major = 8;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!dependentLaunches(&d));

    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: Stream = .{ .d = &d, .handle = null };
    Mock.plain = 0;
    Mock.pdl = 0;
    const on: Nvfp4Round = .{ .mod = .{ .d = &d, .handle = null }, .kv_fn = f, .pdl = true };
    try on.kv(s, 16, 32, 2, 128, 0, 0, 0, 0, 0);
    const off: Nvfp4Round = .{ .mod = .{ .d = &d, .handle = null }, .kv_fn = f, .pdl = false };
    try off.kv(s, 16, 32, 2, 128, 0, 0, 0, 0, 0);
    try std.testing.expectEqual(@as(usize, 1), Mock.pdl);
    try std.testing.expectEqual(@as(usize, 1), Mock.plain);
}
