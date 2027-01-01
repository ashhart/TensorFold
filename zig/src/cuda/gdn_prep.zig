//! gdn_prep.cu's Gated DeltaNet inputs for every CUDA family: each row's conv window, SiLU, q/k norms, g and beta.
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

/// The kernel's buffers (addresses; strides in elements), as gdn_prep.cu's Io.
pub const Io = extern struct {
    qkv: u64, // [rows, qkv_ld] bf16: q (kh dk), k (kh dk), v (vh dk) channels
    qkv_ld: i64,
    state: u64, // [streams * keep, c] bf16: each stream's kept conv rows
    conv: u64, // [c, keep + 1] bf16 taps a channel
    win: u64, // [rows, keep + 1] i32: < keep a kept row of the row's stream, else qkv row (win - keep)
    sid: u64 = 0, // [rows] i32 stream (0: every row stream 0)
    a: u64, // [rows, a_ld] bf16
    a_ld: i64,
    b: u64, // [rows, b_ld] bf16
    b_ld: i64,
    a_log: u64, // [vh] fp32
    dt_bias: u64, // [vh] fp32
    q: u64, // [rows, kh, dk] bf16
    k: u64,
    v: u64, // [rows, vh, dk] bf16
    g: u64, // [rows, vh] fp32
    beta: u64,
};

/// Channels a row (c = 2 kh dk + vh dk), heads and kept conv rows (taps - 1).
pub const Shape = struct { kh: usize, vh: usize, dk: usize, keep: usize, eps: f32 = 1e-6 };

/// Whether the current context's device supports Hopper+ programmatic dependent launches (sm_90+).
pub fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

pub const GdnPrep = struct {
    mod: Module,
    fns: [3]Function, // dk 64, 128, 256
    pdl: bool = false,

    pub fn load(d: *const Driver) !GdnPrep {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.gdn_prep);
        errdefer mod.unload();
        return .{ .mod = mod, .fns = .{ try mod.function("tf_gdn_prep_64"), try mod.function("tf_gdn_prep_128"), try mod.function("tf_gdn_prep_256") }, .pdl = dependentLaunches(d) };
    }

    pub fn unload(g: *GdnPrep) void {
        g.mod.unload();
    }

    /// Per row's conv window c = silu(conv): q = l2norm(c) / sqrt(dk), k = l2norm(c), v = c, g and beta.
    pub fn run(g: *const GdnPrep, s: Stream, io: Io, rows: usize, sh: Shape) !void {
        const which: usize = switch (sh.dk) {
            64 => 0,
            128 => 1,
            256 => 2,
            else => return error.GdnShape,
        };
        if (sh.keep + 1 > 8 or sh.keep == 0) return error.GdnShape;
        if (rows == 0) return;
        const heads = 2 * sh.kh + sh.vh;
        var a: launch_.Args = .{};
        a.add(io);
        a.add(@as(i32, @intCast(heads * sh.dk))); // c: a kept row's channels
        a.add(@as(i32, @intCast(sh.kh)));
        a.add(@as(i32, @intCast(sh.vh)));
        a.add(@as(i32, @intCast(sh.keep)));
        a.add(sh.eps);
        const t = launch_.rowThreads(rows, 128, 64); // a warp a head either way
        try launch_.launch(g.fns[which], .{ .grid = .{ .x = @intCast(rows), .y = @intCast((heads + t / 32 - 1) / (t / 32)), .z = 1 }, .block = .{ .x = t }, .pdl = g.pdl }, s, &a);
    }
};

test "gdn_prep: PDL gates on sm_90+ and emits programmatic launch attribute when enabled" {
    const Mock = struct {
        var ctx_res: abi.Result = abi.success;
        var major: c_int = 12;
        var plain_calls: usize = 0;
        var ex_calls: usize = 0;
        var saw_pdl: bool = false;

        fn ctxDev(dev: *abi.Device) callconv(.c) abi.Result {
            dev.* = 0;
            return ctx_res;
        }
        fn devAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) major else 0;
            return abi.success;
        }
        fn plain(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain_calls += 1;
            return abi.success;
        }
        fn ex(cfg: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            ex_calls += 1;
            saw_pdl = false;
            if (cfg.attrs) |attrs| for (attrs[0..cfg.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) saw_pdl = true;
            };
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = Mock.ctxDev;
    d.api.cuDeviceGetAttribute = Mock.devAttr;
    d.api.cuLaunchKernel = Mock.plain;
    d.api.cuLaunchKernelEx = Mock.ex;

    Mock.ctx_res = abi.success;
    Mock.major = 12;
    try std.testing.expect(dependentLaunches(&d));
    Mock.major = 9;
    try std.testing.expect(dependentLaunches(&d));
    Mock.major = 8;
    try std.testing.expect(!dependentLaunches(&d));
    Mock.ctx_res = abi.error_not_ready;
    try std.testing.expect(!dependentLaunches(&d));

    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: Stream = .{ .d = &d, .handle = null };
    const io: Io = .{ .qkv = 16, .qkv_ld = 256, .state = 32, .conv = 48, .win = 64, .a = 80, .a_ld = 4, .b = 96, .b_ld = 4, .a_log = 112, .dt_bias = 128, .q = 144, .k = 160, .v = 176, .g = 192, .beta = 208 };
    const sh: Shape = .{ .kh = 2, .vh = 4, .dk = 128, .keep = 3 };
    Mock.plain_calls = 0;
    Mock.ex_calls = 0;
    Mock.saw_pdl = false;

    const g_on: GdnPrep = .{ .mod = .{ .d = &d, .handle = null }, .fns = .{ f, f, f }, .pdl = true };
    try g_on.run(s, io, 1, sh);
    try std.testing.expectEqual(@as(usize, 1), Mock.ex_calls);
    try std.testing.expect(Mock.saw_pdl);
    try std.testing.expectEqual(@as(usize, 0), Mock.plain_calls);

    const g_off: GdnPrep = .{ .mod = .{ .d = &d, .handle = null }, .fns = .{ f, f, f }, .pdl = false };
    try g_off.run(s, io, 1, sh);
    try std.testing.expectEqual(@as(usize, 1), Mock.plain_calls);
    try std.testing.expectEqual(@as(usize, 1), Mock.ex_calls);
}
