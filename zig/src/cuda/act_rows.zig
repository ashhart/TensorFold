//! act_rows.cu's activation rows for every CUDA family: SwiGLU, GeGLU, sigmoid output gates and 64-value group sums.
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

const threads = 256;

fn aligned(ptrs: []const u64, strides: []const usize) bool {
    for (ptrs) |p| if (p % 16 != 0) return false;
    for (strides) |v| if (v % 8 != 0) return false;
    return true;
}

fn grid(rows: usize, n: usize, t: u32) launch_.Dim3 {
    return .{ .x = @intCast(rows), .y = @intCast((n / 8 + t - 1) / t), .z = 1 };
}

pub fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    var major: c_int = 0;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

pub const ActRows = struct {
    mod: Module,
    swiglu_fn: Function,
    gate_fn: Function,
    sums_fn: Function,
    dconv_fn: Function,
    geglu_fn: Function,
    swiglu_round_fn: Function,
    softcap_fn: Function,
    gate_l2_fn: Function,
    swiglu_l2_fn: Function,
    head_gate_fn: Function,
    gelu_erf_fn: Function,
    situ_fn: Function,
    pdl: bool = false,

    pub fn load(d: *const Driver) !ActRows {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.act_rows);
        errdefer mod.unload();
        return .{ .mod = mod, .swiglu_fn = try mod.function("tf_swiglu_rows"), .gate_fn = try mod.function("tf_gate_rows"), .sums_fn = try mod.function("tf_group_sums_rows"), .dconv_fn = try mod.function("tf_dconv_rows"), .geglu_fn = try mod.function("tf_geglu_rows"), .swiglu_round_fn = try mod.function("tf_swiglu_rows_round"), .softcap_fn = try mod.function("tf_softcap_rows"), .gate_l2_fn = try mod.function("tf_gate_l2_rows"), .swiglu_l2_fn = try mod.function("tf_swiglu_l2_rows"), .head_gate_fn = try mod.function("tf_head_gate_rows"), .gelu_erf_fn = try mod.function("tf_gelu_erf_rows"), .situ_fn = try mod.function("tf_situ_rows"), .pdl = dependentLaunches(d) };
    }

    /// out = bf16(situ(gate, up)) at betas beta and lin (ERNIE 5.5's 4 and 25), rows as swiglu's; xs: sums.
    pub fn situ(g: *const ActRows, s: Stream, gate: u64, g_ld: usize, up: u64, u_ld: usize, out: u64, xs: ?u64, rows: usize, n: usize, beta: f32, lin: f32) !void {
        return g.glu(g.situ_fn, s, gate, g_ld, up, u_ld, out, xs, rows, n, .{ beta, lin });
    }

    /// out = bf16(bf16(gelu_erf(gate)) * up) as PyTorch's exact GELU then the product, rows as swiglu's; xs: sums.
    pub fn gegluErf(g: *const ActRows, s: Stream, gate: u64, g_ld: usize, up: u64, u_ld: usize, out: u64, xs: ?u64, rows: usize, n: usize) !void {
        return g.glu(g.gelu_erf_fn, s, gate, g_ld, up, u_ld, out, xs, rows, n, null);
    }

    /// out [rows, heads d] = bf16(o * bf16(sigmoid(gate))), one gate a head at r * g_ld + h; o packed; xs: sums.
    pub fn headGate(g: *const ActRows, s: Stream, o: u64, gate_: u64, g_ld: usize, out: u64, xs: ?u64, rows: usize, heads: usize, d: usize) !void {
        if (d % 64 != 0 or !aligned(&.{ o, out }, &.{})) return error.RowShape;
        if (rows == 0 or heads == 0) return;
        var a: launch_.Args = .{};
        a.add(o);
        a.add(gate_);
        a.add(@as(i64, @intCast(g_ld)));
        a.add(out);
        a.add(xs orelse 0);
        a.add(@as(i32, @intCast(heads)));
        a.add(@as(i32, @intCast(d)));
        const t = launch_.rowThreads(rows, threads, 64);
        try launch_.launch(g.head_gate_fn, .{ .grid = grid(rows, heads * d, t), .block = .{ .x = t }, .pdl = g.pdl }, s, &a);
    }

    pub fn unload(g: *ActRows) void {
        g.mod.unload();
    }

    /// out [rows, n] = bf16(silu(gate) * up), rows at strides g_ld, u_ld; xs (or null): out's 64-value sums.
    pub fn swiglu(g: *const ActRows, s: Stream, gate: u64, g_ld: usize, up: u64, u_ld: usize, out: u64, xs: ?u64, rows: usize, n: usize) !void {
        return g.glu(g.swiglu_fn, s, gate, g_ld, up, u_ld, out, xs, rows, n, null);
    }

    /// swiglu in MLX's bf16 steps (tf_draft_swiglu's: exp, 1 + e, its reciprocal, the sigmoid, silu, each rounded).
    pub fn swigluRound(g: *const ActRows, s: Stream, gate: u64, g_ld: usize, up: u64, u_ld: usize, out: u64, xs: ?u64, rows: usize, n: usize) !void {
        return g.glu(g.swiglu_round_fn, s, gate, g_ld, up, u_ld, out, xs, rows, n, null);
    }

    /// out = bf16(gelu_tanh(gate) * up) as mlx_lm's geglu in MLX's bf16 ops, rows as swiglu's; xs (or null): sums.
    pub fn geglu(g: *const ActRows, s: Stream, gate: u64, g_ld: usize, up: u64, u_ld: usize, out: u64, xs: ?u64, rows: usize, n: usize) !void {
        return g.glu(g.geglu_fn, s, gate, g_ld, up, u_ld, out, xs, rows, n, null);
    }

    /// The gated rows' launch; betas (or null): SiTU's two.
    fn glu(g: *const ActRows, f: Function, s: Stream, gate: u64, g_ld: usize, up: u64, u_ld: usize, out: u64, xs: ?u64, rows: usize, n: usize, betas: ?[2]f32) !void {
        if (n % 64 != 0 or !aligned(&.{ gate, up, out }, &.{ g_ld, u_ld })) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(gate);
        a.add(@as(i64, @intCast(g_ld)));
        a.add(up);
        a.add(@as(i64, @intCast(u_ld)));
        a.add(out);
        a.add(xs orelse 0);
        a.add(@as(i32, @intCast(n)));
        if (betas) |b| for (b) |v| a.add(v);
        const t = launch_.rowThreads(rows, threads, 128);
        try launch_.launch(f, .{ .grid = grid(rows, n, t), .block = .{ .x = t }, .pdl = g.pdl }, s, &a);
    }

    /// out [rows, n] = bf16(cap * tanh(x / cap)) in MLX's bf16 steps (x / cap and tanh rounded); out may be x.
    pub fn softcap(g: *const ActRows, s: Stream, x: u64, out: u64, rows: usize, n: usize, cap: f32) !void {
        if (n % 8 != 0 or n > std.math.maxInt(i32) or !aligned(&.{ x, out }, &.{n})) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(out);
        a.add(@as(i32, @intCast(n)));
        a.add(cap);
        const t = launch_.rowThreads(rows, threads, 128);
        try launch_.launch(g.softcap_fn, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((n / 8 + t - 1) / t), .z = 1 }, .block = .{ .x = t }, .pdl = g.pdl }, s, &a);
    }

    /// out = bf16(o * sigmoid(gate)), head h's gate at r * g_ld + h * g_hs ([q | gate]: q + d, 2 d); xs: sums.
    pub fn outputGate(g: *const ActRows, s: Stream, o: u64, gate_: u64, g_ld: usize, g_hs: usize, out: u64, xs: ?u64, rows: usize, heads: usize, d: usize) !void {
        if (d % 64 != 0 or !aligned(&.{ o, gate_, out }, &.{ g_ld, g_hs })) return error.RowShape;
        if (rows == 0 or heads == 0) return;
        var a: launch_.Args = .{};
        a.add(o);
        a.add(gate_);
        a.add(@as(i64, @intCast(g_ld)));
        a.add(@as(i64, @intCast(g_hs)));
        a.add(out);
        a.add(xs orelse 0);
        a.add(@as(i32, @intCast(heads)));
        a.add(@as(i32, @intCast(d)));
        const t = launch_.rowThreads(rows, threads, 64);
        try launch_.launch(g.gate_fn, .{ .grid = grid(rows, heads * d, t), .block = .{ .x = t }, .pdl = g.pdl }, s, &a);
    }

    /// Dory's gate: out [rows, n] = bf16(l2(bf16(o * sigmoid(g * sg)))), o packed, g rows g_ld apart, sg fp32 [n].
    pub fn gateL2(g: *const ActRows, s: Stream, o: u64, gate_: u64, g_ld: usize, sg: u64, out: u64, rows: usize, n: usize, eps: f32) !void {
        if (n % 64 != 0 or n > 8192 or !aligned(&.{ o, gate_, out, sg }, &.{g_ld})) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(o);
        a.add(gate_);
        a.add(@as(i64, @intCast(g_ld)));
        a.add(sg);
        a.add(out);
        a.add(@as(i32, @intCast(n)));
        a.add(eps);
        try launch_.launch(g.gate_l2_fn, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = threads }, .pdl = g.pdl }, s, &a);
    }

    /// Dory's MLP: out = bf16(l2(bf16(silu(bf16(g * sug)) * bf16(u * suu)))), sug and suu fp32 [n].
    pub fn swigluL2(g: *const ActRows, s: Stream, gate_: u64, g_ld: usize, up: u64, u_ld: usize, sug: u64, suu: u64, out: u64, rows: usize, n: usize, eps: f32) !void {
        if (n % 64 != 0 or n > 8192 or !aligned(&.{ gate_, up, out, sug, suu }, &.{ g_ld, u_ld })) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(gate_);
        a.add(@as(i64, @intCast(g_ld)));
        a.add(up);
        a.add(@as(i64, @intCast(u_ld)));
        a.add(sug);
        a.add(suu);
        a.add(out);
        a.add(@as(i32, @intCast(n)));
        a.add(eps);
        try launch_.launch(g.swiglu_l2_fn, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = threads }, .pdl = g.pdl }, s, &a);
    }

    /// xs [rows, k / 64]: x's rows (stride ld) summed over each 64 values. k % 64 == 0.
    pub fn groupSums(g: *const ActRows, s: Stream, x: u64, ld: usize, xs: u64, rows: usize, k: usize) !void {
        if (k % 64 != 0 or !aligned(&.{x}, &.{ld})) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i64, @intCast(ld)));
        a.add(xs);
        a.add(@as(i32, @intCast(k)));
        try launch_.launch(g.sums_fn, .{ .grid = grid(rows, k, threads), .block = .{ .x = threads }, .pdl = g.pdl }, s, &a);
    }

    /// DFlash2's two-tap conv over [rows, d] bf16: dyn [rows, 2, 2, d / gs], base [2, 2, d]; res (or null) added.
    pub fn dconv(g: *const ActRows, s: Stream, x: u64, dyn: u64, base: u64, res: ?u64, out: u64, rows: usize, d: usize, gs: usize, branch: usize, seg: usize) !void {
        if (d % 8 != 0 or gs % 8 != 0 or d % gs != 0 or branch > 1 or seg == 0 or !aligned(&.{ x, base, res orelse 0, out }, &.{})) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        for ([_]u64{ x, dyn, base, res orelse 0, out }) |v| a.add(v);
        for ([_]usize{ d, gs, branch, seg }) |v| a.add(@as(i32, @intCast(v)));
        try launch_.launch(g.dconv_fn, .{ .grid = grid(rows, d, threads), .block = .{ .x = threads }, .pdl = g.pdl }, s, &a);
    }
};

test "act_rows: dependentLaunches gates sm_90+ and all launchers propagate pdl with identical geometry" {
    const Mock = struct {
        var major: c_int = 12;
        var plain: usize = 0;
        var dependent: usize = 0;
        var grid_seen: [3]u32 = .{ 0, 0, 0 };
        var block_seen: [3]u32 = .{ 0, 0, 0 };

        fn reset() void {
            plain = 0;
            dependent = 0;
        }

        fn dev(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return abi.success;
        }

        fn attr(out: *c_int, key: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (key == .compute_capability_major) major else 0;
            return abi.success;
        }

        fn run(_: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            grid_seen = .{ gx, gy, gz };
            block_seen = .{ bx, by, bz };
            return abi.success;
        }

        fn ex(c: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            grid_seen = .{ c.grid_x, c.grid_y, c.grid_z };
            block_seen = .{ c.block_x, c.block_y, c.block_z };
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| if (at.id == .programmatic_stream_serialization and at.value.int == 1) {
                dependent += 1;
                return abi.success;
            };
            plain += 1;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuCtxGetDevice = Mock.dev;
    d.api.cuDeviceGetAttribute = Mock.attr;
    d.api.cuLaunchKernel = Mock.run;
    d.api.cuLaunchKernelEx = Mock.ex;
    for ([_]c_int{ 7, 8 }) |m| {
        Mock.major = m;
        try std.testing.expect(!dependentLaunches(&d));
    }
    for ([_]c_int{ 9, 10, 12 }) |m| {
        Mock.major = m;
        try std.testing.expect(dependentLaunches(&d));
    }
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(0x10) };
    const s: Stream = .{ .d = &d, .handle = null };
    var act: ActRows = .{
        .mod = undefined,
        .swiglu_fn = f,
        .gate_fn = f,
        .sums_fn = f,
        .dconv_fn = f,
        .geglu_fn = f,
        .swiglu_round_fn = f,
        .softcap_fn = f,
        .gate_l2_fn = f,
        .swiglu_l2_fn = f,
        .head_gate_fn = f,
        .gelu_erf_fn = f,
        .situ_fn = f,
    };
    try std.testing.expect(!act.pdl);
    inline for (.{ false, true }) |pdl| {
        act.pdl = pdl;
        Mock.reset();
        try act.swiglu(s, 0x1000, 128, 0x2000, 128, 0x3000, null, 2, 128);
        try act.headGate(s, 0x1000, 0x2000, 8, 0x3000, null, 2, 4, 64);
        try act.softcap(s, 0x1000, 0x2000, 2, 64, 30.0);
        try act.outputGate(s, 0x1000, 0x2000, 128, 64, 0x3000, null, 2, 2, 64);
        try act.gateL2(s, 0x1000, 0x2000, 128, 0x3000, 0x4000, 2, 128, 1e-6);
        try act.swigluL2(s, 0x1000, 128, 0x2000, 128, 0x3000, 0x4000, 0x5000, 2, 128, 1e-6);
        try act.groupSums(s, 0x1000, 128, 0x2000, 2, 128);
        try act.dconv(s, 0x1000, 0x2000, 0x3000, null, 0x4000, 2, 128, 16, 0, 2);
        try std.testing.expectEqual(@as(usize, if (pdl) 0 else 8), Mock.plain);
        try std.testing.expectEqual(@as(usize, if (pdl) 8 else 0), Mock.dependent);
        try std.testing.expectEqual([3]u32{ 2, 1, 1 }, Mock.grid_seen);
        try std.testing.expectEqual([3]u32{ threads, 1, 1 }, Mock.block_seen);
    }
}
