//! TF_LORA_ZERO_SKIP: unset or 0, the served learned change launches main's dense kernel; 1 opts in to the skip.
const std = @import("std");
const cuda = @import("cuda");
const lora = @import("lora_zero_skip.zig");
const train_ops = @import("cuda_train_ops.zig");
const kern = @import("cuda_kernels.zig");
const weights = @import("cuda_weights.zig");
const lesson_route = @import("living").lesson_route;
const env = @import("sys").env;
const t = std.testing;

var launched: [8]usize = undefined;
var count: usize = 0;

fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
    if (count < launched.len) launched[count] = @intFromPtr(f);
    count += 1;
    return 0;
}

/// The fake handle of training kernel `name`: its index in the loaded names, plus one.
fn handle(name: []const u8) usize {
    for (train_ops.names, 1..) |n, i| if (std.mem.eql(u8, n, name)) return i;
    unreachable;
}

/// The kernel the served adapter's output step launches, after a load reading TF_LORA_ZERO_SKIP as `raw` (null: unset).
fn served(raw: ?[:0]const u8) !usize {
    if (raw) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv("TF_LORA_ZERO_SKIP", v.ptr, 1));
    } else _ = env.unsetenv("TF_LORA_ZERO_SKIP");
    defer _ = env.unsetenv("TF_LORA_ZERO_SKIP");
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = launch;
    // load reads the switch before it needs the fatbins, so a host build gets past it
    if (!cuda.kernels.available) try t.expectError(error.BuiltWithoutKernels, train_ops.Kernels.load(&d));
    var k: kern.Kernels = undefined;
    k.train = .{ .module = undefined, .fns = undefined, .zero_skip = try lora.on() };
    for (&k.train.fns, 1..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(i) };
    const o: kern.Ops = .{ .k = &k, .s = .{ .d = &d, .handle = null } };
    const ad: weights.Adapter = .{ .a = 1, .b = 2, .tau = 3, .xa = 4, .xn = 5, .gates = 6, .need = 7, .latch = 8, .score = 9, .whole = false, .in = 64, .out = 300, .rank = 16, .scale = 1, .unit = 1 };
    const route: lesson_route.Route = .{};
    count = 0;
    try @import("cuda_lesson_trace.zig").adapt(o, ad, 10, 64, 11, 300, false, 2, &route);
    try t.expectEqual(@as(usize, 3), count); // xa, the gates, then the output
    try t.expectEqual(handle("tf_train_lora_in"), launched[0]);
    return launched[2];
}

test "lora zero skip: unset or 0 serves main's dense output kernel; exactly 1 opts in to the skip" {
    try t.expectEqual(handle(lora.dense), try served(null));
    try t.expectEqual(handle(lora.dense), try served("0"));
    try t.expectEqual(handle(lora.sparse), try served("1"));
    try t.expect(handle(lora.dense) != handle(lora.sparse));
}

test "lora zero skip: any value but 0 or 1 refuses the kernels' load" {
    defer _ = env.unsetenv("TF_LORA_ZERO_SKIP");
    try t.expectError(error.InvalidEnvironment, @import("sys").environment.value(bool, "TF_LORA_ZERO_SKIP", "", false));
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    for ([_][:0]const u8{ "", "2", "true", "on", " 1", "1 ", "01" }) |v| {
        if (@import("builtin").os.tag == .windows and v.len == 0) continue; // _putenv_s("", ...) unsets on Windows
        try t.expectEqual(@as(c_int, 0), env.setenv("TF_LORA_ZERO_SKIP", v.ptr, 1));
        try t.expectError(error.InvalidEnvironment, train_ops.Kernels.load(&d));
    }
}

/// One output of tf_train_lora_out (dense) or tf_train_lora_out_skip, in f32: the kernels' sum, then y + scale * s.
fn mirror(skip: bool, xa: []const f32, b: []const f32, y: f32, scale: f32) f32 {
    var s: f32 = 0;
    for (xa, b) |x, w| {
        if (skip and @as(u32, @bitCast(x)) & 0x7fffffff == 0) continue;
        s += x * w;
    }
    return y + scale * s;
}

test "lora zero skip: the scalar witness, xa 0 against a NaN or infinite b, is NaN dense and 1 skipped" {
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        for ([_]f32{ 0.0, -0.0 }) |zero| {
            try t.expect(std.math.isNan(mirror(false, &.{zero}, &.{bad}, 1, 1))); // main: 0 * b is added
            try t.expectEqual(@as(f32, 1), mirror(true, &.{zero}, &.{bad}, 1, 1)); // the opt-in drops it
        }
    }
    const xa = [_]f32{ 0.0, -0.0, 0.5, 0.0 };
    const b = [_]f32{ 3.0, -7.0, 0.25, -1.5e30 };
    for ([_]f32{ 1, -0.0, 0.0, 1e-30 }) |y| {
        const want: u32 = @bitCast(mirror(false, &xa, &b, y, 0.75));
        try t.expectEqual(want, @as(u32, @bitCast(mirror(true, &xa, &b, y, 0.75)))); // finite b: the same bits
    }
}

test "lora zero skip: under a fused multiply-add a -0.0 sum survives a skipped rank, so a -0.0 y can flip sign" {
    const xa = [_]f32{ 0x1p-100, 0.0 };
    const b = [_]f32{ -0x1p-100, 1.0 };
    var dense: f32 = 0;
    for (xa, b) |x, w| dense = @mulAdd(f32, x, w, dense); // -0.0 after the underflow, then +0.0 + -0.0 = +0.0
    const skipped: f32 = @mulAdd(f32, xa[0], b[0], 0); // the zero rank is not added: -0.0 stays
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(dense)));
    try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(skipped)));
    const y: f32 = -0.0;
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(y + dense)));
    try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(y + skipped)));
}
