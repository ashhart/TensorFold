//! 1-D rotary inverse frequencies as HF's default rope computes them in float32; angles and cos/sin are device work.
const std = @import("std");
const cuda = @import("cuda");

/// Frequencies a head of `dim` dims takes: one a rotated pair.
pub fn count(dim: usize) usize {
    return dim / 2;
}

/// out[i] = 1 / theta^(2i / dim): the exponent an f32 quotient, the power of the f32 operands rounded once to f32.
pub fn inverse(theta: f64, dim: usize, out: []f32) void {
    std.debug.assert(out.len == count(dim));
    const base: f32 = @floatCast(theta);
    for (out, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim));
        const pw: f32 = @floatCast(std.math.pow(f64, base, e));
        v.* = @as(f32, 1.0) / pw;
    }
}

/// Parse the publisher reference's frozen FP32 rotary frequencies (core's, shared with the Metal path).
pub const referenceWords = @import("core").rope_words.referenceWords;

/// Shared launch ABI for the biased and biasless instantiations of the rounded head-128 rotary.
pub fn qkv128(kernel: cuda.Function, s: cuda.Stream, acc: u64, bias: ?u64, inv: u64, pos: u64, q: u64, kv: u64, rows: usize, h: usize, hk: usize) !void {
    return qkv128Pdl(kernel, s, acc, bias, inv, pos, q, kv, rows, h, hk, false);
}

/// Shared launch ABI for the rounded head-128 rotary with optional Hopper+ PDL launch serialization.
pub fn qkv128Pdl(kernel: cuda.Function, s: cuda.Stream, acc: u64, bias: ?u64, inv: u64, pos: u64, q: u64, kv: u64, rows: usize, h: usize, hk: usize, pdl: bool) !void {
    if (rows == 0) return;
    var args: cuda.Args = .{};
    args.add(acc);
    if (bias) |b| args.add(b);
    for ([_]u64{ inv, pos, q, kv }) |v| args.add(v);
    args.add(@as(c_int, @intCast(h)));
    args.add(@as(c_int, @intCast(hk)));
    try cuda.launch.launch(kernel, .{
        .grid = .{ .x = @intCast(rows), .y = @intCast(h + 2 * hk), .z = 1 },
        .block = .{ .x = 64 },
        .pdl = pdl,
    }, s, &args);
}

test "dots' inverse frequencies (theta 1e6, head dim 128) in float32" {
    var got: [64]f32 = undefined;
    inverse(1e6, 128, &got);
    for (got, 0..) |v, i| {
        const e = @as(f32, @floatFromInt(i * 2)) / 128.0;
        const want = @as(f32, 1.0) / @as(f32, @floatCast(std.math.pow(f64, @as(f32, 1e6), e)));
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(v)));
    }
    try std.testing.expectEqual(@as(f32, 1), got[0]);
    try std.testing.expectEqual(@as(f32, 1e-3), got[32]); // theta^(1/2): 1000 exactly, its f32 reciprocal
    try std.testing.expect(got[63] < got[62] and got[63] > 1e-6);
}

test "qkv128Pdl: default off uses cuLaunchKernel, pdl=true emits programmatic serialization" {
    const abi = cuda.abi;
    const Mock = struct {
        var plain: usize = 0;
        var pdl_ex: usize = 0;
        fn plainFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn exFn(cfg_l: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (cfg_l.attrs) |attrs| for (attrs[0..cfg_l.num_attrs]) |at| {
                if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl_ex += 1;
            };
            return abi.success;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Mock.plainFn;
    d.api.cuLaunchKernelEx = Mock.exFn;
    const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    Mock.plain = 0;
    Mock.pdl_ex = 0;
    try qkv128(f, s, 1, 2, 3, 4, 5, 6, 4, 12, 2);
    try qkv128Pdl(f, s, 1, null, 3, 4, 5, 6, 4, 48, 8, true);
    try std.testing.expectEqual(@as(usize, 1), Mock.plain);
    try std.testing.expectEqual(@as(usize, 1), Mock.pdl_ex);
}
