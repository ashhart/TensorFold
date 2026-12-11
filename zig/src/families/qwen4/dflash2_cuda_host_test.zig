//! qwen4_dflash2.cu compiled for the CPU against the host kernels: conv and gather bit for bit, RoPE within an ulp.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const hk = @import("dflash2_host_kernels.zig");
const K = hk.Kernels(n.B);
const T = @import("arena.zig").Arena(n.B).Tensor;
extern fn tf_q4d2_cpu_conv(x: [*]const u16, dyn: [*]const u16, base: [*]const u16, res: ?[*]const u16, rows: u32, width: u32, group: u32, block: u32, branch: u32, y: [*]u16) void;
extern fn tf_q4d2_cpu_rope(x: [*]const u16, pos: [*]const i32, inv: [*]const f32, rows: u32, heads: u32, dim: u32, y: [*]u16) void;
extern fn tf_q4d2_cpu_heads(src: [*]const u16, rows: u32, heads: u32, dim: u32, cap: u32, begin: u64, dst: [*]u16) void;

fn random(words: []u16, seed: u64, scale: f32) void {
    var rng: std.Random.DefaultPrng = .init(seed);
    for (words) |*w| w.* = hk.bf((rng.random().float(f32) - 0.5) * scale);
}
fn tensor(b: *n.B, words: []const u16, rows: usize, width: usize) !T {
    return .{ .buffer = try b.upload(std.mem.sliceAsBytes(words)), .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
}

test "Qwen4 DFlash2 CUDA conv on CPU equals the host conv bit for bit: both branches, residual, block edges, NaN" {
    var b: n.B = .{};
    var k: K = .{ .a = a, .b = &b };
    const rows = 8;
    const width = 2048;
    var x: [rows * width]u16 = undefined;
    random(&x, 21, 6);
    x[3 * width + 17] = 0x7fc1; // a NaN carries through both kernels alike
    var dyn: [rows * 512]u16 = undefined;
    random(&dyn, 22, 2);
    var base: [4 * width]u16 = undefined;
    random(&base, 23, 2);
    var res: [rows * width]u16 = undefined;
    random(&res, 24, 8);
    const xt = try tensor(&b, &x, rows, width);
    defer b.release(xt.buffer);
    const dt = try tensor(&b, &dyn, rows, 512);
    defer b.release(dt.buffer);
    const bt = try tensor(&b, &base, 1, 4 * width);
    defer b.release(bt.buffer);
    const rt = try tensor(&b, &res, rows, width);
    defer b.release(rt.buffer);
    var want: [rows * width]u16 = undefined;
    var got: [rows * width]u16 = undefined;
    const yt = try tensor(&b, &want, rows, width);
    defer b.release(yt.buffer);
    for ([_]u32{ 8, 4 }) |block| for ([_]u32{ 0, 1 }) |branch| for ([_]bool{ false, true }) |with| {
        try k.conv(xt, dt, bt, if (with) rt else null, branch, 16, block, yt);
        try b.read(yt.buffer, 0, std.mem.sliceAsBytes(&want));
        @memset(&got, 0xffff);
        tf_q4d2_cpu_conv(&x, &dyn, &base, if (with) &res else null, rows, width, 16, block, branch, &got);
        try t.expectEqualSlices(u16, &want, &got);
    };
}

test "Qwen4 DFlash2 CUDA gather on CPU: a wrapped ring's rows land head-major for block_attention" {
    const cap = 2175;
    const kw = 2 * 128;
    const ring = try a.alloc(u16, cap * kw);
    defer a.free(ring);
    for (ring, 0..) |*w, i| w.* = @truncate(i *% 2654435761);
    const rows = 2047;
    const out = try a.alloc(u16, rows * kw);
    defer a.free(out);
    const begin: u64 = 5 * cap - 900; // wraps after 900 rows
    tf_q4d2_cpu_heads(ring.ptr, rows, 2, 128, cap, begin, out.ptr);
    for (0..2) |h| for (0..rows) |i| for (0..128) |d| {
        try t.expectEqual(ring[((begin + i) % cap) * kw + h * 128 + d], out[(h * rows + i) * 128 + d]);
    };
}

test "Qwen4 DFlash2 CUDA RoPE on CPU is the host RoPE within an ulp (sine and cosine are the platform's)" {
    var b: n.B = .{};
    var k: K = .{ .a = a, .b = &b };
    const rows = 8;
    const heads = 16;
    var x: [rows * heads * 128]u16 = undefined;
    random(&x, 25, 4);
    const positions = [_]u64{ 0, 1, 7, 100, 2047, 4000, 70000, 1 << 20 };
    var pos: [rows]i32 = undefined;
    for (&pos, positions) |*p, q| p.* = @intCast(q);
    var inv: [64]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = hk.inverse(1e7, 128, i);
    var want: [x.len]u16 = undefined;
    var got: [x.len]u16 = undefined;
    const xt = try tensor(&b, &x, rows, heads * 128);
    defer b.release(xt.buffer);
    const yt = try tensor(&b, &want, rows, heads * 128);
    defer b.release(yt.buffer);
    try k.rope(xt, &positions, heads, 128, 1e7, yt);
    try b.read(yt.buffer, 0, std.mem.sliceAsBytes(&want));
    tf_q4d2_cpu_rope(&x, &pos, &inv, rows, heads, 128, &got);
    for (want, got) |w, g| try t.expectApproxEqAbs(hk.f(w), hk.f(g), @max(@abs(hk.f(w)), @abs(hk.f(g))) / 128 + 1e-6);
    try t.expectEqualSlices(u16, x[0 .. heads * 128], got[0 .. heads * 128]); // position 0 turns nothing
}
