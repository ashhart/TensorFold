//! Actual Metal bodies executed on the CPU against the independent host kernels at the published drafter shapes.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const hk = @import("dflash2_host_kernels.zig");
const K = hk.Kernels(n.B);
const T = @import("arena.zig").Arena(n.B).Tensor;
extern fn tf_q4d2_metal_rms([*]const u16, [*]const f32, u32, u32, u32, f32, [*]u16) void;
extern fn tf_q4d2_metal_rope([*]const u16, [*]const i32, [*]const f32, u32, u32, u32, [*]u16) void;
extern fn tf_q4d2_metal_conv([*]const u16, [*]const u16, [*]const u16, ?[*]const u16, u32, u32, u32, u32, u32, [*]u16) void;
extern fn tf_q4d2_metal_attention([*]const u16, [*]const u16, [*]const u16, [*]const u16, [*]const u16, u32, u32, u64, u64, u32, u32, f32, [*]u16) void;
const Rig = struct {
    b: n.B = .{},
    held: std.ArrayList(n.B.Buffer) = .empty,
    fn tensor(r: *Rig, words: []const u16, rows: usize, width: usize) !T {
        const b = try r.b.upload(std.mem.sliceAsBytes(words));
        errdefer r.b.release(b);
        try r.held.append(a, b);
        return .{ .buffer = b, .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
    }
    fn deinit(r: *Rig) void {
        for (r.held.items) |b| r.b.release(b);
        r.held.deinit(a);
    }
};
fn random(words: []u16, seed: u64, scale: f32) void {
    var rng: std.Random.DefaultPrng = .init(seed);
    for (words) |*w| w.* = hk.bf((rng.random().float(f32) - 0.5) * scale);
}
test "Qwen4 DFlash2 Metal RMS: serial FP32 squares, unrounded normalized product, exact at 2048 and 128" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    var words: [8 * 2048]u16 = undefined;
    random(&words, 17, 8);
    const x = try r.tensor(&words, 8, 2048);
    var want: [words.len]u16 = undefined;
    var got: [words.len]u16 = undefined;
    const y = try r.tensor(&want, 8, 2048);
    for ([_][2]u32{ .{ 1, 2048 }, .{ 16, 128 } }) |shape| {
        const gain = try a.alloc(f32, shape[1]);
        defer a.free(gain);
        for (gain, 0..) |*g, i| g.* = hk.round(1 + @as(f32, @floatFromInt(i % 17)) / 64);
        const w = try r.b.upload(std.mem.sliceAsBytes(gain));
        defer r.b.release(w);
        try k.rms(x, .{ .buffer = w, .offset = 0, .rows = 1, .width = gain.len, .kind = .f32 }, shape[0], shape[1], 1e-6, y);
        try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(&want));
        tf_q4d2_metal_rms(&words, gain.ptr, 8, shape[0], shape[1], 1e-6, &got);
        try t.expectEqualSlices(u16, &want, &got);
    }
}
test "Qwen4 DFlash2 Metal RoPE: host inverse table, separate products and both rotate-half outputs are exact" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    var words: [8 * 2048]u16 = undefined;
    random(&words, 18, 4);
    const pos = [_]u64{ 0, 1, 7, 2047, 2048, 70000, 1048575, 1048576 };
    var pi: [8]i32 = undefined;
    for (&pi, pos) |*p, v| p.* = @intCast(v);
    var inv: [64]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = hk.inverse(1e7, 128, i);
    const x = try r.tensor(&words, 8, 2048);
    var want: [words.len]u16 = undefined;
    var got: [words.len]u16 = undefined;
    const y = try r.tensor(&want, 8, 2048);
    try k.rope(x, &pos, 16, 128, 1e7, y);
    try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(&want));
    tf_q4d2_metal_rope(&words, &pi, &inv, 8, 16, 128, &got);
    try t.expectEqualSlices(u16, &want, &got);
    try t.expectEqualSlices(u16, words[0..2048], got[0..2048]);
}
test "Qwen4 DFlash2 Metal conv: reused body matches host bits for branches, residual, block edges and NaN" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    var words: [8 * 2048]u16 = undefined;
    var dyn: [8 * 512]u16 = undefined;
    var base: [4 * 2048]u16 = undefined;
    var res: [words.len]u16 = undefined;
    random(&words, 19, 4);
    words[77] = 0x7fc1;
    random(&dyn, 20, 2);
    random(&base, 21, 2);
    random(&res, 22, 4);
    const x = try r.tensor(&words, 8, 2048);
    const d = try r.tensor(&dyn, 8, 512);
    const b = try r.tensor(&base, 1, base.len);
    const rr = try r.tensor(&res, 8, 2048);
    var want: [words.len]u16 = undefined;
    var got: [words.len]u16 = undefined;
    const y = try r.tensor(&want, 8, 2048);
    for ([_]u32{ 4, 8 }) |block| for ([_]u32{ 0, 1 }) |branch| for ([_]bool{ false, true }) |with| {
        try k.conv(x, d, b, if (with) rr else null, branch, 16, block, y);
        try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(&want));
        tf_q4d2_metal_conv(&words, &dyn, &base, if (with) &res else null, 8, 2048, 16, block, branch, &got);
        try t.expectEqualSlices(u16, &want, &got);
    };
}
test "Qwen4 DFlash2 Metal attention: exact serial scores and softmax at 16/2/128, wrapped ring and causal window" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    const cap = 2175;
    const rk = try a.alloc(u16, cap * 256);
    defer a.free(rk);
    const rv = try a.alloc(u16, cap * 256);
    defer a.free(rv);
    random(rk, 23, 2);
    random(rv, 24, 2);
    var q: [8 * 2048]u16 = undefined;
    var kb: [8 * 256]u16 = undefined;
    var vb: [8 * 256]u16 = undefined;
    random(&q, 25, 1);
    random(&kb, 26, 2);
    random(&vb, 27, 2);
    const qt = try r.tensor(&q, 8, 2048);
    const kt = try r.tensor(&kb, 8, 256);
    const vt = try r.tensor(&vb, 8, 256);
    const keys = try r.tensor(rk, cap, 256);
    const values = try r.tensor(rv, cap, 256);
    var want: [q.len]u16 = undefined;
    var got: [q.len]u16 = undefined;
    const y = try r.tensor(&want, 8, 2048);
    for ([_]u32{ 0, 40, 2047 }) |kept| for ([_]bool{ false, true }) |causal| {
        const begin: u64 = 4 * cap - 17;
        try k.attend(.{ .q = qt, .k = kt, .v = vt, .keys = keys.buffer, .values = values.buffer, .cap = cap, .begin = begin, .end = begin + kept, .heads = 16, .kv_heads = 2, .dim = 128, .window = 2048, .causal = causal, .scale = 0.125 }, undefined, y);
        try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(&want));
        tf_q4d2_metal_attention(&q, &kb, &vb, rk.ptr, rv.ptr, 8, cap, begin, begin + kept, 2048, @intFromBool(causal), 0.125, &got);
        try t.expectEqualSlices(u16, &want, &got);
    };
}
