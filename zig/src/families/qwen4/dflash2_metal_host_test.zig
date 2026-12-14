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
test "Qwen4 DFlash2 Metal RMS: serial FP32 squares at full width and both query/key head counts" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    for ([_]u32{ 8, 128 }) |rows| {
        const words = try a.alloc(u16, rows * 2048);
        defer a.free(words);
        random(words, 17, 8);
        const want = try a.alloc(u16, words.len);
        defer a.free(want);
        const got = try a.alloc(u16, words.len);
        defer a.free(got);
        for ([_][2]u32{ .{ 1, 2048 }, .{ 16, 128 }, .{ 2, 128 } }) |shape| {
            const width = shape[0] * shape[1];
            const count = rows * width;
            const x = try r.tensor(words[0..count], rows, width);
            const y = try r.tensor(want[0..count], rows, width);
            const gain = try a.alloc(f32, shape[1]);
            defer a.free(gain);
            for (gain, 0..) |*g, i| g.* = hk.round(1 + @as(f32, @floatFromInt(i % 17)) / 64);
            const w = try r.b.upload(std.mem.sliceAsBytes(gain));
            defer r.b.release(w);
            try k.rms(x, .{ .buffer = w, .offset = 0, .rows = 1, .width = gain.len, .kind = .f32 }, shape[0], shape[1], 1e-6, y);
            try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(want[0..count]));
            tf_q4d2_metal_rms(words.ptr, gain.ptr, rows, shape[0], shape[1], 1e-6, got.ptr);
            try t.expectEqualSlices(u16, want[0..count], got[0..count]);
        }
    }
}
test "Qwen4 DFlash2 Metal RMS: nonfinite heads use the contract NaN convention without changing the oracle" {
    const bits = @import("../../../tests/contract/qwen4_dflash2_bits.zig");
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    var words: [8 * 2048]u16 = undefined;
    var want: [words.len]u16 = @splat(0xa5a5);
    var got: [words.len]u16 = undefined;
    try t.expectEqual(@as(u16, 0x7fc1), hk.bf(hk.f(0x7fc1)));
    for ([_]u32{ 128, 2048 }) |dim| {
        random(&words, 17, 8);
        words[0] = 0x7fc1;
        words[2047] = 0x7f80;
        words[2048] = 0xff80;
        const x = try r.tensor(&words, 8, 2048);
        const y = try r.tensor(&want, 8, 2048);
        const gain = try a.alloc(f32, dim);
        defer a.free(gain);
        for (gain, 0..) |*g, i| g.* = hk.round(1 + @as(f32, @floatFromInt(i % 17)) / 64);
        const w = try r.b.upload(std.mem.sliceAsBytes(gain));
        defer r.b.release(w);
        try k.rms(x, .{ .buffer = w, .offset = 0, .rows = 1, .width = dim, .kind = .f32 }, 2048 / dim, dim, 1e-6, y);
        try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(&want));
        tf_q4d2_metal_rms(&words, gain.ptr, 8, 2048 / dim, dim, 1e-6, &got);
        try bits.arithmetic(std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&got));
        try t.expect(std.math.isNan(hk.f(got[0])));
    }
}
test "Qwen4 DFlash2 Metal RoPE: both query/key head counts and absorb rows match the host bits" {
    var r: Rig = .{};
    defer r.deinit();
    var k: K = .{ .a = a, .b = &r.b };
    var pos: [128]u64 = undefined;
    var pi: [128]i32 = undefined;
    const positions = [_]u64{ 0, 1, 7, 2047, 2048, 70000, 1048575, 1048576 };
    for (&pos, &pi, 0..) |*p0, *p1, i| {
        p0.* = positions[i % positions.len];
        p1.* = @intCast(p0.*);
    }
    for ([_]u32{ 8, 128 }) |rows| for ([_]u32{ 16, 2 }) |heads| {
        const width = heads * 128;
        const words = try a.alloc(u16, rows * width);
        defer a.free(words);
        random(words, 18, 4);
        const want = try a.alloc(u16, words.len);
        defer a.free(want);
        const got = try a.alloc(u16, words.len);
        defer a.free(got);
        const x = try r.tensor(words, rows, width);
        const y = try r.tensor(want, rows, width);
        try k.rope(x, pos[0..rows], heads, 128, 1e7, y);
        try r.b.read(y.buffer, 0, std.mem.sliceAsBytes(want));
        const table = try hk.rope_table.build(a, pos[0..rows], 128, 1e7);
        defer a.free(table);
        tf_q4d2_metal_rope(words.ptr, pi[0..rows].ptr, table.ptr, rows, heads, 128, got.ptr);
        try t.expectEqualSlices(u16, want, got);
        try t.expectEqualSlices(u16, words[0..width], got[0..width]);
    };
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
