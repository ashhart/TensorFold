//! tf_nvfp4_round_kv on the device against core/nvfp4_round.zig on the host: equal bits, rows and cache rows alike.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");

const Gpu = check.Gpu;
const fr = core.nvfp4_round;

fn bf16Of(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return 0x7FC0;
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16); // nearest, ties to even
}

fn f32Of(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn same(a: u16, b: u16) bool {
    return a == b or (isNan(a) and isNan(b)); // any NaN payload is the poisoned group
}

fn isNan(x: u16) bool {
    return x & 0x7f80 == 0x7f80 and x & 0x7f != 0;
}

/// Rows of 512 values (4 key heads of 128): random spreads, exact e2m1 midpoints, zeros, infinities and a NaN.
pub fn run(gpu: Gpu) !void {
    const a = gpu.gpa;
    const n = 97;
    const width = 512;
    const ctx = 200;
    var prng = std.Random.DefaultPrng.init(1126);
    const r = prng.random();
    const k = try a.alloc(u16, n * width);
    defer a.free(k);
    const v = try a.alloc(u16, n * width);
    defer a.free(v);
    for (k, v, 0..) |*x, *y, i| {
        const spread = std.math.pow(f32, 2, @floatFromInt(r.intRangeAtMost(i32, -12, 10)));
        x.* = bf16Of(@floatCast(r.floatNorm(f64) * spread));
        y.* = bf16Of(@floatCast(r.floatNorm(f64) * @as(f64, if (i % 3 == 0) 1e-3 else 4)));
    }
    const mids = [_]f32{ 6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.25, -2.5, -5, 0, 0, 0, 0, 0 };
    for (mids, 0..) |m, i| k[16 + i] = bf16Of(m); // row 0, group 1: ties under a scale of 1
    @memset(k[32..48], 0); // an all-zero group
    k[64 + 3] = bf16Of(std.math.inf(f32));
    k[width + 5] = bf16Of(std.math.nan(f32)); // row 1, group 0: all NaN
    const want_k = try a.alloc(f32, n * width);
    defer a.free(want_k);
    const want_v = try a.alloc(f32, n * width);
    defer a.free(want_v);
    for (want_k, k) |*w, x| w.* = f32Of(x);
    for (want_v, v) |*w, x| w.* = f32Of(x);
    fr.roundRow(want_k);
    fr.roundRow(want_v);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var rows = try cuda.nvfp4_round.Nvfp4Round.load(gpu.d);
    defer rows.unload();
    const slots = try a.alloc(i32, n);
    defer a.free(slots);
    const pos = try a.alloc(i32, n);
    defer a.free(pos);
    for (slots, pos, 0..) |*sl, *p, i| {
        sl.* = @intCast(i % 2);
        p.* = @intCast(i);
    }
    var bufs: [6]cuda.DeviceBuffer = undefined;
    const sizes = [_]usize{ n * width * 2, n * width * 2, 2 * ctx * width * 2, 2 * ctx * width * 2, n * 4, n * 4 };
    for (&bufs, sizes) |*b, z| b.* = try cuda.DeviceBuffer.alloc(gpu.d, z);
    defer for (&bufs) |*b| b.free();
    try bufs[0].upload(0, std.mem.sliceAsBytes(k));
    try bufs[1].upload(0, std.mem.sliceAsBytes(v));
    try bufs[4].upload(0, std.mem.sliceAsBytes(slots));
    try bufs[5].upload(0, std.mem.sliceAsBytes(pos));
    try rows.kv(s, bufs[0].ptr, bufs[1].ptr, n, width, bufs[2].ptr, bufs[3].ptr, bufs[4].ptr, bufs[5].ptr, ctx);
    try s.synchronize();
    const got = try a.alloc(u16, n * width);
    defer a.free(got);
    const cache = try a.alloc(u16, 2 * ctx * width);
    defer a.free(cache);
    var bad: usize = 0;
    for ([_]usize{ 0, 1 }, [_][]f32{ want_k, want_v }) |which, want| {
        try bufs[which].download(0, std.mem.sliceAsBytes(got));
        try bufs[2 + which].download(0, std.mem.sliceAsBytes(cache));
        for (0..n) |row| for (0..width) |e| {
            const w = bf16Of(want[row * width + e]);
            const g = got[row * width + e];
            const c = cache[(@as(usize, @intCast(slots[row])) * ctx + row) * width + e];
            if (!same(g, w) or !same(c, w)) {
                if (bad < 5) std.debug.print("RESULT nvfp4 round {s} row {d} element {d}: device {x} cache {x}, host {x}\n", .{ if (which == 0) "K" else "V", row, e, g, c, w });
                bad += 1;
            }
        };
    }
    try check.expect(bad == 0, "nvfp4 round: {d} values differ from core nvfp4_round", .{bad});
    check.pass("nvfp4 round: {d} K and V rows of {d} (ties, zeros, inf, NaN) equal core nvfp4_round, rows and cache", .{ n, width });
}
