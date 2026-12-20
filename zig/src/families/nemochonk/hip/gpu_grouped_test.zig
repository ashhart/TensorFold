//! NemoChonk's prompt experts grouped by expert against a pair a row, on a real MoE layer: same bits, and the time.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const weights = @import("weights.zig");
const ffn = @import("ffn.zig");
const rig = @import("gpu_rig_test.zig");

const nc = hip.launches.nemochonk;
const Gpu = rig.Gpu;
const checkpointDir = rig.checkpointDir;
const gpa = std.testing.allocator;
const io = std.testing.io;

test "NemoChonk prompt experts grouped by expert equal a pair a row (VRAM and host tiers, 256 rows); time each" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var first: usize = 0;
    while (c.blocks()[first].ffn != .moe) first += 1;
    const g = try Gpu.open(512 << 20);
    defer g.close();
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 400, .blocks = first + 1 });
    defer w.deinit();
    const m = w.layers[first].ffn.moe;
    const sh = ffn.Shape.of(&c);
    const o = g.ops();
    const rows = 256;
    const pairs = rows * sh.top_k;
    g.l.nemochonk.grouped_wide = 0;
    var rng = std.Random.DefaultPrng.init(0x4E47);
    const zb = try gpa.alloc(u16, rows * sh.latent);
    defer gpa.free(zb);
    for (zb) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    const ids = try gpa.alloc(i32, pairs);
    defer gpa.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(((i / sh.top_k) * 7919 + (i % sh.top_k) * 51) % sh.experts);
    var dz = try g.upload(zb);
    defer dz.free();
    var dp = try g.upload(ids);
    defer dp.free();
    const z: hip.ops.Tensor = .{ .ptr = @intFromPtr(dz.ptr), .kind = if (o.bf16) .bf16 else .f16 };
    for ([_]weights.Tier{ m.vram.?, m.host.? }, [_][]const u8{ "VRAM", "host" }) |t, name| {
        try std.testing.expect(ffn.groupable(t, pairs));
        var ms: [2]f64 = undefined;
        var outs: [2][]f32 = undefined;
        for (0..2) |k| {
            g.arena.reset();
            const y = try ffn.tierBy(o, t, sh, z, @intFromPtr(dp.ptr), pairs, k == 1);
            try g.stream.synchronize();
            outs[k] = try g.download(f32, y, pairs * sh.latent);
            const t0 = std.Io.Clock.awake.now(io);
            for (0..3) |_| {
                g.arena.reset();
                _ = try ffn.tierBy(o, t, sh, z, @intFromPtr(dp.ptr), pairs, k == 1);
            }
            try g.stream.synchronize();
            ms[k] = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 3e6;
        }
        defer for (outs) |x| gpa.free(x);
        var same: usize = 0;
        for (outs[0], outs[1]) |u, v| same += @intFromBool(@as(u32, @bitCast(u)) == @as(u32, @bitCast(v)));
        std.debug.print("  nemochonk {s} tier, {d} experts: a pair a row {d:.2} ms, grouped {d:.2} ms; {d} of {d} values bit-equal\n", .{ name, t.count, ms[0], ms[1], same, outs[0].len });
        try std.testing.expectEqualSlices(f32, outs[0], outs[1]);
    }
}

test "NemoChonk grouped prompt experts on the matrix cores equal dot2 within fp32 sum order, by rows an expert; time each" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var first: usize = 0;
    while (c.blocks()[first].ffn != .moe) first += 1;
    const g = try Gpu.open(512 << 20);
    defer g.close();
    if (!g.l.nemochonk.wmma) return error.SkipZigTest;
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 400, .blocks = first + 1 });
    defer w.deinit();
    const t = w.layers[first].ffn.moe.vram.?;
    const sh = ffn.Shape.of(&c);
    const o = g.ops();
    const remap = try g.download(i32, t.remap, sh.experts);
    defer gpa.free(remap);
    const global = try gpa.alloc(i32, t.count);
    defer gpa.free(global);
    for (remap, 0..) |at, e| if (at >= 0) {
        global[@intCast(at)] = @intCast(e);
    };
    const most = 256 * sh.top_k;
    var rng = std.Random.DefaultPrng.init(0x4E48);
    const zb = try gpa.alloc(u16, most / sh.top_k * sh.latent);
    defer gpa.free(zb);
    for (zb) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    var dz = try g.upload(zb);
    defer dz.free();
    const z: hip.ops.Tensor = .{ .ptr = @intFromPtr(dz.ptr), .kind = if (o.bf16) .bf16 else .f16 };
    const ids = try gpa.alloc(i32, most);
    defer gpa.free(ids);
    // a linear's input, [most, k] for k up to `inter`, and its output before a run
    const xb = try gpa.alloc(u16, most * sh.inter);
    defer gpa.free(xb);
    for (xb) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    var dx = try g.upload(xb);
    defer dx.free();
    const blank = try gpa.alloc(f32, most * sh.inter);
    defer gpa.free(blank);
    // from the tier's last expert; 0: expert j has 1 + j % 40 rows and the kernels share them at the served threshold
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 8, 10, 12, 15, 16, 17, 24, 32, 33, 64, 100, 128, 129, 200 }) |per| {
        const pairs = if (per == 0) most else @min(most, t.count * per) / sh.top_k * sh.top_k;
        var e: usize = 0;
        var left: usize = 1;
        for (ids[0..pairs], 0..) |*v, i| {
            if (per == 0 and left == 0) {
                e += 1;
                left = 1 + e % 40;
            }
            left -= @intFromBool(per == 0);
            v.* = global[t.count - 1 - (if (per == 0) e else i / per) % t.count];
        }
        var dp = try g.upload(ids[0..pairs]);
        defer dp.free();
        // each linear alone, on one sort: the matrix cores first, into rows of NaN that a kernel must fill
        g.arena.reset();
        const local = try o.arena.of(i32, pairs);
        try o.moeLocalize(@intFromPtr(dp.ptr), t.remap, local, pairs, t.count);
        const order = try o.arena.of(i32, pairs);
        const slot = try o.arena.of(i32, pairs);
        const offsets = try o.arena.of(i32, t.count + 1);
        try nc.sortPairs(o.l, local, pairs, t.count, order, slot, offsets, o.stream);
        var worst: f64 = 1;
        var rel: f64 = 0;
        for ([_]weights.Projection{ t.w1, t.w2 }, [_][2]usize{ .{ sh.latent, sh.inter }, .{ sh.inter, sh.latent } }) |p, kn| {
            const e3 = p.exl3.?;
            const xh = try o.arena.take(pairs * kn[0] * 2);
            try nc.rotInSorted(o.l, @intFromPtr(dx.ptr), @backingInt(z.kind), 1, true, e3.suh, local, order, offsets, t.count, xh, pairs, kn[0], o.stream);
            var outs: [2][]f32 = undefined;
            for ([_]usize{ 1, 0 }) |k| {
                @memset(blank[0 .. pairs * kn[1]], std.math.nan(f32));
                var dy = try g.upload(blank[0 .. pairs * kn[1]]);
                defer dy.free();
                g.l.nemochonk.grouped_wide = if (per == 0) k * nc.grouped_wide_rows else k;
                try nc.linearGrouped(o.l, xh, e3.trellis, e3.halves, e3.svh, offsets, t.count, @intFromPtr(dy.ptr), pairs, kn[0], kn[1], o.stream);
                try g.stream.synchronize();
                outs[k] = try g.download(f32, @intFromPtr(dy.ptr), pairs * kn[1]);
            }
            defer for (outs) |x| gpa.free(x);
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            var err: f32 = 0;
            var top: f32 = 0;
            for (outs[0], outs[1]) |u, v| {
                try std.testing.expect(!std.math.isNan(u) and !std.math.isNan(v));
                dot += @as(f64, u) * v;
                na += @as(f64, u) * u;
                nb += @as(f64, v) * v;
                err = @max(err, @abs(u - v));
                top = @max(top, @abs(u));
            }
            worst = @min(worst, dot / @sqrt(na * nb));
            rel = @max(rel, err / top);
        }
        var ms: [2]f64 = undefined;
        for (0..2) |k| {
            g.l.nemochonk.grouped_wide = if (per == 0) k * nc.grouped_wide_rows else k;
            g.arena.reset();
            _ = try ffn.tierBy(o, t, sh, z, @intFromPtr(dp.ptr), pairs, true);
            try g.stream.synchronize();
            const t0 = std.Io.Clock.awake.now(io);
            for (0..5) |_| {
                g.arena.reset();
                _ = try ffn.tierBy(o, t, sh, z, @intFromPtr(dp.ptr), pairs, true);
            }
            try g.stream.synchronize();
            ms[k] = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 5e6;
        }
        std.debug.print("  nemochonk grouped, {d} rows an expert, {d} experts: w1 and w2 cosine {d:.9}, max abs error {e:.3} of the max abs; the tier dot2 {d:.3} ms, matrix {d:.3} ms\n", .{ per, if (per == 0) e + 1 else (pairs + per - 1) / per, worst, rel, ms[0], ms[1] });
        try std.testing.expect(worst > 0.999999 and rel < 1e-4);
    }
}
