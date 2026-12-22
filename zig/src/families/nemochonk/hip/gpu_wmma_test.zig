//! NemoChonk's prompt projections on gfx12's matrix cores against the dot2 kernels, on real matrices: error and time.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const weights = @import("weights.zig");
const project = @import("project.zig");
const rig = @import("gpu_rig_test.zig");

const nc = hip.launches.nemochonk;
const Gpu = rig.Gpu;
const gpa = std.testing.allocator;
const io = std.testing.io;

const Case = struct { name: []const u8, p: weights.Projection };

/// `p` (EXL3 or plain fp16) of `rows` rows in fp32, on the matrix cores (`wide`) or not.
fn run(o: hip.ops.Ops, x: hip.ops.Tensor, p: weights.Projection, rows: usize, wide: bool) !hip.ops.Tensor {
    return if (p.exl3 != null) project.trellis(o, x, p, rows, true, wide) else project.plain(o, x, p, rows, true, wide);
}

/// Milliseconds of one projection of `rows` rows on the matrix cores (`wide`) or not, the mean of `reps` after one.
fn time(g: *Gpu, x: hip.ops.Tensor, p: weights.Projection, rows: usize, wide: bool, reps: usize) !f64 {
    const o = g.ops();
    g.arena.reset();
    _ = try run(o, x, p, rows, wide);
    try g.stream.synchronize();
    const t0 = std.Io.Clock.awake.now(io);
    for (0..reps) |_| {
        g.arena.reset();
        _ = try run(o, x, p, rows, wide);
    }
    try g.stream.synchronize();
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(reps));
}

test "NemoChonk prompt rows on the matrix cores equal the dot2 kernels within fp32 sum order (real shapes); time each" {
    const dir = rig.checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const g = try Gpu.open(1 << 30);
    defer g.close();
    if (!g.l.nemochonk.wmma) return error.SkipZigTest;
    // blocks 0..3 hold each kind: GDP with a dense FFN, DSA with a MoE
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 8, .blocks = 4 });
    defer w.deinit();
    var cases: std.ArrayList(Case) = .empty;
    defer cases.deinit(gpa);
    var seen: [3]bool = @splat(false);
    for (w.layers) |l| {
        switch (l.mixer) {
            .gdp => |m| if (!seen[0]) {
                seen[0] = true;
                try cases.appendSlice(gpa, &.{ .{ .name = "gdp.q", .p = m.q }, .{ .name = "gdp.k", .p = m.k }, .{ .name = "gdp.v", .p = m.v }, .{ .name = "gdp.z", .p = m.z }, .{ .name = "gdp.o", .p = m.o }, .{ .name = "gdp.decay", .p = m.decay }, .{ .name = "gdp.beta", .p = m.beta } });
            },
            .dsa => |m| try cases.appendSlice(gpa, &.{ .{ .name = "dsa.q", .p = m.q }, .{ .name = "dsa.k", .p = m.k }, .{ .name = "dsa.o", .p = m.o }, .{ .name = "dsa.wq", .p = m.wq }, .{ .name = "dsa.wk", .p = m.wk }, .{ .name = "dsa.weights", .p = m.weights } }),
        }
        switch (l.ffn) {
            .dense => |f| if (!seen[1]) {
                seen[1] = true;
                try cases.appendSlice(gpa, &.{ .{ .name = "dense.w1", .p = f.w1 }, .{ .name = "dense.w2", .p = f.w2 } });
            },
            .moe => |m| try cases.appendSlice(gpa, &.{ .{ .name = "moe.down", .p = m.down }, .{ .name = "moe.up", .p = m.up }, .{ .name = "shared.w1", .p = m.shared_w1 }, .{ .name = "shared.w2", .p = m.shared_w2 }, .{ .name = "moe.gate", .p = m.gate } }),
            .none => {},
        }
    }
    try std.testing.expectEqual(@as(usize, 20), cases.items.len);
    const most = 256;
    var rng = std.Random.DefaultPrng.init(0x574D);
    const xb = try gpa.alloc(u16, most * 12288);
    defer gpa.free(xb);
    const o = g.ops();
    for (xb) |*v| {
        const f = rng.random().floatNorm(f32);
        v.* = if (o.bf16) @truncate(@as(u32, @bitCast(f)) >> 16) else @bitCast(@as(f16, @floatCast(f)));
    }
    var dx = try g.upload(xb);
    defer dx.free();
    const x: hip.ops.Tensor = .{ .ptr = @intFromPtr(dx.ptr), .kind = if (o.bf16) .bf16 else .f16 };
    for (cases.items) |cs| {
        const p = cs.p;
        const k2 = if (p.exl3) |h| h.halves else 0;
        try std.testing.expect(if (k2 != 0) nc.wmmaFits(&g.l, k2, most, p.k, p.n) else nc.plainWmmaFits(&g.l, @backingInt(x.kind), most, p.n, p.k));
        // a prompt's last chunk has any row count: tiles and slabs with rows past the end
        for ([_]usize{ 17, 41, 129, 255, 256 }) |rows| {
            var outs: [2][]f32 = undefined;
            for ([_]bool{ false, true }, &outs) |wide, *out| {
                g.arena.reset();
                const y = try run(o, x, p, rows, wide);
                try g.stream.synchronize();
                out.* = try g.download(f32, y.ptr, rows * p.n);
            }
            defer for (outs) |v| gpa.free(v);
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            var worst: f64 = 0;
            var top: f64 = 0;
            for (outs[0], outs[1]) |a, b| {
                dot += @as(f64, a) * b;
                na += @as(f64, a) * a;
                nb += @as(f64, b) * b;
                worst = @max(worst, @abs(@as(f64, a) - b));
                top = @max(top, @abs(@as(f64, a)));
            }
            const cos = dot / @sqrt(na * nb);
            if (rows == most or cos < 0.9999999 or worst > 1e-4 * top) {
                std.debug.print("  nemochonk wmma {s:<11} [{d}, {d}] k2 {d} sk {d}, {d} rows: cosine {d:.9}, max abs error {e:.3} (max abs {d:.3})\n", .{ cs.name, p.k, p.n, k2, if (k2 != 0) nc.wmmaSlices(p.k, p.n) else 1, rows, cos, worst, top });
            }
            try std.testing.expect(cos > 0.999999 and worst < 1e-4 * top);
        }
    }
    // each path's time by row count: where `nc.wmma_rows` comes from
    for (cases.items) |cs| {
        std.debug.print("  nemochonk wmma {s:<11} ms (dot2, matrix):", .{cs.name});
        for ([_]usize{ 8, 16, 24, 32, 64, 128, 256 }) |rows| {
            std.debug.print("  {d} rows {d:.3} {d:.3};", .{ rows, try time(g, x, cs.p, rows, false, 5), try time(g, x, cs.p, rows, true, 5) });
        }
        std.debug.print("\n", .{});
    }
}
