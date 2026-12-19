//! GPU accuracy, fused-producer & invariance tests for opt-in gfx12 FP8 EXL3 dense prefill kernels.

const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_dense_fused.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

pub const ErrStats = struct { rel_l2: f64, cos_sim: f64, max_abs: f64 };

pub fn errStats(ref: []const f32, got: []const f32) ErrStats {
    var d2: f64 = 0;
    var r2: f64 = 0;
    var g2: f64 = 0;
    var dot: f64 = 0;
    var ma: f64 = 0;
    for (ref, got) |a, b| {
        const fa: f64 = a;
        const fb: f64 = b;
        const diff = fb - fa;
        d2 += diff * diff;
        r2 += fa * fa;
        g2 += fb * fb;
        dot += fa * fb;
        ma = @max(ma, @abs(diff));
    }
    return .{
        .rel_l2 = if (r2 > 0) @sqrt(d2 / r2) else 0,
        .cos_sim = if (r2 > 0 and g2 > 0) dot / @sqrt(r2 * g2) else 1,
        .max_abs = ma,
    };
}

test "exl3 fp8 dense + quantXhGroup + denseFused match FP16 within FP8 error bound and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xF812 };
    const m: usize = 269;
    const k: usize = 512;
    const n: usize = 256;
    const nb_k: usize = k / 128;
    const w = fmt.Width{ .halves = 12 };
    const st = h.stridesOf(w, k, n, false);

    const x = try h.randomBf16(&rng, m * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);
    const tr = try h.randomTrellis(&rng, w, k, n);
    defer gpa.free(tr);

    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dt = try t.upload(tr);
    defer dt.free();
    var dxh16 = try t.alloc(m * k * 2);
    defer dxh16.free();
    var dxh8 = try t.alloc(m * k);
    defer dxh8.free();
    var dxa = try t.alloc(m * nb_k * 4);
    defer dxa.free();
    var dxh8_a = try t.alloc(k);
    defer dxh8_a.free();
    var dxa_a = try t.alloc(nb_k * 4);
    defer dxa_a.free();
    var dy16 = try t.alloc(m * n * 4);
    defer dy16.free();
    var dy8 = try t.alloc(m * n * 4);
    defer dy8.free();
    var dy8_q = try t.alloc(m * n * 4);
    defer dy8_q.free();
    var dy8_alone = try t.alloc(n * 4);
    defer dy8_alone.free();

    try pre.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 2, .suh = .{ at(dsuh), 0, 0, 0 }, .xh = .{ at(dxh16), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    try pre.dense(&t.on, 12, .{ .mat = .{ .xh = at(dxh16), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy16), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

    // 1. rotInGroup + dense FP8 (per-128-K block scales) vs exact FP16
    try fp8.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 2, .suh = .{ at(dsuh), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8), 0, 0, 0 }, .xa_blk = .{ at(dxa), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8), .xa_blk = at(dxa), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy8), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

    // 2. --alone == --serial on row 173 (full rotInGroup + dense on 1 row vs batched m=269)
    const row_chk: usize = 173;
    try fp8.rotInGroup(&t.on, .{ .x = at(dx) + row_chk * k * 2, .x_kind = 2, .suh = .{ at(dsuh), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8_a), 0, 0, 0 }, .xa_blk = .{ at(dxa_a), 0, 0, 0 }, .count = 1, .m = 1, .k = k, .m0 = 0 }, 1, t.stream.handle);
    try fp8.dense(&t.on, 12, .{ .mat = .{ .xh_fp8 = at(dxh8_a), .xa_blk = at(dxa_a), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy8_alone), .y_kind = 0, .n = n }, .m = 1, .k = k, .m0 = 0, .m_count = 1, .nb0 = 0 }, n / 128, t.stream.handle);

    // 3. quantXhGroup (fallback from FP16 xh) + denseGroup FP8
    try fp8.quantXhGroup(&t.on, .{ .xh = .{ at(dxh16), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8), 0, 0, 0 }, .xa_blk = .{ at(dxa), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    var mats: [fp8.max_group]fp8.DenseMat = @splat(std.mem.zeroes(fp8.DenseMat));
    mats[0] = .{ .xh_fp8 = at(dxh8), .xa_blk = at(dxa), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy8_q), .y_kind = 0, .n = n };
    try fp8.denseGroup(&t.on, 12, .{ .mats = mats, .count = 1, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

    // 4. denseFused FP8 (hc_write epilogue) vs FP16 denseFused
    const streams: usize = 4;
    const h0 = try h.randomBf16(&rng, m * streams * n);
    defer gpa.free(h0);
    const inj = try h.randomBf16(&rng, m * streams);
    defer gpa.free(inj);
    var dh16 = try t.upload(h0);
    defer dh16.free();
    var dh8 = try t.upload(h0);
    defer dh8.free();
    var dinj = try t.upload(inj);
    defer dinj.free();
    var dp16 = try t.alloc(m * streams * (n / 128) * 4);
    defer dp16.free();
    var dp8 = try t.alloc(m * streams * (n / 128) * 4);
    defer dp8.free();
    try fus.denseFused(&t.on, 12, .{
        .xh = at(dxh16),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .rinv = 0,
        .out = at(dh16),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dp16),
        .kind = 2,
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = streams,
        .gate_stride = 1,
        .gate_off = 0,
        .m = m,
        .k = k,
        .n = n,
        .m0 = 0,
        .m_count = m,
        .nb0 = 0,
    }, n / 128, t.stream.handle);
    try fp8.denseFused(&t.on, 12, .{
        .xh_fp8 = at(dxh8),
        .xa_blk = at(dxa),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .rinv = 0,
        .out = at(dh8),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dp8),
        .kind = 2,
        .epi_mode = @backingInt(fus.EpiMode.hc_write),
        .streams = streams,
        .gate_stride = 1,
        .gate_off = 0,
        .m = m,
        .k = k,
        .n = n,
        .m0 = 0,
        .m_count = m,
        .nb0 = 0,
    }, n / 128, t.stream.handle);
    try t.stream.synchronize();

    const y16 = try rig.download(f32, dy16);
    defer gpa.free(y16);
    const y8 = try rig.download(f32, dy8);
    defer gpa.free(y8);
    const y8q = try rig.download(f32, dy8_q);
    defer gpa.free(y8q);
    const y8a = try rig.download(f32, dy8_alone);
    defer gpa.free(y8a);

    const e1 = errStats(y16, y8);
    const e2 = errStats(y16, y8q);
    try std.testing.expect(e1.rel_l2 < 0.04 and e1.cos_sim > 0.999);
    try std.testing.expect(e2.rel_l2 < 0.04 and e2.cos_sim > 0.999);
    for (0..n) |j| {
        try std.testing.expectEqual(@as(u32, @bitCast(y8[row_chk * n + j])), @as(u32, @bitCast(y8a[j])));
    }

    const hb16 = try rig.download(u16, dh16);
    defer gpa.free(hb16);
    const hb8 = try rig.download(u16, dh8);
    defer gpa.free(hb8);
    var f16_v = try gpa.alloc(f32, hb16.len);
    defer gpa.free(f16_v);
    var f8_v = try gpa.alloc(f32, hb8.len);
    defer gpa.free(f8_v);
    for (hb16, hb8, 0..) |a, b, idx| {
        f16_v[idx] = @floatCast(rig.bf16Value(a));
        f8_v[idx] = @floatCast(rig.bf16Value(b));
    }
    const ef = errStats(f16_v, f8_v);
    try std.testing.expect(ef.rel_l2 < 0.04 and ef.cos_sim > 0.999);
}
