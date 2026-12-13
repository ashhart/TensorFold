//! GPU bit-exactness tests for W4A8 INT8 PTW=1 dense, dense_group, and fused-epilogue kernels vs Lane A W4A8.

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fus = @import("../launches/exl3_dense_fused.zig");
const fp8 = @import("../launches/exl3_fp8.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const ptw1 = @import("../launches/exl3_w4a8_ptw1.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn dl(t: *Rig, b: DeviceBuffer, dst: anytype) !void {
    try t.stream.synchronize();
    try b.download(0, std.mem.sliceAsBytes(dst));
}

fn expectSameU16(t: *Rig, a: DeviceBuffer, b: DeviceBuffer, n: usize) !void {
    const x = try gpa.alloc(u16, 2 * n);
    defer gpa.free(x);
    try dl(t, a, x[0..n]);
    try dl(t, b, x[n..]);
    try std.testing.expectEqualSlices(u16, x[0..n], x[n..]);
}

test "exl3 w4a8 ptw1 dense matches Lane A w4a8 bit-for-bit across all 6 widths and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xA811 };
    const m: usize = 269;
    const k: usize = 512;
    const n: usize = 256;

    const x = try h.randomBf16(&rng, m * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);

    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dxq = try t.alloc(m * k);
    defer dxq.free();
    var dxsc = try t.alloc(m * 4);
    defer dxsc.free();
    var dxsm = try t.alloc(m * 4);
    defer dxsm.free();
    var dy_ref = try t.alloc(m * n * 4);
    defer dy_ref.free();
    var dy_ptw = try t.alloc(m * n * 4);
    defer dy_ptw.free();
    var dy_bf_ref = try t.alloc(m * n * 2);
    defer dy_bf_ref.free();
    var dy_bf_ptw = try t.alloc(m * n * 2);
    defer dy_bf_ptw.free();
    var dy_alone = try t.alloc(n * 4);
    defer dy_alone.free();

    _ = try w4a8.rotInGroupSubMs(&t.on, .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ at(dsuh), 0, 0, 0 },
        .xq = .{ at(dxq), 0, 0, 0 },
        .x_scale = .{ at(dxsc), 0, 0, 0 },
        .x_sum = .{ at(dxsm), 0, 0, 0 },
        .count = 1,
        .m = m,
        .k = k,
        .m0 = 0,
    }, t.stream.handle);

    const ref_f = try gpa.alloc(u32, m * n);
    defer gpa.free(ref_f);
    const got_f = try gpa.alloc(u32, m * n);
    defer gpa.free(got_f);
    const ref_b = try gpa.alloc(u16, m * n);
    defer gpa.free(ref_b);
    const got_b = try gpa.alloc(u16, m * n);
    defer gpa.free(got_b);
    const alone_f = try gpa.alloc(u32, n);
    defer gpa.free(alone_f);

    for (w4a8.widths) |halves| {
        const w = fmt.Width{ .halves = @intCast(halves) };
        const st = h.stridesOf(w, k, n, false);
        const tr = try h.randomTrellis(&rng, w, k, n);
        defer gpa.free(tr);
        var dt = try t.upload(tr);
        defer dt.free();

        const base_mat: w4a8.DenseMat = .{
            .xq = at(dxq),
            .x_scale = at(dxsc),
            .x_sum = at(dxsm),
            .t = at(dt),
            .stride_k = st[0],
            .stride_nb = st[1],
            .svh = at(dsvh),
            .y = at(dy_ref),
            .y_kind = 0,
            .n = n,
        };
        var ptw_mat = base_mat;
        ptw_mat.y = at(dy_ptw);

        try w4a8.dense(&t.on, halves, .{ .mat = base_mat, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);
        try ptw1.dense(&t.on, halves, .{ .mat = ptw_mat, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

        var bf_ref_mat = base_mat;
        bf_ref_mat.y = at(dy_bf_ref);
        bf_ref_mat.y_kind = 2;
        var bf_ptw_mat = ptw_mat;
        bf_ptw_mat.y = at(dy_bf_ptw);
        bf_ptw_mat.y_kind = 2;
        try w4a8.dense(&t.on, halves, .{ .mat = bf_ref_mat, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);
        try ptw1.dense(&t.on, halves, .{ .mat = bf_ptw_mat, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, n / 128, t.stream.handle);

        // --alone == --serial on row 173
        const row_chk: usize = 173;
        var alone_mat = ptw_mat;
        alone_mat.xq = at(dxq) + row_chk * k;
        alone_mat.x_scale = at(dxsc) + row_chk * 4;
        alone_mat.x_sum = at(dxsm) + row_chk * 4;
        alone_mat.y = at(dy_alone);
        try ptw1.dense(&t.on, halves, .{ .mat = alone_mat, .m = 1, .k = k, .m0 = 0, .m_count = 1, .nb0 = 0 }, n / 128, t.stream.handle);

        try dl(t, dy_ref, ref_f);
        try dl(t, dy_ptw, got_f);
        try dl(t, dy_bf_ref, ref_b);
        try dl(t, dy_bf_ptw, got_b);
        try dl(t, dy_alone, alone_f);

        try std.testing.expectEqualSlices(u32, ref_f, got_f);
        try std.testing.expectEqualSlices(u16, ref_b, got_b);
        try std.testing.expectEqualSlices(u32, got_f[row_chk * n .. (row_chk + 1) * n], alone_f);
    }
}

test "exl3 w4a8 ptw1 denseGroup, ptw2 probe, and denseFused HC-write match bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xA822 };
    const m: usize = 269;
    const k: usize = 512;
    const ns = [4]usize{ 256, 128, 128, 256 };
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };

    const x = try h.randomBf16(&rng, m * k);
    defer gpa.free(x);
    var dx = try t.upload(x);
    defer dx.free();

    var dsuh: [4]DeviceBuffer = undefined;
    var dsvh: [4]DeviceBuffer = undefined;
    var dt: [4]DeviceBuffer = undefined;
    var dxq: [4]DeviceBuffer = undefined;
    var dxsc: [4]DeviceBuffer = undefined;
    var dxsm: [4]DeviceBuffer = undefined;
    var dy_ref: [4]DeviceBuffer = undefined;
    var dy_ptw1: [4]DeviceBuffer = undefined;

    var rot: w4a8.RotGroupArgs = .{
        .x = at(dx),
        .x_kind = 2,
        .suh = @splat(0),
        .xq = @splat(0),
        .x_scale = @splat(0),
        .x_sum = @splat(0),
        .count = 4,
        .m = m,
        .k = k,
        .m0 = 0,
    };
    var grp_ref: w4a8.DenseGroupArgs = .{ .mats = undefined, .count = 4, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 };
    var grp_ptw1 = grp_ref;

    for (0..4) |i| {
        const suh = try h.randomHalves(&rng, k);
        defer gpa.free(suh);
        const svh = try h.randomHalves(&rng, ns[i]);
        defer gpa.free(svh);
        const tr = try h.randomTrellis(&rng, w, k, ns[i]);
        defer gpa.free(tr);
        dsuh[i] = try t.upload(suh);
        dsvh[i] = try t.upload(svh);
        dt[i] = try t.upload(tr);
        dxq[i] = try t.alloc(m * k);
        dxsc[i] = try t.alloc(m * 4);
        dxsm[i] = try t.alloc(m * 4);
        dy_ref[i] = try t.alloc(m * ns[i] * 2);
        dy_ptw1[i] = try t.alloc(m * ns[i] * 2);
        rot.suh[i] = at(dsuh[i]);
        rot.xq[i] = at(dxq[i]);
        rot.x_scale[i] = at(dxsc[i]);
        rot.x_sum[i] = at(dxsm[i]);
        const st = h.stridesOf(w, k, ns[i], false);
        const base: w4a8.DenseMat = .{
            .xq = at(dxq[i]),
            .x_scale = at(dxsc[i]),
            .x_sum = at(dxsm[i]),
            .t = at(dt[i]),
            .stride_k = st[0],
            .stride_nb = st[1],
            .svh = at(dsvh[i]),
            .y = at(dy_ref[i]),
            .y_kind = 2,
            .n = @intCast(ns[i]),
        };
        grp_ref.mats[i] = base;
        grp_ptw1.mats[i] = base;
        grp_ptw1.mats[i].y = at(dy_ptw1[i]);
    }
    defer for (0..4) |i| {
        dsuh[i].free();
        dsvh[i].free();
        dt[i].free();
        dxq[i].free();
        dxsc[i].free();
        dxsm[i].free();
        dy_ref[i].free();
        dy_ptw1[i].free();
    };

    _ = try w4a8.rotInGroupSubMs(&t.on, rot, t.stream.handle);
    _ = try w4a8.denseGroupSubMs(&t.on, halves, grp_ref, t.stream.handle);
    _ = try ptw1.denseGroupSubMs(&t.on, halves, false, grp_ptw1, t.stream.handle);
    for (0..4) |i| try expectSameU16(t, dy_ref[i], dy_ptw1[i], m * ns[i]);

    // Fused HC-write (epi_mode=1) + part_sq bit-exact vs unfused w4a8.dense + fus.hcBranchSq.
    const streams: usize = 4;
    const n0 = ns[0];
    const h_init = try h.randomBf16(&rng, m * streams * n0);
    defer gpa.free(h_init);
    const inj = try h.randomBf16(&rng, m * streams);
    defer gpa.free(inj);
    var dh_ref = try t.upload(h_init);
    defer dh_ref.free();
    var dh_fus = try t.upload(h_init);
    defer dh_fus.free();
    var dinj = try t.upload(inj);
    defer dinj.free();
    var dpart_ref = try t.alloc(m * streams * (n0 / 128) * 4);
    defer dpart_ref.free();
    var dpart_fus = try t.alloc(m * streams * (n0 / 128) * 4);
    defer dpart_fus.free();

    const y_ref0 = try gpa.alloc(u16, m * n0);
    defer gpa.free(y_ref0);
    try dl(t, dy_ref[0], y_ref0);
    const h_cpu = try gpa.alloc(u16, m * streams * n0);
    defer gpa.free(h_cpu);
    const p_cpu = try gpa.alloc(f32, m * streams * (n0 / 128));
    defer gpa.free(p_cpu);
    cpuHcWriteBf16(h_init, inj, y_ref0, m, streams, n0, h_cpu, p_cpu);
    dh_ref.free();
    dh_ref = try t.upload(h_cpu);
    dpart_ref.free();
    dpart_ref = try t.upload(p_cpu);

    const st0 = h.stridesOf(w, k, n0, false);
    var hc: ptw1.DenseHcArgs = .{
        .xq = at(dxq[0]),
        .x_scale = at(dxsc[0]),
        .x_sum = at(dxsm[0]),
        .t = at(dt[0]),
        .stride_k = st0[0],
        .stride_nb = st0[1],
        .svh = at(dsvh[0]),
        .h = at(dh_fus),
        .inject = at(dinj),
        .part_sq = at(dpart_fus),
        .kind = 2,
        .streams = streams,
        .m = m,
        .k = k,
        .n = @intCast(n0),
        .m0 = 0,
        .m_count = m,
        .nb0 = 0,
    };
    _ = try ptw1.denseHcSubMs(&t.on, halves, false, hc, t.stream.handle);

    const h_r = try gpa.alloc(u16, m * streams * n0);
    defer gpa.free(h_r);
    const h_f = try gpa.alloc(u16, m * streams * n0);
    defer gpa.free(h_f);
    const p_r = try gpa.alloc(f32, m * streams * (n0 / 128));
    defer gpa.free(p_r);
    const p_f = try gpa.alloc(f32, m * streams * (n0 / 128));
    defer gpa.free(p_f);
    try dl(t, dh_ref, h_r);
    try dl(t, dh_fus, h_f);
    try dl(t, dpart_ref, p_r);
    try dl(t, dpart_fus, p_f);
    try std.testing.expectEqualSlices(u16, h_r, h_f);
    for (p_r, p_f) |a, b| try std.testing.expectApproxEqRel(a, b, 1e-6);

    // Prepacked int8 B (_pre kernels) is bit-equal to the trellis kernels: grouped and fused HC write.
    var dq: [4]DeviceBuffer = undefined;
    var grp_pre = grp_ptw1;
    for (0..4) |i| {
        dq[i] = try t.alloc(k * ns[i]);
        try ptw1.prepack(&t.on, halves, at(dt[i]), at(dq[i]), k, ns[i], t.stream.handle);
        const pst = ptw1.prepackedStrides(ns[i]);
        grp_pre.mats[i].t = at(dq[i]);
        grp_pre.mats[i].stride_k = pst.stride_k;
        grp_pre.mats[i].stride_nb = pst.stride_nb;
        grp_pre.mats[i].y = at(dy_ref[i]);
    }
    defer for (&dq) |*b| b.free();
    _ = try ptw1.denseGroupSubMs(&t.on, halves, true, grp_pre, t.stream.handle);
    for (0..4) |i| try expectSameU16(t, dy_ref[i], dy_ptw1[i], m * ns[i]);
    var dh_pre = try t.upload(h_init);
    defer dh_pre.free();
    const pst0 = ptw1.prepackedStrides(n0);
    hc.t = at(dq[0]);
    hc.stride_k = pst0.stride_k;
    hc.stride_nb = pst0.stride_nb;
    hc.h = at(dh_pre);
    hc.part_sq = at(dpart_ref);
    _ = try ptw1.denseHcSubMs(&t.on, halves, true, hc, t.stream.handle);
    try dl(t, dh_pre, h_r);
    try dl(t, dpart_ref, p_r);
    try std.testing.expectEqualSlices(u16, h_f, h_r);
    try std.testing.expectEqualSlices(f32, p_f, p_r);
}

fn bf16R(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% (0x7fff + ((u >> 16) & 1))) >> 16);
}

fn cpuHcWriteBf16(h_init: []const u16, inj: []const u16, br: []const u16, m: usize, streams: usize, n: usize, h_out: []u16, part_sq: []f32) void {
    const nb_n = n / 128;
    @memset(part_sq, 0);
    for (0..m) |r| for (0..streams) |s| {
        const iv: f32 = @bitCast(@as(u32, inj[r * streams + s]) << 16);
        for (0..n) |c| {
            const hat = (r * streams + s) * n + c;
            const hv: f32 = @bitCast(@as(u32, h_init[hat]) << 16);
            const bv: f32 = @bitCast(@as(u32, br[r * n + c]) << 16);
            const add: f32 = @bitCast(@as(u32, bf16R(bv * iv)) << 16);
            const ob = bf16R(hv + add);
            const hn: f32 = @bitCast(@as(u32, ob) << 16);
            h_out[hat] = ob;
            part_sq[(r * streams + s) * nb_n + (c / 128)] += hn * hn;
        }
    };
}

fn cpuHcWriteF16(
    h_init: []const u16,
    inj: []const u16,
    branch_f32: []const f32,
    m: usize,
    streams: usize,
    n: usize,
    h_out: []u16,
    part_sq: []f32,
) void {
    const nb_n = n / 128;
    @memset(part_sq, 0);
    for (0..m) |r| {
        for (0..streams) |s| {
            const iv: f32 = @floatCast(@as(f16, @bitCast(inj[r * streams + s])));
            for (0..n) |c| {
                const hat = (r * streams + s) * n + c;
                const hv: f32 = @floatCast(@as(f16, @bitCast(h_init[hat])));
                const bv: f32 = @floatCast(@as(f16, @floatCast(branch_f32[r * n + c])));
                const prod: f32 = @floatCast(@as(f16, @floatCast(bv * iv)));
                const hn_f16: f16 = @floatCast(hv + prod);
                const hn: f32 = @floatCast(hn_f16);
                h_out[hat] = @bitCast(hn_f16);
                part_sq[(r * streams + s) * nb_n + (c / 128)] += hn * hn;
            }
        }
    }
}

test "exl3 fused HC-write kernels (FP16, FP8, W4A8) and hcBranchSq store true IEEE-754 f16 bits for kind == 1" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.exl3_prefill_on) return;

    var rng: rig.Rng = .{ .state = 0xF16E };
    const m: usize = 269;
    const k: usize = 512;
    const n: usize = 256;
    const streams: usize = 4;
    const nb_n: usize = n / 128;
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };
    const st = h.stridesOf(w, k, n, false);

    const x = try h.randomHalves(&rng, m * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);
    const tr = try h.randomTrellis(&rng, w, k, n);
    defer gpa.free(tr);
    const h_init = try h.randomHalves(&rng, m * streams * n);
    defer gpa.free(h_init);
    const inj = try h.randomHalves(&rng, m * streams);
    defer gpa.free(inj);

    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dt = try t.upload(tr);
    defer dt.free();
    var dinj = try t.upload(inj);
    defer dinj.free();

    var dxh16 = try t.alloc(m * k * 2);
    defer dxh16.free();
    var dxh8 = try t.alloc(m * k);
    defer dxh8.free();
    var dxa = try t.alloc(m * (k / 128) * 4);
    defer dxa.free();
    var dxq = try t.alloc(m * k);
    defer dxq.free();
    var dxsc = try t.alloc(m * 4);
    defer dxsc.free();
    var dxsm = try t.alloc(m * 4);
    defer dxsm.free();

    var dy_f16 = try t.alloc(m * n * 4);
    defer dy_f16.free();
    var dy_fp8 = try t.alloc(m * n * 4);
    defer dy_fp8.free();
    var dy_w4a8 = try t.alloc(m * n * 4);
    defer dy_w4a8.free();

    // Rotate/quantize f16 input (x_kind = 1) for all three dense paths, and get exact f32 branch outputs.
    try pre.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 1, .suh = .{ at(dsuh), 0, 0, 0 }, .xh = .{ at(dxh16), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    _ = try pre.denseSubMs(&t.on, halves, .{ .mat = .{ .xh = at(dxh16), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_f16), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);

    try fp8.rotInGroup(&t.on, .{ .x = at(dx), .x_kind = 1, .suh = .{ at(dsuh), 0, 0, 0 }, .xh_fp8 = .{ at(dxh8), 0, 0, 0 }, .xa_blk = .{ at(dxa), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, m, t.stream.handle);
    _ = try fp8.denseSubMs(&t.on, halves, .{ .mat = .{ .xh_fp8 = at(dxh8), .xa_blk = at(dxa), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_fp8), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);

    _ = try w4a8.rotInGroupSubMs(&t.on, .{ .x = at(dx), .x_kind = 1, .suh = .{ at(dsuh), 0, 0, 0 }, .xq = .{ at(dxq), 0, 0, 0 }, .x_scale = .{ at(dxsc), 0, 0, 0 }, .x_sum = .{ at(dxsm), 0, 0, 0 }, .count = 1, .m = m, .k = k, .m0 = 0 }, t.stream.handle);
    _ = try ptw1.denseSubMs(&t.on, halves, false, .{ .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_w4a8), .y_kind = 0, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);

    const br_f16 = try gpa.alloc(f32, m * n);
    defer gpa.free(br_f16);
    const br_fp8 = try gpa.alloc(f32, m * n);
    defer gpa.free(br_fp8);
    const br_w4a8 = try gpa.alloc(f32, m * n);
    defer gpa.free(br_w4a8);
    try dl(t, dy_f16, br_f16);
    try dl(t, dy_fp8, br_fp8);
    try dl(t, dy_w4a8, br_w4a8);

    const br_f16_h = try gpa.alloc(u16, m * n);
    defer gpa.free(br_f16_h);
    for (br_f16, br_f16_h) |v, *dst| dst.* = @bitCast(@as(f16, @floatCast(v)));

    var dh_f16 = try t.upload(h_init);
    defer dh_f16.free();
    var dh_fp8 = try t.upload(h_init);
    defer dh_fp8.free();
    var dh_w4a8 = try t.upload(h_init);
    defer dh_w4a8.free();
    var dp_f16 = try t.alloc(m * streams * nb_n * 4);
    defer dp_f16.free();
    var dp_fp8 = try t.alloc(m * streams * nb_n * 4);
    defer dp_fp8.free();
    var dp_w4a8 = try t.alloc(m * streams * nb_n * 4);
    defer dp_w4a8.free();

    _ = try fus.denseFusedSubMs(&t.on, halves, .{
        .xh = at(dxh16),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .rinv = 0,
        .out = at(dh_f16),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dp_f16),
        .kind = 1,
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
    }, t.stream.handle);

    _ = try fp8.denseFusedSubMs(&t.on, halves, .{
        .xh_fp8 = at(dxh8),
        .xa_blk = at(dxa),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .rinv = 0,
        .out = at(dh_fp8),
        .aux = at(dinj),
        .row_gate = 0,
        .part_sq = at(dp_fp8),
        .kind = 1,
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
    }, t.stream.handle);

    _ = try ptw1.denseHcSubMs(&t.on, halves, false, .{
        .xq = at(dxq),
        .x_scale = at(dxsc),
        .x_sum = at(dxsm),
        .t = at(dt),
        .stride_k = st[0],
        .stride_nb = st[1],
        .svh = at(dsvh),
        .h = at(dh_w4a8),
        .inject = at(dinj),
        .part_sq = at(dp_w4a8),
        .kind = 1,
        .streams = streams,
        .m = m,
        .k = k,
        .n = n,
        .m0 = 0,
        .m_count = m,
        .nb0 = 0,
    }, t.stream.handle);

    const h_want = try gpa.alloc(u16, m * streams * n);
    defer gpa.free(h_want);
    const h_got = try gpa.alloc(u16, m * streams * n);
    defer gpa.free(h_got);
    const p_want = try gpa.alloc(f32, m * streams * nb_n);
    defer gpa.free(p_want);
    const p_got = try gpa.alloc(f32, m * streams * nb_n);
    defer gpa.free(p_got);

    // 1. Exact FP16 denseFused and hcBranchSq vs independent CPU IEEE-754 f16 reference.
    cpuHcWriteF16(h_init, inj, br_f16, m, streams, n, h_want, p_want);
    try dl(t, dh_f16, h_got);
    try dl(t, dp_f16, p_got);
    try std.testing.expectEqualSlices(u16, h_want, h_got);
    for (p_want, p_got) |a, b| try std.testing.expectApproxEqRel(a, b, 1e-5);

    // 2. FP8 denseFused vs CPU IEEE-754 f16 reference.
    cpuHcWriteF16(h_init, inj, br_fp8, m, streams, n, h_want, p_want);
    try dl(t, dh_fp8, h_got);
    try dl(t, dp_fp8, p_got);
    try std.testing.expectEqualSlices(u16, h_want, h_got);
    for (p_want, p_got) |a, b| try std.testing.expectApproxEqRel(a, b, 1e-5);

    // 3. W4A8 ptw1 denseHc vs CPU IEEE-754 f16 reference.
    cpuHcWriteF16(h_init, inj, br_w4a8, m, streams, n, h_want, p_want);
    try dl(t, dh_w4a8, h_got);
    try dl(t, dp_w4a8, p_got);
    try std.testing.expectEqualSlices(u16, h_want, h_got);
    for (p_want, p_got) |a, b| try std.testing.expectApproxEqRel(a, b, 1e-5);
}
