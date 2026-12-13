//! EXL3-INT8 (mul24 = 0x00DCD12D, RDNA4 WMMA) GPU parity tests: dense/decode FP16 & INT8, groups, gnorm, packMul24Nb.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

pub fn cpuMul24Matmul(w: fmt.Width, trellis: []const i16, suh: []const u16, svh: []const u16, x_bf16: []const u16, m: usize, k: usize, n: usize) ![]f32 {
    const wq = try gpa.alloc(f16, k * n);
    defer gpa.free(wq);
    fmt.unpackMul24(w, trellis, k / 16, n / 16, wq);

    const w_f64 = try gpa.alloc(f64, k * n);
    defer gpa.free(w_f64);
    for (wq, 0..) |v, i| w_f64[i] = @floatCast(v);
    fmt.rotate(w_f64, k, n, 0);
    fmt.rotate(w_f64, k, n, 1);
    for (0..k) |r| {
        const sr: f64 = @floatCast(@as(f16, @bitCast(suh[r])));
        for (0..n) |c| {
            const sc: f64 = @floatCast(@as(f16, @bitCast(svh[c])));
            w_f64[r * n + c] *= sr * sc;
        }
    }

    const out = try gpa.alloc(f32, m * n);
    for (0..m) |r| {
        for (0..n) |c| {
            var acc: f64 = 0.0;
            for (0..k) |j| {
                const xv: f32 = @bitCast(@as(u32, x_bf16[r * k + j]) << 16);
                acc += @as(f64, xv) * w_f64[j * n + c];
            }
            out[r * n + c] = @floatCast(acc);
        }
    }
    return out;
}

pub fn cpuRotQuantI8(x_bf16: []const u16, suh: []const u16, m: usize, k: usize) !struct { q: []i8, sc: []f32, sm: []f32 } {
    const q = try gpa.alloc(i8, m * k);
    const sc = try gpa.alloc(f32, m);
    const sm = try gpa.alloc(f32, m);
    const tmp = try gpa.alloc(f64, k);
    defer gpa.free(tmp);
    for (0..m) |r| {
        for (0..k) |j| {
            const xv: f32 = @bitCast(@as(u32, x_bf16[r * k + j]) << 16);
            const sv: f32 = @floatCast(@as(f16, @bitCast(suh[j])));
            tmp[j] = @as(f64, xv) * @as(f64, sv);
        }
        fmt.rotate(tmp, 1, k, 1);
        var am: f32 = 0.0;
        for (0..k) |j| am = @max(am, @abs(@as(f32, @floatCast(tmp[j]))));
        const s: f32 = if (am > 0.0) am / 127.0 else 0.0;
        const inv: f32 = if (am > 0.0) 127.0 / am else 0.0;
        sc[r] = s;
        var qsum: i64 = 0;
        for (0..k) |j| {
            const v: f32 = @floatCast(tmp[j]);
            const qi: i32 = @intFromFloat(@round(v * inv));
            const qc: i8 = @intCast(@max(-127, @min(127, qi)));
            q[r * k + j] = qc;
            qsum += qc;
        }
        sm[r] = s * @as(f32, @floatFromInt(qsum));
    }
    return .{ .q = q, .sc = sc, .sm = sm };
}

pub fn relL2(ref: []const f32, got: []const f32) f64 {
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (ref, got) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        num += d * d;
        den += @as(f64, a) * @as(f64, a);
    }
    return if (den > 0.0) @sqrt(num / den) else 0.0;
}

test "exl3 mul24: dense_f16, mm16_f16, dense_i8, and dec_i8 match scalar unpackMul24 across K=4 and K=6" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2418 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const m: usize = 8;
        const k: usize = 512;
        const n: usize = 256;

        const suh = try exl3_test.randomHalves(&rng, k);
        defer gpa.free(suh);
        const svh = try exl3_test.randomHalves(&rng, n);
        defer gpa.free(svh);
        const words = try exl3_test.randomTrellis(&rng, w, k, n);
        defer gpa.free(words);
        const x = try gpa.alloc(u16, m * k);
        defer gpa.free(x);
        for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));

        const ref = try cpuMul24Matmul(w, words, suh, svh, x, m, k, n);
        defer gpa.free(ref);

        var dsuh = try t.upload(suh);
        defer dsuh.free();
        var dsvh = try t.upload(svh);
        defer dsvh.free();
        var dtr = try t.upload(words);
        defer dtr.free();
        var dx = try t.upload(x);
        defer dx.free();
        var dxh = try t.alloc(m * k * 2);
        defer dxh.free();
        var dy = try t.alloc(m * n * 4);
        defer dy.free();
        var dz = try t.alloc(2 * m * n * 4);
        defer dz.free();

        const st = exl3.stored(at(dtr), halves, n);

        try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), m, k, t.stream.handle);
        try m24.denseF16SubMs(&t.on, halves, .{
            .xh = at(dxh),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh),
            .y = at(dy),
            .y_kind = 0,
            .m = m,
            .k = k,
            .n = n,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);
        try t.stream.synchronize();
        const got_f16 = try rig.download(f32, dy);
        defer gpa.free(got_f16);
        try std.testing.expect(relL2(ref, got_f16) < 3e-3);

        try m24.mm16F16(&t.on, halves, .{
            .x = at(dx),
            .suh = at(dsuh),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh),
            .y = at(dy),
            .z = at(dz),
            .flags = at(dflags),
            .n = n,
            .x_kind = 2,
            .y_kind = 0,
            .m = m,
            .k = k,
            .sk = 2,
            .rot = 1,
        }, t.stream.handle);
        try t.stream.synchronize();
        const got_mm16 = try rig.download(f32, dy);
        defer gpa.free(got_mm16);
        try std.testing.expect(relL2(ref, got_mm16) < 3e-3);

        try m24.decI8(&t.on, halves, .{
            .x = at(dx),
            .suh = at(dsuh),
            .t = st.words,
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .svh = at(dsvh),
            .y = at(dy),
            .z = at(dz),
            .flags = at(dflags),
            .n = n,
            .x_kind = 2,
            .y_kind = 0,
            .m = m,
            .k = k,
            .sk = 2,
            .rot = 1,
        }, t.stream.handle);
        try t.stream.synchronize();
        const got_dec_i8 = try rig.download(f32, dy);
        defer gpa.free(got_dec_i8);
        try std.testing.expect(relL2(ref, got_dec_i8) < 1.5e-2);

        const rq = try cpuRotQuantI8(x, suh, m, k);
        defer gpa.free(rq.q);
        defer gpa.free(rq.sc);
        defer gpa.free(rq.sm);
        var dxq = try t.upload(rq.q);
        defer dxq.free();
        var dxsc = try t.upload(rq.sc);
        defer dxsc.free();
        var dxsm = try t.upload(rq.sm);
        defer dxsm.free();
        try m24.denseI8SubMs(&t.on, halves, .{
            .mat = .{
                .xq = at(dxq),
                .x_scale = at(dxsc),
                .x_sum = at(dxsm),
                .t = st.words,
                .stride_k = @intCast(st.stride_k),
                .stride_nb = @intCast(st.stride_nb),
                .svh = at(dsvh),
                .y = at(dy),
                .y_kind = 0,
                .n = n,
            },
            .m = m,
            .k = k,
            .m0 = 0,
            .m_count = m,
            .nb0 = 0,
        }, t.stream.handle);
        try t.stream.synchronize();
        const got_pre_i8 = try rig.download(f32, dy);
        defer gpa.free(got_pre_i8);
        try std.testing.expect(relL2(ref, got_pre_i8) < 2e-2);
    }
}

test "exl3 mul24: decI8Group, mm16F16Group (mixed K4+K6), mm16List, and decI8Gnorm are bit-exact vs single kernels and M=1==M=8" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x9924 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const m: usize = 8;
    const k: usize = 512;
    const n0: usize = 256;
    const n1: usize = 128;
    const w8 = fmt.Width{ .halves = 8 };
    const w12 = fmt.Width{ .halves = 12 };

    const suh0 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh0);
    const suh1 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh1);
    const svh0 = try exl3_test.randomHalves(&rng, n0);
    defer gpa.free(svh0);
    const svh1 = try exl3_test.randomHalves(&rng, n1);
    defer gpa.free(svh1);
    const t0_8 = try exl3_test.randomTrellis(&rng, w8, k, n0);
    defer gpa.free(t0_8);
    const t1_8 = try exl3_test.randomTrellis(&rng, w8, k, n1);
    defer gpa.free(t1_8);
    const t0_12 = try exl3_test.randomTrellis(&rng, w12, k, n0);
    defer gpa.free(t0_12);
    const t1_12 = try exl3_test.randomTrellis(&rng, w12, k, n1);
    defer gpa.free(t1_12);
    const x = try gpa.alloc(u16, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));

    var dsuh0 = try t.upload(suh0);
    defer dsuh0.free();
    var dsuh1 = try t.upload(suh1);
    defer dsuh1.free();
    var dsvh0 = try t.upload(svh0);
    defer dsvh0.free();
    var dsvh1 = try t.upload(svh1);
    defer dsvh1.free();
    var dt0_8 = try t.upload(t0_8);
    defer dt0_8.free();
    var dt1_8 = try t.upload(t1_8);
    defer dt1_8.free();
    var dt0_12 = try t.upload(t0_12);
    defer dt0_12.free();
    var dt1_12 = try t.upload(t1_12);
    defer dt1_12.free();
    var dx = try t.upload(x);
    defer dx.free();
    var dref0 = try t.alloc(m * n0 * 2);
    defer dref0.free();
    var dref1 = try t.alloc(m * n1 * 2);
    defer dref1.free();
    var dy0 = try t.alloc(m * n0 * 2);
    defer dy0.free();
    var dy1 = try t.alloc(m * n1 * 2);
    defer dy1.free();
    var dz = try t.alloc(2 * m * (n0 + n1) * 4);
    defer dz.free();

    for ([_]u32{ 8, 12 }) |h| {
        const st0 = exl3.stored(if (h == 8) at(dt0_8) else at(dt0_12), h, n0);
        const st1 = exl3.stored(if (h == 8) at(dt1_8) else at(dt1_12), h, n1);
        try m24.decI8(&t.on, h, .{ .x = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dref0), .z = at(dz), .flags = at(dflags), .n = n0, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try m24.decI8(&t.on, h, .{ .x = at(dx), .suh = at(dsuh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dref1), .z = at(dz), .flags = at(dflags), .n = n1, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        var mats: [4]m24.GroupMat = @splat(.{});
        mats[0] = .{ .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy0), .n = n0, .nb_off = 0, .k2 = @intCast(h) };
        mats[1] = .{ .suh = at(dsuh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dy1), .n = n1, .nb_off = n0 / 128, .k2 = @intCast(h) };
        try m24.decI8Group(&t.on, h, .{ .x = at(dx), .mats = mats, .z = at(dz), .flags = at(dflags), .count = 2, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2 }, (n0 + n1) / 128, t.stream.handle);
        try t.stream.synchronize();
        const r0 = try rig.download(u16, dref0);
        defer gpa.free(r0);
        const r1 = try rig.download(u16, dref1);
        defer gpa.free(r1);
        const g0 = try rig.download(u16, dy0);
        defer gpa.free(g0);
        const g1 = try rig.download(u16, dy1);
        defer gpa.free(g1);
        try std.testing.expectEqualSlices(u16, r0, g0);
        try std.testing.expectEqualSlices(u16, r1, g1);
    }

    {
        const st0 = exl3.stored(at(dt0_12), 12, n0);
        const st1 = exl3.stored(at(dt1_8), 8, n1);
        try m24.mm16F16(&t.on, 12, .{ .x = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dref0), .z = at(dz), .flags = at(dflags), .n = n0, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try m24.mm16F16(&t.on, 8, .{ .x = at(dx), .suh = at(dsuh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dref1), .z = at(dz), .flags = at(dflags), .n = n1, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        var mats: [4]m24.GroupMat = @splat(.{});
        mats[0] = .{ .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy0), .n = n0, .nb_off = 0, .k2 = 12 };
        mats[1] = .{ .suh = at(dsuh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dy1), .n = n1, .nb_off = n0 / 128, .k2 = 8 };
        try m24.mm16F16Group(&t.on, .{ .x = at(dx), .mats = mats, .z = at(dz), .flags = at(dflags), .count = 2, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2 }, (n0 + n1) / 128, t.stream.handle);
        const list_host = [_]i32{ 0, 1 };
        var dlist = try t.upload(list_host[0..]);
        defer dlist.free();
        var dy_list = try t.alloc(m * n0 * 2);
        defer dy_list.free();
        try m24.mm16List(&t.on, 12, .{ .x = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_list), .z = at(dz), .flags = at(dflags), .n = n0, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, at(dlist), 2, t.stream.handle);
        try t.stream.synchronize();
        const r0 = try rig.download(u16, dref0);
        defer gpa.free(r0);
        const r1 = try rig.download(u16, dref1);
        defer gpa.free(r1);
        const g0 = try rig.download(u16, dy0);
        defer gpa.free(g0);
        const g1 = try rig.download(u16, dy1);
        defer gpa.free(g1);
        const gl0 = try rig.download(u16, dy_list);
        defer gpa.free(gl0);
        try std.testing.expectEqualSlices(u16, r0, g0);
        try std.testing.expectEqualSlices(u16, r1, g1);
        try std.testing.expectEqualSlices(u16, r0, gl0);
    }

    const y_gdn = try gpa.alloc(f32, m * k);
    defer gpa.free(y_gdn);
    const nw = try gpa.alloc(f32, 128);
    defer gpa.free(nw);
    for (y_gdn) |*v| v.* = @floatCast(rng.normal());
    for (nw) |*v| v.* = @floatCast(0.5 + rng.unit());
    var dyg = try t.upload(y_gdn);
    defer dyg.free();
    var dnw = try t.upload(nw);
    defer dnw.free();
    var dgn = try t.alloc(m * k * 2);
    defer dgn.free();
    var dy_m1 = try t.alloc(n0 * 2);
    defer dy_m1.free();

    for ([_]u32{ 8, 12 }) |h| {
        const st0 = exl3.stored(if (h == 8) at(dt0_8) else at(dt0_12), h, n0);
        try t.on.tf_gnorm_out(@ptrFromInt(at(dyg)), @ptrFromInt(at(dnw)), @ptrFromInt(at(dx)), @ptrFromInt(at(dgn)), 2, @intCast(m * (k / 128)), 128, 1e-6, 0, t.stream.handle);
        try m24.decI8(&t.on, h, .{ .x = at(dgn), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dref0), .z = at(dz), .flags = at(dflags), .n = n0, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try m24.decI8Gnorm(&t.on, h, .{ .gnorm_y = at(dyg), .gnorm_w = at(dnw), .gnorm_z = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy0), .z = at(dz), .flags = at(dflags), .x_kind = 2, .y_kind = 2, .gnorm_sig = 0, .gnorm_eps = 1e-6, .m = m, .k = k, .n = n0, .sk = 2 }, t.stream.handle);
        try m24.decI8Gnorm(&t.on, h, .{ .gnorm_y = at(dyg), .gnorm_w = at(dnw), .gnorm_z = at(dx), .suh = at(dsuh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_m1), .z = at(dz), .flags = at(dflags), .x_kind = 2, .y_kind = 2, .gnorm_sig = 0, .gnorm_eps = 1e-6, .m = 1, .k = k, .n = n0, .sk = 2 }, t.stream.handle);
        try t.stream.synchronize();
        const r0 = try rig.download(u16, dref0);
        defer gpa.free(r0);
        const g0 = try rig.download(u16, dy0);
        defer gpa.free(g0);
        const m1 = try rig.download(u16, dy_m1);
        defer gpa.free(m1);
        try std.testing.expectEqualSlices(u16, r0, g0);
        try std.testing.expectEqualSlices(u16, m1, g0[0..n0]);
    }
}

test "exl3 mul24: packMul24Nb matches raw bit-for-bit for decI8, mm16F16, denseI8, denseF16, prepack, and wide on tested shapes" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x5A24 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const m: usize = 8;
    const k: usize = 512;
    const n: usize = 256;
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const x = try gpa.alloc(u16, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));

    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dx = try t.upload(x);
    defer dx.free();
    var dxh = try t.alloc(m * k * 2);
    defer dxh.free();
    var dy_raw = try t.alloc(m * n * 2);
    defer dy_raw.free();
    var dy_pk = try t.alloc(m * n * 2);
    defer dy_pk.free();
    var dz = try t.alloc(2 * m * n * 4);
    defer dz.free();

    const rq = try cpuRotQuantI8(x, suh, m, k);
    defer gpa.free(rq.q);
    defer gpa.free(rq.sc);
    defer gpa.free(rq.sm);
    var dxq = try t.upload(rq.q);
    defer dxq.free();
    var dxsc = try t.upload(rq.sc);
    defer dxsc.free();
    var dxsm = try t.upload(rq.sm);
    defer dxsm.free();
    try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), m, k, t.stream.handle);

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const raw_words = try exl3_test.randomTrellis(&rng, w, k, n);
        defer gpa.free(raw_words);
        const pk_words = try gpa.alloc(i16, raw_words.len);
        defer gpa.free(pk_words);
        core.quant.exl3.packMul24Nb(std.mem.sliceAsBytes(raw_words), std.mem.sliceAsBytes(pk_words), k, n, halves);

        var dt_raw = try t.upload(raw_words);
        defer dt_raw.free();
        var dt_pk = try t.upload(pk_words);
        defer dt_pk.free();
        const st_raw = exl3.stored(at(dt_raw), halves, n);
        const mult: usize = if (halves == 8) 16 else 24;
        const pk_snb: c_longlong = @intCast(k * mult);

        try m24.decI8(&t.on, halves, .{ .x = at(dx), .suh = at(dsuh), .t = st_raw.words, .stride_k = @intCast(st_raw.stride_k), .stride_nb = @intCast(st_raw.stride_nb), .svh = at(dsvh), .y = at(dy_raw), .z = at(dz), .flags = at(dflags), .n = n, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try m24.decI8(&t.on, halves, .{ .x = at(dx), .suh = at(dsuh), .t = at(dt_pk), .stride_k = @intCast(8 * 4 * @as(usize, halves)), .stride_nb = pk_snb, .svh = at(dsvh), .y = at(dy_pk), .z = at(dz), .flags = at(dflags), .n = n, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try t.stream.synchronize();
        const r1 = try rig.download(u16, dy_raw);
        defer gpa.free(r1);
        const g1 = try rig.download(u16, dy_pk);
        defer gpa.free(g1);
        try std.testing.expectEqualSlices(u16, r1, g1);

        try m24.mm16F16(&t.on, halves, .{ .x = at(dx), .suh = at(dsuh), .t = st_raw.words, .stride_k = @intCast(st_raw.stride_k), .stride_nb = @intCast(st_raw.stride_nb), .svh = at(dsvh), .y = at(dy_raw), .z = at(dz), .flags = at(dflags), .n = n, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try m24.mm16F16(&t.on, halves, .{ .x = at(dx), .suh = at(dsuh), .t = at(dt_pk), .stride_k = @intCast(8 * 4 * @as(usize, halves)), .stride_nb = pk_snb, .svh = at(dsvh), .y = at(dy_pk), .z = at(dz), .flags = at(dflags), .n = n, .x_kind = 2, .y_kind = 2, .m = m, .k = k, .sk = 2, .rot = 1 }, t.stream.handle);
        try t.stream.synchronize();
        const r2 = try rig.download(u16, dy_raw);
        defer gpa.free(r2);
        const g2 = try rig.download(u16, dy_pk);
        defer gpa.free(g2);
        try std.testing.expectEqualSlices(u16, r2, g2);

        try m24.denseI8SubMs(&t.on, halves, .{ .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = st_raw.words, .stride_k = @intCast(st_raw.stride_k), .stride_nb = @intCast(st_raw.stride_nb), .svh = at(dsvh), .y = at(dy_raw), .y_kind = 2, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try m24.denseI8SubMs(&t.on, halves, .{ .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt_pk), .stride_k = @intCast(8 * 4 * @as(usize, halves)), .stride_nb = pk_snb, .svh = at(dsvh), .y = at(dy_pk), .y_kind = 2, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try t.stream.synchronize();
        const r3 = try rig.download(u16, dy_raw);
        defer gpa.free(r3);
        const g3 = try rig.download(u16, dy_pk);
        defer gpa.free(g3);
        try std.testing.expectEqualSlices(u16, r3, g3);

        try m24.denseF16SubMs(&t.on, halves, .{ .xh = at(dxh), .t = st_raw.words, .stride_k = @intCast(st_raw.stride_k), .stride_nb = @intCast(st_raw.stride_nb), .svh = at(dsvh), .y = at(dy_raw), .y_kind = 2, .m = m, .k = k, .n = n, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try m24.denseF16SubMs(&t.on, halves, .{ .xh = at(dxh), .t = at(dt_pk), .stride_k = @intCast(8 * 4 * @as(usize, halves)), .stride_nb = pk_snb, .svh = at(dsvh), .y = at(dy_pk), .y_kind = 2, .m = m, .k = k, .n = n, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try t.stream.synchronize();
        const r4 = try rig.download(u16, dy_raw);
        defer gpa.free(r4);
        const g4 = try rig.download(u16, dy_pk);
        defer gpa.free(g4);
        try std.testing.expectEqualSlices(u16, r4, g4);

        var dq_raw = try t.alloc(k * n);
        defer dq_raw.free();
        var dq_pk = try t.alloc(k * n);
        defer dq_pk.free();
        try m24.prepackNbGroup(&t.on, halves, .{ .t = .{ st_raw.words, 0, 0, 0 }, .q = .{ at(dq_raw), 0, 0, 0 }, .stride_k = .{ @intCast(st_raw.stride_k), 0, 0, 0 }, .n_nb = .{ n / 128, 0, 0, 0 }, .n_k32 = k / 32, .count = 1 }, t.stream.handle);
        try m24.prepackNbGroup(&t.on, halves, .{ .t = .{ at(dt_pk), 0, 0, 0 }, .q = .{ at(dq_pk), 0, 0, 0 }, .stride_k = .{ @intCast(8 * 4 * @as(usize, halves)), 0, 0, 0 }, .n_nb = .{ n / 128, 0, 0, 0 }, .n_k32 = k / 32, .count = 1 }, t.stream.handle);
        try m24.denseWideSubMs(&t.on, halves, .{ .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dq_pk), .stride_k = 0, .stride_nb = 0, .svh = at(dsvh), .y = at(dy_pk), .y_kind = 2, .n = n }, .m = m, .k = k, .m0 = 0, .m_count = m, .nb0 = 0 }, t.stream.handle);
        try t.stream.synchronize();
        const r5 = try rig.download(u8, dq_raw);
        defer gpa.free(r5);
        const g5 = try rig.download(u8, dq_pk);
        defer gpa.free(g5);
        const gw = try rig.download(u16, dy_pk);
        defer gpa.free(gw);
        try std.testing.expectEqualSlices(u8, r5, g5);
        try std.testing.expectEqualSlices(u16, r3, gw);
    }
}
