//! Bit-exact scalar INT8 reference tests for Lane I opt-in INT8 HC kernels (--policy exl3_int8=on).

const std = @import("std");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const fus = @import("../launches/exl3_hc.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn randomBf16(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.5));
    return out;
}

fn randomHalves(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.normal() * 0.5)));
    return out;
}

/// IEEE-754 round-to-nearest-even matching HIP `__float2int_rn` + [-127, 127] clamp.
fn q1I8(v: f32, inv: f32) i8 {
    const x: f32 = v * inv;
    const fl = @floor(x);
    const frac = x - fl;
    var q: i32 = @intFromFloat(fl);
    if (frac > 0.5 or (frac == 0.5 and (@mod(q, 2) != 0))) q += 1;
    return @intCast(@max(-127, @min(127, q)));
}

fn scalarQuantRowsI8(src_u16: []const u16, kind: c_int, rows: usize, k: usize, dst_q: []i8, dst_sc: []f32) void {
    const n_kb = k / 128;
    for (0..rows) |r| {
        for (0..n_kb) |kb| {
            var vals: [128]f32 = undefined;
            var am: f32 = 0.0;
            for (0..128) |c| {
                const bits = src_u16[r * k + kb * 128 + c];
                const v: f32 = if (kind == 2) @floatCast(rig.bf16Value(bits)) else @floatCast(rig.f16Value(bits));
                vals[c] = v;
                am = @max(am, @abs(v));
            }
            const sc: f32 = if (am > 0.0) am * (1.0 / 127.0) else 0.0;
            const inv: f32 = if (am > 0.0) 127.0 / am else 0.0;
            dst_sc[r * n_kb + kb] = sc;
            for (0..128) |c| dst_q[r * k + kb * 128 + c] = q1I8(vals[c], inv);
        }
    }
}

fn scalarHcDownI8(
    h_u16: []const u16,
    rinv: []const f32,
    scale: []const f32,
    w_q: []const i8,
    w_sc: []const f32,
    rows: usize,
    streams: usize,
    hidden: usize,
    n_tot: usize,
    z_out: []f32,
) void {
    const wide = streams * hidden;
    const kb_per_s = hidden / 128;
    const n_kb_tot = wide / 128;
    @memset(z_out, 0.0);
    for (0..rows) |m| {
        for (0..streams) |st| {
            const rv = rinv[m * streams + st];
            for (0..kb_per_s) |kb| {
                const nb_g = st * kb_per_s + kb;
                const col0 = st * hidden + kb * 128;
                var xv: [128]f32 = undefined;
                var am: f32 = 0.0;
                for (0..128) |c| {
                    const hv: f32 = @floatCast(rig.bf16Value(h_u16[m * wide + col0 + c]));
                    const v: f32 = hv * scale[col0 + c];
                    xv[c] = v;
                    am = @max(am, @abs(v));
                }
                const sc_raw: f32 = if (am > 0.0) am * (1.0 / 127.0) else 0.0;
                const xsc: f32 = rv * sc_raw;
                const inv: f32 = if (am > 0.0) 127.0 / am else 0.0;
                var xq: [128]i8 = undefined;
                for (0..128) |c| xq[c] = q1I8(xv[c], inv);
                for (0..n_tot) |n| {
                    var dot: i32 = 0;
                    const wbase = n * wide + col0;
                    for (0..128) |c| dot += @as(i32, xq[c]) * @as(i32, w_q[wbase + c]);
                    const ws = w_sc[n * n_kb_tot + nb_g];
                    z_out[m * n_tot + n] = @mulAdd(f32, xsc * ws, @floatFromInt(dot), z_out[m * n_tot + n]);
                }
            }
        }
    }
}

fn scalarHcUpI8(
    act_q: []const i8,
    act_sc: []const f32,
    wu_q: []const i8,
    wu_sc: []const f32,
    rows: usize,
    wide: usize,
    low: usize,
    g_out: []f32,
) void {
    const n_kb = low / 128;
    @memset(g_out, 0.0);
    for (0..rows) |m| {
        for (0..wide) |col| {
            var acc: f32 = 0.0;
            for (0..n_kb) |kb| {
                var dot: i32 = 0;
                for (0..128) |c| {
                    dot += @as(i32, act_q[m * low + kb * 128 + c]) * @as(i32, wu_q[col * low + kb * 128 + c]);
                }
                acc = @mulAdd(f32, act_sc[m * n_kb + kb] * wu_sc[col * n_kb + kb], @floatFromInt(dot), acc);
            }
            g_out[m * wide + col] = acc;
        }
    }
}

fn expectF32BitExact(label: []const u8, want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        const uw: u32 = @bitCast(w);
        const ug: u32 = @bitCast(g);
        if (uw != ug) {
            std.debug.print("  BIT MISMATCH [{s}] idx={d}: want={d} (0x{x:0>8}) got={d} (0x{x:0>8})\n", .{ label, i, w, uw, g, ug });
            return error.TestExpectedEqual;
        }
    }
}

test "exl3 INT8 HC quant, down (n128, n256, m64), and up match scalar INT8 ref bit-for-bit & --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x18C3 };
    const rows: usize = 131;
    const streams: usize = 4;
    const hidden: usize = 256;
    const wide = streams * hidden;
    const low: usize = 256;
    const n_down = low + streams;
    const nb_h = hidden / 128;
    const n_kb_w = wide / 128;
    const n_kb_l = low / 128;

    const h = try randomBf16(&rng, rows * wide);
    defer gpa.free(h);
    const scale = try gpa.alloc(f32, wide);
    defer gpa.free(scale);
    for (scale, 0..) |*s, i| s.* = if (i % 97 == 0) 14.0 else if (i % 53 == 0) -5.5 else rng.unit() * 1.5;
    const wd_f16 = try randomHalves(&rng, n_down * wide);
    defer gpa.free(wd_f16);
    const wu_f16 = try randomHalves(&rng, wide * low);
    defer gpa.free(wu_f16);
    const suh0 = try randomHalves(&rng, hidden);
    defer gpa.free(suh0);

    const part_sq = try gpa.alloc(f32, rows * streams * nb_h);
    defer gpa.free(part_sq);
    for (0..rows) |r| for (0..streams) |s| for (0..nb_h) |b| {
        var sq: f32 = 0;
        for (0..128) |j| {
            const v: f32 = @floatCast(rig.bf16Value(h[(r * streams + s) * hidden + b * 128 + j]));
            sq += v * v;
        }
        part_sq[(r * streams + s) * nb_h + b] = sq;
    };

    var dh = try t.upload(h);
    defer dh.free();
    var dpart = try t.upload(part_sq);
    defer dpart.free();
    var dsc = try t.upload(scale);
    defer dsc.free();
    var dwd = try t.upload(wd_f16);
    defer dwd.free();
    var dwu = try t.upload(wu_f16);
    defer dwu.free();
    var dsuh = try t.upload(suh0);
    defer dsuh.free();

    var dwd_q = try t.alloc(n_down * wide);
    defer dwd_q.free();
    var dwd_sc = try t.alloc(n_down * n_kb_w * 4);
    defer dwd_sc.free();
    var dwu_q = try t.alloc(wide * low);
    defer dwu_q.free();
    var dwu_sc = try t.alloc(wide * n_kb_l * 4);
    defer dwu_sc.free();

    try fus.hcQuantRowsI8(&t.on, .{ .src = at(dwd), .dst_q = at(dwd_q), .dst_sc = at(dwd_sc), .kind = 1, .rows = n_down, .k = wide }, t.stream.handle);
    try fus.hcQuantRowsI8(&t.on, .{ .src = at(dwu), .dst_q = at(dwu_q), .dst_sc = at(dwu_sc), .kind = 1, .rows = wide, .k = low }, t.stream.handle);
    try t.stream.synchronize();

    const wd_q_ref = try gpa.alloc(i8, n_down * wide);
    defer gpa.free(wd_q_ref);
    const wd_sc_ref = try gpa.alloc(f32, n_down * n_kb_w);
    defer gpa.free(wd_sc_ref);
    scalarQuantRowsI8(wd_f16, 1, n_down, wide, wd_q_ref, wd_sc_ref);
    const wd_q_got = try rig.download(i8, dwd_q);
    defer gpa.free(wd_q_got);
    const wd_sc_got = try rig.download(f32, dwd_sc);
    defer gpa.free(wd_sc_got);
    try std.testing.expectEqualSlices(i8, wd_q_ref, wd_q_got);
    try expectF32BitExact("quant_w_down_sc", wd_sc_ref, wd_sc_got);

    const wu_q_ref = try gpa.alloc(i8, wide * low);
    defer gpa.free(wu_q_ref);
    const wu_sc_ref = try gpa.alloc(f32, wide * n_kb_l);
    defer gpa.free(wu_sc_ref);
    scalarQuantRowsI8(wu_f16, 1, wide, low, wu_q_ref, wu_sc_ref);
    const wu_q_got = try rig.download(i8, dwu_q);
    defer gpa.free(wu_q_got);
    const wu_sc_got = try rig.download(f32, dwu_sc);
    defer gpa.free(wu_sc_got);
    try std.testing.expectEqualSlices(i8, wu_q_ref, wu_q_got);
    try expectF32BitExact("quant_w_up_sc", wu_sc_ref, wu_sc_got);

    var drinv = try t.alloc(rows * streams * 4);
    defer drinv.free();
    var dact_q = try t.alloc(rows * low);
    defer dact_q.free();
    var dact_sc = try t.alloc(rows * n_kb_l * 4);
    defer dact_sc.free();
    var dinj = try t.alloc(rows * streams * 2);
    defer dinj.free();
    var dz_n128 = try t.alloc(rows * n_down * 4);
    defer dz_n128.free();
    var dz_n256 = try t.alloc(rows * n_down * 4);
    defer dz_n256.free();
    var dz_m64 = try t.alloc(rows * n_down * 4);
    defer dz_m64.free();

    const dn_base: fus.HcDownI8Args = .{
        .h = at(dh),
        .part_sq = at(dpart),
        .scale = at(dsc),
        .rinv_out = at(drinv),
        .w_q = at(dwd_q),
        .w_sc = at(dwd_sc),
        .w_raw = 0,
        .act = 0,
        .act_q = at(dact_q),
        .act_sc = at(dact_sc),
        .inject = at(dinj),
        .z_out = at(dz_n128),
        .kind = 2,
        .w_kind = 1,
        .m = rows,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .nb_h = nb_h,
        .eps = 1e-6,
        .m0 = 0,
        .m_count = rows,
    };
    try fus.hcDownGatesI8(&t.on, .n128, dn_base, t.stream.handle);
    try t.stream.synchronize();
    const rinv_gpu = try rig.download(f32, drinv);
    defer gpa.free(rinv_gpu);
    const z_ref = try gpa.alloc(f32, rows * n_down);
    defer gpa.free(z_ref);
    scalarHcDownI8(h, rinv_gpu, scale, wd_q_ref, wd_sc_ref, rows, streams, hidden, n_down, z_ref);

    const z_n128 = try rig.download(f32, dz_n128);
    defer gpa.free(z_n128);
    try expectF32BitExact("hc_down_i8_n128", z_ref, z_n128);
    const actq_n128 = try rig.download(i8, dact_q);
    defer gpa.free(actq_n128);
    const actsc_n128 = try rig.download(f32, dact_sc);
    defer gpa.free(actsc_n128);
    const inj_n128 = try rig.download(u16, dinj);
    defer gpa.free(inj_n128);

    var dn256 = dn_base;
    dn256.z_out = at(dz_n256);
    try fus.hcDownGatesI8(&t.on, .n256, dn256, t.stream.handle);
    var dnm64 = dn_base;
    dnm64.z_out = at(dz_m64);
    try fus.hcDownGatesI8(&t.on, .m64, dnm64, t.stream.handle);
    var dnm64_p = dn_base;
    dnm64_p.z_out = 0;
    try fus.hcDownGatesI8(&t.on, .m64, dnm64_p, t.stream.handle);
    try t.stream.synchronize();

    const z_n256 = try rig.download(f32, dz_n256);
    defer gpa.free(z_n256);
    const z_m64 = try rig.download(f32, dz_m64);
    defer gpa.free(z_m64);
    try expectF32BitExact("hc_down_i8_n256", z_ref, z_n256);
    try expectF32BitExact("hc_down_i8_m64", z_ref, z_m64);
    const actq_m64 = try rig.download(i8, dact_q);
    defer gpa.free(actq_m64);
    const actsc_m64 = try rig.download(f32, dact_sc);
    defer gpa.free(actsc_m64);
    const inj_m64 = try rig.download(u16, dinj);
    defer gpa.free(inj_m64);
    try std.testing.expectEqualSlices(i8, actq_n128, actq_m64);
    try expectF32BitExact("hc_down_act_sc_n128_vs_m64", actsc_n128, actsc_m64);
    try std.testing.expectEqualSlices(u16, inj_n128, inj_m64);

    var dg_128 = try t.alloc(rows * wide * 4);
    defer dg_128.free();
    var dmix = try t.alloc(rows * hidden * 2);
    defer dmix.free();
    var dmix_p = try t.alloc(rows * hidden * 2);
    defer dmix_p.free();
    var dxh = try t.alloc(rows * hidden * 2);
    defer dxh.free();
    var dmix_alone = try t.alloc(hidden * 2);
    defer dmix_alone.free();
    var dxh_alone = try t.alloc(hidden * 2);
    defer dxh_alone.free();

    const up_base: fus.HcUpI8Args = .{
        .act = 0,
        .act_q = at(dact_q),
        .act_sc = at(dact_sc),
        .w_up_q = at(dwu_q),
        .w_up_sc = at(dwu_sc),
        .h = at(dh),
        .rinv = at(drinv),
        .scale = at(dsc),
        .mixed_out = at(dmix),
        .g_out = at(dg_128),
        .suh = .{ at(dsuh), 0, 0, 0 },
        .xh = .{ at(dxh), 0, 0, 0 },
        .rot_count = 1,
        .kind = 2,
        .m = rows,
        .streams = streams,
        .hidden = hidden,
        .low = low,
        .m0 = 0,
        .m_count = rows,
    };
    try fus.hcUpMixRotI8(&t.on, up_base, t.stream.handle);
    var up_prod = up_base;
    up_prod.g_out = 0;
    up_prod.mixed_out = at(dmix_p);
    try fus.hcUpMixRotI8(&t.on, up_prod, t.stream.handle);
    try t.stream.synchronize();

    const mix_d = try rig.download(u16, dmix);
    defer gpa.free(mix_d);
    const mix_p = try rig.download(u16, dmix_p);
    defer gpa.free(mix_p);
    try std.testing.expectEqualSlices(u16, mix_d, mix_p);

    const g_ref = try gpa.alloc(f32, rows * wide);
    defer gpa.free(g_ref);
    scalarHcUpI8(actq_m64, actsc_m64, wu_q_ref, wu_sc_ref, rows, wide, low, g_ref);
    const g_got = try rig.download(f32, dg_128);
    defer gpa.free(g_got);
    try expectF32BitExact("hc_up_i8_qact", g_ref, g_got);

    // Verify .auto dispatch matches bit-for-bit + --alone == --serial on probe row 127.
    var dmix_auto = try t.alloc(rows * hidden * 2);
    defer dmix_auto.free();
    var up_auto = up_prod;
    up_auto.mixed_out = at(dmix_auto);
    try fus.hcDownGatesI8(&t.on, .auto, dnm64_p, t.stream.handle);
    try fus.hcUpMixRotI8(&t.on, up_auto, t.stream.handle);
    try t.stream.synchronize();
    const mix_auto = try rig.download(u16, dmix_auto);
    defer gpa.free(mix_auto);
    try std.testing.expectEqualSlices(u16, mix_d, mix_auto);

    const probe: usize = 127;
    var dn_a = dn_base;
    dn_a.h = at(dh) + probe * wide * 2;
    dn_a.part_sq = at(dpart) + probe * streams * nb_h * 4;
    dn_a.rinv_out = at(drinv) + probe * streams * 4;
    dn_a.act_q = at(dact_q) + probe * low;
    dn_a.act_sc = at(dact_sc) + probe * n_kb_l * 4;
    dn_a.inject = at(dinj) + probe * streams * 2;
    dn_a.z_out = 0;
    dn_a.m = 1;
    dn_a.m_count = 1;
    var up_a = up_base;
    up_a.act_q = dn_a.act_q;
    up_a.act_sc = dn_a.act_sc;
    up_a.h = dn_a.h;
    up_a.rinv = dn_a.rinv_out;
    up_a.mixed_out = at(dmix_alone);
    up_a.g_out = 0;
    up_a.xh = .{ at(dxh_alone), 0, 0, 0 };
    up_a.m = 1;
    up_a.m_count = 1;
    try fus.hcDownGatesI8(&t.on, .auto, dn_a, t.stream.handle);
    try fus.hcUpMixRotI8(&t.on, up_a, t.stream.handle);
    try t.stream.synchronize();

    const mix_a = try rig.download(u16, dmix_alone);
    defer gpa.free(mix_a);
    const xh_s = try rig.download(u16, dxh);
    defer gpa.free(xh_s);
    const xh_a = try rig.download(u16, dxh_alone);
    defer gpa.free(xh_a);
    const inj_a = try rig.download(u16, dinj);
    defer gpa.free(inj_a);
    try std.testing.expectEqualSlices(u16, mix_d[probe * hidden ..][0..hidden], mix_a);
    try std.testing.expectEqualSlices(u16, xh_s[probe * hidden ..][0..hidden], xh_a);
    try std.testing.expectEqualSlices(u16, inj_n128[probe * streams ..][0..streams], inj_a[probe * streams ..][0..streams]);
    std.debug.print("  [HC INT8 exactness] quant + down(n128,n256,m64,auto) + up(qact) matched scalar INT8 ref & --alone==--serial bit-for-bit on tested shapes\n", .{});
}
