//! GPU 0-ULP bit-exact test for fused HC chain (f16 & bf16 weights), L2 striping, hcBranchSq, and --alone == --serial.
const std = @import("std");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const fus = @import("../launches/exl3_hc.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn randomBf16(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    return out;
}

fn randomHalves(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.f16Bits(rng.unit() * 0.5);
    return out;
}

fn randomFloats(rng: *rig.Rng, n: usize, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*v| v.* = rng.unit() * scale;
    return out;
}

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn ptrCF(b: DeviceBuffer) ?[*]const f32 {
    return @ptrFromInt(at(b));
}

fn bf16ToF16Slice(src: []const u16) ![]u16 {
    const out = try gpa.alloc(u16, src.len);
    for (src, out) |b, *o| o.* = rig.f16Bits(@floatCast(rig.bf16Value(b)));
    return out;
}

fn runHcChainCase(t: *Rig, comptime low: usize) !void {
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x1A06 +% low };
    const rows: usize = 131;
    const streams: usize = 4;
    const hidden: usize = 256;
    const wide = streams * hidden;
    const n_down = low + streams;
    const nb_h = @min(hidden, 1024) / 32;
    const h0 = try randomBf16(&rng, rows * wide);
    defer gpa.free(h0);
    const branch = try randomBf16(&rng, rows * hidden);
    defer gpa.free(branch);
    const prev_inj = try randomBf16(&rng, rows * streams);
    defer gpa.free(prev_inj);
    const scale = try randomFloats(&rng, wide, 1.0);
    defer gpa.free(scale);
    const w_down_bf = try randomBf16(&rng, n_down * wide);
    defer gpa.free(w_down_bf);
    const w_up_bf = try randomBf16(&rng, wide * low);
    defer gpa.free(w_up_bf);
    const w_down_f16 = try bf16ToF16Slice(w_down_bf);
    defer gpa.free(w_down_f16);
    const w_up_f16 = try bf16ToF16Slice(w_up_bf);
    defer gpa.free(w_up_f16);
    var suhs: [2][]u16 = undefined;
    var dsuh: [2]DeviceBuffer = undefined;
    var dxh_ref: [2]DeviceBuffer = undefined;
    var dxh_fus: [2]DeviceBuffer = undefined;
    var dxh_str: [2]DeviceBuffer = undefined;
    var dxh_alone: [2]DeviceBuffer = undefined;
    for (0..2) |i| {
        suhs[i] = try randomHalves(&rng, hidden);
        dsuh[i] = try t.upload(suhs[i]);
        dxh_ref[i] = try t.alloc(rows * hidden * 2);
        dxh_fus[i] = try t.alloc(rows * hidden * 2);
        dxh_str[i] = try t.alloc(rows * hidden * 2);
        dxh_alone[i] = try t.alloc(hidden * 2);
    }
    defer for (0..2) |i| {
        gpa.free(suhs[i]);
        dsuh[i].free();
        dxh_ref[i].free();
        dxh_fus[i].free();
        dxh_str[i].free();
        dxh_alone[i].free();
    };
    var dh_ref = try t.upload(h0);
    defer dh_ref.free();
    var dh_fus = try t.upload(h0);
    defer dh_fus.free();
    var dbr = try t.upload(branch);
    defer dbr.free();
    var dpinj = try t.upload(prev_inj);
    defer dpinj.free();
    var dsc = try t.upload(scale);
    defer dsc.free();
    var dx_norm = try t.alloc(rows * wide * 2);
    defer dx_norm.free();
    var dwd_bf = try t.upload(w_down_bf);
    defer dwd_bf.free();
    var dwu_bf = try t.upload(w_up_bf);
    defer dwu_bf.free();
    var dwd_f16 = try t.upload(w_down_f16);
    defer dwd_f16.free();
    var dwu_f16 = try t.upload(w_up_f16);
    defer dwu_f16.free();
    var dz_ref = try t.alloc(rows * n_down * 4);
    defer dz_ref.free();
    var dact_ref = try t.alloc(rows * low * 2);
    defer dact_ref.free();
    var dinj_ref = try t.alloc(rows * streams * 2);
    defer dinj_ref.free();
    var dg_ref = try t.alloc(rows * wide * 4);
    defer dg_ref.free();
    var dmix_ref = try t.alloc(rows * hidden * 2);
    defer dmix_ref.free();
    var dpart = try t.alloc(rows * streams * nb_h * 4);
    defer dpart.free();
    try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dpinj), ptr(dh_ref), ptr(dx_norm), ptrCF(dsc), 2, rows, streams, hidden, 1e-6, t.stream.handle);
    try t.on.dense.gemm(&t.r, .wmma12, at(dx_norm), at(dwd_bf), at(dz_ref), 0, rows, n_down, wide, t.stream.handle);
    try t.on.fn_hc_gates(ptrCF(dz_ref), ptr(dact_ref), ptr(dinj_ref), 2, rows, low, streams, t.stream.handle);
    try t.on.dense.gemm(&t.r, .wmma12, at(dact_ref), at(dwu_bf), at(dg_ref), 0, rows, wide, low, t.stream.handle);
    try t.on.fn_hc_mix(ptrCF(dg_ref), ptr(dx_norm), ptr(dmix_ref), 2, rows, streams, hidden, t.stream.handle);
    for (0..2) |g| {
        try exl3.rotIn(&t.on, at(dmix_ref), 2, at(dsuh[g]), at(dxh_ref[g]), rows, hidden, t.stream.handle);
    }
    try fus.hcBranchSq(&t.on, .{
        .h = at(dh_fus),
        .branch = at(dbr),
        .inject = at(dpinj),
        .part_sq = at(dpart),
        .kind = 2,
        .m = rows,
        .d = hidden,
        .streams = streams,
        .m0 = 0,
    }, rows, t.stream.handle);
    try t.stream.synchronize();
    const h_want = try rig.download(u16, dh_ref);
    defer gpa.free(h_want);
    const h_got = try rig.download(u16, dh_fus);
    defer gpa.free(h_got);
    try std.testing.expectEqualSlices(u16, h_want, h_got);
    var drinv = try t.alloc(rows * streams * 4);
    defer drinv.free();
    var dact_fus = try t.alloc(rows * low * 2);
    defer dact_fus.free();
    var dinj_fus = try t.alloc(rows * streams * 2);
    defer dinj_fus.free();
    var dmix_fus = try t.alloc(rows * hidden * 2);
    defer dmix_fus.free();
    var dmix_str = try t.alloc(rows * hidden * 2);
    defer dmix_str.free();
    var dmix_alone = try t.alloc(hidden * 2);
    defer dmix_alone.free();
    const mix_want = try rig.download(u16, dmix_ref);
    defer gpa.free(mix_want);
    const inj_want = try rig.download(u16, dinj_ref);
    defer gpa.free(inj_want);
    const xh0_want = try rig.download(u16, dxh_ref[0]);
    defer gpa.free(xh0_want);
    for ([_]c_int{ 1, 2 }) |w_kind| {
        const wd = if (w_kind == 1) at(dwd_f16) else at(dwd_bf);
        const wu = if (w_kind == 1) at(dwu_f16) else at(dwu_bf);
        const dn: fus.HcDownArgs = .{
            .h = at(dh_fus),
            .part_sq = at(dpart),
            .scale = at(dsc),
            .rinv_out = at(drinv),
            .w = wd,
            .act = at(dact_fus),
            .inject = at(dinj_fus),
            .kind = 2,
            .m = rows,
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .nb_h = nb_h,
            .eps = 1e-6,
            .m0 = 0,
            .m_count = rows,
        };
        const up: fus.HcUpMixRotArgs = .{
            .act = at(dact_fus),
            .w_up = wu,
            .h = at(dh_fus),
            .rinv = at(drinv),
            .scale = at(dsc),
            .mixed_out = at(dmix_fus),
            .suh = .{ at(dsuh[0]), at(dsuh[1]), 0, 0 },
            .xh = .{ at(dxh_fus[0]), at(dxh_fus[1]), 0, 0 },
            .rot_count = 2,
            .kind = 2,
            .m = rows,
            .streams = streams,
            .hidden = hidden,
            .low = low,
            .m0 = 0,
            .m_count = rows,
        };
        try fus.hcDownGates(&t.on, w_kind, dn, t.stream.handle);
        try fus.hcUpMixRot(&t.on, w_kind, up, t.stream.handle);
        // Verify coalesced rot_count == 0 (mhc) path produces bit-identical mixed_out.
        var up_r0 = up;
        up_r0.rot_count = 0;
        up_r0.mixed_out = at(dmix_str);
        try fus.hcUpMixRot(&t.on, w_kind, up_r0, t.stream.handle);
        try t.stream.synchronize();
        const mix_r0 = try rig.download(u16, dmix_str);
        defer gpa.free(mix_r0);
        // Verify wide (64x256) and n128 (64x128) down kernels are bit-identical for low == 256.
        if (low == 256) {
            var a_w: @import("../launches/util.zig").Args = .{};
            try a_w.add(dn);
            const f_w = if (w_kind == 1) t.on.exl3_hc.hc_down_gates_f16 else t.on.exl3_hc.hc_down_gates_bf16;
            try t.on.go(f_w, .{ .x = 1, .y = (rows + 63) / 64, .z = 1 }, .{ .x = 256, .y = 1, .z = 1 }, 0, t.stream.handle, &a_w);
            try fus.hcUpMixRot(&t.on, w_kind, up_r0, t.stream.handle);
            try t.stream.synchronize();
            const mix_wide = try rig.download(u16, dmix_str);
            defer gpa.free(mix_wide);
            try std.testing.expectEqualSlices(u16, mix_r0, mix_wide);
        }
        var up_str = up;
        up_str.mixed_out = at(dmix_str);
        up_str.xh = .{ at(dxh_str[0]), at(dxh_str[1]), 0, 0 };
        _ = try fus.hc_pre.hcPreStriped(&t.on, w_kind, dn, up_str, 64, t.stream.handle);
        const probe: usize = 127;
        var dn_a = dn;
        dn_a.h = at(dh_fus) + probe * wide * 2;
        dn_a.part_sq = at(dpart) + probe * streams * nb_h * 4;
        dn_a.rinv_out = at(drinv) + probe * streams * 4;
        dn_a.act = at(dact_fus) + probe * low * 2;
        dn_a.inject = at(dinj_fus) + probe * streams * 2;
        dn_a.m = 1;
        dn_a.m_count = 1;
        var up_a = up;
        up_a.act = dn_a.act;
        up_a.h = dn_a.h;
        up_a.rinv = dn_a.rinv_out;
        up_a.mixed_out = at(dmix_alone);
        up_a.xh = .{ at(dxh_alone[0]), at(dxh_alone[1]), 0, 0 };
        up_a.m = 1;
        up_a.m_count = 1;
        try fus.hcDownGates(&t.on, w_kind, dn_a, t.stream.handle);
        try fus.hcUpMixRot(&t.on, w_kind, up_a, t.stream.handle);
        try t.stream.synchronize();
        const mix_got = try rig.download(u16, dmix_fus);
        defer gpa.free(mix_got);
        const mix_s = try rig.download(u16, dmix_str);
        defer gpa.free(mix_s);
        const mix_a = try rig.download(u16, dmix_alone);
        defer gpa.free(mix_a);
        const inj_got = try rig.download(u16, dinj_fus);
        defer gpa.free(inj_got);
        const xh0_got = try rig.download(u16, dxh_fus[0]);
        defer gpa.free(xh0_got);
        const xh0_s = try rig.download(u16, dxh_str[0]);
        defer gpa.free(xh0_s);
        const xh0_a = try rig.download(u16, dxh_alone[0]);
        defer gpa.free(xh0_a);
        try std.testing.expectEqualSlices(u16, mix_want, mix_got);
        try std.testing.expectEqualSlices(u16, inj_want, inj_got);
        try std.testing.expectEqualSlices(u16, xh0_want, xh0_got);
        try std.testing.expectEqualSlices(u16, mix_got, mix_r0);
        try std.testing.expectEqualSlices(u16, mix_got, mix_s);
        try std.testing.expectEqualSlices(u16, xh0_got, xh0_s);
        try std.testing.expectEqualSlices(u16, mix_got[probe * hidden ..][0..hidden], mix_a);
        try std.testing.expectEqualSlices(u16, xh0_got[probe * hidden ..][0..hidden], xh0_a);
        // Verify BK=64 W12 (down & up) match BK=32 bit-for-bit on these test shapes.
        var up_k32 = up;
        up_k32.mixed_out = at(dmix_str);
        up_k32.xh = .{ at(dxh_str[0]), at(dxh_str[1]), 0, 0 };
        try fus.hcDownGatesK32(&t.on, w_kind, dn, t.stream.handle);
        try fus.hcUpMixRotK32(&t.on, w_kind, up_k32, t.stream.handle);
        try t.stream.synchronize();
        const k32_inj = try rig.download(u16, dinj_fus);
        defer gpa.free(k32_inj);
        const k32_mix = try rig.download(u16, dmix_str);
        defer gpa.free(k32_mix);
        const k32_xh0 = try rig.download(u16, dxh_str[0]);
        defer gpa.free(k32_xh0);
        try std.testing.expectEqualSlices(u16, inj_want, k32_inj);
        try std.testing.expectEqualSlices(u16, mix_want, k32_mix);
        try std.testing.expectEqualSlices(u16, xh0_want, k32_xh0);
        // Verify gfx12 w12p up matches w12 (rot_count==0 & >0) and --alone == --serial on tested shapes.
        if (w_kind == 1 and low == 256 and fus.hc_pre.useUp(1, 2, streams, hidden, low)) {
            var up_pr0 = up;
            up_pr0.rot_count = 0;
            up_pr0.mixed_out = at(dmix_str);
            try fus.hc_pre.launchUp(&t.on, up, t.stream.handle);
            try fus.hc_pre.launchUp(&t.on, up_pr0, t.stream.handle);
            try fus.hc_pre.launchUp(&t.on, up_a, t.stream.handle);
            try t.stream.synchronize();
            const mp = try rig.download(u16, dmix_fus);
            defer gpa.free(mp);
            const mp0 = try rig.download(u16, dmix_str);
            defer gpa.free(mp0);
            const mpa = try rig.download(u16, dmix_alone);
            defer gpa.free(mpa);
            const xp = try rig.download(u16, dxh_fus[0]);
            defer gpa.free(xp);
            const xpa = try rig.download(u16, dxh_alone[0]);
            defer gpa.free(xpa);
            try std.testing.expectEqualSlices(u16, mix_want, mp);
            try std.testing.expectEqualSlices(u16, mix_want, mp0);
            try std.testing.expectEqualSlices(u16, xh0_want, xp);
            try std.testing.expectEqualSlices(u16, mp[probe * hidden ..][0..hidden], mpa);
            try std.testing.expectEqualSlices(u16, xp[probe * hidden ..][0..hidden], xpa);
            // Also verify planar padded [4, rows, hidden + 128] w12p down + up match bit for bit.
            const rs: usize = hidden + 128;
            const ss: usize = rows * rs + 256;
            const h_pl = try gpa.alloc(u16, streams * ss);
            defer gpa.free(h_pl);
            @memset(h_pl, 0);
            for (0..rows) |r| for (0..streams) |s| {
                @memcpy(h_pl[s * ss + r * rs ..][0..hidden], h_got[(r * streams + s) * hidden ..][0..hidden]);
            };
            var dh_pl = try t.upload(h_pl);
            defer dh_pl.free();
            var dn_pl = dn;
            dn_pl.h = at(dh_pl);
            dn_pl.h_row_stride = @intCast(rs);
            dn_pl.h_stream_stride = @intCast(ss);
            var up_pl = up;
            up_pl.h = at(dh_pl);
            up_pl.h_row_stride = @intCast(rs);
            up_pl.h_stream_stride = @intCast(ss);
            up_pl.mixed_out = at(dmix_str);
            try fus.hc_pre.launchDown(&t.on, dn_pl, t.stream.handle);
            try fus.hc_pre.launchUp(&t.on, up_pl, t.stream.handle);
            try t.stream.synchronize();
            const pl_inj = try rig.download(u16, dinj_fus);
            defer gpa.free(pl_inj);
            const pl_mix = try rig.download(u16, dmix_str);
            defer gpa.free(pl_mix);
            const pl_xh0 = try rig.download(u16, dxh_fus[0]);
            defer gpa.free(pl_xh0);
            try std.testing.expectEqualSlices(u16, inj_want, pl_inj);
            try std.testing.expectEqualSlices(u16, mix_want, pl_mix);
            try std.testing.expectEqualSlices(u16, xh0_want, pl_xh0);
        }
    }
}

test "exl3 fused HC chain (f16 & bf16 weights) is 0-ULP bit-exact vs unfused wmma12 pipeline, striped, and --alone" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    try runHcChainCase(t, 128);
    try runHcChainCase(t, 256);
}

test "exl3 hcBranchSq matches fn_hc_norm bit-for-bit across D=256 and D=2048 (contiguous & planar)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x51AB };
    const rows: usize = 37;
    const streams: usize = 4;
    for ([_]usize{ 256, 2048 }) |d| {
        const nb_h = @min(d, 1024) / 32;
        const h0 = try randomBf16(&rng, rows * streams * d);
        defer gpa.free(h0);
        const br = try randomBf16(&rng, rows * d);
        defer gpa.free(br);
        const inj = try randomBf16(&rng, rows * streams);
        defer gpa.free(inj);
        const sc = try randomFloats(&rng, streams * d, 1.0);
        defer gpa.free(sc);
        var dh_ref = try t.upload(h0);
        defer dh_ref.free();
        var dh_fus = try t.upload(h0);
        defer dh_fus.free();
        var dbr = try t.upload(br);
        defer dbr.free();
        var dinj = try t.upload(inj);
        defer dinj.free();
        var dsc = try t.upload(sc);
        defer dsc.free();
        var dx_norm = try t.alloc(rows * streams * d * 2);
        defer dx_norm.free();
        var dpart = try t.alloc(rows * streams * nb_h * 4);
        defer dpart.free();
        var dpart0 = try t.alloc(rows * streams * nb_h * 4);
        defer dpart0.free();
        try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dinj), ptr(dh_ref), ptr(dx_norm), ptrCF(dsc), 2, rows, streams, @intCast(d), 1e-6, t.stream.handle);
        try fus.hcBranchSq(&t.on, .{
            .h = at(dh_fus),
            .branch = at(dbr),
            .inject = at(dinj),
            .part_sq = at(dpart),
            .kind = 2,
            .m = rows,
            .d = @intCast(d),
            .streams = streams,
            .m0 = 0,
        }, rows, t.stream.handle);
        try fus.hcBranchSq(&t.on, .{
            .h = at(dh_fus),
            .branch = 0,
            .inject = 0,
            .part_sq = at(dpart0),
            .kind = 2,
            .m = rows,
            .d = @intCast(d),
            .streams = streams,
            .m0 = 0,
        }, rows, t.stream.handle);
        try t.stream.synchronize();
        const h_want = try rig.download(u16, dh_ref);
        defer gpa.free(h_want);
        const h_got = try rig.download(u16, dh_fus);
        defer gpa.free(h_got);
        const sq1 = try rig.download(f32, dpart);
        defer gpa.free(sq1);
        const sq0 = try rig.download(f32, dpart0);
        defer gpa.free(sq0);
        try std.testing.expectEqualSlices(u16, h_want, h_got);
        try std.testing.expectEqualSlices(f32, sq1, sq0);
        // Planar padded [S, M, d + 64] hcBranchSq matches contiguous [M, S, d] bit for bit.
        const row_st = d + 64;
        const stream_st = rows * row_st + 128;
        const h_pl0 = try gpa.alloc(u16, streams * stream_st);
        defer gpa.free(h_pl0);
        @memset(h_pl0, 0);
        for (0..rows) |r| for (0..streams) |s| {
            @memcpy(h_pl0[s * stream_st + r * row_st ..][0..d], h0[(r * streams + s) * d ..][0..d]);
        };
        var dh_pl = try t.upload(h_pl0);
        defer dh_pl.free();
        try fus.hcBranchSq(&t.on, .{
            .h = at(dh_pl),
            .branch = at(dbr),
            .inject = at(dinj),
            .part_sq = at(dpart0),
            .kind = 2,
            .m = rows,
            .d = @intCast(d),
            .streams = streams,
            .m0 = 0,
            .h_row_stride = @intCast(row_st),
            .h_stream_stride = @intCast(stream_st),
        }, rows, t.stream.handle);
        try t.stream.synchronize();
        const h_pl = try rig.download(u16, dh_pl);
        defer gpa.free(h_pl);
        const h_unp = try gpa.alloc(u16, rows * streams * d);
        defer gpa.free(h_unp);
        for (0..rows) |r| for (0..streams) |s| {
            @memcpy(h_unp[(r * streams + s) * d ..][0..d], h_pl[s * stream_st + r * row_st ..][0..d]);
        };
        const sq_pl = try rig.download(f32, dpart0);
        defer gpa.free(sq_pl);
        try std.testing.expectEqualSlices(u16, h_want, h_unp);
        try std.testing.expectEqualSlices(f32, sq1, sq_pl);
        // Verify on-the-fly norm using part_sq from hcBranchSq matches fn_hc_norm's pre-normed dx_norm 0-ULP!
        const low: usize = 128;
        const w_bf = try randomBf16(&rng, low * streams * d);
        defer gpa.free(w_bf);
        var dw = try t.upload(w_bf);
        defer dw.free();
        var dact_a = try t.alloc(rows * low * 2);
        defer dact_a.free();
        var dact_b = try t.alloc(rows * low * 2);
        defer dact_b.free();
        try fus.hcDownGates(&t.on, 2, .{
            .h = at(dx_norm),
            .part_sq = 0,
            .scale = 0,
            .rinv_out = 0,
            .w = at(dw),
            .act = at(dact_a),
            .inject = 0,
            .kind = 2,
            .m = rows,
            .streams = streams,
            .hidden = @intCast(d),
            .low = low,
            .nb_h = 0,
            .eps = 1e-6,
            .m0 = 0,
            .m_count = rows,
        }, t.stream.handle);
        try fus.hcDownGates(&t.on, 2, .{
            .h = at(dh_fus),
            .part_sq = at(dpart),
            .scale = at(dsc),
            .rinv_out = 0,
            .w = at(dw),
            .act = at(dact_b),
            .inject = 0,
            .kind = 2,
            .m = rows,
            .streams = streams,
            .hidden = @intCast(d),
            .low = low,
            .nb_h = @intCast(nb_h),
            .eps = 1e-6,
            .m0 = 0,
            .m_count = rows,
        }, t.stream.handle);
        try t.stream.synchronize();
        const act_a = try rig.download(u16, dact_a);
        defer gpa.free(act_a);
        const act_b = try rig.download(u16, dact_b);
        defer gpa.free(act_b);
        try std.testing.expectEqualSlices(u16, act_a, act_b);
    }
}
