//! GPU correctness test for Lane I fused HC chain (f16 & bf16 weights), L2 striping, and --alone == --serial.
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
    var rng: rig.Rng = .{ .state = 0x1A06 +% low };
    const rows: usize = 131;
    const streams: usize = 4;
    const hidden: usize = 256;
    const wide = streams * hidden;
    const n_down = low + streams;
    const nb_h = hidden / 128;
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
    try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dpinj), ptr(dh_ref), ptr(dx_norm), ptrCF(dsc), 2, rows, streams, hidden, 1e-6, t.stream.handle);
    try t.on.dense.gemm(&t.r, .dot2, at(dx_norm), at(dwd_bf), at(dz_ref), 0, rows, n_down, wide, t.stream.handle);
    try t.on.fn_hc_gates(ptrCF(dz_ref), ptr(dact_ref), ptr(dinj_ref), 2, rows, low, streams, t.stream.handle);
    try t.on.dense.gemm(&t.r, .dot2, at(dact_ref), at(dwu_bf), at(dg_ref), 0, rows, wide, low, t.stream.handle);
    try t.on.fn_hc_mix(ptrCF(dg_ref), ptr(dx_norm), ptr(dmix_ref), 2, rows, streams, hidden, t.stream.handle);
    for (0..2) |g| {
        try exl3.rotIn(&t.on, at(dmix_ref), 2, at(dsuh[g]), at(dxh_ref[g]), rows, hidden, t.stream.handle);
    }
    try t.stream.synchronize();
    const h_updated = try rig.download(u16, dh_ref);
    defer gpa.free(h_updated);
    const part_sq = try gpa.alloc(f32, rows * streams * nb_h);
    defer gpa.free(part_sq);
    for (0..rows) |r| for (0..streams) |s| for (0..nb_h) |b| {
        var sq: f32 = 0;
        for (0..128) |j| {
            const v: f32 = @floatCast(rig.bf16Value(h_updated[(r * streams + s) * hidden + b * 128 + j]));
            sq += v * v;
        }
        part_sq[(r * streams + s) * nb_h + b] = sq;
    };
    var dpart = try t.upload(part_sq);
    defer dpart.free();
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
            .h = at(dh_ref),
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
            .h = at(dh_ref),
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
        // Also verify coalesced rot_count == 0 (mhc) path produces bit-identical mixed_out.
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
        dn_a.h = at(dh_ref) + probe * wide * 2;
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
        try std.testing.expectEqualSlices(u16, mix_got, mix_r0);
        try std.testing.expectEqualSlices(u16, mix_got, mix_s);
        try std.testing.expectEqualSlices(u16, xh0_got, xh0_s);
        try std.testing.expectEqualSlices(u16, mix_got[probe * hidden ..][0..hidden], mix_a);
        try std.testing.expectEqualSlices(u16, xh0_got[probe * hidden ..][0..hidden], xh0_a);
        // Verify BK=64 W12 (down & up) match BK=32 M1 bit-for-bit on these test shapes.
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
        try std.testing.expectEqualSlices(u16, inj_got, k32_inj);
        try std.testing.expectEqualSlices(u16, mix_got, k32_mix);
        try std.testing.expectEqualSlices(u16, xh0_got, k32_xh0);
        var max_mix: f64 = 0;
        for (mix_want, mix_got) |w, g| max_mix = @max(max_mix, @abs(rig.bf16Value(w) - rig.bf16Value(g)));
        var max_inj: f64 = 0;
        for (inj_want, inj_got) |w, g| max_inj = @max(max_inj, @abs(rig.bf16Value(w) - rig.bf16Value(g)));
        var max_xh: f64 = 0;
        for (xh0_want, xh0_got) |w, g| max_xh = @max(max_xh, @abs(rig.f16Value(w) - rig.f16Value(g)));
        if (!(max_mix < 5e-3 and max_inj < 2e-2 and max_xh < 2e-2)) {
            std.debug.print("HC mismatch w_kind={d}: max_mix={d:.6} max_inj={d:.6} max_xh={d:.6}\n", .{ w_kind, max_mix, max_inj, max_xh });
        }
        try std.testing.expect(max_mix < 5e-3);
        try std.testing.expect(max_inj < 2e-2);
        try std.testing.expect(max_xh < 2e-2);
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
            try std.testing.expectEqualSlices(u16, mix_got, mp);
            try std.testing.expectEqualSlices(u16, mix_got, mp0);
            try std.testing.expectEqualSlices(u16, xh0_got, xp);
            try std.testing.expectEqualSlices(u16, mp[probe * hidden ..][0..hidden], mpa);
            try std.testing.expectEqualSlices(u16, xp[probe * hidden ..][0..hidden], xpa);
            // Also verify planar padded [4, rows, hidden + 128] w12p down + up match bit for bit.
            const h_post = try rig.download(u16, dh_ref);
            defer gpa.free(h_post);
            const rs: usize = hidden + 128;
            const ss: usize = rows * rs + 256;
            const h_pl = try gpa.alloc(u16, streams * ss);
            defer gpa.free(h_pl);
            @memset(h_pl, 0);
            for (0..rows) |r| for (0..streams) |s| {
                @memcpy(h_pl[s * ss + r * rs ..][0..hidden], h_post[(r * streams + s) * hidden ..][0..hidden]);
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
            try std.testing.expectEqualSlices(u16, inj_got, pl_inj);
            try std.testing.expectEqualSlices(u16, mix_got, pl_mix);
            try std.testing.expectEqualSlices(u16, xh0_got, pl_xh0);
        }
    }
}
test "exl3 fused HC chain (f16 & bf16 weights) matches unfused GPU pipeline, striped == unstriped, --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    try runHcChainCase(t, 128);
    try runHcChainCase(t, 256);
}
test "exl3 plainWmma (single & paired a+b) and hcBranchSq match loader scalar path and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x51AB };
    const rows: usize = 131;
    const k: usize = 256;
    const n1: usize = 32;
    const n2: usize = 32;
    const x = try randomBf16(&rng, rows * k);
    defer gpa.free(x);
    const w1_bf = try randomBf16(&rng, n1 * k);
    defer gpa.free(w1_bf);
    const w2_bf = try randomBf16(&rng, n2 * k);
    defer gpa.free(w2_bf);
    const w1 = try bf16ToF16Slice(w1_bf);
    defer gpa.free(w1);
    const w2 = try bf16ToF16Slice(w2_bf);
    defer gpa.free(w2);
    var dx = try t.upload(x);
    defer dx.free();
    var dw1 = try t.upload(w1);
    defer dw1.free();
    var dw2 = try t.upload(w2);
    defer dw2.free();
    var dy1_ref = try t.alloc(rows * n1 * 2);
    defer dy1_ref.free();
    var dy2_ref = try t.alloc(rows * n2 * 2);
    defer dy2_ref.free();
    var dy1_wmma = try t.alloc(rows * n1 * 2);
    defer dy1_wmma.free();
    var dy2_wmma = try t.alloc(rows * n2 * 2);
    defer dy2_wmma.free();
    var dy1_alone = try t.alloc(n1 * 2);
    defer dy1_alone.free();
    var dy2_alone = try t.alloc(n2 * 2);
    defer dy2_alone.free();
    // Loader scalar tf_exl3_plain reference
    try exl3.plain(&t.on, at(dx), 2, at(dw1), at(dy1_ref), 2, rows, n1, k, t.stream.handle);
    try exl3.plain(&t.on, at(dx), 2, at(dw2), at(dy2_ref), 2, rows, n2, k, t.stream.handle);
    // Fused paired WMMA
    try fus.plainWmma(&t.on, .{
        .x = at(dx),
        .w1 = at(dw1),
        .w2 = at(dw2),
        .y1 = at(dy1_wmma),
        .y2 = at(dy2_wmma),
        .x_kind = 2,
        .y_kind = 2,
        .m = rows,
        .k = k,
        .n1 = n1,
        .n2 = n2,
        .m0 = 0,
        .m_count = rows,
    }, t.stream.handle);
    const probe: usize = 73;
    try fus.plainWmma(&t.on, .{
        .x = at(dx) + probe * k * 2,
        .w1 = at(dw1),
        .w2 = at(dw2),
        .y1 = at(dy1_alone),
        .y2 = at(dy2_alone),
        .x_kind = 2,
        .y_kind = 2,
        .m = 1,
        .k = k,
        .n1 = n1,
        .n2 = n2,
        .m0 = 0,
        .m_count = 1,
    }, t.stream.handle);
    try t.stream.synchronize();
    const r1 = try rig.download(u16, dy1_ref);
    defer gpa.free(r1);
    const r2 = try rig.download(u16, dy2_ref);
    defer gpa.free(r2);
    const g1 = try rig.download(u16, dy1_wmma);
    defer gpa.free(g1);
    const g2 = try rig.download(u16, dy2_wmma);
    defer gpa.free(g2);
    const a1 = try rig.download(u16, dy1_alone);
    defer gpa.free(a1);
    const a2 = try rig.download(u16, dy2_alone);
    defer gpa.free(a2);
    try std.testing.expectEqualSlices(u16, g1[probe * n1 ..][0..n1], a1);
    try std.testing.expectEqualSlices(u16, g2[probe * n2 ..][0..n2], a2);
    var max_d: f64 = 0;
    for (r1, g1) |w, g| max_d = @max(max_d, @abs(rig.bf16Value(w) - rig.bf16Value(g)));
    for (r2, g2) |w, g| max_d = @max(max_d, @abs(rig.bf16Value(w) - rig.bf16Value(g)));
    try std.testing.expect(max_d < 5e-3);
    // Wide single projection (n1 = 260, non-multiple of 128) exercising tf_exl3_plain_w12_128 + --alone == --serial.
    const nw: usize = 260;
    const ww_bf = try randomBf16(&rng, nw * k);
    defer gpa.free(ww_bf);
    const ww = try bf16ToF16Slice(ww_bf);
    defer gpa.free(ww);
    var dww = try t.upload(ww);
    defer dww.free();
    var dyw_ref = try t.alloc(rows * nw * 2);
    defer dyw_ref.free();
    var dyw_got = try t.alloc(rows * nw * 2);
    defer dyw_got.free();
    var dyw_alone = try t.alloc(nw * 2);
    defer dyw_alone.free();
    try exl3.plain(&t.on, at(dx), 2, at(dww), at(dyw_ref), 2, rows, nw, k, t.stream.handle);
    try fus.plainWmma(&t.on, .{
        .x = at(dx),
        .w1 = at(dww),
        .w2 = 0,
        .y1 = at(dyw_got),
        .y2 = 0,
        .x_kind = 2,
        .y_kind = 2,
        .m = rows,
        .k = k,
        .n1 = nw,
        .n2 = 0,
        .m0 = 0,
        .m_count = rows,
    }, t.stream.handle);
    try fus.plainWmma(&t.on, .{
        .x = at(dx) + probe * k * 2,
        .w1 = at(dww),
        .w2 = 0,
        .y1 = at(dyw_alone),
        .y2 = 0,
        .x_kind = 2,
        .y_kind = 2,
        .m = 1,
        .k = k,
        .n1 = nw,
        .n2 = 0,
        .m0 = 0,
        .m_count = 1,
    }, t.stream.handle);
    try t.stream.synchronize();
    const rw = try rig.download(u16, dyw_ref);
    defer gpa.free(rw);
    const gw = try rig.download(u16, dyw_got);
    defer gpa.free(gw);
    const aw = try rig.download(u16, dyw_alone);
    defer gpa.free(aw);
    try std.testing.expectEqualSlices(u16, gw[probe * nw ..][0..nw], aw);
    var max_w: f64 = 0;
    for (rw, gw) |w, g| max_w = @max(max_w, @abs(rig.bf16Value(w) - rig.bf16Value(g)));
    try std.testing.expect(max_w < 5e-3);
    // hcBranchSq (branch != 0 and branch == 0) bit-exact on h and exact part_sq vs fn_hc_norm
    const streams: usize = 4;
    const d: usize = 256;
    const nb_d = d / 128;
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
    var dx_tmp = try t.alloc(rows * streams * d * 2);
    defer dx_tmp.free();
    var dpart = try t.alloc(rows * streams * nb_d * 4);
    defer dpart.free();
    var dpart0 = try t.alloc(rows * streams * nb_d * 4);
    defer dpart0.free();
    try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dinj), ptr(dh_ref), ptr(dx_tmp), ptrCF(dsc), 2, rows, streams, d, 1e-6, t.stream.handle);
    try fus.hcBranchSq(&t.on, .{ .h = at(dh_fus), .branch = at(dbr), .inject = at(dinj), .part_sq = at(dpart), .kind = 2, .m = rows, .d = d, .streams = streams, .m0 = 0 }, rows, t.stream.handle);
    try fus.hcBranchSq(&t.on, .{ .h = at(dh_fus), .branch = 0, .inject = 0, .part_sq = at(dpart0), .kind = 2, .m = rows, .d = d, .streams = streams, .m0 = 0 }, rows, t.stream.handle);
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
    try fus.hcBranchSq(&t.on, .{ .h = at(dh_pl), .branch = at(dbr), .inject = at(dinj), .part_sq = at(dpart0), .kind = 2, .m = rows, .d = d, .streams = streams, .m0 = 0, .h_row_stride = row_st, .h_stream_stride = stream_st }, rows, t.stream.handle);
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
}
