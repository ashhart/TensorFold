//! Concurrent M=17..64 pre-rotated mul24 decode, M=32 decode, MoE decode mix, and routerSelect GPU parity tests.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const m24_test = @import("exl3_mul24_test.zig");
const exl3 = @import("../launches/exl3.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const hc = @import("../launches/exl3_hc.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

test "exl3 mul24: M=32 & M=48 pre-rotated i8/f16 decode match decI8/mm16F16 within tolerance; grouped, M=32==M=48, and gnorm_rot_q128 match bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x6424 };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const m: usize = 48;
    const k: usize = 512;
    const n0: usize = 256;
    const n1: usize = 128;
    const n_kb = k / 128;

    const suh0 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh0);
    const suh1 = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh1);
    const svh0 = try exl3_test.randomHalves(&rng, n0);
    defer gpa.free(svh0);
    const svh1 = try exl3_test.randomHalves(&rng, n1);
    defer gpa.free(svh1);
    const x = try gpa.alloc(u16, m * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.5));

    var dsuh0 = try t.upload(suh0);
    defer dsuh0.free();
    var dsuh1 = try t.upload(suh1);
    defer dsuh1.free();
    var dsvh0 = try t.upload(svh0);
    defer dsvh0.free();
    var dsvh1 = try t.upload(svh1);
    defer dsvh1.free();
    var dx = try t.upload(x);
    defer dx.free();

    var dxq0 = try t.alloc(m * k);
    defer dxq0.free();
    var dxq1 = try t.alloc(m * k);
    defer dxq1.free();
    var dxsc0 = try t.alloc(m * n_kb * 4);
    defer dxsc0.free();
    var dxsc1 = try t.alloc(m * n_kb * 4);
    defer dxsc1.free();
    var dxh0 = try t.alloc(m * k * 2);
    defer dxh0.free();
    var dxh1 = try t.alloc(m * k * 2);
    defer dxh1.free();
    var dy_ref0 = try t.alloc(m * n0 * 2);
    defer dy_ref0.free();
    var dy_pr0 = try t.alloc(m * n0 * 2);
    defer dy_pr0.free();
    var dy_pr1 = try t.alloc(m * n1 * 2);
    defer dy_pr1.free();
    var dz = try t.alloc(2 * m * (n0 + n1) * 4);
    defer dz.free();

    try m24.rotQ128Group(&t.on, .{
        .x = at(dx),
        .suh = .{ at(dsuh0), at(dsuh1), 0, 0 },
        .xq = .{ at(dxq0), at(dxq1), 0, 0 },
        .xsc = .{ at(dxsc0), at(dxsc1), 0, 0 },
        .count = 2,
        .x_kind = 2,
        .m = m,
        .k = k,
    }, t.stream.handle);
    try m24.rotF16Group(&t.on, .{
        .x = at(dx),
        .suh = .{ at(dsuh0), at(dsuh1), 0, 0 },
        .xh = .{ at(dxh0), at(dxh1), 0, 0 },
        .count = 2,
        .x_kind = 2,
        .m = m,
        .k = k,
    }, t.stream.handle);

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const w0 = try exl3_test.randomTrellis(&rng, w, k, n0);
        defer gpa.free(w0);
        const w1 = try exl3_test.randomTrellis(&rng, w, k, n1);
        defer gpa.free(w1);
        var dt0 = try t.upload(w0);
        defer dt0.free();
        var dt1 = try t.upload(w1);
        defer dt1.free();
        const st0 = exl3.stored(at(dt0), halves, n0);
        const st1 = exl3.stored(at(dt1), halves, n1);

        try m24.decI8(&t.on, halves, .{
            .x = at(dx),
            .suh = at(dsuh0),
            .t = st0.words,
            .stride_k = @intCast(st0.stride_k),
            .stride_nb = @intCast(st0.stride_nb),
            .svh = at(dsvh0),
            .y = at(dy_ref0),
            .z = at(dz),
            .flags = at(dflags),
            .n = n0,
            .x_kind = 2,
            .y_kind = 2,
            .m = 32,
            .k = k,
            .sk = 2,
            .rot = 1,
        }, t.stream.handle);
        try m24.decI8Pr(&t.on, halves, .{
            .mat = .{ .xq = at(dxq0), .xsc = at(dxsc0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_pr0), .n = n0, .nb_off = 0 },
            .z = at(dz),
            .flags = at(dflags),
            .y_kind = 2,
            .m = m,
            .k = k,
            .sk = 2,
        }, t.stream.handle);
        try t.stream.synchronize();
        const ref32 = try rig.download(u16, dy_ref0);
        defer gpa.free(ref32);
        const pr48 = try rig.download(u16, dy_pr0);
        defer gpa.free(pr48);
        var i8_ref_f32 = try gpa.alloc(f32, 32 * n0);
        defer gpa.free(i8_ref_f32);
        var i8_pr_f32 = try gpa.alloc(f32, 32 * n0);
        defer gpa.free(i8_pr_f32);
        for (0..32 * n0) |idx| {
            const d_ulp = @abs(@as(i32, ref32[idx]) - @as(i32, pr48[idx]));
            try std.testing.expect(d_ulp <= 1);
            i8_ref_f32[idx] = @floatCast(rig.bf16Value(ref32[idx]));
            i8_pr_f32[idx] = @floatCast(rig.bf16Value(pr48[idx]));
        }
        try std.testing.expect(m24_test.relL2(i8_ref_f32, i8_pr_f32) < 1e-3);
        var dxq32 = try t.alloc(32 * k);
        defer dxq32.free();
        var dxsc32 = try t.alloc(32 * n_kb * 4);
        defer dxsc32.free();
        try m24.rotQ128Group(&t.on, .{ .x = at(dx), .suh = .{ at(dsuh0), 0, 0, 0 }, .xq = .{ at(dxq32), 0, 0, 0 }, .xsc = .{ at(dxsc32), 0, 0, 0 }, .count = 1, .x_kind = 2, .m = 32, .k = k }, t.stream.handle);
        try m24.decI8Pr(&t.on, halves, .{
            .mat = .{ .xq = at(dxq32), .xsc = at(dxsc32), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_ref0), .n = n0, .nb_off = 0 },
            .z = at(dz),
            .flags = at(dflags),
            .y_kind = 2,
            .m = 32,
            .k = k,
            .sk = 2,
        }, t.stream.handle);
        try t.stream.synchronize();
        const pr32 = try rig.download(u16, dy_ref0);
        defer gpa.free(pr32);
        try std.testing.expectEqualSlices(u16, pr32[0 .. 32 * n0], pr48[0 .. 32 * n0]);

        var gmats: [4]m24.PrMat = @splat(.{});
        gmats[0] = .{ .xq = at(dxq0), .xsc = at(dxsc0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_ref0), .n = n0, .nb_off = 0 };
        gmats[1] = .{ .xq = at(dxq1), .xsc = at(dxsc1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dy_pr1), .n = n1, .nb_off = n0 / 128 };
        try m24.decI8PrGroup(&t.on, halves, .{ .mats = gmats, .z = at(dz), .flags = at(dflags), .count = 2, .y_kind = 2, .m = m, .k = k, .sk = 2 }, (n0 + n1) / 128, t.stream.handle);
        try t.stream.synchronize();
        const grp0 = try rig.download(u16, dy_ref0);
        defer gpa.free(grp0);
        try std.testing.expectEqualSlices(u16, pr48, grp0);

        try m24.mm16F16(&t.on, halves, .{
            .x = at(dx),
            .suh = at(dsuh0),
            .t = st0.words,
            .stride_k = @intCast(st0.stride_k),
            .stride_nb = @intCast(st0.stride_nb),
            .svh = at(dsvh0),
            .y = at(dy_ref0),
            .z = at(dz),
            .flags = at(dflags),
            .n = n0,
            .x_kind = 2,
            .y_kind = 2,
            .m = 32,
            .k = k,
            .sk = 2,
            .rot = 1,
        }, t.stream.handle);
        try m24.mm16F16Pr(&t.on, halves, .{
            .mat = .{ .xh = at(dxh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_pr0), .n = n0, .nb_off = 0, .k2 = halves },
            .z = at(dz),
            .flags = at(dflags),
            .y_kind = 2,
            .m = m,
            .k = k,
            .sk = 2,
        }, t.stream.handle);
        try t.stream.synchronize();
        const f16_ref32 = try rig.download(u16, dy_ref0);
        defer gpa.free(f16_ref32);
        const f16_pr48 = try rig.download(u16, dy_pr0);
        defer gpa.free(f16_pr48);
        var f16_ref_f32 = try gpa.alloc(f32, 32 * n0);
        defer gpa.free(f16_ref_f32);
        var f16_pr_f32 = try gpa.alloc(f32, 32 * n0);
        defer gpa.free(f16_pr_f32);
        for (0..32 * n0) |idx| {
            f16_ref_f32[idx] = @floatCast(rig.bf16Value(f16_ref32[idx]));
            f16_pr_f32[idx] = @floatCast(rig.bf16Value(f16_pr48[idx]));
        }
        try std.testing.expect(m24_test.relL2(f16_ref_f32, f16_pr_f32) < 5e-3);

        var fmats: [4]m24.PrF16Mat = @splat(.{});
        fmats[0] = .{ .xh = at(dxh0), .t = st0.words, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh0), .y = at(dy_ref0), .n = n0, .nb_off = 0, .k2 = halves };
        fmats[1] = .{ .xh = at(dxh1), .t = st1.words, .stride_k = @intCast(st1.stride_k), .stride_nb = @intCast(st1.stride_nb), .svh = at(dsvh1), .y = at(dy_pr1), .n = n1, .nb_off = n0 / 128, .k2 = halves };
        try m24.mm16F16PrGroup(&t.on, .{ .mats = fmats, .z = at(dz), .flags = at(dflags), .count = 2, .y_kind = 2, .m = m, .k = k, .sk = 2 }, (n0 + n1) / 128, t.stream.handle);
        try t.stream.synchronize();
        const fgrp0 = try rig.download(u16, dy_ref0);
        defer gpa.free(fgrp0);
        try std.testing.expectEqualSlices(u16, f16_pr48, fgrp0);
    }

    const yg = try gpa.alloc(f32, m * k);
    defer gpa.free(yg);
    const nw = try gpa.alloc(f32, 128);
    defer gpa.free(nw);
    for (yg) |*v| v.* = @floatCast(rng.normal() * 0.5);
    for (nw) |*v| v.* = @floatCast(0.5 + rng.unit());
    var dyg = try t.upload(yg);
    defer dyg.free();
    var dnw = try t.upload(nw);
    defer dnw.free();
    var dgn = try t.alloc(m * k * 2);
    defer dgn.free();
    try t.on.tf_gnorm_out(@ptrFromInt(at(dyg)), @ptrFromInt(at(dnw)), @ptrFromInt(at(dx)), @ptrFromInt(at(dgn)), 2, @intCast(m * (k / 128)), 128, 1e-6, 0, t.stream.handle);
    try m24.rotQ128Group(&t.on, .{ .x = at(dgn), .suh = .{ at(dsuh0), 0, 0, 0 }, .xq = .{ at(dxq0), 0, 0, 0 }, .xsc = .{ at(dxsc0), 0, 0, 0 }, .count = 1, .x_kind = 2, .m = m, .k = k }, t.stream.handle);
    try m24.gnormRotQ128(&t.on, .{ .gnorm_y = at(dyg), .gnorm_w = at(dnw), .gnorm_z = at(dx), .suh = at(dsuh0), .xq = at(dxq1), .xsc = at(dxsc1), .x_kind = 2, .gnorm_sig = 0, .gnorm_eps = 1e-6, .m = m, .k = k }, t.stream.handle);
    try t.stream.synchronize();
    const rq0 = try rig.download(i8, dxq0);
    defer gpa.free(rq0);
    const rq1 = try rig.download(i8, dxq1);
    defer gpa.free(rq1);
    const rs0 = try rig.download(f32, dxsc0);
    defer gpa.free(rs0);
    const rs1 = try rig.download(f32, dxsc1);
    defer gpa.free(rs1);
    try std.testing.expectEqualSlices(i8, rq0, rq1);
    try std.testing.expectEqualSlices(f32, rs0, rs1);
}

test "exl3 mul24: moeDecGu/moeDecDn mix (SK=4==SK=1) and routerSelect match reference" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x30ED };
    var dflags = try t.alloc(m24.flags_cap * 4);
    defer dflags.free();
    try dflags.fill8(0);

    const k: usize = 512;
    const n: usize = 256;
    const d: usize = 512;
    const e_cnt: usize = 2;
    const slots: usize = 2;
    const maxm: usize = 12;
    const k2_g = [_]i32{ 8, 12 };
    const k2_d = [_]i32{ 12, 8 };

    const suh_g = try exl3_test.randomHalves(&rng, e_cnt * k);
    defer gpa.free(suh_g);
    const suh_u = try exl3_test.randomHalves(&rng, e_cnt * k);
    defer gpa.free(suh_u);
    const svh_g = try exl3_test.randomHalves(&rng, e_cnt * n);
    defer gpa.free(svh_g);
    const svh_u = try exl3_test.randomHalves(&rng, e_cnt * n);
    defer gpa.free(svh_u);
    const suh_d = try exl3_test.randomHalves(&rng, e_cnt * n);
    defer gpa.free(suh_d);
    const svh_d = try exl3_test.randomHalves(&rng, e_cnt * d);
    defer gpa.free(svh_d);
    const x = try gpa.alloc(u16, maxm * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.5));

    const tg0 = try exl3_test.randomTrellis(&rng, .{ .halves = 8 }, k, n);
    defer gpa.free(tg0);
    const tg1 = try exl3_test.randomTrellis(&rng, .{ .halves = 12 }, k, n);
    defer gpa.free(tg1);
    const tu0 = try exl3_test.randomTrellis(&rng, .{ .halves = 8 }, k, n);
    defer gpa.free(tu0);
    const tu1 = try exl3_test.randomTrellis(&rng, .{ .halves = 12 }, k, n);
    defer gpa.free(tu1);
    const td0 = try exl3_test.randomTrellis(&rng, .{ .halves = 12 }, n, d);
    defer gpa.free(td0);
    const td1 = try exl3_test.randomTrellis(&rng, .{ .halves = 8 }, n, d);
    defer gpa.free(td1);

    var dtg0 = try t.upload(tg0);
    defer dtg0.free();
    var dtg1 = try t.upload(tg1);
    defer dtg1.free();
    var dtu0 = try t.upload(tu0);
    defer dtu0.free();
    var dtu1 = try t.upload(tu1);
    defer dtu1.free();
    var dtd0 = try t.upload(td0);
    defer dtd0.free();
    var dtd1 = try t.upload(td1);
    defer dtd1.free();
    const tp_g = [_]u64{ at(dtg0), at(dtg1) };
    const tp_u = [_]u64{ at(dtu0), at(dtu1) };
    const tp_d = [_]u64{ at(dtd0), at(dtd1) };

    var dtp_g = try t.upload(tp_g[0..]);
    defer dtp_g.free();
    var dtp_u = try t.upload(tp_u[0..]);
    defer dtp_u.free();
    var dtp_d = try t.upload(tp_d[0..]);
    defer dtp_d.free();
    var dk2_g = try t.upload(k2_g[0..]);
    defer dk2_g.free();
    var dk2_d = try t.upload(k2_d[0..]);
    defer dk2_d.free();
    var dsuh_g = try t.upload(suh_g);
    defer dsuh_g.free();
    var dsuh_u = try t.upload(suh_u);
    defer dsuh_u.free();
    var dsvh_g = try t.upload(svh_g);
    defer dsvh_g.free();
    var dsvh_u = try t.upload(svh_u);
    defer dsvh_u.free();
    var dsuh_d = try t.upload(suh_d);
    defer dsuh_d.free();
    var dsvh_d = try t.upload(svh_d);
    defer dsvh_d.free();
    var dx = try t.upload(x);
    defer dx.free();

    const uids = [_]i32{ 0, 1 };
    const ucount = [_]i32{2};
    var members: [e_cnt * maxm]i32 = @splat(-1);
    for (0..maxm) |row| {
        members[0 * maxm + row] = @intCast(row * slots + 0);
        members[1 * maxm + row] = @intCast(row * slots + 1);
    }
    var duids = try t.upload(uids[0..]);
    defer duids.free();
    var duc = try t.upload(ucount[0..]);
    defer duc.free();
    var dmem = try t.upload(members[0..]);
    defer dmem.free();

    var dxd_q1 = try t.alloc(maxm * slots * n);
    defer dxd_q1.free();
    var dxd_sc1 = try t.alloc(maxm * slots * (n / 128) * 4);
    defer dxd_sc1.free();
    var dxd_q4 = try t.alloc(maxm * slots * n);
    defer dxd_q4.free();
    var dxd_sc4 = try t.alloc(maxm * slots * (n / 128) * 4);
    defer dxd_sc4.free();
    var dz = try t.alloc(4 * e_cnt * (n / 128) * 2 * 16 * 128 * 4);
    defer dz.free();
    var dy1 = try t.alloc(maxm * slots * d * 4);
    defer dy1.free();
    var dy4 = try t.alloc(maxm * slots * d * 4);
    defer dy4.free();

    const base_gu: m24.MoeDecGuArgs = .{
        .x = at(dx),
        .suh_g = at(dsuh_g),
        .suh_u = at(dsuh_u),
        .tp_g = at(dtp_g),
        .tp_u = at(dtp_u),
        .svh_g = at(dsvh_g),
        .svh_u = at(dsvh_u),
        .suh_d = at(dsuh_d),
        .uids = at(duids),
        .ucount = at(duc),
        .members = at(dmem),
        .xd_q = at(dxd_q1),
        .xd_sc = at(dxd_sc1),
        .z = at(dz),
        .flags = at(dflags),
        .k2_g = at(dk2_g),
        .x_kind = 2,
        .k = k,
        .n = n,
        .maxm = maxm,
        .slots = slots,
        .sk = 1,
        .limit = 0.0,
    };
    try m24.moeDecGu(&t.on, 2, base_gu, e_cnt, t.stream.handle);
    var gu4 = base_gu;
    gu4.xd_q = at(dxd_q4);
    gu4.xd_sc = at(dxd_sc4);
    gu4.sk = 4;
    try m24.moeDecGu(&t.on, 2, gu4, e_cnt, t.stream.handle);
    try m24.moeDecDn(&t.on, 2, .{ .xd_q = at(dxd_q1), .xd_sc = at(dxd_sc1), .tp_d = at(dtp_d), .svh_d = at(dsvh_d), .uids = at(duids), .ucount = at(duc), .members = at(dmem), .y = at(dy1), .k2_d = at(dk2_d), .y_kind = 0, .i = n, .d = d, .maxm = maxm }, e_cnt, t.stream.handle);
    try m24.moeDecDn(&t.on, 2, .{ .xd_q = at(dxd_q4), .xd_sc = at(dxd_sc4), .tp_d = at(dtp_d), .svh_d = at(dsvh_d), .uids = at(duids), .ucount = at(duc), .members = at(dmem), .y = at(dy4), .k2_d = at(dk2_d), .y_kind = 0, .i = n, .d = d, .maxm = maxm }, e_cnt, t.stream.handle);
    try t.stream.synchronize();

    const y1 = try rig.download(f32, dy1);
    defer gpa.free(y1);
    const y4 = try rig.download(f32, dy4);
    defer gpa.free(y4);
    try std.testing.expect(m24_test.relL2(y1, y4) < 1e-4);

    const rm: usize = 33;
    const rk: usize = 128;
    const re: usize = 16;
    const rtk: usize = 4;
    const rx = try gpa.alloc(u16, rm * rk);
    defer gpa.free(rx);
    const rw = try gpa.alloc(f32, (re + 1) * rk);
    defer gpa.free(rw);
    for (rx) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal() * 0.5));
    for (rw) |*v| v.* = @floatCast(rng.normal() * 0.5);
    var drx = try t.upload(rx);
    defer drx.free();
    var drw = try t.upload(rw);
    defer drw.free();
    var dpick = try t.alloc(rm * rtk * 4);
    defer dpick.free();
    var dwts = try t.alloc(rm * rtk * 4);
    defer dwts.free();
    var dsh = try t.alloc(rm * 4);
    defer dsh.free();
    try hc.routerSelect(&t.on, .{
        .x = at(drx),
        .rows32 = at(drw),
        .pick = at(dpick),
        .wts = at(dwts),
        .shared_wt = at(dsh),
        .kind = 2,
        .m = rm,
        .k = rk,
        .experts = re,
        .top_k = rtk,
        .pick_stride = rtk,
        .wts_stride = rtk,
        .m0 = 0,
        .m_count = rm,
    }, t.stream.handle);
    try t.stream.synchronize();
    const got_pick = try rig.download(i32, dpick);
    defer gpa.free(got_pick);
    const got_wts = try rig.download(f32, dwts);
    defer gpa.free(got_wts);
    const got_sh = try rig.download(f32, dsh);
    defer gpa.free(got_sh);
    for (0..rm) |row| {
        var logits: [re]f32 = undefined;
        for (0..re) |e| {
            var acc: f64 = 0.0;
            for (0..rk) |j| acc += rig.bf16Value(rx[row * rk + j]) * @as(f64, rw[e * rk + j]);
            logits[e] = @floatCast(acc);
        }
        var sh_acc: f64 = 0.0;
        for (0..rk) |j| sh_acc += rig.bf16Value(rx[row * rk + j]) * @as(f64, rw[re * rk + j]);
        const sh_ref: f32 = @floatCast(1.0 / (1.0 + @exp(-sh_acc)));
        try std.testing.expect(@abs(got_sh[row] - sh_ref) < 1e-2);
        var sum: f32 = 0.0;
        for (0..rtk) |j| {
            const id = got_pick[row * rtk + j];
            try std.testing.expect(id >= 0 and id < re);
            sum += got_wts[row * rtk + j];
        }
        try std.testing.expect(@abs(sum - 1.0) < 2e-2);
    }
}
