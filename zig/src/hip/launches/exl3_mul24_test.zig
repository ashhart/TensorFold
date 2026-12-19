//! Host bounds-check and refusal tests for EXL3-INT8 (mul24) launchers without a GPU.
const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const Launcher = @import("../launches.zig").Launcher;
const Function = @import("../module.zig").Function;
const m24 = @import("exl3_mul24.zig");
const t = std.testing;

const Rec = struct {
    var count: usize = 0;
    var last_fn: usize = 0;
    var last_gx: c_uint = 0;
    var last_gy: c_uint = 0;
    var last_gz: c_uint = 0;

    fn launch(
        f: abi.Function,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: abi.Stream,
        _: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        count += 1;
        last_fn = @intFromPtr(f.?);
        last_gx = gx;
        last_gy = gy;
        last_gz = gz;
        return 0;
    }

    fn reset() void {
        count = 0;
        last_fn = 0;
        last_gx = 0;
        last_gy = 0;
        last_gz = 0;
    }
};

fn fnOf(r: *const runtime.Runtime, id: usize) Function {
    return .{ .r = r, .handle = @ptrFromInt(id) };
}

fn makeLauncher(r: *runtime.Runtime) Launcher {
    r.api.hipModuleLaunchKernel = Rec.launch;
    var l: Launcher = undefined;
    l.r = r;
    l.dense.wmma12 = true;
    l.exl3_mul24.dec_i8 = .{ fnOf(r, 1), fnOf(r, 2) };
    l.exl3_mul24.dec_i8_m32 = .{ fnOf(r, 3), fnOf(r, 4) };
    l.exl3_mul24.mm16_f16 = .{ fnOf(r, 5), fnOf(r, 6) };
    l.exl3_mul24.mm16_f16_m32 = .{ fnOf(r, 7), fnOf(r, 8) };
    l.exl3_mul24.mm16_list = .{ fnOf(r, 9), fnOf(r, 10) };
    l.exl3_mul24.dec_i8_group = .{ fnOf(r, 11), fnOf(r, 12) };
    l.exl3_mul24.dec_i8_group_m32 = .{ fnOf(r, 13), fnOf(r, 14) };
    l.exl3_mul24.mm16_f16_group = fnOf(r, 15);
    l.exl3_mul24.mm16_f16_group_m32 = fnOf(r, 16);
    l.exl3_mul24.dec_i8_gnorm = .{ fnOf(r, 17), fnOf(r, 18) };
    l.exl3_mul24.dec_i8_gnorm_m32 = .{ fnOf(r, 19), fnOf(r, 20) };
    l.exl3_mul24.rot_q128_group = fnOf(r, 21);
    l.exl3_mul24.rot_f16_group = fnOf(r, 22);
    l.exl3_mul24.gnorm_rot_q128 = fnOf(r, 23);
    l.exl3_mul24.dec_i8_pr_m32 = .{ fnOf(r, 24), fnOf(r, 25) };
    l.exl3_mul24.dec_i8_pr_m64 = .{ fnOf(r, 26), fnOf(r, 27) };
    l.exl3_mul24.dec_i8_pr_group_m32 = .{ fnOf(r, 28), fnOf(r, 29) };
    l.exl3_mul24.dec_i8_pr_group_m64 = .{ fnOf(r, 30), fnOf(r, 31) };
    l.exl3_mul24.mm16_f16_pr_m32 = .{ fnOf(r, 32), fnOf(r, 33) };
    l.exl3_mul24.mm16_f16_pr_m64 = .{ fnOf(r, 34), fnOf(r, 35) };
    l.exl3_mul24.mm16_f16_pr_group_m32 = fnOf(r, 36);
    l.exl3_mul24.mm16_f16_pr_group_m64 = fnOf(r, 37);
    l.exl3_mul24.dec_i8_gdn = .{ .{ fnOf(r, 38), fnOf(r, 39) }, .{ fnOf(r, 40), fnOf(r, 41) } };
    l.exl3_mul24.moe_dec_gu = .{ fnOf(r, 42), fnOf(r, 43), fnOf(r, 44) };
    l.exl3_mul24.moe_dec_dn = .{ fnOf(r, 45), fnOf(r, 46), fnOf(r, 47) };
    l.exl3_mul24.moe_dec_gudn = .{ fnOf(r, 48), fnOf(r, 49), fnOf(r, 50) };
    return l;
}

fn validMm() m24.MmArgs {
    return .{
        .x = 0x100,
        .suh = 0x200,
        .t = 0x300,
        .stride_k = 64,
        .stride_nb = 256,
        .svh = 0x400,
        .y = 0x500,
        .n = 256,
        .x_kind = 2,
        .y_kind = 2,
        .m = 16,
        .k = 512,
        .sk = 1,
        .rot = 1,
    };
}

fn validRotQ128() m24.RotQ128Args {
    return .{
        .x = 0x100,
        .suh = .{ 1, 2, 3, 4 },
        .xq = .{ 5, 6, 7, 8 },
        .xsc = .{ 9, 10, 11, 12 },
        .count = 4,
        .x_kind = 2,
        .m = 9,
        .k = 256,
    };
}

test "exl3_mul24: rotQ128Group and group launchers reject out-of-range counts and invalid shapes" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);
    Rec.reset();

    const ok_rot = validRotQ128();
    try m24.rotQ128Group(&l, ok_rot, null);
    try t.expectEqual(@as(usize, 1), Rec.count);
    try t.expectEqual(@as(usize, 21), Rec.last_fn);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gx);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gy);
    try t.expectEqual(@as(c_uint, 4), Rec.last_gz);

    Rec.reset();
    for ([_]c_int{ -1, 0, 5, 99 }) |bad_count| {
        var bad = ok_rot;
        bad.count = bad_count;
        try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad, null));
    }
    var bad_rot = ok_rot;
    bad_rot.k = 130;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));
    bad_rot = ok_rot;
    bad_rot.k = 0;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));
    bad_rot = ok_rot;
    bad_rot.m = 0;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));
    bad_rot = ok_rot;
    bad_rot.m = -4;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));
    bad_rot = ok_rot;
    bad_rot.x_kind = 3;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));
    bad_rot = ok_rot;
    bad_rot.x = 0;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));
    bad_rot = ok_rot;
    bad_rot.xq[3] = 0;
    try t.expectError(error.Invalid, m24.rotQ128Group(&l, bad_rot, null));

    const ok_rf16: m24.RotF16Args = .{ .x = 0x100, .suh = .{ 1, 2, 0, 0 }, .xh = .{ 3, 4, 0, 0 }, .count = 2, .x_kind = 2, .m = 8, .k = 128 };
    var bad_rf16 = ok_rf16;
    bad_rf16.count = 5;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));
    bad_rf16 = ok_rf16;
    bad_rf16.xh[1] = 0;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));

    var mats: [m24.max_group]m24.GroupMat = @splat(.{});
    mats[0] = .{ .suh = 1, .t = 2, .svh = 3, .y = 4, .n = 128, .nb_off = 0, .k2 = 8 };
    const ok_grp: m24.GroupArgs = .{ .x = 0x100, .mats = mats, .count = 1, .x_kind = 2, .y_kind = 2, .m = 16, .k = 256, .sk = 1 };
    var bad_grp = ok_grp;
    bad_grp.count = 0;
    try t.expectError(error.Invalid, m24.decI8Group(&l, 8, bad_grp, 1, null));
    bad_grp.count = 5;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.m = 33;
    try t.expectError(error.Invalid, m24.decI8Group(&l, 8, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.mats[0].nb_off = 1;
    try t.expectError(error.Invalid, m24.decI8Group(&l, 8, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.mats[0].k2 = 6;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.sk = 2;
    try t.expectError(error.Invalid, m24.decI8Group(&l, 8, bad_grp, 1, null));
    try t.expectEqual(@as(usize, 0), Rec.count);

    try m24.rotF16Group(&l, ok_rf16, null);
    try m24.decI8Group(&l, 8, ok_grp, 1, null);
    try m24.mm16F16Group(&l, ok_grp, 1, null);
    try t.expectEqual(@as(usize, 3), Rec.count);
}

test "exl3_mul24: decI8 and decode launchers enforce row, alignment, split-K, and pointer bounds" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);
    const ok = validMm();

    Rec.reset();
    try m24.decI8(&l, 8, ok, null);
    try t.expectEqual(@as(usize, 1), Rec.last_fn);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gx);
    try t.expectEqual(@as(c_uint, 1), Rec.last_gy);

    var ok32 = ok;
    ok32.m = 32;
    ok32.sk = 4;
    ok32.z = 0x600;
    ok32.flags = 0x700;
    try m24.decI8(&l, 12, ok32, null);
    try t.expectEqual(@as(usize, 4), Rec.last_fn);
    try t.expectEqual(@as(c_uint, 4), Rec.last_gy);

    var ok_norot = ok;
    ok_norot.rot = 0;
    ok_norot.suh = 0;
    try m24.decI8(&l, 8, ok_norot, null);
    try t.expectEqual(@as(usize, 3), Rec.count);

    Rec.reset();
    l.dense.wmma12 = false;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, ok, null));
    l.dense.wmma12 = true;
    try t.expectError(error.Invalid, m24.decI8(&l, 6, ok, null));
    for ([_]c_int{ -1, 0, 33, 64 }) |bad_m| {
        var bad = ok;
        bad.m = bad_m;
        try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
        try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    }
    var bad = ok;
    bad.m = 17;
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, bad, 0x800, 1, null));
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, ok, 0, 1, null));
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, ok, 0x800, 0, null));

    for ([_]c_int{ -128, 0, 64, 129 }) |bad_dim| {
        bad = ok;
        bad.n = bad_dim;
        try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
        bad = ok;
        bad.k = bad_dim;
        try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    }
    for ([_]c_int{ -1, 0, 3, 8 }) |bad_sk| {
        bad = ok32;
        bad.sk = bad_sk;
        try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    }
    bad = ok32;
    bad.z = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok32;
    bad.flags = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok32;
    bad.n = @intCast((m24.flags_cap + 1) * 128);
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));

    bad = ok;
    bad.x = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.suh = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.t = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.svh = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.y = 0;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.x_kind = -1;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.y_kind = 3;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));
    bad = ok;
    bad.stride_k = -1;
    try t.expectError(error.Invalid, m24.decI8(&l, 8, bad, null));

    const ok_pr: m24.PrArgs = .{ .mat = .{ .xq = 1, .xsc = 2, .t = 3, .svh = 4, .y = 5, .n = 128 }, .y_kind = 2, .m = 64, .k = 256, .sk = 1 };
    var bad_pr = ok_pr;
    bad_pr.m = 65;
    try t.expectError(error.Invalid, m24.decI8Pr(&l, 8, bad_pr, null));
    bad_pr = ok_pr;
    bad_pr.sk = 2;
    try t.expectError(error.Invalid, m24.decI8Pr(&l, 8, bad_pr, null));

    var pr_grp: m24.PrGroupArgs = .{ .count = 5, .y_kind = 2, .m = 32, .k = 128, .sk = 1 };
    pr_grp.mats[0] = ok_pr.mat;
    try t.expectError(error.Invalid, m24.decI8PrGroup(&l, 8, pr_grp, 1, null));

    const bad_gn: m24.GnormArgs = .{ .gnorm_y = 1, .gnorm_w = 0, .gnorm_z = 3, .suh = 4, .t = 5, .stride_k = 1, .stride_nb = 1, .svh = 6, .y = 7, .x_kind = 2, .y_kind = 2, .gnorm_sig = 0, .gnorm_eps = 1e-6, .m = 16, .k = 128, .n = 128, .sk = 1 };
    try t.expectError(error.Invalid, m24.decI8Gnorm(&l, 8, bad_gn, null));

    const bad_gdn: m24.MmGdnArgs = .{ .x = 1, .nb_total = 2, .x_kind = 2, .y_kind = 2, .m = 17, .k = 128, .sk = 1 };
    try t.expectError(error.Invalid, m24.decI8Gdn(&l, 8, false, bad_gdn, null));
    try t.expectEqual(@as(usize, 0), Rec.count);

    try m24.decI8Pr(&l, 8, ok_pr, null);
    const ok_gn_rot: m24.GnormRotQ128Args = .{ .gnorm_y = 1, .gnorm_w = 0, .gnorm_z = 2, .suh = 3, .xq = 4, .xsc = 5, .x_kind = 2, .gnorm_sig = 0, .gnorm_eps = 1e-6, .m = 8, .k = 128 };
    try m24.gnormRotQ128(&l, ok_gn_rot, null);
    try t.expectEqual(@as(usize, 2), Rec.count);

    Rec.reset();
    var gu = std.mem.zeroes(m24.MoeDecGuArgs);
    gu.x_kind = 2;
    gu.k = 256;
    gu.n = 128;
    gu.maxm = 4;
    gu.sk = 2;
    try t.expectError(error.Invalid, m24.moeDecGu(&l, 0, gu, 1, null));
    gu.sk = 1;
    try t.expectError(error.Invalid, m24.moeDecGu(&l, 0, gu, 0, null));
    var dn = std.mem.zeroes(m24.MoeDecDnArgs);
    dn.y_kind = 0;
    dn.i = 130;
    dn.d = 128;
    dn.maxm = 4;
    try t.expectError(error.Invalid, m24.moeDecDn(&l, 0, dn, 1, null));
    var gudn = std.mem.zeroes(m24.MoeDecGuDnArgs);
    gudn.k = 128;
    gudn.n = 128;
    gudn.maxm = 4;
    try t.expectError(error.Invalid, m24.moeDecGuDn(&l, 0, gudn, 17, null));
    try t.expectEqual(@as(usize, 0), Rec.count);
}
