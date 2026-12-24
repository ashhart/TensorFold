//! Host bounds-check, alignment, and refusal tests for exact-activation FP16 EXL3 mul24 launchers without a GPU.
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
    l.exl3_mul24.dense_f16 = .{ fnOf(r, 1), fnOf(r, 2) };
    l.exl3_mul24.moe_gu_f16 = .{ fnOf(r, 3), fnOf(r, 4) };
    l.exl3_mul24.moe_dn_f16 = .{ fnOf(r, 5), fnOf(r, 6) };
    l.exl3_mul24.mm16_f16 = .{ fnOf(r, 7), fnOf(r, 8) };
    l.exl3_mul24.mm16_f16_m32 = .{ fnOf(r, 9), fnOf(r, 10) };
    l.exl3_mul24.mm16_f16_group = fnOf(r, 11);
    l.exl3_mul24.mm16_f16_group_m32 = fnOf(r, 12);
    l.exl3_mul24.mm16_list = .{ fnOf(r, 13), fnOf(r, 14) };
    l.exl3_mul24.rot_f16_group = fnOf(r, 15);
    l.exl3_mul24.mm16_f16_pr_m32 = .{ fnOf(r, 16), fnOf(r, 17) };
    l.exl3_mul24.mm16_f16_pr_m64 = .{ fnOf(r, 18), fnOf(r, 19) };
    l.exl3_mul24.mm16_f16_pr_group_m32 = fnOf(r, 20);
    l.exl3_mul24.mm16_f16_pr_group_m64 = fnOf(r, 21);
    l.exl3_mul24.prepack_f16_nb_group = .{ fnOf(r, 22), fnOf(r, 23) };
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

test "exl3_mul24: rotF16Group, mm16F16Group, and pre-rotated launchers enforce count, shape, and alignment bounds" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);
    Rec.reset();

    const ok_rf16: m24.RotF16Args = .{
        .x = 0x100,
        .suh = .{ 0x200, 0x210, 0, 0 },
        .xh = .{ 0x300, 0x310, 0, 0 },
        .count = 2,
        .x_kind = 2,
        .m = 9,
        .k = 256,
    };
    try m24.rotF16Group(&l, ok_rf16, null);
    try t.expectEqual(@as(usize, 1), Rec.count);
    try t.expectEqual(@as(usize, 15), Rec.last_fn);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gx);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gy);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gz);

    Rec.reset();
    for ([_]c_int{ -1, 0, 5, 99 }) |bad_count| {
        var bad = ok_rf16;
        bad.count = bad_count;
        try t.expectError(error.Invalid, m24.rotF16Group(&l, bad, null));
    }
    var bad_rf16 = ok_rf16;
    bad_rf16.k = 130;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));
    bad_rf16 = ok_rf16;
    bad_rf16.m = 0;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));
    bad_rf16 = ok_rf16;
    bad_rf16.x_kind = 0;
    bad_rf16.x = 0x108;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));
    bad_rf16 = ok_rf16;
    bad_rf16.xh[1] = 0x304;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));
    bad_rf16 = ok_rf16;
    bad_rf16.suh[0] = 0;
    try t.expectError(error.Invalid, m24.rotF16Group(&l, bad_rf16, null));

    var mats: [m24.max_group]m24.GroupMat = @splat(.{});
    mats[0] = .{ .suh = 0x200, .t = 0x300, .svh = 0x400, .y = 0x500, .n = 128, .nb_off = 0, .k2 = 8 };
    const ok_grp: m24.GroupArgs = .{ .x = 0x100, .mats = mats, .count = 1, .x_kind = 2, .y_kind = 2, .m = 16, .k = 256, .sk = 1 };
    var bad_grp = ok_grp;
    bad_grp.count = 0;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp.count = 5;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.m = 33;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.mats[0].nb_off = 1;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.mats[0].k2 = 6;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.mats[0].y = 0x504;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));
    bad_grp = ok_grp;
    bad_grp.sk = 2;
    try t.expectError(error.Invalid, m24.mm16F16Group(&l, bad_grp, 1, null));

    const ok_pr: m24.PrF16Args = .{
        .mat = .{ .xh = 0x100, .t = 0x200, .svh = 0x300, .y = 0x400, .n = 128, .k2 = 8 },
        .y_kind = 2,
        .m = 64,
        .k = 256,
        .sk = 1,
    };
    var bad_pr = ok_pr;
    bad_pr.m = 65;
    try t.expectError(error.Invalid, m24.mm16F16Pr(&l, 8, bad_pr, null));
    bad_pr = ok_pr;
    bad_pr.mat.xh = 0x108;
    try t.expectError(error.Invalid, m24.mm16F16Pr(&l, 8, bad_pr, null));
    bad_pr = ok_pr;
    bad_pr.sk = 2;
    try t.expectError(error.Invalid, m24.mm16F16Pr(&l, 8, bad_pr, null));

    var pr_grp: m24.PrF16GroupArgs = .{ .count = 1, .y_kind = 2, .m = 32, .k = 128, .sk = 1 };
    pr_grp.mats[0] = ok_pr.mat;
    var bad_pr_grp = pr_grp;
    bad_pr_grp.count = 5;
    try t.expectError(error.Invalid, m24.mm16F16PrGroup(&l, bad_pr_grp, 1, null));
    bad_pr_grp = pr_grp;
    bad_pr_grp.mats[0].k2 = 4;
    try t.expectError(error.Invalid, m24.mm16F16PrGroup(&l, bad_pr_grp, 1, null));
    try t.expectEqual(@as(usize, 0), Rec.count);

    try m24.mm16F16Group(&l, ok_grp, 1, null);
    try m24.mm16F16Pr(&l, 8, ok_pr, null);
    try m24.mm16F16PrGroup(&l, pr_grp, 1, null);
    try t.expectEqual(@as(usize, 3), Rec.count);
}

test "exl3_mul24: mm16F16 and mm16List enforce row, alignment, split-K, and pointer bounds" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);
    const ok = validMm();

    Rec.reset();
    try m24.mm16F16(&l, 8, ok, null);
    try t.expectEqual(@as(usize, 7), Rec.last_fn);
    try t.expectEqual(@as(c_uint, 2), Rec.last_gx);
    try t.expectEqual(@as(c_uint, 1), Rec.last_gy);

    var ok32 = ok;
    ok32.m = 32;
    ok32.sk = 4;
    ok32.z = 0x600;
    ok32.flags = 0x700;
    try m24.mm16F16(&l, 12, ok32, null);
    try t.expectEqual(@as(usize, 10), Rec.last_fn);
    try t.expectEqual(@as(c_uint, 4), Rec.last_gy);

    var ok_norot = ok;
    ok_norot.rot = 0;
    ok_norot.suh = 0;
    try m24.mm16F16(&l, 8, ok_norot, null);
    try m24.mm16List(&l, 12, ok, 0x800, 2, null);
    try t.expectEqual(@as(usize, 4), Rec.count);

    Rec.reset();
    l.dense.wmma12 = false;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, ok, null));
    l.dense.wmma12 = true;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 6, ok, null));
    for ([_]c_int{ -1, 0, 33, 64 }) |bad_m| {
        var bad = ok;
        bad.m = bad_m;
        try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    }
    var bad = ok;
    bad.m = 17;
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, bad, 0x800, 1, null));
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, ok, 0, 1, null));
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, ok, 0x802, 1, null));
    try t.expectError(error.Invalid, m24.mm16List(&l, 8, ok, 0x800, 0, null));

    for ([_]c_int{ -128, 0, 64, 129 }) |bad_dim| {
        bad = ok;
        bad.n = bad_dim;
        try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
        bad = ok;
        bad.k = bad_dim;
        try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    }
    for ([_]c_int{ -1, 0, 3, 8 }) |bad_sk| {
        bad = ok32;
        bad.sk = bad_sk;
        try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    }
    bad = ok32;
    bad.z = 0x608;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    bad = ok32;
    bad.flags = 0x702;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    bad = ok32;
    bad.n = @intCast((m24.flags_cap + 1) * 128);
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    bad = ok;
    bad.y_kind = 0;
    bad.y = 0x508;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    bad = ok;
    bad.suh = 0;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    bad = ok;
    bad.stride_k = -1;
    try t.expectError(error.Invalid, m24.mm16F16(&l, 8, bad, null));
    try t.expectEqual(@as(usize, 0), Rec.count);
}

test "exl3_mul24_pf: prepackF16, denseF16, moeGuF16, and moeDnF16 enforce shape, pointer, stride, and 16B alignment bounds" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);

    const ok_pp: m24.PrepackF16GroupArgs = .{
        .t = .{ 0x100, 0x200, 0, 0 },
        .b = .{ 0x300, 0x400, 0, 0 },
        .stride_k = .{ 256, 256, 0, 0 },
        .n_nb = .{ 2, 1, 0, 0 },
        .n_k16 = 8,
        .count = 2,
    };
    const ok_df: m24.DenseF16Args = .{
        .xh = 0x100,
        .t = 0x200,
        .stride_k = 256,
        .stride_nb = 1024,
        .svh = 0x300,
        .y = 0x400,
        .y_kind = 0,
        .m = 32,
        .k = 256,
        .n = 256,
    };
    const ok_gu: m24.MoeGuF16Args = .{
        .xg = 0x100,
        .xu = 0x200,
        .tg_base = 0x300,
        .tu_base = 0x400,
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = 4096,
        .stride_k = 256,
        .stride_nb = 1024,
        .items = 0x500,
        .item_count = 0x600,
        .svh_g = 0x700,
        .svh_u = 0x800,
        .suh_d = 0x900,
        .xd = 0xa00,
        .k = 256,
        .n = 256,
        .limit = 0.0,
        .act_mode = 0,
    };
    const ok_dn: m24.MoeDnF16Args = .{
        .xd = 0x100,
        .td_base = 0x200,
        .td_ptrs = 0,
        .stride_e = 4096,
        .stride_k = 256,
        .stride_nb = 1024,
        .items = 0x300,
        .item_count = 0x400,
        .members = 0x500,
        .svh_d = 0x600,
        .y = 0x700,
        .y_kind = 0,
        .k = 256,
        .d = 256,
    };

    Rec.reset();
    try m24.prepackF16NbGroup(&l, 8, ok_pp, null);
    try m24.denseF16SubMs(&l, 12, ok_df, null);
    try m24.moeGuF16SubMs(&l, 8, ok_gu, 4, 16, null);
    try m24.moeDnF16SubMs(&l, 12, ok_dn, 4, 16, null);
    try t.expectEqual(@as(usize, 4), Rec.count);

    Rec.reset();
    var bad_pp = ok_pp;
    bad_pp.count = 0;
    try t.expectError(error.Invalid, m24.prepackF16NbGroup(&l, 8, bad_pp, null));
    bad_pp = ok_pp;
    bad_pp.count = 5;
    try t.expectError(error.Invalid, m24.prepackF16NbGroup(&l, 8, bad_pp, null));
    bad_pp = ok_pp;
    bad_pp.t[1] = 0x208;
    try t.expectError(error.Invalid, m24.prepackF16NbGroup(&l, 8, bad_pp, null));
    bad_pp = ok_pp;
    bad_pp.stride_k[0] = 2;
    try t.expectError(error.Invalid, m24.prepackF16NbGroup(&l, 8, bad_pp, null));

    var bad_df = ok_df;
    bad_df.xh = 0x108;
    try t.expectError(error.Invalid, m24.denseF16SubMs(&l, 8, bad_df, null));
    bad_df = ok_df;
    bad_df.t = 0x208;
    try t.expectError(error.Invalid, m24.denseF16SubMs(&l, 8, bad_df, null));
    bad_df = ok_df;
    bad_df.y = 0x408;
    try t.expectError(error.Invalid, m24.denseF16SubMs(&l, 8, bad_df, null));
    bad_df = ok_df;
    bad_df.k = 12;
    try t.expectError(error.Invalid, m24.denseF16SubMs(&l, 8, bad_df, null));
    bad_df = ok_df;
    bad_df.n = 64;
    try t.expectError(error.Invalid, m24.denseF16SubMs(&l, 8, bad_df, null));

    var bad_gu = ok_gu;
    bad_gu.xg = 0x108;
    try t.expectError(error.Invalid, m24.moeGuF16SubMs(&l, 8, bad_gu, 4, 16, null));
    bad_gu = ok_gu;
    bad_gu.tg_base = 0;
    try t.expectError(error.Invalid, m24.moeGuF16SubMs(&l, 8, bad_gu, 4, 16, null));
    bad_gu = ok_gu;
    bad_gu.act_mode = 4;
    try t.expectError(error.Invalid, m24.moeGuF16SubMs(&l, 8, bad_gu, 4, 16, null));
    try t.expectError(error.Invalid, m24.moeGuF16SubMs(&l, 8, ok_gu, 0, 16, null));

    var bad_dn = ok_dn;
    bad_dn.xd = 0x108;
    try t.expectError(error.Invalid, m24.moeDnF16SubMs(&l, 8, bad_dn, 4, 16, null));
    bad_dn = ok_dn;
    bad_dn.td_base = 0;
    try t.expectError(error.Invalid, m24.moeDnF16SubMs(&l, 8, bad_dn, 4, 16, null));
    bad_dn = ok_dn;
    bad_dn.y = 0x708;
    try t.expectError(error.Invalid, m24.moeDnF16SubMs(&l, 8, bad_dn, 4, 16, null));
    try t.expectError(error.Invalid, m24.moeDnF16SubMs(&l, 8, ok_dn, 0, 16, null));
    try t.expectEqual(@as(usize, 0), Rec.count);
}
