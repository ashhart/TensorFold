//! Host bounds-check, alignment, arch-guard, and overflow refusal tests for EXL3 HC/prologue launchers without a GPU.
const std = @import("std");
const abi = @import("../abi.zig");
const runtime = @import("../runtime.zig");
const Launcher = @import("../launches.zig").Launcher;
const Function = @import("../module.zig").Function;
const hc = @import("exl3_hc.zig");
const t = std.testing;

const Rec = struct {
    var count: usize = 0;
    var last_fn: usize = 0;

    fn launch(
        f: abi.Function,
        _: c_uint,
        _: c_uint,
        _: c_uint,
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
        return 0;
    }

    fn reset() void {
        count = 0;
        last_fn = 0;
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
    l.exl3_hc.hc_down_gates_f16 = fnOf(r, 1);
    l.exl3_hc.hc_down_gates_bf16 = fnOf(r, 2);
    l.exl3_hc.hc_down_gates_n128_f16 = fnOf(r, 3);
    l.exl3_hc.hc_down_gates_n128_bf16 = fnOf(r, 4);
    l.exl3_hc.hc_up_mix_rot_f16 = fnOf(r, 5);
    l.exl3_hc.hc_up_mix_rot_bf16 = fnOf(r, 6);
    l.exl3_hc.hc_down_gates_w12_f16 = fnOf(r, 7);
    l.exl3_hc.hc_down_gates_w12_bf16 = fnOf(r, 8);
    l.exl3_hc.hc_up_mix_rot_w12_f16 = fnOf(r, 9);
    l.exl3_hc.hc_up_mix_rot_w12_bf16 = fnOf(r, 10);
    l.exl3_hc.down_frag = .{ .f16 = fnOf(r, 11), .bf16 = fnOf(r, 12) };
    l.exl3_hc.prefill = .{ .down_f16 = fnOf(r, 13), .up_f16 = fnOf(r, 14), .embed_sq = fnOf(r, 15) };
    l.exl3_hc.gnorm_rot_in = fnOf(r, 21);
    l.exl3_hc.attn_gate_rot_in = fnOf(r, 22);
    l.exl3_hc.rms_rot_in_group = fnOf(r, 23);
    l.exl3_hc.moe_combine_hc = fnOf(r, 24);
    l.exl3_hc.hc_branch_sq = fnOf(r, 25);
    return l;
}

fn validDown() hc.HcDownArgs {
    return .{
        .h = 0x100,
        .part_sq = 0x200,
        .scale = 0x300,
        .rinv_out = 0x400,
        .w = 0x500,
        .act = 0x600,
        .inject = 0x700,
        .kind = 2,
        .m = 64,
        .streams = 4,
        .hidden = 256,
        .low = 128,
        .nb_h = 2,
        .eps = 1e-6,
        .m0 = 0,
        .m_count = 64,
    };
}

fn validUp() hc.HcUpMixRotArgs {
    return .{
        .act = 0x100,
        .w_up = 0x200,
        .h = 0x300,
        .rinv = 0x400,
        .scale = 0x500,
        .mixed_out = 0x600,
        .suh = .{ 0x700, 0, 0, 0 },
        .xh = .{ 0x800, 0, 0, 0 },
        .rot_count = 1,
        .kind = 2,
        .m = 64,
        .streams = 4,
        .hidden = 256,
        .low = 128,
        .m0 = 0,
        .m_count = 64,
    };
}

test "exl3_hc: down, up, frag, prefill, and embedSq enforce alignment, window, arch, and overflow bounds" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);
    const dn = validDown();
    const up = validUp();

    Rec.reset();
    try hc.hcDownGates(&l, 1, dn, null);
    try hc.hcUpMixRot(&l, 1, up, null);
    try hc.hc_frag.launch(&l, 1, dn, null);
    try hc.hc_pre.launchDown(&l, dn, null);
    try hc.hc_pre.launchUp(&l, up, null);
    _ = try hc.hc_pre.hcPreStriped(&l, 1, dn, up, 64, null);
    try hc.hc_pre.embedSq(&l, 0x100, 0x200, 0x300, 0x400, 8, 4, 256, .{}, null);
    try t.expectEqual(@as(usize, 8), Rec.count);

    Rec.reset();
    var ovf_dn = dn;
    ovf_dn.streams = 1_000_000;
    ovf_dn.hidden = 1_000_000;
    try t.expect(!hc.hc_frag.use(ovf_dn));

    l.dense.wmma12 = false;
    try t.expectError(error.Invalid, hc.hc_frag.launch(&l, 1, dn, null));
    try t.expectError(error.Invalid, hc.hc_pre.launchDown(&l, dn, null));
    try t.expectError(error.Invalid, hc.hc_pre.launchUp(&l, up, null));
    l.dense.wmma12 = true;

    var bad_dn = dn;
    bad_dn.h = 0x108;
    try t.expectError(error.Invalid, hc.hcDownGates(&l, 1, bad_dn, null));
    bad_dn = dn;
    bad_dn.w = 0x508;
    try t.expectError(error.Invalid, hc.hcDownGates(&l, 1, bad_dn, null));
    bad_dn = dn;
    bad_dn.scale = 0x308;
    try t.expectError(error.Invalid, hc.hcDownGates(&l, 1, bad_dn, null));
    bad_dn = dn;
    bad_dn.m0 = -1;
    try t.expectError(error.Invalid, hc.hcDownGates(&l, 1, bad_dn, null));
    bad_dn = dn;
    bad_dn.m0 = 32;
    bad_dn.m_count = 33;
    try t.expectError(error.Invalid, hc.hcDownGates(&l, 1, bad_dn, null));

    var bad_up = up;
    bad_up.act = 0x108;
    try t.expectError(error.Invalid, hc.hcUpMixRot(&l, 1, bad_up, null));
    bad_up = up;
    bad_up.rot_count = 0;
    bad_up.mixed_out = 0;
    try t.expectError(error.Invalid, hc.hcUpMixRot(&l, 1, bad_up, null));
    bad_up = up;
    bad_up.xh[0] = 0x804;
    try t.expectError(error.Invalid, hc.hcUpMixRot(&l, 1, bad_up, null));
    try t.expectError(error.Invalid, hc.hc_pre.hcPreStriped(&l, 1, dn, up, 0, null));
    try t.expectError(error.Invalid, hc.hc_pre.embedSq(&l, 0x104, 0x200, 0x300, 0x400, 8, 4, 256, .{}, null));
    try t.expectEqual(@as(usize, 0), Rec.count);
}

test "exl3_hc: rmsRotInGroup, attnGateRotIn, gnorm, combine, and branchSq enforce bounds" {
    var r: runtime.Runtime = undefined;
    var l = makeLauncher(&r);

    const ok_rms: hc.RmsRotGroupArgs = .{
        .x = 0x100,
        .residual = 0x200,
        .weight = 0x300,
        .suh = .{ 0x400, 0, 0, 0 },
        .xh = .{ 0x500, 0, 0, 0 },
        .count = 1,
        .kind = 2,
        .m = 16,
        .k = 8192,
        .eps = 1e-6,
        .m0 = 0,
    };
    const ok_ag: hc.AttnGateRotArgs = .{
        .att = 0x100,
        .qg = 0x200,
        .suh = 0x300,
        .xh = 0x400,
        .kind = 2,
        .m = 16,
        .heads = 8,
        .d = 128,
        .rows_major = 1,
        .m0 = 0,
    };
    const ok_gn: hc.GnormRotArgs = .{
        .y = 0x100,
        .weight = 0x200,
        .z = 0x300,
        .suh = 0x400,
        .xh = 0x500,
        .kind = 2,
        .m = 16,
        .heads = 4,
        .eps = 1e-6,
        .sigmoid_gate = 0,
        .m0 = 0,
    };
    const ok_mc: hc.MoeCombineHcArgs = .{
        .y = 0x100,
        .y_kind = 0,
        .wts = 0x200,
        .shared = 0x300,
        .h = 0x400,
        .inject = 0x500,
        .part_sq = 0x600,
        .kind = 2,
        .m = 16,
        .top_k = 4,
        .wts_stride = 4,
        .d = 256,
        .streams = 4,
        .m0 = 0,
    };
    const ok_bs: hc.HcBranchSqArgs = .{
        .h = 0x100,
        .branch = 0x200,
        .inject = 0x300,
        .part_sq = 0x400,
        .kind = 2,
        .m = 16,
        .d = 256,
        .streams = 4,
        .m0 = 0,
    };

    Rec.reset();
    try hc.rmsRotInGroup(&l, ok_rms, 16, null);
    try hc.attnGateRotIn(&l, ok_ag, 16, null);
    try hc.gnormRotIn(&l, ok_gn, 16, null);
    _ = try hc.moeCombineHcSubMs(&l, ok_mc, 16, null);
    try hc.hcBranchSq(&l, ok_bs, 16, null);
    try t.expectEqual(@as(usize, 5), Rec.count);

    Rec.reset();
    var bad_rms = ok_rms;
    bad_rms.k = 8320;
    try t.expectError(error.Invalid, hc.rmsRotInGroup(&l, bad_rms, 16, null));
    bad_rms = ok_rms;
    bad_rms.weight = 0x308;
    try t.expectError(error.Invalid, hc.rmsRotInGroup(&l, bad_rms, 16, null));
    bad_rms = ok_rms;
    bad_rms.m0 = 10;
    try t.expectError(error.Invalid, hc.rmsRotInGroup(&l, bad_rms, 7, null));

    var bad_ag = ok_ag;
    bad_ag.heads = std.math.maxInt(c_int);
    bad_ag.d = 128;
    try t.expectError(error.Invalid, hc.attnGateRotIn(&l, bad_ag, 16, null));
    bad_ag = ok_ag;
    bad_ag.att = 0x108;
    try t.expectError(error.Invalid, hc.attnGateRotIn(&l, bad_ag, 16, null));

    var bad_gn = ok_gn;
    bad_gn.suh = 0x404;
    try t.expectError(error.Invalid, hc.gnormRotIn(&l, bad_gn, 16, null));

    var bad_mc = ok_mc;
    bad_mc.m0 = -1;
    try t.expectError(error.Invalid, hc.moeCombineHcSubMs(&l, bad_mc, 16, null));
    bad_mc = ok_mc;
    bad_mc.y = 0x108;
    try t.expectError(error.Invalid, hc.moeCombineHc(&l, bad_mc, 16, null));

    var bad_bs = ok_bs;
    bad_bs.h = 0x104;
    try t.expectError(error.Invalid, hc.hcBranchSq(&l, bad_bs, 16, null));
    bad_bs = ok_bs;
    bad_bs.part_sq = 0;
    try t.expectError(error.Invalid, hc.hcBranchSq(&l, bad_bs, 16, null));
    try t.expectEqual(@as(usize, 0), Rec.count);
}
