//! EXL3-INT8 (mul24 0x00DCD12D) gfx1201 HIP launches (exl3_mul24.hip); credit kusuriya-labs & powderluv/plasm.

const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
pub const types = @import("exl3_mul24_types.zig");
const pf = @import("exl3_mul24_pf.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

pub const widths = [_]u32{ 8, 12 };
pub const dense_bm: usize = 256;
pub const moe_bm_f16: usize = 128;
pub const moe_bm_i8: usize = 256;
pub const moe_bm_q: usize = 256;
pub const max_group: usize = types.max_group;
pub const flags_cap: usize = 2048;

pub const DenseMat = types.DenseMat;
pub const DenseArgs = types.DenseArgs;
pub const DenseGroupArgs = types.DenseGroupArgs;
pub const DenseHcArgs = types.DenseHcArgs;
pub const PrepackGroupArgs = types.PrepackGroupArgs;
pub const PrepackF16GroupArgs = types.PrepackF16GroupArgs;
pub const MoeGateUpArgs = types.MoeGateUpArgs;
pub const MoeDownArgs = types.MoeDownArgs;
pub const MoeGateUpSplitArgs = types.MoeGateUpSplitArgs;
pub const MoeSiluRotArgs = types.MoeSiluRotArgs;
pub const MoeRotInTokArgs = types.MoeRotInTokArgs;
pub const MoeDownAccArgs = types.MoeDownAccArgs;
pub const DenseF16Args = types.DenseF16Args;
pub const MoeGuF16Args = types.MoeGuF16Args;
pub const MoeDnF16Args = types.MoeDnF16Args;
pub const MmArgs = types.MmArgs;
pub const GroupMat = types.GroupMat;
pub const GroupArgs = types.GroupArgs;
pub const GnormArgs = types.GnormArgs;
pub const RotQ128Args = types.RotQ128Args;
pub const GnormRotQ128Args = types.GnormRotQ128Args;
pub const PrMat = types.PrMat;
pub const PrArgs = types.PrArgs;
pub const PrGroupArgs = types.PrGroupArgs;
pub const RotF16Args = types.RotF16Args;
pub const PrF16Mat = types.PrF16Mat;
pub const PrF16Args = types.PrF16Args;
pub const PrF16GroupArgs = types.PrF16GroupArgs;
pub const MoeDecGuArgs = types.MoeDecGuArgs;
pub const MoeDecDnArgs = types.MoeDecDnArgs;
pub const MoeDecGuDnArgs = types.MoeDecGuDnArgs;
pub const MmGdnArgs = types.MmGdnArgs;

pub fn widthIdx(halves: u32) ?usize {
    return switch (halves) {
        8 => 0,
        12 => 1,
        else => null,
    };
}

pub const Fns = struct {
    dense_f16: [2]Function,
    moe_gu_f16: [2]Function,
    moe_dn_f16: [2]Function,
    dense_i8: [2]Function,
    moe_gu_i8: [2]Function,
    moe_dn_i8: [2]Function,
    mm16_f16: [2]Function,
    mm16_f16_m32: [2]Function,
    mm16_f16_group: Function,
    mm16_f16_group_m32: Function,
    mm16_list: [2]Function,
    dec_i8: [2]Function,
    dec_i8_m32: [2]Function,
    dec_i8_group: [2]Function,
    dec_i8_group_m32: [2]Function,
    dec_i8_gnorm: [2]Function,
    dec_i8_gnorm_m32: [2]Function,
    rot_q128_group: Function,
    gnorm_rot_q128: Function,
    dec_i8_pr_m32: [2]Function,
    dec_i8_pr_m64: [2]Function,
    dec_i8_pr_group_m32: [2]Function,
    dec_i8_pr_group_m64: [2]Function,
    rot_f16_group: Function,
    mm16_f16_pr_m32: [2]Function,
    mm16_f16_pr_m64: [2]Function,
    mm16_f16_pr_group_m32: Function,
    mm16_f16_pr_group_m64: Function,
    dec_i8_gdn: [2][2]Function,
    moe_dec_gu: [3]Function,
    moe_dec_dn: [3]Function,
    moe_dec_gudn: [3]Function,
    prepack_nb_group: [2]Function,
    prepack_f16_nb_group: [2]Function,
    dense_i8_wide: Function,
    dense_i8_group_wide: Function,
    dense_hc_i8_wide: Function,
    dense_i8_nb128: Function,
    dense_i8_group_nb128: Function,
    moe_gu_split_i8: [2]Function,
    moe_dn_i8_q: [2]Function,
    moe_dn_acc_i8: [2]Function,
    moe_silu_rot_in_bf16: Function,
    moe_gu_fused_i8_k8: Function,
    moe_rot_in_tok: Function,

    pub fn load(mod: Module) Error!Fns {
        return .{
            .dense_f16 = .{ try mod.function("tf_exl3_m24_dense_f16_k8"), try mod.function("tf_exl3_m24_dense_f16_k12") },
            .moe_gu_f16 = .{ try mod.function("tf_exl3_m24_moe_gu_f16_k8"), try mod.function("tf_exl3_m24_moe_gu_f16_k12") },
            .moe_dn_f16 = .{ try mod.function("tf_exl3_m24_moe_dn_f16_k8"), try mod.function("tf_exl3_m24_moe_dn_f16_k12") },
            .dense_i8 = .{ try mod.function("tf_exl3_m24_dense_i8_k8"), try mod.function("tf_exl3_m24_dense_i8_k12") },
            .moe_gu_i8 = .{ try mod.function("tf_exl3_m24_moe_gu_i8_k8"), try mod.function("tf_exl3_m24_moe_gu_i8_k12") },
            .moe_dn_i8 = .{ try mod.function("tf_exl3_m24_moe_dn_i8_k8"), try mod.function("tf_exl3_m24_moe_dn_i8_k12") },
            .mm16_f16 = .{ try mod.function("tf_exl3_m24_mm16_f16_k8"), try mod.function("tf_exl3_m24_mm16_f16_k12") },
            .mm16_f16_m32 = .{ try mod.function("tf_exl3_m24_mm16_f16_m32_k8"), try mod.function("tf_exl3_m24_mm16_f16_m32_k12") },
            .mm16_f16_group = try mod.function("tf_exl3_m24_mm16_f16_group"),
            .mm16_f16_group_m32 = try mod.function("tf_exl3_m24_mm16_f16_group_m32"),
            .mm16_list = .{ try mod.function("tf_exl3_m24_mm16_list_k8"), try mod.function("tf_exl3_m24_mm16_list_k12") },
            .dec_i8 = .{ try mod.function("tf_exl3_m24_dec_i8_k8"), try mod.function("tf_exl3_m24_dec_i8_k12") },
            .dec_i8_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_m32_k12") },
            .dec_i8_group = .{ try mod.function("tf_exl3_m24_dec_i8_group_k8"), try mod.function("tf_exl3_m24_dec_i8_group_k12") },
            .dec_i8_group_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_group_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_group_m32_k12") },
            .dec_i8_gnorm = .{ try mod.function("tf_exl3_m24_dec_i8_gnorm_k8"), try mod.function("tf_exl3_m24_dec_i8_gnorm_k12") },
            .dec_i8_gnorm_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_gnorm_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_gnorm_m32_k12") },
            .rot_q128_group = try mod.function("tf_exl3_m24_rot_q128_group"),
            .gnorm_rot_q128 = try mod.function("tf_exl3_m24_gnorm_rot_q128"),
            .dec_i8_pr_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_m32_k12") },
            .dec_i8_pr_m64 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_m64_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_m64_k12") },
            .dec_i8_pr_group_m32 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_group_m32_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m32_k12") },
            .dec_i8_pr_group_m64 = .{ try mod.function("tf_exl3_m24_dec_i8_pr_group_m64_k8"), try mod.function("tf_exl3_m24_dec_i8_pr_group_m64_k12") },
            .rot_f16_group = try mod.function("tf_exl3_m24_rot_f16_group"),
            .mm16_f16_pr_m32 = .{ try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k8"), try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k12") },
            .mm16_f16_pr_m64 = .{ try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k8"), try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k12") },
            .mm16_f16_pr_group_m32 = try mod.function("tf_exl3_m24_mm16_f16_pr_group_m32"),
            .mm16_f16_pr_group_m64 = try mod.function("tf_exl3_m24_mm16_f16_pr_group_m64"),
            .dec_i8_gdn = .{
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k8"), try mod.function("tf_exl3_m24_dec_i8_gdn_k8_f16") },
                .{ try mod.function("tf_exl3_m24_dec_i8_gdn_k12"), try mod.function("tf_exl3_m24_dec_i8_gdn_k12_f16") },
            },
            .moe_dec_gu = .{ try mod.function("tf_exl3_m24_moe_dec_gu_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_gu_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_gu_i8_mix") },
            .moe_dec_dn = .{ try mod.function("tf_exl3_m24_moe_dec_dn_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_dn_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_dn_i8_mix") },
            .moe_dec_gudn = .{ try mod.function("tf_exl3_m24_moe_dec_gudn_i8_k8"), try mod.function("tf_exl3_m24_moe_dec_gudn_i8_k12"), try mod.function("tf_exl3_m24_moe_dec_gudn_i8_mix") },
            .prepack_nb_group = .{ try mod.function("tf_exl3_m24_prepack_nb_group_k8"), try mod.function("tf_exl3_m24_prepack_nb_group_k12") },
            .prepack_f16_nb_group = .{ try mod.function("tf_exl3_m24_prepack_f16_nb_group_k8"), try mod.function("tf_exl3_m24_prepack_f16_nb_group_k12") },
            .dense_i8_wide = try mod.function("tf_exl3_m24_dense_i8_wide"),
            .dense_i8_group_wide = try mod.function("tf_exl3_m24_dense_i8_group_wide"),
            .dense_hc_i8_wide = try mod.function("tf_exl3_m24_dense_hc_i8_wide"),
            .dense_i8_nb128 = try mod.function("tf_exl3_m24_dense_i8_nb128"),
            .dense_i8_group_nb128 = try mod.function("tf_exl3_m24_dense_i8_group_nb128"),
            .moe_gu_split_i8 = .{ try mod.function("tf_exl3_m24_moe_gu_split_i8_k8"), try mod.function("tf_exl3_m24_moe_gu_split_i8_k12") },
            .moe_dn_i8_q = .{ try mod.function("tf_exl3_m24_moe_dn_i8_q_k8"), try mod.function("tf_exl3_m24_moe_dn_i8_q_k12") },
            .moe_dn_acc_i8 = .{ try mod.function("tf_exl3_m24_moe_dn_acc_i8_k8"), try mod.function("tf_exl3_m24_moe_dn_acc_i8_k12") },
            .moe_silu_rot_in_bf16 = try mod.function("tf_exl3_m24_moe_silu_rot_in_bf16"),
            .moe_gu_fused_i8_k8 = try mod.function("tf_exl3_m24_moe_gu_fused_i8_k8"),
            .moe_rot_in_tok = try mod.function("tf_exl3_m24_moe_rot_in_tok"),
        };
    }
};

pub fn splitK(k: usize, nb: usize) usize {
    if (nb == 0 or nb >= 128 or nb > flags_cap) return 1;
    var sk: usize = if (nb <= 8) 16 else if (nb <= 16) 8 else if (nb <= 32) 4 else 2;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

pub fn moeGuSplitK(k: usize, nb: usize, max_u: usize) usize {
    if (nb == 0 or max_u * nb >= 64 or max_u * nb > flags_cap) return 1;
    var sk: usize = 4;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

pub const prepackNbGroup = pf.prepackNbGroup;
pub const prepackF16NbGroup = pf.prepackF16NbGroup;
pub const denseWideSubMs = pf.denseWideSubMs;
pub const denseGroupWideSubMs = pf.denseGroupWideSubMs;
pub const denseHcWideSubMs = pf.denseHcWideSubMs;
pub const denseF16SubMs = pf.denseF16SubMs;
pub const denseI8SubMs = pf.denseI8SubMs;
pub const moeGuF16SubMs = pf.moeGuF16SubMs;
pub const moeDnF16SubMs = pf.moeDnF16SubMs;
pub const moeGuI8SubMs = pf.moeGuI8SubMs;
pub const moeGuFusedI8SubMs = pf.moeGuFusedI8SubMs;
pub const moeRotInTokSubMs = pf.moeRotInTokSubMs;
pub const moeDnI8SubMs = pf.moeDnI8SubMs;
pub const moeGuSplitI8SubMs = pf.moeGuSplitI8SubMs;
pub const moeSiluRotInBf16SubMs = pf.moeSiluRotInBf16SubMs;
pub const moeDnI8QSubMs = pf.moeDnI8QSubMs;
pub const moeDnAccI8SubMs = pf.moeDnAccI8SubMs;

pub fn mm16F16(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_m32[wi] else l.exl3_mul24.mm16_f16[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Group(l: *const Launcher, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_group_m32 else l.exl3_mul24.mm16_f16_group;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16List(l: *const Launcher, halves: u32, a: MmArgs, list: u64, blocks: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try args.add(list);
    try l.go(l.exl3_mul24.mm16_list[wi], dim(blocks, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_m32[wi] else l.exl3_mul24.dec_i8[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Group(l: *const Launcher, halves: u32, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_group_m32[wi] else l.exl3_mul24.dec_i8_group[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gnorm(l: *const Launcher, halves: u32, a: GnormArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_gnorm_m32[wi] else l.exl3_mul24.dec_i8_gnorm[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotQ128Group(l: *const Launcher, a: RotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const n_kb: usize = @as(usize, @intCast(a.k)) / 128;
    const my: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    try l.go(l.exl3_mul24.rot_q128_group, dim(n_kb, my, @as(usize, @intCast(a.count))), dim(256, 1, 1), 0, s, &args);
}

pub fn gnormRotQ128(l: *const Launcher, a: GnormRotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const n_kb: usize = @as(usize, @intCast(a.k)) / 128;
    const my: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    try l.go(l.exl3_mul24.gnorm_rot_q128, dim(n_kb, my, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Pr(l: *const Launcher, halves: u32, a: PrArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 32) l.exl3_mul24.dec_i8_pr_m64[wi] else l.exl3_mul24.dec_i8_pr_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.mat.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8PrGroup(l: *const Launcher, halves: u32, a: PrGroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 32) l.exl3_mul24.dec_i8_pr_group_m64[wi] else l.exl3_mul24.dec_i8_pr_group_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotF16Group(l: *const Launcher, a: RotF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    var args: Args = .{};
    try args.add(a);
    const n_kb: usize = @as(usize, @intCast(a.k)) / 128;
    const my: usize = (@as(usize, @intCast(a.m)) + 7) / 8;
    try l.go(l.exl3_mul24.rot_f16_group, dim(n_kb, my, @as(usize, @intCast(a.count))), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Pr(l: *const Launcher, halves: u32, a: PrF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_m64[wi] else l.exl3_mul24.mm16_f16_pr_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(@as(usize, @intCast(a.mat.n)) / 128, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16PrGroup(l: *const Launcher, a: PrF16GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_group_m64 else l.exl3_mul24.mm16_f16_pr_group_m32;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gdn(l: *const Launcher, halves: u32, f16_state: bool, a: MmGdnArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    const wi = widthIdx(halves) orelse return invalid("exl3_mul24 width");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.dec_i8_gdn[wi][@intFromBool(f16_state)], dim(@as(usize, @intCast(a.nb_total)), @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecGu(l: *const Launcher, mode: usize, a: MoeDecGuArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3) return invalid("exl3_mul24 moe mode");
    var args: Args = .{};
    try args.add(a);
    const gx = max_u * (@as(usize, @intCast(a.n)) / 128);
    try l.go(l.exl3_mul24.moe_dec_gu[mode], dim(gx, @as(usize, @intCast(a.sk)), 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecDn(l: *const Launcher, mode: usize, a: MoeDecDnArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3) return invalid("exl3_mul24 moe mode");
    var args: Args = .{};
    try args.add(a);
    const gx = max_u * (@as(usize, @intCast(a.d)) / 128);
    try l.go(l.exl3_mul24.moe_dec_dn[mode], dim(gx, 1, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecGuDn(l: *const Launcher, mode: usize, a: MoeDecGuDnArgs, n_slots: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3_mul24 arch");
    if (mode >= 3 or n_slots == 0 or n_slots > 16) return invalid("exl3_mul24 moe gudn mode");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.moe_dec_gudn[mode], dim(n_slots * 16, 1, 1), dim(256, 1, 1), 0, s, &args);
}
