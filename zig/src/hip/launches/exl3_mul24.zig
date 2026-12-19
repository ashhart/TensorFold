//! EXL3-INT8 (mul24 0x00DCD12D) gfx1201 HIP launches (exl3_mul24.hip); credit kusuriya-labs & powderluv/plasm.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const launch = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
pub const types = @import("exl3_mul24_types.zig");
const pf = @import("exl3_mul24_pf.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const most_yz: usize = launch.most_yz;
const max_grid_x: usize = std.math.maxInt(u32) / 256;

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

fn validKind(kind: c_int) bool {
    return kind >= 0 and kind <= 2;
}

fn validHalfKind(kind: c_int) bool {
    return kind == 1 or kind == 2;
}

fn validCount(count: c_int) ?usize {
    if (count <= 0 or count > max_group) return null;
    return @intCast(count);
}

fn validBlocks(n: c_int) ?usize {
    if (n <= 0 or @rem(n, 128) != 0) return null;
    return @divExact(@as(usize, @intCast(n)), 128);
}

fn validSplitK(k: c_int, sk: c_int, slots: usize, z: u64, flags: u64) ?usize {
    const n_kb = validBlocks(k) orelse return null;
    if (sk <= 0) return null;
    const sk_u: usize = @intCast(sk);
    if (sk_u > most_yz or n_kb % sk_u != 0) return null;
    if (sk_u > 1 and (z == 0 or flags == 0 or slots > flags_cap)) return null;
    return sk_u;
}

fn validMm(a: MmArgs, max_m: c_int) ?struct { nb: usize, sk: usize } {
    if (a.m <= 0 or a.m > max_m) return null;
    if (!validKind(a.x_kind) or !validKind(a.y_kind)) return null;
    if (a.x == 0 or a.t == 0 or a.svh == 0 or a.y == 0) return null;
    if (a.rot != 0 and a.suh == 0) return null;
    if (a.stride_k < 0 or a.stride_nb < 0) return null;
    const nb = validBlocks(a.n) orelse return null;
    const sk = validSplitK(a.k, a.sk, nb, a.z, a.flags) orelse return null;
    return .{ .nb = nb, .sk = sk };
}

fn validGroup(a: GroupArgs, total_nb: usize, check_k2: bool) ?usize {
    const count = validCount(a.count) orelse return null;
    if (total_nb == 0 or total_nb > max_grid_x or a.m <= 0 or a.m > 32) return null;
    if (!validKind(a.x_kind) or !validKind(a.y_kind) or a.x == 0) return null;
    for (0..count) |i| {
        const mat = a.mats[i];
        const nb = validBlocks(mat.n) orelse return null;
        if (mat.suh == 0 or mat.t == 0 or mat.svh == 0 or mat.y == 0) return null;
        if (mat.stride_k < 0 or mat.stride_nb < 0 or mat.nb_off < 0) return null;
        if (@as(usize, @intCast(mat.nb_off)) + nb > total_nb) return null;
        if (check_k2 and (mat.k2 <= 0 or widthIdx(@intCast(mat.k2)) == null)) return null;
    }
    return validSplitK(a.k, a.sk, total_nb, a.z, a.flags);
}

fn validRotRows(m: c_int) ?usize {
    if (m <= 0) return null;
    const my = util.cdiv(m, 8);
    if (my > most_yz) return null;
    return my;
}

fn validPrMat(mat: PrMat) ?usize {
    if (mat.xq == 0 or mat.xsc == 0 or mat.t == 0 or mat.svh == 0 or mat.y == 0) return null;
    if (mat.stride_k < 0 or mat.stride_nb < 0 or mat.nb_off < 0) return null;
    return validBlocks(mat.n);
}

fn validPrF16Mat(mat: PrF16Mat, check_k2: bool) ?usize {
    if (mat.xh == 0 or mat.t == 0 or mat.svh == 0 or mat.y == 0) return null;
    if (mat.stride_k < 0 or mat.stride_nb < 0 or mat.nb_off < 0) return null;
    if (check_k2 and (mat.k2 <= 0 or widthIdx(@intCast(mat.k2)) == null)) return null;
    return validBlocks(mat.n);
}

pub fn mm16F16(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    const g = validMm(a, 32) orelse return error.Invalid;
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_m32[wi] else l.exl3_mul24.mm16_f16[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(g.nb, g.sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Group(l: *const Launcher, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const sk = validGroup(a, total_nb, true) orelse return error.Invalid;
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_group_m32 else l.exl3_mul24.mm16_f16_group;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16List(l: *const Launcher, halves: u32, a: MmArgs, list: u64, blocks: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    const g = validMm(a, 16) orelse return error.Invalid;
    if (list == 0 or blocks == 0 or blocks > max_grid_x) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try args.add(list);
    try l.go(l.exl3_mul24.mm16_list[wi], dim(blocks, g.sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8(l: *const Launcher, halves: u32, a: MmArgs, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    const g = validMm(a, 32) orelse return error.Invalid;
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_m32[wi] else l.exl3_mul24.dec_i8[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(g.nb, g.sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Group(l: *const Launcher, halves: u32, a: GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    const sk = validGroup(a, total_nb, false) orelse return error.Invalid;
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_group_m32[wi] else l.exl3_mul24.dec_i8_group[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gnorm(l: *const Launcher, halves: u32, a: GnormArgs, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    if (a.m <= 0 or a.m > 32 or !validHalfKind(a.x_kind) or !validKind(a.y_kind)) return error.Invalid;
    if (a.gnorm_y == 0 or a.gnorm_w == 0 or a.gnorm_z == 0 or a.suh == 0 or a.t == 0 or a.svh == 0 or a.y == 0) return error.Invalid;
    if (a.stride_k < 0 or a.stride_nb < 0) return error.Invalid;
    const nb = validBlocks(a.n) orelse return error.Invalid;
    const sk = validSplitK(a.k, a.sk, nb, a.z, a.flags) orelse return error.Invalid;
    const func = if (a.m > 16) l.exl3_mul24.dec_i8_gnorm_m32[wi] else l.exl3_mul24.dec_i8_gnorm[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotQ128Group(l: *const Launcher, a: RotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const count = validCount(a.count) orelse return error.Invalid;
    const n_kb = validBlocks(a.k) orelse return error.Invalid;
    const my = validRotRows(a.m) orelse return error.Invalid;
    if (!validKind(a.x_kind) or a.x == 0) return error.Invalid;
    for (0..count) |i| if (a.suh[i] == 0 or a.xq[i] == 0 or a.xsc[i] == 0) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.rot_q128_group, dim(n_kb, my, count), dim(256, 1, 1), 0, s, &args);
}

pub fn gnormRotQ128(l: *const Launcher, a: GnormRotQ128Args, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const n_kb = validBlocks(a.k) orelse return error.Invalid;
    const my = validRotRows(a.m) orelse return error.Invalid;
    if (!validHalfKind(a.x_kind)) return error.Invalid;
    if (a.gnorm_y == 0 or a.gnorm_z == 0 or a.suh == 0 or a.xq == 0 or a.xsc == 0) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.gnorm_rot_q128, dim(n_kb, my, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Pr(l: *const Launcher, halves: u32, a: PrArgs, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    if (a.m <= 0 or a.m > 64 or !validKind(a.y_kind)) return error.Invalid;
    const nb = validPrMat(a.mat) orelse return error.Invalid;
    const sk = validSplitK(a.k, a.sk, nb, a.z, a.flags) orelse return error.Invalid;
    const func = if (a.m > 32) l.exl3_mul24.dec_i8_pr_m64[wi] else l.exl3_mul24.dec_i8_pr_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8PrGroup(l: *const Launcher, halves: u32, a: PrGroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    const count = validCount(a.count) orelse return error.Invalid;
    if (total_nb == 0 or total_nb > max_grid_x or a.m <= 0 or a.m > 64 or !validKind(a.y_kind)) return error.Invalid;
    for (0..count) |i| {
        const nb = validPrMat(a.mats[i]) orelse return error.Invalid;
        if (@as(usize, @intCast(a.mats[i].nb_off)) + nb > total_nb) return error.Invalid;
    }
    const sk = validSplitK(a.k, a.sk, total_nb, a.z, a.flags) orelse return error.Invalid;
    const func = if (a.m > 32) l.exl3_mul24.dec_i8_pr_group_m64[wi] else l.exl3_mul24.dec_i8_pr_group_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotF16Group(l: *const Launcher, a: RotF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const count = validCount(a.count) orelse return error.Invalid;
    const n_kb = validBlocks(a.k) orelse return error.Invalid;
    const my = validRotRows(a.m) orelse return error.Invalid;
    if (!validKind(a.x_kind) or a.x == 0) return error.Invalid;
    for (0..count) |i| if (a.suh[i] == 0 or a.xh[i] == 0) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.rot_f16_group, dim(n_kb, my, count), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Pr(l: *const Launcher, halves: u32, a: PrF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    if (a.m <= 0 or a.m > 64 or !validKind(a.y_kind)) return error.Invalid;
    const nb = validPrF16Mat(a.mat, false) orelse return error.Invalid;
    const sk = validSplitK(a.k, a.sk, nb, a.z, a.flags) orelse return error.Invalid;
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_m64[wi] else l.exl3_mul24.mm16_f16_pr_m32[wi];
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16PrGroup(l: *const Launcher, a: PrF16GroupArgs, total_nb: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const count = validCount(a.count) orelse return error.Invalid;
    if (total_nb == 0 or total_nb > max_grid_x or a.m <= 0 or a.m > 64 or !validKind(a.y_kind)) return error.Invalid;
    for (0..count) |i| {
        const nb = validPrF16Mat(a.mats[i], true) orelse return error.Invalid;
        if (@as(usize, @intCast(a.mats[i].nb_off)) + nb > total_nb) return error.Invalid;
    }
    const sk = validSplitK(a.k, a.sk, total_nb, a.z, a.flags) orelse return error.Invalid;
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_group_m64 else l.exl3_mul24.mm16_f16_pr_group_m32;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn decI8Gdn(l: *const Launcher, halves: u32, f16_state: bool, a: MmGdnArgs, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    if (a.m <= 0 or a.m > 16 or a.nb_total <= 0 or a.nb0 < 0 or a.nb0 > a.nb_total) return error.Invalid;
    if (!validKind(a.x_kind) or !validKind(a.y_kind) or a.x == 0) return error.Invalid;
    const nb_total: usize = @intCast(a.nb_total);
    if (nb_total > max_grid_x) return error.Invalid;
    const sk = validSplitK(a.k, a.sk, nb_total, a.z_sk, a.flags) orelse return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.dec_i8_gdn[wi][@intFromBool(f16_state)], dim(nb_total, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecGu(l: *const Launcher, mode: usize, a: MoeDecGuArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    if (mode >= 3 or max_u == 0 or a.maxm <= 0 or !validKind(a.x_kind)) return error.Invalid;
    const nb = validBlocks(a.n) orelse return error.Invalid;
    const gx = std.math.mul(usize, max_u, nb) catch return error.Invalid;
    if (gx > max_grid_x) return error.Invalid;
    const sk = validSplitK(a.k, a.sk, gx, a.z, a.flags) orelse return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.moe_dec_gu[mode], dim(gx, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecDn(l: *const Launcher, mode: usize, a: MoeDecDnArgs, max_u: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    if (mode >= 3 or max_u == 0 or a.maxm <= 0 or !validKind(a.y_kind)) return error.Invalid;
    if (validBlocks(a.i) == null) return error.Invalid;
    const nb = validBlocks(a.d) orelse return error.Invalid;
    const gx = std.math.mul(usize, max_u, nb) catch return error.Invalid;
    if (gx > max_grid_x) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.moe_dec_dn[mode], dim(gx, 1, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn moeDecGuDn(l: *const Launcher, mode: usize, a: MoeDecGuDnArgs, n_slots: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    if (mode >= 3 or n_slots == 0 or n_slots > 16 or a.maxm <= 0) return error.Invalid;
    if (validBlocks(a.k) == null or validBlocks(a.n) == null) return error.Invalid;
    if (!validKind(a.x_kind) or !validKind(a.y_kind) or !validKind(a.out_kind)) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.moe_dec_gudn[mode], dim(n_slots * 16, 1, 1), dim(256, 1, 1), 0, s, &args);
}

test {
    _ = @import("exl3_mul24_test.zig");
}
