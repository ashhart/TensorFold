//! Exact FP16 EXL3 mul24 (0x00DCD12D) gfx1201 HIP launches (exl3_mul24.hip); credit kusuriya-labs & powderluv/plasm.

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
pub const max_group: usize = types.max_group;
pub const flags_cap: usize = 2048;

pub const PrepackF16GroupArgs = types.PrepackF16GroupArgs;
pub const DenseF16Args = types.DenseF16Args;
pub const MoeGuF16Args = types.MoeGuF16Args;
pub const MoeDnF16Args = types.MoeDnF16Args;
pub const MmArgs = types.MmArgs;
pub const GroupMat = types.GroupMat;
pub const GroupArgs = types.GroupArgs;
pub const RotF16Args = types.RotF16Args;
pub const PrF16Mat = types.PrF16Mat;
pub const PrF16Args = types.PrF16Args;
pub const PrF16GroupArgs = types.PrF16GroupArgs;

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
    mm16_f16: [2]Function,
    mm16_f16_m32: [2]Function,
    mm16_f16_group: Function,
    mm16_f16_group_m32: Function,
    mm16_list: [2]Function,
    rot_f16_group: Function,
    mm16_f16_pr_m32: [2]Function,
    mm16_f16_pr_m64: [2]Function,
    mm16_f16_pr_group_m32: Function,
    mm16_f16_pr_group_m64: Function,
    prepack_f16_nb_group: [2]Function,

    pub fn load(mod: Module) Error!Fns {
        return .{
            .dense_f16 = .{ try mod.function("tf_exl3_m24_dense_f16_k8"), try mod.function("tf_exl3_m24_dense_f16_k12") },
            .moe_gu_f16 = .{ try mod.function("tf_exl3_m24_moe_gu_f16_k8"), try mod.function("tf_exl3_m24_moe_gu_f16_k12") },
            .moe_dn_f16 = .{ try mod.function("tf_exl3_m24_moe_dn_f16_k8"), try mod.function("tf_exl3_m24_moe_dn_f16_k12") },
            .mm16_f16 = .{ try mod.function("tf_exl3_m24_mm16_f16_k8"), try mod.function("tf_exl3_m24_mm16_f16_k12") },
            .mm16_f16_m32 = .{ try mod.function("tf_exl3_m24_mm16_f16_m32_k8"), try mod.function("tf_exl3_m24_mm16_f16_m32_k12") },
            .mm16_f16_group = try mod.function("tf_exl3_m24_mm16_f16_group"),
            .mm16_f16_group_m32 = try mod.function("tf_exl3_m24_mm16_f16_group_m32"),
            .mm16_list = .{ try mod.function("tf_exl3_m24_mm16_list_k8"), try mod.function("tf_exl3_m24_mm16_list_k12") },
            .rot_f16_group = try mod.function("tf_exl3_m24_rot_f16_group"),
            .mm16_f16_pr_m32 = .{ try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k8"), try mod.function("tf_exl3_m24_mm16_f16_pr_m32_k12") },
            .mm16_f16_pr_m64 = .{ try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k8"), try mod.function("tf_exl3_m24_mm16_f16_pr_m64_k12") },
            .mm16_f16_pr_group_m32 = try mod.function("tf_exl3_m24_mm16_f16_pr_group_m32"),
            .mm16_f16_pr_group_m64 = try mod.function("tf_exl3_m24_mm16_f16_pr_group_m64"),
            .prepack_f16_nb_group = .{ try mod.function("tf_exl3_m24_prepack_f16_nb_group_k8"), try mod.function("tf_exl3_m24_prepack_f16_nb_group_k12") },
        };
    }
};

pub fn splitK(k: usize, nb: usize) usize {
    if (nb == 0 or nb >= 128 or nb > flags_cap) return 1;
    var sk: usize = if (nb <= 8) 16 else if (nb <= 16) 8 else if (nb <= 32) 4 else 2;
    while (sk > 1 and (k % (sk * 128) != 0 or k < sk * 128)) sk /= 2;
    return sk;
}

pub const prepackF16NbGroup = pf.prepackF16NbGroup;
pub const denseF16SubMs = pf.denseF16SubMs;
pub const moeGuF16SubMs = pf.moeGuF16SubMs;
pub const moeDnF16SubMs = pf.moeDnF16SubMs;

fn alignedKind(addr: u64, kind: c_int) bool {
    return addr % (if (kind == 0) @as(u64, 16) else @as(u64, 8)) == 0;
}

fn validKind(kind: c_int) bool {
    return kind >= 0 and kind <= 2;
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
    if (sk_u > 1 and (z == 0 or flags == 0 or z % 16 != 0 or flags % 4 != 0 or slots > flags_cap)) return null;
    return sk_u;
}

fn validMm(a: MmArgs, max_m: c_int) ?struct { nb: usize, sk: usize } {
    if (a.m <= 0 or a.m > max_m) return null;
    if (!validKind(a.x_kind) or !validKind(a.y_kind)) return null;
    if (a.x == 0 or a.t == 0 or a.svh == 0 or a.y == 0) return null;
    if (a.rot != 0 and (a.suh == 0 or a.suh % 8 != 0 or !alignedKind(a.x, a.x_kind))) return null;
    if (a.rot == 0 and a.x % 8 != 0) return null;
    if (a.t % 4 != 0 or a.svh % 8 != 0 or !alignedKind(a.y, a.y_kind)) return null;
    if (a.stride_k < 0 or a.stride_nb < 0) return null;
    const nb = validBlocks(a.n) orelse return null;
    const sk = validSplitK(a.k, a.sk, nb, a.z, a.flags) orelse return null;
    return .{ .nb = nb, .sk = sk };
}

fn validGroup(a: GroupArgs, total_nb: usize) ?usize {
    const count = validCount(a.count) orelse return null;
    if (total_nb == 0 or total_nb > max_grid_x or a.m <= 0 or a.m > 32) return null;
    if (!validKind(a.x_kind) or !validKind(a.y_kind) or a.x == 0 or !alignedKind(a.x, a.x_kind)) return null;
    for (0..count) |i| {
        const mat = a.mats[i];
        const nb = validBlocks(mat.n) orelse return null;
        if (mat.suh == 0 or mat.t == 0 or mat.svh == 0 or mat.y == 0) return null;
        if (mat.suh % 8 != 0 or mat.t % 4 != 0 or mat.svh % 8 != 0 or !alignedKind(mat.y, a.y_kind)) return null;
        if (mat.stride_k < 0 or mat.stride_nb < 0 or mat.nb_off < 0) return null;
        if (@as(usize, @intCast(mat.nb_off)) + nb > total_nb) return null;
        if (mat.k2 <= 0 or widthIdx(@intCast(mat.k2)) == null) return null;
    }
    return validSplitK(a.k, a.sk, total_nb, a.z, a.flags);
}

fn validRotRows(m: c_int) ?usize {
    if (m <= 0) return null;
    const my = util.cdiv(m, 8);
    if (my > most_yz) return null;
    return my;
}

fn validPrF16Mat(mat: PrF16Mat, y_kind: c_int, check_k2: bool) ?usize {
    if (mat.xh == 0 or mat.t == 0 or mat.svh == 0 or mat.y == 0) return null;
    if (mat.xh % 16 != 0 or mat.t % 4 != 0 or mat.svh % 8 != 0 or !alignedKind(mat.y, y_kind)) return null;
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
    const sk = validGroup(a, total_nb) orelse return error.Invalid;
    const func = if (a.m > 16) l.exl3_mul24.mm16_f16_group_m32 else l.exl3_mul24.mm16_f16_group;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16List(l: *const Launcher, halves: u32, a: MmArgs, list: u64, blocks: usize, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    const g = validMm(a, 16) orelse return error.Invalid;
    if (list == 0 or list % 4 != 0 or blocks == 0 or blocks > max_grid_x) return error.Invalid;
    var args: Args = .{};
    try args.add(a);
    try args.add(list);
    try l.go(l.exl3_mul24.mm16_list[wi], dim(blocks, g.sk, 1), dim(256, 1, 1), 0, s, &args);
}

pub fn rotF16Group(l: *const Launcher, a: RotF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const count = validCount(a.count) orelse return error.Invalid;
    const n_kb = validBlocks(a.k) orelse return error.Invalid;
    const my = validRotRows(a.m) orelse return error.Invalid;
    if (!validKind(a.x_kind) or a.x == 0 or !alignedKind(a.x, a.x_kind)) return error.Invalid;
    for (0..count) |i| {
        if (a.suh[i] == 0 or a.xh[i] == 0 or a.suh[i] % 8 != 0 or a.xh[i] % 8 != 0) return error.Invalid;
    }
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3_mul24.rot_f16_group, dim(n_kb, my, count), dim(256, 1, 1), 0, s, &args);
}

pub fn mm16F16Pr(l: *const Launcher, halves: u32, a: PrF16Args, s: S) Error!void {
    if (!l.dense.wmma12) return error.Invalid;
    const wi = widthIdx(halves) orelse return error.Invalid;
    if (a.m <= 0 or a.m > 64 or !validKind(a.y_kind)) return error.Invalid;
    const nb = validPrF16Mat(a.mat, a.y_kind, false) orelse return error.Invalid;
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
        const nb = validPrF16Mat(a.mats[i], a.y_kind, true) orelse return error.Invalid;
        if (@as(usize, @intCast(a.mats[i].nb_off)) + nb > total_nb) return error.Invalid;
    }
    const sk = validSplitK(a.k, a.sk, total_nb, a.z, a.flags) orelse return error.Invalid;
    const func = if (a.m > 32) l.exl3_mul24.mm16_f16_pr_group_m64 else l.exl3_mul24.mm16_f16_pr_group_m32;
    var args: Args = .{};
    try args.add(a);
    try l.go(func, dim(total_nb, sk, 1), dim(256, 1, 1), 0, s, &args);
}

test {
    _ = @import("exl3_mul24_test.zig");
}
