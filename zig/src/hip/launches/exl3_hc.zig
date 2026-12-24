//! Fused EXL3 HC down+gates, up+mix+rot, and prologue HIP launches.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const launch = @import("../launch.zig");
pub const hc_frag = @import("exl3_hc_frag.zig");
pub const hc_pre = @import("exl3_hc_prefill.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const most_yz: usize = launch.most_yz;

fn invalid(what: []const u8) Error {
    return if (@import("builtin").is_test) error.Invalid else util.invalid(what);
}

pub const max_group: usize = 4;
pub const hc_down_bm: usize = 64;
pub const hc_down_bn: usize = 256;
pub const hc_down_n128_bn: usize = 128;
pub const hc_down_wide_min_rows: usize = 4096;
pub const hc_up_bm: usize = 64;
pub const hc_up_bn: usize = 128;
pub const l2_hc_stripe: usize = 2048;

pub const HcLayout = struct {
    row_stride: usize = 0,
    stream_stride: usize = 0,

    pub fn isPlanar(self: HcLayout) bool {
        return self.row_stride != 0;
    }

    pub fn rowStride(self: HcLayout, streams: usize, hidden: usize) usize {
        return if (self.row_stride != 0) self.row_stride else streams * hidden;
    }

    pub fn streamStride(self: HcLayout, hidden: usize) usize {
        return if (self.stream_stride != 0) self.stream_stride else hidden;
    }
};

pub const Fns = struct {
    hc_down_gates_f16: Function,
    hc_down_gates_bf16: Function,
    hc_down_gates_n128_f16: Function,
    hc_down_gates_n128_bf16: Function,
    hc_up_mix_rot_f16: Function,
    hc_up_mix_rot_bf16: Function,
    hc_down_gates_w12_f16: Function,
    hc_down_gates_w12_bf16: Function,
    hc_up_mix_rot_w12_f16: Function,
    hc_up_mix_rot_w12_bf16: Function,
    down_frag: hc_frag.Fns,
    prefill: hc_pre.Fns,
    gnorm_rot_in: Function,
    attn_gate_rot_in: Function,
    rms_rot_in_group: Function,
    moe_combine_hc: Function,
    hc_branch_sq: Function,

    pub fn load(hc_mod: Module) Error!Fns {
        return .{
            .hc_down_gates_f16 = try hc_mod.function("tf_exl3_hc_down_gates_f16"),
            .hc_down_gates_bf16 = try hc_mod.function("tf_exl3_hc_down_gates_bf16"),
            .hc_down_gates_n128_f16 = try hc_mod.function("tf_exl3_hc_down_gates_n128_f16"),
            .hc_down_gates_n128_bf16 = try hc_mod.function("tf_exl3_hc_down_gates_n128_bf16"),
            .hc_up_mix_rot_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_f16"),
            .hc_up_mix_rot_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_bf16"),
            .hc_down_gates_w12_f16 = try hc_mod.function("tf_exl3_hc_down_gates_w12_f16"),
            .hc_down_gates_w12_bf16 = try hc_mod.function("tf_exl3_hc_down_gates_w12_bf16"),
            .hc_up_mix_rot_w12_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_f16"),
            .hc_up_mix_rot_w12_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_bf16"),
            .down_frag = try hc_frag.Fns.load(hc_mod),
            .prefill = try hc_pre.Fns.load(hc_mod),
            .gnorm_rot_in = try hc_mod.function("tf_exl3_gnorm_rot_in"),
            .attn_gate_rot_in = try hc_mod.function("tf_exl3_attn_gate_rot_in"),
            .rms_rot_in_group = try hc_mod.function("tf_exl3_rms_rot_in_group"),
            .moe_combine_hc = try hc_mod.function("tf_exl3_moe_combine_hc"),
            .hc_branch_sq = try hc_mod.function("tf_exl3_hc_branch_sq"),
        };
    }
};

pub const HcDownArgs = extern struct {
    h: u64,
    part_sq: u64,
    scale: u64,
    rinv_out: u64,
    w: u64,
    act: u64,
    inject: u64,
    kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    nb_h: c_int,
    eps: f32,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const HcUpMixRotArgs = extern struct {
    act: u64,
    w_up: u64,
    h: u64,
    rinv: u64,
    scale: u64,
    mixed_out: u64,
    suh: [max_group]u64,
    xh: [max_group]u64,
    rot_count: c_int,
    kind: c_int,
    m: c_int,
    streams: c_int,
    hidden: c_int,
    low: c_int,
    m0: c_int,
    m_count: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const RmsRotGroupArgs = extern struct {
    x: u64,
    residual: u64,
    weight: u64,
    suh: [max_group]u64,
    xh: [max_group]u64,
    count: c_int,
    kind: c_int,
    m: c_int,
    k: c_int,
    eps: f32,
    m0: c_int,
};

pub const GnormRotArgs = extern struct {
    y: u64,
    weight: u64,
    z: u64,
    suh: u64,
    xh: u64,
    kind: c_int,
    m: c_int,
    heads: c_int,
    eps: f32,
    sigmoid_gate: c_int,
    m0: c_int,
};

pub const AttnGateRotArgs = extern struct {
    att: u64,
    qg: u64,
    suh: u64,
    xh: u64,
    kind: c_int,
    m: c_int,
    heads: c_int,
    d: c_int,
    rows_major: c_int,
    m0: c_int,
};

pub const MoeCombineHcArgs = extern struct {
    y: u64,
    y_kind: c_int,
    wts: u64,
    shared: u64,
    h: u64,
    inject: u64,
    part_sq: u64,
    kind: c_int,
    m: c_int,
    top_k: c_int,
    wts_stride: c_int,
    d: c_int,
    streams: c_int,
    m0: c_int,
    shared_kind: c_int = 0,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub const HcBranchSqArgs = extern struct {
    h: u64,
    branch: u64,
    inject: u64,
    part_sq: u64,
    kind: c_int,
    m: c_int,
    d: c_int,
    streams: c_int,
    m0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

fn aligned(addr: u64, bytes: u64) bool {
    return addr % bytes == 0;
}

fn validWindow(m: c_int, m0: c_int, m_count: c_int) bool {
    if (m <= 0 or m0 < 0 or m_count <= 0) return false;
    return @as(i64, m0) + @as(i64, m_count) <= @as(i64, m);
}

fn validRowWindow(m: c_int, m0: c_int, row_count: usize) bool {
    if (m <= 0 or m0 < 0 or row_count == 0) return false;
    const m0_u: u64 = @intCast(m0);
    const end = std.math.add(u64, m0_u, @as(u64, row_count)) catch return false;
    return end <= @as(u64, @intCast(m));
}

fn validHcStrides(h_row_stride: c_int, h_stream_stride: c_int, hidden: c_int, align_elems: c_int) bool {
    if (h_row_stride < 0 or h_stream_stride < 0) return false;
    if (h_row_stride > 0 and (h_row_stride < hidden or @rem(h_row_stride, align_elems) != 0)) return false;
    if (h_stream_stride > 0 and (h_stream_stride < hidden or @rem(h_stream_stride, align_elems) != 0)) return false;
    return true;
}

pub fn validHcDown(w_kind: c_int, args: HcDownArgs) bool {
    if (!validWindow(args.m, args.m0, args.m_count)) return false;
    if (args.streams <= 0 or args.streams > 8) return false;
    if (args.hidden <= 0 or @rem(args.hidden, 32) != 0 or args.low <= 0) return false;
    if ((args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2)) return false;
    if (!validHcStrides(args.h_row_stride, args.h_stream_stride, args.hidden, 8)) return false;
    if (args.h == 0 or args.w == 0 or args.act == 0) return false;
    if (!aligned(args.h, 16) or !aligned(args.w, 16) or !aligned(args.act, 2)) return false;
    if (args.inject != 0 and !aligned(args.inject, 2)) return false;
    if (args.part_sq != 0) {
        if (args.scale == 0 or args.nb_h <= 0) return false;
        if (!aligned(args.part_sq, 4) or !aligned(args.scale, 16)) return false;
        if (args.rinv_out != 0 and !aligned(args.rinv_out, 4)) return false;
    }
    return true;
}

pub fn validHcUp(w_kind: c_int, args: HcUpMixRotArgs) bool {
    if (!validWindow(args.m, args.m0, args.m_count)) return false;
    if (args.streams <= 0 or args.streams > 8) return false;
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0) return false;
    if (args.rot_count < 0 or args.rot_count > max_group) return false;
    if ((args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2)) return false;
    if (!validHcStrides(args.h_row_stride, args.h_stream_stride, args.hidden, 8)) return false;
    if (args.act == 0 or args.w_up == 0 or args.h == 0) return false;
    if (!aligned(args.act, 16) or !aligned(args.w_up, 16) or !aligned(args.h, 16)) return false;
    if (args.rot_count == 0 and args.mixed_out == 0) return false;
    if (args.mixed_out != 0 and !aligned(args.mixed_out, 8)) return false;
    if (args.rinv != 0) {
        if (args.scale == 0 or !aligned(args.rinv, 4) or !aligned(args.scale, 16)) return false;
    }
    for (0..@intCast(args.rot_count)) |i| {
        if (args.suh[i] == 0 or args.xh[i] == 0) return false;
        if (!aligned(args.suh[i], 8) or !aligned(args.xh[i], 8)) return false;
    }
    return true;
}

pub fn hcDownGatesK32(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (!validHcDown(w_kind, args)) return invalid("exl3 hc_down_gates");
    var a: Args = .{};
    try a.add(args);
    const m_cnt: usize = @intCast(args.m_count);
    const low_u: usize = @intCast(args.low);
    const use_wide = m_cnt >= hc_down_wide_min_rows and low_u > hc_down_n128_bn;
    const bn = if (use_wide) hc_down_bn else hc_down_n128_bn;
    const nx = cdiv(low_u, bn);
    const ny = cdiv(m_cnt, hc_down_bm);
    if (ny > most_yz) return invalid("exl3 hc_down_gates grid");
    const f = if (use_wide)
        (if (w_kind == 1) l.exl3_hc.hc_down_gates_f16 else l.exl3_hc.hc_down_gates_bf16)
    else
        (if (w_kind == 1) l.exl3_hc.hc_down_gates_n128_f16 else l.exl3_hc.hc_down_gates_n128_bf16);
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcUpMixRotK32(l: *const Launcher, w_kind: c_int, args: HcUpMixRotArgs, s: S) Error!void {
    if (!validHcUp(w_kind, args)) return invalid("exl3 hc_up_mix_rot");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    if (ny > most_yz) return invalid("exl3 hc_up_mix_rot grid");
    const f = if (w_kind == 1) l.exl3_hc.hc_up_mix_rot_f16 else l.exl3_hc.hc_up_mix_rot_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcDownGates(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (!validHcDown(w_kind, args)) return invalid("exl3 hc_down_gates");
    if (@rem(args.hidden, 64) != 0) return hcDownGatesK32(l, w_kind, args, s);
    if (l.dense.wmma12 and hc_frag.use(args)) return hc_frag.launch(l, w_kind, args, s);
    if (l.dense.wmma12 and hc_pre.useDown(w_kind, args)) return hc_pre.launchDown(l, args, s);
    var a: Args = .{};
    try a.add(args);
    const nx = cdiv(@as(usize, @intCast(args.low)), hc_down_n128_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_down_bm);
    if (ny > most_yz) return invalid("exl3 hc_down_gates grid");
    const f = if (w_kind == 1) l.exl3_hc.hc_down_gates_w12_f16 else l.exl3_hc.hc_down_gates_w12_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcUpMixRot(l: *const Launcher, w_kind: c_int, args: HcUpMixRotArgs, s: S) Error!void {
    if (!validHcUp(w_kind, args)) return invalid("exl3 hc_up_mix_rot");
    if (@rem(args.low, 64) != 0) return hcUpMixRotK32(l, w_kind, args, s);
    if (l.dense.wmma12 and hc_pre.useUp(w_kind, args.kind, args.streams, args.hidden, args.low))
        return hc_pre.launchUp(l, args, s);
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    if (ny > most_yz) return invalid("exl3 hc_up_mix_rot grid");
    const f = if (w_kind == 1) l.exl3_hc.hc_up_mix_rot_w12_f16 else l.exl3_hc.hc_up_mix_rot_w12_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn gnormRotIn(l: *const Launcher, args: GnormRotArgs, row_count: usize, s: S) Error!void {
    if (!validRowWindow(args.m, args.m0, row_count) or row_count > most_yz or args.heads <= 0)
        return invalid("exl3 gnorm_rot_in");
    if (args.kind < 0 or args.kind > 2) return invalid("exl3 gnorm_rot_in kind");
    if (args.y == 0 or args.z == 0 or args.suh == 0 or args.xh == 0) return invalid("exl3 gnorm_rot_in ptr");
    const z_align: u64 = if (args.kind == 0) 4 else 2;
    if (!aligned(args.y, 4) or !aligned(args.z, z_align) or !aligned(args.suh, 8) or !aligned(args.xh, 8))
        return invalid("exl3 gnorm_rot_in align");
    if (args.weight != 0 and !aligned(args.weight, 4)) return invalid("exl3 gnorm_rot_in align");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_hc.gnorm_rot_in, dim(cdiv(@as(usize, @intCast(args.heads)), 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn attnGateRotIn(l: *const Launcher, args: AttnGateRotArgs, row_count: usize, s: S) Error!void {
    if (!validRowWindow(args.m, args.m0, row_count) or row_count > most_yz or args.heads <= 0 or args.d <= 0)
        return invalid("exl3 attn_gate_rot_in");
    if (@rem(args.d, 4) != 0) return invalid("exl3 attn_gate_rot_in shape");
    const width = std.math.mul(i64, args.heads, args.d) catch return invalid("exl3 attn_gate_rot_in shape");
    if (width <= 0 or width > std.math.maxInt(c_int) or @rem(width, 128) != 0) return invalid("exl3 attn_gate_rot_in shape");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 attn_gate_rot_in kind");
    if (args.att == 0 or args.qg == 0 or args.suh == 0 or args.xh == 0) return invalid("exl3 attn_gate_rot_in ptr");
    if (!aligned(args.att, 16) or !aligned(args.qg, 8) or !aligned(args.suh, 8) or !aligned(args.xh, 8))
        return invalid("exl3 attn_gate_rot_in align");
    var a: Args = .{};
    try a.add(args);
    const nb: usize = @divExact(@as(usize, @intCast(width)), 128);
    try l.go(l.exl3_hc.attn_gate_rot_in, dim(cdiv(nb, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn rmsRotInGroup(l: *const Launcher, args: RmsRotGroupArgs, row_count: usize, s: S) Error!void {
    if (!validRowWindow(args.m, args.m0, row_count) or args.k <= 0 or @rem(args.k, 128) != 0)
        return invalid("exl3 rms_rot_in_group");
    if (args.count <= 0 or args.count > max_group) return invalid("exl3 rms_rot_in_group count");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 rms_rot_in_group kind");
    if (args.k > 8192) return invalid("exl3 rms_rot_in_group k");
    if (args.x == 0 or !aligned(args.x, 2)) return invalid("exl3 rms_rot_in_group ptr");
    if (args.residual != 0 and !aligned(args.residual, 2)) return invalid("exl3 rms_rot_in_group align");
    if (args.weight != 0 and !aligned(args.weight, 16)) return invalid("exl3 rms_rot_in_group align");
    for (0..@intCast(args.count)) |i| {
        if (args.suh[i] == 0 or args.xh[i] == 0) return invalid("exl3 rms_rot_in_group ptr");
        if (!aligned(args.suh[i], 8) or !aligned(args.xh[i], 8)) return invalid("exl3 rms_rot_in_group align");
    }
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_hc.rms_rot_in_group, dim(row_count, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeCombineHc(l: *const Launcher, args: MoeCombineHcArgs, row_count: usize, s: S) Error!void {
    if (!validRowWindow(args.m, args.m0, row_count) or row_count > most_yz or args.d <= 0 or @rem(args.d, 128) != 0)
        return invalid("exl3 moe_combine_hc");
    if (args.top_k <= 0 or args.wts_stride < args.top_k or args.streams <= 0 or args.streams > 8)
        return invalid("exl3 moe_combine_hc shape");
    if ((args.y_kind != 0 and args.y_kind != 2) or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 moe_combine_hc kind");
    if (args.shared_kind < 0 or args.shared_kind > 2) return invalid("exl3 moe_combine_hc shared_kind");
    if (!validHcStrides(args.h_row_stride, args.h_stream_stride, args.d, 4)) return invalid("exl3 moe_combine_hc stride");
    if (args.y == 0 or args.wts == 0 or args.h == 0) return invalid("exl3 moe_combine_hc ptr");
    const y_align: u64 = if (args.y_kind == 0) 16 else 8;
    const sh_align: u64 = if (args.shared_kind == 0) 16 else 8;
    if (!aligned(args.y, y_align) or !aligned(args.wts, 4) or !aligned(args.h, 8)) return invalid("exl3 moe_combine_hc align");
    if (args.shared != 0 and !aligned(args.shared, sh_align)) return invalid("exl3 moe_combine_hc align");
    if (args.inject != 0 and !aligned(args.inject, 2)) return invalid("exl3 moe_combine_hc align");
    if (args.part_sq != 0 and !aligned(args.part_sq, 4)) return invalid("exl3 moe_combine_hc align");
    var a: Args = .{};
    try a.add(args);
    const nb_1k: usize = @min(@as(usize, @intCast(args.d)), 1024) / 128;
    try l.go(l.exl3_hc.moe_combine_hc, dim(cdiv(nb_1k, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn moeCombineHcSubMs(l: *const Launcher, args: MoeCombineHcArgs, rows: usize, s: S) Error!usize {
    if (!validRowWindow(args.m, args.m0, rows)) return invalid("exl3 moe_combine_hc");
    const slice = @min(most_yz, rows);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const stop = r + rows;
    while (r < stop) : (r += slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        try moeCombineHc(l, cur, @min(slice, stop - r), s);
        launches += 1;
    }
    return launches;
}

pub fn hcBranchSq(l: *const Launcher, args: HcBranchSqArgs, row_count: usize, s: S) Error!void {
    if (!validRowWindow(args.m, args.m0, row_count) or row_count > most_yz or args.d <= 0 or @rem(args.d, 128) != 0)
        return invalid("exl3 hc_branch_sq");
    if (args.streams <= 0 or args.streams > 8 or (args.kind != 1 and args.kind != 2)) return invalid("exl3 hc_branch_sq kind");
    if (!validHcStrides(args.h_row_stride, args.h_stream_stride, args.d, 4)) return invalid("exl3 hc_branch_sq stride");
    if (args.h == 0 or args.part_sq == 0) return invalid("exl3 hc_branch_sq ptr");
    if (!aligned(args.h, 8) or !aligned(args.part_sq, 4)) return invalid("exl3 hc_branch_sq align");
    if (args.branch != 0 and !aligned(args.branch, 8)) return invalid("exl3 hc_branch_sq align");
    if (args.inject != 0 and !aligned(args.inject, 2)) return invalid("exl3 hc_branch_sq align");
    var a: Args = .{};
    try a.add(args);
    const nb_1k: usize = @min(@as(usize, @intCast(args.d)), 1024) / 128;
    try l.go(l.exl3_hc.hc_branch_sq, dim(cdiv(nb_1k, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

test {
    _ = @import("exl3_hc_test.zig");
}
