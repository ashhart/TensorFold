//! Fused EXL3 HC down+gates, up+mix+rot, INT8 HC, router_select, prologues, and plain WMMA HIP launches.

const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const launch = @import("../launch.zig");
pub const hc_i8 = @import("exl3_hc_i8.zig");
pub const hc_frag = @import("exl3_hc_frag.zig");
pub const hc_pre = @import("exl3_hc_prefill.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;
const most_yz: usize = launch.most_yz;

pub const max_group: usize = 4;
pub const hc_down_bm: usize = 64;
pub const hc_down_bn: usize = 256;
pub const hc_down_n128_bn: usize = 128;
pub const hc_down_wide_min_rows: usize = 4096;
pub const hc_up_bm: usize = 64;
pub const hc_up_bn: usize = 128;
pub const plain_wmma_bm: usize = 64;
pub const plain_wmma_bn: usize = 64;
pub const plain_w12_wide_bm: usize = 128;
pub const plain_w12_wide_bn: usize = 128;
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
    hc_up_mix_rot_fp8_f16: Function,
    hc_up_mix_rot_fp8_bf16: Function,
    hc_up_mix_rot_w12_fp8_f16: Function,
    hc_up_mix_rot_w12_fp8_bf16: Function,
    i8_hc: hc_i8.Fns,
    down_frag: hc_frag.Fns,
    prefill: hc_pre.Fns,
    plain_wmma: Function,
    router_select: Function,
    router_select_bf16: Function,
    plain_w12_128: Function,
    plain_w12_64: Function,
    gnorm_rot_in: Function,
    gnorm_rot_in_fp8: Function,
    attn_gate_rot_in: Function,
    attn_gate_rot_in_fp8: Function,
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
            .hc_up_mix_rot_fp8_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_fp8_f16"),
            .hc_up_mix_rot_fp8_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_fp8_bf16"),
            .hc_up_mix_rot_w12_fp8_f16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_fp8_f16"),
            .hc_up_mix_rot_w12_fp8_bf16 = try hc_mod.function("tf_exl3_hc_up_mix_rot_w12_fp8_bf16"),
            .i8_hc = try hc_i8.Fns.load(hc_mod),
            .down_frag = try hc_frag.Fns.load(hc_mod),
            .prefill = try hc_pre.Fns.load(hc_mod),
            .plain_wmma = try hc_mod.function("tf_exl3_plain_wmma"),
            .router_select = try hc_mod.function("tf_exl3_router_select"),
            .router_select_bf16 = try hc_mod.function("tf_exl3_router_select_bf16"),
            .plain_w12_128 = try hc_mod.function("tf_exl3_plain_w12_128"),
            .plain_w12_64 = try hc_mod.function("tf_exl3_plain_w12_64"),
            .gnorm_rot_in = try hc_mod.function("tf_exl3_gnorm_rot_in"),
            .gnorm_rot_in_fp8 = try hc_mod.function("tf_exl3_gnorm_rot_in_fp8"),
            .attn_gate_rot_in = try hc_mod.function("tf_exl3_attn_gate_rot_in"),
            .attn_gate_rot_in_fp8 = try hc_mod.function("tf_exl3_attn_gate_rot_in_fp8"),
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

pub const HcUpMixRotFp8Args = extern struct {
    act: u64,
    w_up: u64,
    h: u64,
    rinv: u64,
    scale: u64,
    mixed_out: u64,
    suh: [max_group]u64,
    xh_fp8: [max_group]u64,
    xa_blk: [max_group]u64,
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

pub const GnormRotFp8Args = extern struct {
    y: u64,
    weight: u64,
    z: u64,
    suh: u64,
    xh_fp8: u64,
    xa_blk: u64,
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

pub const AttnGateRotFp8Args = extern struct {
    att: u64,
    qg: u64,
    suh: u64,
    xh_fp8: u64,
    xa_blk: u64,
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

pub const PlainWmmaArgs = extern struct {
    x: u64,
    w1: u64,
    w2: u64,
    y1: u64,
    y2: u64,
    x_kind: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n1: c_int,
    n2: c_int,
    m0: c_int,
    m_count: c_int,
};

pub const RouterSelectArgs = extern struct {
    x: u64,
    rows32: u64,
    rows16: u64 = 0,
    pick: u64,
    wts: u64,
    shared_wt: u64,
    kind: c_int,
    m: c_int,
    k: c_int,
    experts: c_int,
    top_k: c_int,
    pick_stride: c_int,
    wts_stride: c_int,
    m0: c_int,
    m_count: c_int,
};

pub const HcQuantArgs = hc_i8.HcQuantArgs;
pub const HcDownI8Args = hc_i8.HcDownI8Args;
pub const HcUpI8Args = hc_i8.HcUpI8Args;
pub const HcDownI8Mode = hc_i8.HcDownI8Mode;
pub const hcDownI8Pick = hc_i8.hcDownI8Pick;
pub const hcQuantRowsI8 = hc_i8.hcQuantRowsI8;
pub const hcDownGatesI8 = hc_i8.hcDownGatesI8;
pub const hcUpMixRotI8 = hc_i8.hcUpMixRotI8;

pub fn hcDownGatesK32(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_down_gates");
    if (args.hidden <= 0 or @rem(args.hidden, 32) != 0 or args.low <= 0) return invalid("exl3 hc_down_gates shape");
    if ((args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2)) return invalid("exl3 hc_down_gates kind");
    var a: Args = .{};
    try a.add(args);
    const m_cnt: usize = @intCast(args.m_count);
    const low_u: usize = @intCast(args.low);
    const use_wide = m_cnt >= hc_down_wide_min_rows and low_u > hc_down_n128_bn;
    const bn = if (use_wide) hc_down_bn else hc_down_n128_bn;
    const nx = cdiv(low_u, bn);
    const ny = cdiv(m_cnt, hc_down_bm);
    const f = if (use_wide)
        (if (w_kind == 1) l.exl3_hc.hc_down_gates_f16 else l.exl3_hc.hc_down_gates_bf16)
    else
        (if (w_kind == 1) l.exl3_hc.hc_down_gates_n128_f16 else l.exl3_hc.hc_down_gates_n128_bf16);
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcUpMixRotK32(l: *const Launcher, w_kind: c_int, args: HcUpMixRotArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_mix_rot");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0)
        return invalid("exl3 hc_up_mix_rot shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2))
        return invalid("exl3 hc_up_mix_rot kind");
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const f = if (w_kind == 1) l.exl3_hc.hc_up_mix_rot_f16 else l.exl3_hc.hc_up_mix_rot_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcDownGates(l: *const Launcher, w_kind: c_int, args: HcDownArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_down_gates");
    if (args.hidden <= 0 or @rem(args.hidden, 32) != 0 or args.low <= 0) return invalid("exl3 hc_down_gates shape");
    if ((args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2)) return invalid("exl3 hc_down_gates kind");
    if (@rem(args.hidden, 64) != 0) return hcDownGatesK32(l, w_kind, args, s);
    if (hc_frag.use(args)) return hc_frag.launch(l, w_kind, args, s);
    if (hc_pre.useDown(w_kind, args)) return hc_pre.launchDown(l, args, s);
    var a: Args = .{};
    try a.add(args);
    const nx = cdiv(@as(usize, @intCast(args.low)), hc_down_n128_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_down_bm);
    const f = if (w_kind == 1) l.exl3_hc.hc_down_gates_w12_f16 else l.exl3_hc.hc_down_gates_w12_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcUpMixRot(l: *const Launcher, w_kind: c_int, args: HcUpMixRotArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_mix_rot");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0)
        return invalid("exl3 hc_up_mix_rot shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2))
        return invalid("exl3 hc_up_mix_rot kind");
    if (@rem(args.low, 64) != 0) return hcUpMixRotK32(l, w_kind, args, s);
    if (hc_pre.useUp(w_kind, args.kind, args.streams, args.hidden, args.low)) return hc_pre.launchUp(l, args, s);
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const f = if (w_kind == 1) l.exl3_hc.hc_up_mix_rot_w12_f16 else l.exl3_hc.hc_up_mix_rot_w12_bf16;
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn hcUpMixRotFp8(l: *const Launcher, w_kind: c_int, args: HcUpMixRotFp8Args, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.streams <= 0 or args.streams > 8) return invalid("exl3 hc_up_mix_rot_fp8");
    if (args.hidden <= 0 or @rem(args.hidden, 128) != 0 or args.low <= 0 or @rem(args.low, 32) != 0)
        return invalid("exl3 hc_up_mix_rot_fp8 shape");
    if (args.rot_count < 0 or args.rot_count > max_group or (args.kind != 1 and args.kind != 2) or (w_kind != 1 and w_kind != 2))
        return invalid("exl3 hc_up_mix_rot_fp8 kind");
    if (hc_pre.useUp(w_kind, args.kind, args.streams, args.hidden, args.low)) return hc_pre.launchUpFp8(l, args, s);
    var a: Args = .{};
    try a.add(args);
    const nx: usize = @divExact(@as(usize, @intCast(args.hidden)), hc_up_bn);
    const ny = cdiv(@as(usize, @intCast(args.m_count)), hc_up_bm);
    const f = if (@rem(args.low, 64) == 0)
        (if (w_kind == 1) l.exl3_hc.hc_up_mix_rot_w12_fp8_f16 else l.exl3_hc.hc_up_mix_rot_w12_fp8_bf16)
    else
        (if (w_kind == 1) l.exl3_hc.hc_up_mix_rot_fp8_f16 else l.exl3_hc.hc_up_mix_rot_fp8_bf16);
    try l.go(f, dim(nx, ny, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn gnormRotIn(l: *const Launcher, args: GnormRotArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0) return invalid("exl3 gnorm_rot_in");
    if (args.kind < 0 or args.kind > 2) return invalid("exl3 gnorm_rot_in kind");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_hc.gnorm_rot_in, dim(cdiv(@as(usize, @intCast(args.heads)), 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn gnormRotInFp8(l: *const Launcher, args: GnormRotFp8Args, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0) return invalid("exl3 gnorm_rot_in_fp8");
    if (args.kind < 0 or args.kind > 2) return invalid("exl3 gnorm_rot_in_fp8 kind");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_hc.gnorm_rot_in_fp8, dim(cdiv(@as(usize, @intCast(args.heads)), 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn attnGateRotIn(l: *const Launcher, args: AttnGateRotArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0 or args.d <= 0) return invalid("exl3 attn_gate_rot_in");
    if (@rem(args.heads * args.d, 128) != 0) return invalid("exl3 attn_gate_rot_in shape");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 attn_gate_rot_in kind");
    var a: Args = .{};
    try a.add(args);
    const nb: usize = @divExact(@as(usize, @intCast(args.heads * args.d)), 128);
    try l.go(l.exl3_hc.attn_gate_rot_in, dim(cdiv(nb, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn attnGateRotInFp8(l: *const Launcher, args: AttnGateRotFp8Args, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.heads <= 0 or args.d <= 0) return invalid("exl3 attn_gate_rot_in_fp8");
    if (@rem(args.heads * args.d, 128) != 0) return invalid("exl3 attn_gate_rot_in_fp8 shape");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 attn_gate_rot_in_fp8 kind");
    var a: Args = .{};
    try a.add(args);
    const nb: usize = @divExact(@as(usize, @intCast(args.heads * args.d)), 128);
    try l.go(l.exl3_hc.attn_gate_rot_in_fp8, dim(cdiv(nb, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn rmsRotInGroup(l: *const Launcher, args: RmsRotGroupArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.k <= 0 or @rem(args.k, 128) != 0) return invalid("exl3 rms_rot_in_group");
    if (args.count <= 0 or args.count > max_group) return invalid("exl3 rms_rot_in_group count");
    if (args.kind != 1 and args.kind != 2) return invalid("exl3 rms_rot_in_group kind");
    if (args.k > 16384) return invalid("exl3 rms_rot_in_group k");
    var a: Args = .{};
    try a.add(args);
    try l.go(l.exl3_hc.rms_rot_in_group, dim(row_count, 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn moeCombineHc(l: *const Launcher, args: MoeCombineHcArgs, row_count: usize, s: S) Error!void {
    if (args.m <= 0 or row_count == 0 or args.d <= 0 or @rem(args.d, 128) != 0) return invalid("exl3 moe_combine_hc");
    if (args.top_k <= 0 or args.wts_stride < args.top_k or args.streams <= 0 or args.streams > 8)
        return invalid("exl3 moe_combine_hc shape");
    if ((args.y_kind != 0 and args.y_kind != 2) or (args.kind != 1 and args.kind != 2))
        return invalid("exl3 moe_combine_hc kind");
    var a: Args = .{};
    try a.add(args);
    const nb_d: usize = @divExact(@as(usize, @intCast(args.d)), 128);
    try l.go(l.exl3_hc.moe_combine_hc, dim(cdiv(nb_d, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn moeCombineHcSubMs(l: *const Launcher, args: MoeCombineHcArgs, rows: usize, s: S) Error!usize {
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
    if (args.m <= 0 or row_count == 0 or args.d <= 0 or @rem(args.d, 128) != 0) return invalid("exl3 hc_branch_sq");
    if (args.streams <= 0 or args.streams > 8 or (args.kind != 1 and args.kind != 2)) return invalid("exl3 hc_branch_sq kind");
    var a: Args = .{};
    try a.add(args);
    const nb_d: usize = @divExact(@as(usize, @intCast(args.d)), 128);
    try l.go(l.exl3_hc.hc_branch_sq, dim(cdiv(nb_d, 4), row_count, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn plainWmma(l: *const Launcher, args: PlainWmmaArgs, s: S) Error!void {
    if (args.m <= 0 or args.m_count <= 0 or args.k <= 0 or @rem(args.k, 32) != 0 or args.n1 <= 0)
        return invalid("exl3 plain_wmma");
    if ((args.x_kind != 1 and args.x_kind != 2) or args.y_kind < 0 or args.y_kind > 2) return invalid("exl3 plain_wmma kind");
    if (args.w2 != 0 and (args.n2 <= 0 or args.y2 == 0)) return invalid("exl3 plain_wmma pair");
    const n_total: usize = @intCast(args.n1 + (if (args.w2 != 0) args.n2 else 0));
    var a: Args = .{};
    try a.add(args);
    const m_cnt: usize = @intCast(args.m_count);
    const w12 = l.dense.wmma12 and @rem(args.k, 64) == 0;
    if (w12 and n_total > plain_wmma_bn) {
        const grid = dim(cdiv(n_total, plain_w12_wide_bn), cdiv(m_cnt, plain_w12_wide_bm), 1);
        return l.go(l.exl3_hc.plain_w12_128, grid, dim(256, 1, 1), 0, s, &a);
    }
    const f = if (w12) l.exl3_hc.plain_w12_64 else l.exl3_hc.plain_wmma;
    try l.go(f, dim(cdiv(n_total, plain_wmma_bn), cdiv(m_cnt, plain_wmma_bm), 1), dim(128, 1, 1), 0, s, &a);
}

pub fn routerSelectFast(l: *const Launcher, args: RouterSelectArgs, bf16_exact: bool, s: S) Error!void {
    if (args.m <= 0 or args.m0 < 0 or args.m_count <= 0 or @as(i64, args.m0) + args.m_count > args.m)
        return invalid("exl3 router_select");
    if (args.k <= 0 or @rem(args.k, 16) != 0 or args.rows32 == 0) return invalid("exl3 router_select");
    if (args.experts < 1 or args.experts > 256 or args.top_k < 1 or args.top_k > 31)
        return invalid("exl3 router_select shape");
    if (args.pick_stride < args.top_k or args.wts_stride < args.top_k or args.kind != 2)
        return invalid("exl3 router_select stride");
    const func = if (bf16_exact and @rem(args.k, 32) == 0) l.exl3_hc.router_select_bf16 else l.exl3_hc.router_select;
    const max_rows: usize = most_yz * 64;
    var r: usize = @intCast(args.m0);
    const stop = r + @as(usize, @intCast(args.m_count));
    while (r < stop) {
        const cnt = @min(max_rows, stop - r);
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(cnt);
        var a: Args = .{};
        try a.add(cur);
        try l.go(func, dim(1, cdiv(cnt, 64), 1), dim(256, 1, 1), 0, s, &a);
        r += cnt;
    }
}

pub fn routerSelect(l: *const Launcher, args: RouterSelectArgs, s: S) Error!void {
    return routerSelectFast(l, args, false, s);
}
