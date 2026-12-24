//! Metal kernel ABI structs and exact BF16 DenseWeight descriptors for NemoChonk.
const store = @import("store.zig");

pub const Ref = store.Ref;

pub const WideArgs = extern struct {
    D: u32,
    rows: u32,
    eps: f32,
    max_forget: f32,
    has_extra: u32 = 0,
    has_read2: u32 = 0,
};

pub const WideFastArgs = extern struct {
    D: u32,
    rows: u32,
    eps: f32,
    flags: u32,
    ww: [3]f32,
    rt: [3]f32,
    f1: [3]f32,
    f2: [3]f32,
};

pub const XMode = enum(u8) {
    bf16 = 0,
    xf32 = 1,
    wv = 2,
};

pub const NormArgs = extern struct {
    D: u32,
    x_stride: u32,
    y_stride: u32,
    eps: f32,
};

pub const RouteArgs = extern struct {
    experts: u32,
    topk: u32,
    routed_scale: f32,
    bias_on_logits: u32 = 0,
};

pub const TopkPlanArgs = extern struct {
    rows: u32,
    experts: u32,
    topk: u32,
    I: u32,
    L: u32,
    routed_scale: f32,
    bias_on_logits: u32 = 0,
    bucket_stride: u32,
};

pub const DenseArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    clamp_scale: f32 = 0.0,
};

pub fn selectLbf11(has_lbf11: bool, raw_freed: bool, a: DenseArgs) bool {
    // Keep one weight representation throughout a supported decode/verify window.
    return has_lbf11 and (raw_freed or a.rows <= 16);
}

pub const GateDownArgs = extern struct {
    K: u32,
    N_gate: u32,
    N_down: u32,
    rows: u32,
};

pub const ExpertPtrs = extern struct {
    w1p: u64,
    w1s: u64,
    w2p: u64,
    w2s: u64,
};

pub const PlanArgs = extern struct {
    pairs: u32,
    experts: u32,
    I: u32,
    L: u32,
};

pub const XpArgs = extern struct {
    K: u32,
    N: u32,
    topk: u32,
    rows: u32,
    clamp_scale: f32,
};

pub const XpSlabArgs = extern struct {
    K: u32,
    N: u32,
    topk: u32,
    rows: u32,
    clamp_scale: f32,
    w1p_stride: u64,
    w1s_stride: u64,
    w2p_stride: u64,
    w2s_stride: u64,
};

pub const GdpSeg = extern struct {
    first: u32,
    rows: u32,
    kept: u32,
    flags: u32,
    slot: u32,
};

pub const seg_commit: u32 = 1;

pub const GdpArgs = extern struct {
    log_rows: u32,
    eps: f32,
    h_num: u32,
    decay_lower_bound: f32,
};

pub const GdpState = extern struct {
    S: u64,
    conv: u64,
    log_g: u64,
    log_k: u64,
    log_u: u64,
    log_x: u64,
};

pub const GdpWeights = extern struct {
    conv_q: u64,
    conv_k: u64,
    conv_v: u64,
    A_log: u64,
    dt_bias: u64,
    o_norm: u64,
};

pub const GdpChunkArgs = extern struct {
    rows: u32,
    nc: u32,
    slot: u32,
    eps: f32,
    h_num: u32 = 24,
    decay_lower_bound: f32 = -1e30,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_w: u64,
    off_u: u64,
    off_kdt: u64,
    off_m: u64,
    off_lg: u64,
    off_bt: u64,
    off_gend: u64,
};

pub const DsaRow = extern struct {
    slot: u32,
    pos: u32,
};

pub const DsaArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32,
    use_sparse: u32,
    splits: u32,
    qkv_stride: u32,
    has_ix: u32,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    n_heads: u32 = 16,
    ix_heads: u32 = 4,
    ix_w_scale: f32 = 0.04419417382415922,
};

pub const DsaTopkPartArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    parts: u32,
    pass: u32 = 0,
    _pad: u32 = 0,
};

/// A 2D projection weight in exact native BF16 (16B-aligned Private+Untracked GPU buffer).
pub const Lbf11Weight = struct {
    data: Ref,
    esc: Ref,
    row_esc: Ref,
    e_base: u32,
    base_pair: u32,
};

pub const SioqKind = enum(u8) {
    hi6_lut64 = 1,
    hi6_g128 = 2,
};

pub const SioqMat = struct {
    kind: SioqKind,
    use_rot: bool,
    rot_seed_right: u64,
    n: u32,
    k: u32,
    codes: Ref,
    scales: Ref,
    rot_signs: ?Ref = null,
};

pub const DenseWeight = struct {
    w: Ref,
    N: u32,
    K: u32,
    lbf11: ?Lbf11Weight = null,
    sioq: ?SioqMat = null,
    raw_freed: bool = false,

    pub fn rowsN(self: DenseWeight) u32 {
        return self.N;
    }

    pub fn colsK(self: DenseWeight) u32 {
        return self.K;
    }

    pub fn sliceRows(self: DenseWeight, row_off: u32, sub_N: u32) DenseWeight {
        return .{ .w = self.w.at(@as(usize, row_off) * self.K * 2), .N = sub_N, .K = self.K };
    }
};

pub const PlanP4Args = extern struct {
    pairs: u32,
    experts: u32,
    I: u32,
    L: u32,
    bucket_stride: u32,
};

pub const TreeGdpArgs = extern struct {
    rows: u32,
    slot: u32,
    eps: f32,
    save_snap: u32,
    accepted_node: i32,
    h_num: u32 = 24,
    decay_lower_bound: f32 = -1e30,
};

pub const DsaTreeArgs = extern struct {
    rows: u32,
    slot: u32,
    slot_keys: u32,
    prefix_len: u32,
    topk: u32,
    use_sparse: u32,
    splits: u32,
    qkv_stride: u32,
    has_ix: u32,
    n_accept: u32,
    q_off: u32 = 0,
    n_heads: u32 = 16,
};

pub const TreePickArgs = extern struct {
    n_emit: u32 = 0,
    n_next: u32 = 0,
    has_lut: u32 = 0,
    alt_off: u32 = 0xFFFFFFFF,
    emit_lane: [16]u32 = @splat(0),
    emit_pidx: [16]u32 = @splat(0),
    emit_rank: [16]u32 = @splat(0),
    next_lane: [16]u32 = @splat(0),
    next_dst: [16]u32 = @splat(0),
};

test "packed-only projections retain their valid representation" {
    const testing = @import("std").testing;
    var a = DenseArgs{ .K = 64, .N = 64, .rows = 1, .x_stride = 64, .y_stride = 64 };
    for ([_]u32{ 1, 8, 12, 16, 17, 32, 64 }) |rows| {
        a.rows = rows;
        try testing.expect(selectLbf11(true, true, a));
    }
    try testing.expect(!selectLbf11(false, false, a));
    try testing.expect(!selectLbf11(true, false, a));
    a.N = 65536;
    a.rows = 12;
    try testing.expect(selectLbf11(true, false, a));
    a.N = 12288;
    try testing.expect(selectLbf11(true, false, a));
    a.rows = 8;
    try testing.expect(selectLbf11(true, false, a));
}
