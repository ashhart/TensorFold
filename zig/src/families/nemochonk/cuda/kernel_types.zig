// Typed device references, exact BF16 & lossless LBF11 weight descriptors, and CUDA launch arg structs.
const std = @import("std");
const cuda = @import("cuda");

pub const GemvSet = struct {
    bf16: [6]cuda.Function, // exact buckets: r1, r2, r3, r4, r5, r8
    f32: [6]cuda.Function,
    mma_bf16: cuda.Function,
    mma_f32: cuda.Function,
    mma_gd: cuda.Function,
    thin_n_bf16: cuda.Function,
    thin_n_f32: cuda.Function,
};

pub const Lbf11GemvSet = struct {
    bf16: [6]cuda.Function,
    f32: [6]cuda.Function,
    bf16_1rw: [5]cuda.Function,
    f32_1rw: [5]cuda.Function,
    sk2: [6]cuda.Function,
    sk3: [6]cuda.Function,
    sk4: [6]cuda.Function,
    sk4_gd: [6]cuda.Function,
    mma_bf16: cuda.Function,
    mma_f32: cuda.Function,
    mma_gd: cuda.Function,
    lmh_reg: [5]cuda.Function, // r2, r3, r4, r5, r8
    lmh_mma: cuda.Function,
    lmh_join_mr: cuda.Function,
};

pub const Ref = struct {
    ptr: cuda.abi.DevicePtr = 0,

    pub fn at(r: Ref, bytes: usize) Ref {
        return .{ .ptr = r.ptr + bytes };
    }

    pub fn fromBuf(b: cuda.DeviceBuffer) Ref {
        return .{ .ptr = b.ptr };
    }
};

pub const Bf16Weight = struct {
    w: Ref,
    N: u32,
    K: u32,
};

pub const Lbf11Weight = struct {
    sm: Ref,
    bp: Ref,
    esc_off: Ref,
    esc: Ref,
    e_base: u32,
    N: u32,
    K: u32,
};

pub const Exl3DenseWeight = struct {
    trellis: Ref,
    suh: Ref,
    svh: Ref,
    N: u32,
    K: u32,
    ks: u64,
    ns: u64,
    bits: u8 = 4,
};

pub const Exl3MoeWeight = struct {
    slab: cuda.DeviceBuffer,
    table: cuda.DeviceBuffer,
    w1_suh: Ref,
    max_padded_i: u32,
    e_lo: u32 = 0,
    e_count: u32 = 0,
    bits: u8 = 4,
};

pub const Exl3ExpertDesc = extern struct {
    w1_trellis: u64,
    w2_trellis: u64,
    w1_svh: u64,
    w2_suh: u64,
    w2_svh: u64,
    active_i: u32,
    padded_i: u32,
    w1_n_stride: u64,
    w2_n_stride: u64,
};

pub const Exl3ScratchRefs = struct {
    x_rot: Ref,
    sums: Ref,
};

pub const Exl3MoeScratchRefs = struct {
    x_rot: Ref,
    x_sorted: Ref,
    sums: Ref,
    act_rot: Ref,
    xp_out: Ref,
    buckets: Ref,
    bpairs: Ref,
    where: Ref,
    bcount: Ref,
    lat_sum: Ref,
};

pub const Exl3RotInArgs = extern struct {
    rows: u32,
    k: u32,
    x_stride: u32,
    pad: u32 = 0,
};

pub const Exl3RotOutArgs = extern struct {
    rows: u32,
    n: u32,
    y_stride: u32,
    splits: u32,
};

pub const Exl3Relu2RotArgs = extern struct {
    rows: u32,
    n: u32,
    splits: u32,
    pad: u32 = 0,
    clamp_scale: f32,
};

pub const Exl3DenseArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    splits: u32,
    ks: u64,
    ns: u64,
};

pub const Exl3MoeArgs = extern struct {
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    e_lo: u32,
    e_count: u32,
    clamp_scale: f32,
};

pub const SioqKind = enum(u8) {
    hi6_lut64 = 0,
    hi6_g128 = 1,
};

pub const SioqWeight = struct {
    kind: SioqKind,
    use_rot: bool,
    rot_ptr: u64 = 0,
    data_ptr: u64,
    scale_ptr: u64,
    N: u32,
    K: u32,
};

pub const DenseWeight = union(enum) {
    bf16: Bf16Weight,
    lbf11: Lbf11Weight,
    exl3: Exl3DenseWeight,
    sioq: SioqWeight,

    pub fn rows(self: DenseWeight) u32 {
        return switch (self) {
            .bf16 => |w| w.N,
            .lbf11 => |w| w.N,
            .exl3 => |w| w.N,
            .sioq => |w| w.N,
        };
    }

    pub fn cols(self: DenseWeight) u32 {
        return switch (self) {
            .bf16 => |w| w.K,
            .lbf11 => |w| w.K,
            .exl3 => |w| w.K,
            .sioq => |w| w.K,
        };
    }

    pub fn sliceRows(self: DenseWeight, row0: u32, n_rows: u32) DenseWeight {
        const r0: usize = row0;
        return switch (self) {
            .bf16 => |w| .{ .bf16 = .{ .w = w.w.at(r0 * w.K * 2), .N = n_rows, .K = w.K } },
            .lbf11 => |w| blk: {
                const g: usize = w.K >> 8;
                const blk0: usize = r0 * g;
                break :blk .{
                    .lbf11 = .{
                        .sm = w.sm.at(blk0 * 256),
                        .bp = w.bp.at(blk0 * 96),
                        .esc_off = w.esc_off.at(blk0 * 4),
                        .esc = w.esc,
                        .e_base = w.e_base,
                        .N = n_rows,
                        .K = w.K,
                    },
                };
            },
            .exl3 => unreachable,
            .sioq => |w| blk: {
                const row_bytes: usize = @as(usize, w.K >> 2) * 3;
                const blk_bytes: usize = @as(usize, w.K >> 7) * 2;
                std.debug.assert(w.kind == .hi6_g128 or row0 == 0);
                break :blk .{
                    .sioq = .{
                        .kind = w.kind,
                        .use_rot = w.use_rot,
                        .rot_ptr = w.rot_ptr,
                        .data_ptr = w.data_ptr + r0 * row_bytes,
                        .scale_ptr = if (w.kind == .hi6_g128) w.scale_ptr + r0 * blk_bytes else w.scale_ptr,
                        .N = n_rows,
                        .K = w.K,
                    },
                };
            },
        };
    }
};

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
    flags: u32 = 0,
    ww: [3]f32 = .{ 0, 0, 0 },
    rt: [3]f32 = .{ 0, 0, 0 },
    f1: [3]f32 = .{ 0, 0, 0 },
    f2: [3]f32 = .{ 0, 0, 0 },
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
};

pub const AdaptiveArgs = extern struct {
    topk: u32,
    min_keep: u32,
    cover: f32,
};

pub const DenseArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    clamp_scale: f32 = 0.0,
};

pub const GateDownArgs = extern struct {
    K: u32,
    N_gate: u32,
    N_down: u32,
    rows: u32,
};

pub const seg_commit: u32 = 1;
pub const seg_tree: u32 = 2;
pub const chain_keep_path: u64 = 0xFEDCBA9876543210;

pub const GdpSeg = extern struct {
    first: u32,
    rows: u32,
    kept: u32,
    flags: u32,
    slot: u32,
    pad: u32 = 0,
    keep_path: u64 = chain_keep_path,
    parent_nibbles: u64 = 0,
    save_nibbles: u64 = 0xFFFFFFFFFFFFFFFF,
};

pub const PutWords = extern struct {
    w: [96]u32,
};

pub const GdpArgs = extern struct {
    log_rows: u32,
    eps: f32,
    h_num: u32 = 24,
};

pub const GdpState = extern struct {
    S: u64,
    conv: u64,
    log_g: u64,
    log_k: u64,
    log_u: u64,
    log_x: u64,
    tree_S: u64 = 0,
    tree_conv: u64 = 0,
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
    pad_h: u32 = 0,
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
    anc_mask: u32 = 0,
    base_pos: u32 = 0,
};

pub const DraftTop4Out = extern struct {
    ids: [4]u32,
    probs: [4]f32,
};

pub const DsaArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32,
    use_sparse: u32,
    splits: u32,
    qkv_stride: u32 = 4608,
    has_ix: u32 = 0,
    row_base: u32 = 0,
    n_heads: u32 = 16,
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

pub const PlanBucketArgs = extern struct {
    pairs: u32,
    experts: u32,
    I: u32,
    L: u32,
    b_stride: u32,
    verify_mode: u32 = 0,
};

pub const XpArgs = extern struct {
    K: u32,
    N: u32,
    topk: u32,
    rows: u32,
    clamp_scale: f32,
};
