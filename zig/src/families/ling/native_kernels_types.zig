//! ABI argument structs and layout constants for lossless Ling Metal kernels.
const std = @import("std");
const mtl = @import("metal");

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(r: Ref, delta: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + delta };
    }
};

pub fn addr(r: Ref) u64 {
    return r.buf.gpuAddress() + r.off;
}

pub const RowsArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    w_stride: u32 = 0,
    ls: u32 = 8,
    slice0: u32 = 0,
    beta: f32 = 0,
    lin: f32 = 0,
};

pub const NormArgs = extern struct { D: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const ProjArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldy: u32, col_off: u32, limit: f32 = 0, pad: u32 = 0 };
pub const Bf16NaxArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32 = 0, limit: f32 = 0, pad0: u32 = 0, pad1: u32 = 0 };
pub const KdaArgs = extern struct { heads: u32, head0: u32, proj_stride: u32, gate_stride: u32, out_stride: u32, log_rows: u32, lower_bound: f32, eps: f32 };
pub const KdaSeg = extern struct { first: u32, rows: u32, kept: u32, flags: u32, slot: u32 };
pub const KdaState = extern struct { S: u64, conv: u64, log_a: u64, log_k: u64, log_u: u64, log_x: u64 };
pub const KdaWeights = extern struct { conv_q: u64, conv_k: u64, conv_v: u64, A_log: u64, dt_bias: u64, o_norm: u64 };

pub const KdaChunkArgs = extern struct {
    heads: u32,
    head0: u32,
    rows: u32,
    nc: u32,
    proj_stride: u32,
    gate_stride: u32,
    out_stride: u32,
    lower_bound: f32,
    eps: f32,
    pad0: u32 = 0,
    off_qhi: u64,
    off_khi: u64,
    off_klo: u64,
    off_vb: u64,
    off_beta: u64,
    off_w: u64,
    off_u: u64,
    off_m: u64,
    off_emid: u64,
    off_o: u64,
};

comptime {
    std.debug.assert(@offsetOf(KdaChunkArgs, "heads") == 0);
    std.debug.assert(@offsetOf(KdaChunkArgs, "head0") == 4);
    std.debug.assert(@offsetOf(KdaChunkArgs, "rows") == 8);
    std.debug.assert(@offsetOf(KdaChunkArgs, "nc") == 12);
    std.debug.assert(@offsetOf(KdaChunkArgs, "proj_stride") == 16);
    std.debug.assert(@offsetOf(KdaChunkArgs, "gate_stride") == 20);
    std.debug.assert(@offsetOf(KdaChunkArgs, "out_stride") == 24);
    std.debug.assert(@offsetOf(KdaChunkArgs, "lower_bound") == 28);
    std.debug.assert(@offsetOf(KdaChunkArgs, "eps") == 32);
    std.debug.assert(@offsetOf(KdaChunkArgs, "pad0") == 36);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_qhi") == 40);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_khi") == 48);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_klo") == 56);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_vb") == 64);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_beta") == 72);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_w") == 80);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_u") == 88);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_m") == 96);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_emid") == 104);
    std.debug.assert(@offsetOf(KdaChunkArgs, "off_o") == 112);
    std.debug.assert(@sizeOf(KdaChunkArgs) == 120);
}

pub const MlaRow = extern struct { slot: u32, pos: u32 };
pub const MlaArgs = extern struct { cache: u64, slot_keys: u32, heads: u32, head0: u32, rows: u32, q_stride: u32, kv_stride: u32, gate_stride: u32, out_stride: u32, eps: f32, scale: f32 };
pub const CsaSeg = extern struct { first: u32, rows: u32, slot: u32, pad: u32 = 0 };

pub const CsaArgs = extern struct {
    mla_cache: u64,
    idx_k_cache: u64,
    idx_raw_k: u64,
    idx_raw_g: u64,
    idx_raw_cs: u64,
    slot_keys: u32,
    max_blocks: u32,
    rows: u32,
    ratio: u32,
    budget: u32,
    idx_heads: u32,
    idx_dim: u32,
    heads: u32,
    q_stride: u32,
    max_scored_blocks: u32,
    k_norm_layernorm: u32,
    weighted_pooling: u32,
    k_norm_eps: f32,
    mla_scale: f32,
};

pub const Fp8ExpertDesc = extern struct {
    gate_w: u64,
    gate_s: u64,
    up_w: u64,
    up_s: u64,
    down_w: u64,
    down_s: u64,
};

pub const Fp8MoeArgs = extern struct {
    rows: u32,
    hidden: u32,
    inter: u32,
    num_experts: u32,
    expert_lo: u32,
    expert_hi: u32,
    top_k: u32,
    has_shared: u32,
    limit: f32,
    pad: u32 = 0,
};

pub const Fp8Tile = extern struct { expert: u32, first: u32, count: u32, pad: u32 = 0 };
pub const LingRouteArgs = extern struct { rows: i32, ne: i32, topk: i32, ng: i32, keep: i32, scale: f32 };
pub const Fp8DequantArgs = extern struct { rows: u32, cols: u32, scale_cols: u32 };
pub const Bf16ExpertDesc = extern struct { gate: u64, up: u64, down: u64 };
pub const Bf16MoeArgs = extern struct { rows: u32, hidden: u32, inter: u32, num_experts: u32, top_k: u32, has_shared: u32, limit: f32 };

pub const Fp8Scratch = struct {
    tiles: Ref,
    members: Ref,
    tile_count: Ref,
    slot_out: Ref,
};

pub const seg_commit: u32 = 1;
pub const mla_splits: u32 = 16;
pub const mla_splits_v2: u32 = 64;
pub const row_blocks = [_]u32{ 1, 2, 4, 8 };
pub const mma_rows: u32 = 16;

pub fn partFloats(rows_n: u32) usize {
    return @as(usize, 8) * @as(usize, rows_n) * 16384;
}

pub fn rowBlock(rows_n: u32) usize {
    for (row_blocks, 0..) |rb, i| if (rows_n <= rb) return i;
    return row_blocks.len - 1;
}

pub fn projRowSlot(rows_n: u32) usize {
    if (rows_n <= 1) return 0;
    if (rows_n <= 2) return 1;
    if (rows_n <= 4) return 2;
    if (rows_n <= 8) return 3;
    return 4;
}

pub fn validFp8MoeArgs(a: Fp8MoeArgs) bool {
    if (a.rows == 0 or a.top_k == 0 or a.hidden == 0 or a.inter == 0) return false;
    if ((a.hidden & 127) != 0 or (a.inter & 127) != 0) return false;
    if (a.expert_hi < a.expert_lo or a.expert_hi > a.num_experts) return false;
    if (a.expert_hi - a.expert_lo > 512) return false;
    return true;
}

pub fn validRdmaSplit(is_fp8: bool, expert_split: u32, experts: u32) bool {
    if (!is_fp8) return false;
    if (experts < 2 or expert_split == 0 or expert_split >= experts) return false;
    if (expert_split > 512 or experts - expert_split > 512) return false;
    return true;
}

pub fn kdaChunkLayout(rows_n: u32, heads: u32) struct { args_base: KdaChunkArgs, total_bytes: usize } {
    const nc: u32 = (rows_n + 15) / 16;
    const r_pad: usize = @as(usize, nc) * 16;
    const f32_b = std.mem.alignForward(usize, @as(usize, heads) * r_pad * 128 * 4, 16);
    const beta_b = std.mem.alignForward(usize, @as(usize, heads) * r_pad * 4, 16);
    const m_b = std.mem.alignForward(usize, @as(usize, heads) * nc * 16 * 16 * 4, 16);
    const emid_b = std.mem.alignForward(usize, @as(usize, heads) * nc * 128 * 4, 16);
    const off_qhi: usize = 0;
    const off_klo: usize = off_qhi + f32_b;
    const off_w: usize = off_klo + f32_b;
    const off_u: usize = off_w + f32_b;
    const off_m: usize = off_u + f32_b;
    const off_emid: usize = off_m + m_b;
    const off_khi: usize = off_emid + emid_b;
    const off_vb: usize = off_khi + f32_b;
    const off_beta: usize = off_vb + f32_b;
    const off_o: usize = off_khi;
    const total = off_beta + beta_b;
    return .{
        .args_base = .{
            .heads = heads,
            .head0 = 0,
            .rows = rows_n,
            .nc = nc,
            .proj_stride = 0,
            .gate_stride = 0,
            .out_stride = 0,
            .lower_bound = 0,
            .eps = 0,
            .off_qhi = off_qhi,
            .off_khi = off_khi,
            .off_klo = off_klo,
            .off_vb = off_vb,
            .off_beta = off_beta,
            .off_w = off_w,
            .off_u = off_u,
            .off_m = off_m,
            .off_emid = off_emid,
            .off_o = off_o,
        },
        .total_bytes = total,
    };
}

test "fp8Moe host validation refuses malformed shapes and expert ranges" {
    const t = std.testing;
    const ok = Fp8MoeArgs{ .rows = 8, .hidden = 4096, .inter = 1280, .num_experts = 512, .expert_lo = 0, .expert_hi = 256, .top_k = 8, .has_shared = 1, .limit = 10.0 };
    try t.expect(validFp8MoeArgs(ok));
    var bad = ok;
    bad.rows = 0;
    try t.expect(!validFp8MoeArgs(bad));
    bad = ok;
    bad.hidden = 4090;
    try t.expect(!validFp8MoeArgs(bad));
    bad = ok;
    bad.inter = 1200;
    try t.expect(!validFp8MoeArgs(bad));
    bad = ok;
    bad.expert_lo = 300;
    bad.expert_hi = 256;
    try t.expect(!validFp8MoeArgs(bad));
    bad = ok;
    bad.expert_hi = 513;
    try t.expect(!validFp8MoeArgs(bad));
    bad = ok;
    bad.top_k = 0;
    try t.expect(!validFp8MoeArgs(bad));
    const lay = kdaChunkLayout(64, 64);
    try t.expectEqual(@as(u32, 4), lay.args_base.nc);
    try t.expect(lay.total_bytes > lay.args_base.off_beta);
    try t.expectEqual(@as(usize, 28), @offsetOf(KdaChunkArgs, "lower_bound"));
    try t.expectEqual(@as(usize, 32), @offsetOf(KdaChunkArgs, "eps"));
    try t.expectEqual(@as(usize, 36), @offsetOf(KdaChunkArgs, "pad0"));
    try t.expectEqual(@as(usize, 40), @offsetOf(KdaChunkArgs, "off_qhi"));
    try t.expectEqual(@as(usize, 120), @sizeOf(KdaChunkArgs));
    try t.expect(validRdmaSplit(true, 256, 512));
    try t.expect(!validRdmaSplit(false, 256, 512));
    try t.expect(!validRdmaSplit(true, 0, 512));
    try t.expect(!validRdmaSplit(true, 512, 512));
    try t.expect(!validRdmaSplit(true, 256, 256));
    try t.expect(!validRdmaSplit(true, 256, 128));
    try t.expect(!validRdmaSplit(true, 1, 1));
    try t.expect(validRdmaSplit(true, 128, 256));
}
