//! ABI argument structs, layout assertions, and host-side refusal guards for lossless Ling Metal kernels.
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
pub const BikdaWeights = extern struct {
    conv_q: u64,
    conv_k: u64,
    conv_v: u64,
    conv_q_r: u64,
    conv_k_r: u64,
    conv_v_r: u64,
    A_log: u64,
    dt_bias: u64,
    o_norm: u64,
};
pub const Llada3ShortlistArgs = extern struct { rows: u32, vocab: u32, row_offset: u32, pad: u32 = 0 };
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
    ep_mid: u32 = 0,
};

comptime {
    std.debug.assert(@offsetOf(Fp8MoeArgs, "rows") == 0);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "hidden") == 4);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "inter") == 8);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "num_experts") == 12);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "expert_lo") == 16);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "expert_hi") == 20);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "top_k") == 24);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "has_shared") == 28);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "limit") == 32);
    std.debug.assert(@offsetOf(Fp8MoeArgs, "ep_mid") == 36);
    std.debug.assert(@sizeOf(Fp8MoeArgs) == 40);
}

pub const Fp8Tile = extern struct { expert: u32, first: u32, count: u32, pad: u32 = 0 };
pub const LingRouteArgs = extern struct { rows: i32, ne: i32, topk: i32, ng: i32, keep: i32, scale: f32 };
pub const VocabMaskArgs = extern struct { rows: u32, vocab: u32, valid_vocab: u32, mask_token: u32 };
pub const Fp8DequantArgs = extern struct { rows: u32, cols: u32, scale_cols: u32 };

comptime {
    std.debug.assert(@sizeOf(VocabMaskArgs) == 16);
    std.debug.assert(@sizeOf(BikdaWeights) == 72);
    std.debug.assert(@sizeOf(Llada3ShortlistArgs) == 16);
}

/// Number of masked logit entries per row for `VocabMaskArgs`, or 0 on invalid/no-op bounds.
pub fn vocabMaskCount(a: VocabMaskArgs) u32 {
    if (a.rows == 0 or a.vocab == 0 or a.valid_vocab > a.vocab) return 0;
    const tail = a.vocab - a.valid_vocab;
    const has_mask: u32 = if (a.mask_token < a.vocab) 1 else 0;
    return tail + has_mask;
}

test "vocabMaskCount returns tail + mask_token count and 0 on invalid or no-op bounds" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 6), vocabMaskCount(.{ .rows = 1, .vocab = 157184, .valid_vocab = 157179, .mask_token = 156894 }));
    try t.expectEqual(@as(u32, 5), vocabMaskCount(.{ .rows = 2, .vocab = 157184, .valid_vocab = 157179, .mask_token = std.math.maxInt(u32) }));
    try t.expectEqual(@as(u32, 1), vocabMaskCount(.{ .rows = 1, .vocab = 157184, .valid_vocab = 157184, .mask_token = 156894 }));
    try t.expectEqual(@as(u32, 0), vocabMaskCount(.{ .rows = 0, .vocab = 157184, .valid_vocab = 157179, .mask_token = 156894 }));
    try t.expectEqual(@as(u32, 0), vocabMaskCount(.{ .rows = 1, .vocab = 157184, .valid_vocab = 157185, .mask_token = 156894 }));
    try t.expectEqual(@as(u32, 0), vocabMaskCount(.{ .rows = 1, .vocab = 157184, .valid_vocab = 157184, .mask_token = 157184 }));
}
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
pub const row_blocks = [_]u32{ 1, 2, 4, 8 };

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

pub fn validBf16NaxMoeArgs(a: Bf16MoeArgs) bool {
    if (a.rows == 0 or a.top_k == 0 or a.hidden == 0 or a.inter == 0) return false;
    if ((a.hidden & 63) != 0 or (a.inter & 63) != 0) return false;
    if (a.num_experts == 0 or a.num_experts > 512) return false;
    return true;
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
    if (experts < 2 or expert_split != experts / 2) return false;
    if (expert_split == 0 or expert_split > 512 or experts - expert_split > 512) return false;
    return true;
}

/// Validate Rank-1 worker range `[expert_lo, expert_hi)` matches the half split `[experts/2, experts)`.
pub fn validWorkerRange(is_fp8: bool, expert_lo: u32, expert_hi: u32, experts: u32) bool {
    return validRdmaSplit(is_fp8, expert_lo, experts) and expert_hi == experts;
}

/// Exact FP32 reference for split-invariant MoE combine: bfloat(shared + (lo_sum + hi_sum)).
pub fn epCombineBitExact(terms: []const f32, experts: []const u32, shared: f32, mid: u32, split: ?u32) u16 {
    var lo: f32 = 0.0;
    var hi: f32 = 0.0;
    const cut = split orelse mid;
    for (terms, experts) |term, ex| {
        if (ex < cut) lo += term else hi += term;
    }
    const total: f32 = shared + (lo + hi);
    return f32ToBf16Rn(total);
}

fn f32ToBf16Rn(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF + lsb)) >> 16);
}

test "fp8Moe host validation and ABI layout" {
    const t = std.testing;
    const ok = Fp8MoeArgs{ .rows = 8, .hidden = 4096, .inter = 1280, .num_experts = 512, .expert_lo = 0, .expert_hi = 256, .top_k = 8, .has_shared = 1, .limit = 10.0, .ep_mid = 256 };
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
    try t.expectEqual(@as(usize, 32), @offsetOf(Fp8MoeArgs, "limit"));
    try t.expectEqual(@as(usize, 36), @offsetOf(Fp8MoeArgs, "ep_mid"));
    try t.expectEqual(@as(usize, 40), @sizeOf(Fp8MoeArgs));
    try t.expect(validRdmaSplit(true, 256, 512));
    try t.expect(!validRdmaSplit(false, 256, 512));
    try t.expect(!validRdmaSplit(true, 0, 512));
    try t.expect(!validRdmaSplit(true, 200, 512));
    try t.expect(!validRdmaSplit(true, 255, 512));
    try t.expect(!validRdmaSplit(true, 257, 512));
    try t.expect(!validRdmaSplit(true, 512, 512));
    try t.expect(!validRdmaSplit(true, 256, 256));
    try t.expect(!validRdmaSplit(true, 256, 128));
    try t.expect(!validRdmaSplit(true, 1, 1));
    try t.expect(validRdmaSplit(true, 128, 256));
    try t.expect(!validRdmaSplit(true, 100, 256));
    try t.expect(validWorkerRange(true, 256, 512, 512));
    try t.expect(validWorkerRange(true, 128, 256, 256));
    try t.expect(!validWorkerRange(false, 256, 512, 512));
    try t.expect(!validWorkerRange(true, 200, 512, 512));
    try t.expect(!validWorkerRange(true, 256, 500, 512));
}

test "EP=2 FP32 combine matches single-node bit-for-bit across interleaved experts" {
    const t = std.testing;
    const experts = [_]u32{ 310, 12, 499, 100, 256, 0, 511, 255 };
    const terms = [_]f32{ 1.2345e-3, -4.5678e-2, 9.8765e-4, 2.3456e-1, -7.6543e-3, 5.4321e-4, 3.1415e-2, -1.6180e-3 };
    const shared: f32 = 0.0625;
    const single = epCombineBitExact(&terms, &experts, shared, 256, null);
    var lo_rank0: f32 = 0.0;
    var hi_rank1: f32 = 0.0;
    for (terms, experts) |term, ex| {
        if (ex < 256) lo_rank0 += term else hi_rank1 += term;
    }
    const ep2 = f32ToBf16Rn(shared + (lo_rank0 + hi_rank1));
    try t.expectEqual(single, ep2);

    // Non-half split (200) shifts BF16 rounding vs half split (256), which is why only experts/2 is admitted.
    const ce_experts = [_]u32{ 166, 179, 59, 219, 496, 49, 51, 356 };
    const ce_terms = [_]f32{ -0x1.d9c40cp-33, -0x1.1101bap-25, -0x1.0151a8p-31, 0x1.681538p-29, -0x1.309018p-30, 0x1.096132p-28, 0x1.d0f6aep-32, 0x1.000174p-8 };
    const single_256 = epCombineBitExact(&ce_terms, &ce_experts, 1.0, 256, null);
    const ep_256 = epCombineBitExact(&ce_terms, &ce_experts, 1.0, 256, 256);
    const ep_200 = epCombineBitExact(&ce_terms, &ce_experts, 1.0, 256, 200);
    try t.expectEqual(@as(u16, 0x3f81), single_256);
    try t.expectEqual(single_256, ep_256);
    try t.expect(ep_200 != single_256);
    try t.expect(!validRdmaSplit(true, 200, 512));
}
