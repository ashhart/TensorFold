//! The Flash Next CUDA geometry as one comptime `Shape`, the single source for the old per-file constants.

const std = @import("std");

pub const Shape = struct {
    /// `num_hidden_layers`
    layers: usize,
    /// `hidden_size`
    dims: usize,
    /// `hc_count`: streams a layer runs (the hyper-connection width is `streams * dims`).
    streams: usize,
    /// `hc_lowrank`
    low: usize,
    /// `vocab_size`
    vocab: usize,
    /// `num_experts`
    experts: usize,
    /// `moe_intermediate_size`
    moe_w: usize,
    /// `num_attention_heads`
    q_heads: usize,
    /// `num_key_value_heads`
    kv_heads: usize,
    /// `head_dim`
    head_dim: usize,
    /// `indexer_n_heads`
    index_heads: usize,
    /// `indexer_head_dim`
    index_dim: usize,
    /// A row's indexer keeps this many best blocks (of `index_ratio` keys each).
    index_top: usize,
    /// `indexer_compress_ratio`
    index_ratio: usize,
    /// `max_position_embeddings`
    window: usize,
    /// The PLE layer's index (`ple_layer_ids[0] - 1`).
    ple_layer: usize,
    /// `linear_num_key_heads`
    nk: usize,
    /// `linear_num_value_heads`
    nv: usize,
    /// `linear_key_head_dim`
    dk: usize,
    /// `linear_value_head_dim`
    dv: usize,
    /// `linear_conv_kernel_dim`
    taps: usize,
    /// `num_experts_per_tok`
    top_k: usize,
    /// `shared_expert_intermediate_size`
    shared: usize,
    /// `rms_norm_eps`, as the kernels take it (fp32).
    eps: f32,

    // derived widths, one value per checkpoint

    wide: usize, // `streams * dims`
    linear_n: usize, // linear-attention layers: `layer % 4 != 3`
    attn_n: usize, // full-attention layers: `layer % 4 == 3`
    slots: usize, // routed experts a row keeps, plus the shared expert: `top_k + 1`
    half: usize, // `head_dim / 8`: the rotated share (64 of 256) as pairs
    state_n: usize, // one layer's DeltaNet state: `nv * dv * dk`
    conv_dim: usize, // DeltaNet conv channels: `2 * nk * dk + nv * dv`
    proj_width: usize, // a DeltaNet projection row: `conv_dim + nv * dv + 2 * nv`
    value_dim: usize, // a DeltaNet output row: `nv * dv`
    groups: usize, // `value_dim / 32` (qmm.group)
    proj_n: usize, // an attention projection row: `(2q + 2kv) * head_dim + index_heads * index_dim + index_dim`
    out_k: usize, // an attention output row: `q_heads * head_dim`
    index_idw: usize, // a row's key list: `index_top * index_ratio + index_ratio`
    dense_keys: usize, // keys a dense row reads before selection: `(index_top + 1) * index_ratio - 1`
    nch: usize, // attention chunks: 2,048 selected keys plus a tail, in 512-key chunks
    dense_nch: usize, // dense attention chunks: 2,051 keys in 512-key chunks
    block_bytes: usize, // one expert block's words × 4 (the block-FP8 128×128 tile)
    tile: usize, // expert tiling
    inj_stride: usize, // the block inject's per-row stride
    wts_stride: usize, // the learned weights' per-row stride
    ple_tail_n: usize, // n-gram tail rows
    hc_sk: usize, // the hyper-connection read-out's K slices
    out_sk: usize, // the output projection's K slices

    /// Asserts every derived field still follows its formula, so a hand-edited value fails to compile.
    pub fn verify(s: Shape) void {
        std.debug.assert(s.wide == s.streams * s.dims);
        std.debug.assert(s.linear_n == s.layers - s.layers / 4);
        std.debug.assert(s.attn_n == s.layers / 4);
        std.debug.assert(s.slots == s.top_k + 1);
        std.debug.assert(s.half == s.head_dim / 8);
        std.debug.assert(s.state_n == s.nv * s.dv * s.dk);
        std.debug.assert(s.conv_dim == 2 * s.nk * s.dk + s.nv * s.dv);
        std.debug.assert(s.proj_width == s.conv_dim + s.nv * s.dv + 2 * s.nv);
        std.debug.assert(s.value_dim == s.nv * s.dv);
        std.debug.assert(s.groups * 32 == s.value_dim);
        std.debug.assert(s.proj_n == (2 * s.q_heads + 2 * s.kv_heads) * s.head_dim + s.index_heads * s.index_dim + s.index_dim);
        std.debug.assert(s.out_k == s.q_heads * s.head_dim);
        std.debug.assert(s.index_idw == s.index_top * s.index_ratio + s.index_ratio);
        std.debug.assert(s.dense_keys == (s.index_top + 1) * s.index_ratio - 1);
    }
};

/// Flash Next 125B-A5B (`qwen4_exp`): today's constants, so a build that selects this set is bit-identical.
pub const flashnext: Shape = .{
    .layers = 48,
    .dims = 2560,
    .streams = 4,
    .low = 320,
    .vocab = 248320,
    .experts = 512,
    .moe_w = 640,
    .q_heads = 24,
    .kv_heads = 2,
    .head_dim = 256,
    .index_heads = 4,
    .index_dim = 128,
    .index_top = 512,
    .index_ratio = 4,
    .window = 262144,
    .ple_layer = 1,
    .nk = 16,
    .nv = 48,
    .dk = 128,
    .dv = 128,
    .taps = 4,
    .top_k = 10,
    .shared = 640,
    .eps = 1e-6,
    .wide = 10240,
    .linear_n = 36,
    .attn_n = 12,
    .slots = 11,
    .half = 32,
    .state_n = 786432,
    .conv_dim = 10240,
    .proj_width = 16480,
    .value_dim = 6144,
    .groups = 192,
    .proj_n = 13952,
    .out_k = 6144,
    .index_idw = 2052,
    .dense_keys = 2051,
    .nch = 5,
    .dense_nch = 3,
    .block_bytes = 640,
    .tile = 16,
    .inj_stride = 16,
    .wts_stride = 48,
    .ple_tail_n = 9,
    .hc_sk = 32,
    .out_sk = 8,
};

/// Qwen4-35B-A3B (`qwen4_moe`): descriptor, config admission and kernel images only; serving is not wired yet.
pub const qwen4_moe: Shape = .{
    .layers = 40,
    .dims = 2048,
    .streams = 4,
    .low = 256,
    .vocab = 248320,
    .experts = 256,
    .moe_w = 512,
    .q_heads = 16,
    .kv_heads = 2,
    .head_dim = 256,
    .index_heads = 4,
    .index_dim = 128,
    .index_top = 512,
    .index_ratio = 4,
    .window = 1048576,
    .ple_layer = 1,
    .nk = 16,
    .nv = 32,
    .dk = 128,
    .dv = 128,
    .taps = 4,
    .top_k = 8,
    .shared = 512,
    .eps = 1e-6,
    .wide = 8192,
    .linear_n = 30,
    .attn_n = 10,
    .slots = 9,
    .half = 32,
    .state_n = 524288,
    .conv_dim = 8192,
    .proj_width = 12352,
    .value_dim = 4096,
    .groups = 128,
    .proj_n = 9856,
    .out_k = 4096,
    .index_idw = 2052,
    .dense_keys = 2051,
    .nch = 5,
    .dense_nch = 3,
    .block_bytes = 640,
    .tile = 16,
    .inj_stride = 16,
    .wts_stride = 48,
    .ple_tail_n = 9,
    .hc_sk = 32,
    .out_sk = 8,
};

/// Every shape set with a descriptor and kernel images; only `flashnext` is served so far.
pub const supported = [_]Shape{ flashnext, qwen4_moe };

/// Which supported shape `hidden_size`, `num_hidden_layers` and `num_experts` name; null when none.
pub fn select(hidden: ?i64, layers: ?i64, experts: ?i64) ?Shape {
    for (supported) |s| {
        if (hidden == @as(i64, @intCast(s.dims)) and
            layers == @as(i64, @intCast(s.layers)) and
            experts == @as(i64, @intCast(s.experts))) return s;
    }
    return null;
}

/// Whether `s` is the shape of an official block-FP8 export (Qwen4-35B-A3B); the checkpoint's own tag still decides.
pub fn hasFp8Export(s: Shape) bool {
    return isQwen4Moe(s);
}

/// Whether `s` is the Qwen4-35B-A3B shape set (256 experts, 2048 hidden).
pub fn isQwen4Moe(s: Shape) bool {
    return s.experts == qwen4_moe.experts and s.dims == qwen4_moe.dims;
}

/// What the qwen4_moe shape serves: NVFP4, EXL3 or TFQ on 1 GPU, or ModelOpt NVFP4 at --tp 2/4 on sm_70.
pub fn qwen4MoeServes(format: bool, modelopt: bool, on_volta: bool, tp: usize, slide: bool, captured: bool) bool {
    if (!format or slide or captured) return false;
    if (tp == 1) return true;
    return modelopt and on_volta and (tp == 2 or tp == 4);
}

comptime {
    flashnext.verify();
    qwen4_moe.verify();
}

test "flashnext's derived widths follow their formulas" {
    const s = flashnext;
    s.verify();
    try std.testing.expectEqual(@as(usize, 2560), s.dims);
    try std.testing.expectEqual(@as(usize, 48), s.layers);
    try std.testing.expectEqual(@as(usize, 512), s.experts);
    try std.testing.expectEqual(@as(usize, 10), s.top_k);
    try std.testing.expectEqual(@as(usize, 640), s.shared);
    try std.testing.expectEqual(@as(usize, 11), s.slots);
    try std.testing.expectEqual(@as(usize, 48), s.nv);
    try std.testing.expectEqual(@as(usize, 16), s.nk);
    try std.testing.expectEqual(@as(usize, 786432), s.state_n);
}

test "qwen4_moe's derived widths follow their formulas and select() picks each set by its discriminators" {
    const s = qwen4_moe;
    s.verify();
    try std.testing.expectEqual(@as(usize, 2048), s.dims);
    try std.testing.expectEqual(@as(usize, 40), s.layers);
    try std.testing.expectEqual(@as(usize, 256), s.experts);
    try std.testing.expectEqual(@as(usize, 8), s.top_k);
    try std.testing.expectEqual(@as(usize, 512), s.shared);
    try std.testing.expectEqual(@as(usize, 9), s.slots);
    try std.testing.expectEqual(@as(usize, 32), s.nv);
    try std.testing.expectEqual(@as(usize, 16), s.nk);
    try std.testing.expectEqual(@as(usize, 524288), s.state_n);
    try std.testing.expectEqual(@as(?Shape, flashnext), select(2560, 48, 512));
    try std.testing.expectEqual(@as(?Shape, qwen4_moe), select(2048, 40, 256));
    try std.testing.expectEqual(@as(?Shape, null), select(2048, 48, 512));
    try std.testing.expectEqual(@as(?Shape, null), select(null, 40, 256));
}

test "hasFp8Export is true only for qwen4_moe" {
    try std.testing.expect(!hasFp8Export(flashnext));
    try std.testing.expect(hasFp8Export(qwen4_moe));
    try std.testing.expect(!isQwen4Moe(flashnext));
    try std.testing.expect(isQwen4Moe(qwen4_moe));
}

test "qwen4MoeServes admits ModelOpt NVFP4, EXL3 or TFQ on 1 GPU and ModelOpt NVFP4 at --tp 2/4 on sm_70" {
    try std.testing.expect(qwen4MoeServes(true, true, false, 1, false, false));
    try std.testing.expect(qwen4MoeServes(true, false, false, 1, false, false));
    try std.testing.expect(qwen4MoeServes(true, true, true, 1, false, false));
    try std.testing.expect(qwen4MoeServes(true, true, true, 2, false, false));
    try std.testing.expect(qwen4MoeServes(true, true, true, 4, false, false));
    try std.testing.expect(!qwen4MoeServes(true, true, true, 3, false, false));
    // EXL3, TFQ and non-Volta GPUs stay refused past --tp 1.
    try std.testing.expect(!qwen4MoeServes(true, false, true, 2, false, false));
    try std.testing.expect(!qwen4MoeServes(true, false, true, 4, false, false));
    try std.testing.expect(!qwen4MoeServes(true, true, false, 2, false, false));
    try std.testing.expect(!qwen4MoeServes(true, true, false, 4, false, false));
    try std.testing.expect(!qwen4MoeServes(true, false, false, 2, false, false));
    try std.testing.expect(!qwen4MoeServes(false, false, true, 1, false, false));
    try std.testing.expect(!qwen4MoeServes(true, true, true, 1, true, false));
    try std.testing.expect(!qwen4MoeServes(true, true, true, 1, false, true));
}
