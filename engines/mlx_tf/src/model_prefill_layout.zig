//! Separate prefill and verification GDN workspace layouts and MoE scratch sizing.
const std = @import("std");
const owner = @import("model.zig");
const w_mod = @import("weights.zig");

pub const moe_bucket_max_experts: usize = 512;

pub const LayoutError = error{LayoutOverflow};

pub const SharedMoeExtent = struct {
    has_shared: bool,
    inter: usize,
};

pub const MoeScratchBytes = struct {
    logits: usize,
    inds: usize,
    weights: usize,
    act: usize,
    out: usize,
    offsets: usize,
    counts: usize,
    buckets: usize,
    x: usize,
    sums: usize,
    shared_gate: usize,
    shared_out: usize,
};

fn addChecked(a: usize, b: usize) LayoutError!usize {
    return std.math.add(usize, a, b) catch error.LayoutOverflow;
}

fn mulChecked(a: usize, b: usize) LayoutError!usize {
    return std.math.mul(usize, a, b) catch error.LayoutOverflow;
}

fn mul3Checked(a: usize, b: usize, c: usize) LayoutError!usize {
    return mulChecked(try mulChecked(a, b), c);
}

/// Aligns `n` up to a 256-byte boundary or returns `LayoutOverflow` when `n + 255` would wrap `usize`.
pub fn align256Checked(n: usize) LayoutError!usize {
    const bumped = try addChecked(n, 255);
    return bumped & ~@as(usize, 255);
}

/// Ceiling division `ceil(dim / 64)` without overflowing `dim + 63` near `maxInt(usize)`.
pub fn groupsForDim(dim: usize) usize {
    if (dim == 0) return 0;
    return (dim - 1) / 64 + 1;
}

pub fn sharedMoeExtent(c: owner.ModelConfig, layers: []const w_mod.LayerWeights) SharedMoeExtent {
    var has_shared = c.has_shared_expert;
    var inter: usize = c.moe_shared_intermediate_size;
    if (c.moe_style == .swiglu_softmax) {
        for (layers) |lw| {
            if (!lw.is_moe or !lw.swiglu_moe.has_shared) continue;
            has_shared = true;
            inter = @max(inter, @as(usize, lw.swiglu_moe.shared_gate_up.rowsOut() / 2));
        }
    }
    return .{ .has_shared = has_shared, .inter = inter };
}

/// Computes MoE scratch byte sizes identically to `moeScratchWithShared`, refusing any `usize` overflow.
pub fn moeScratchWithSharedChecked(c: owner.ModelConfig, max_rows: u32, has_shared: bool) LayoutError!MoeScratchBytes {
    const is_nem = (c.arch == .nemotron_h);
    const is_ergo = (c.arch == .ergo);
    const has_moe_any = is_nem or is_ergo or (c.moe_style == .swiglu_softmax);
    const rows: usize = @as(usize, max_rows);
    const max_slots: usize = if (has_moe_any) try mulChecked(rows, c.num_experts_per_tok) else 0;
    const max_sums_stride: usize = if (max_slots == 0) 0 else try mulChecked((max_slots - 1) / 16 + 1, 16);
    const max_g: usize = groupsForDim(@max(c.hidden_size, c.moe_intermediate_size));
    const has_shared_out = (c.moe_style == .swiglu_softmax or is_ergo) and has_shared;
    return .{
        .logits = @max(@as(usize, 256), if (has_moe_any) try mul3Checked(rows, c.n_routed_experts, 4) else 0),
        .inds = @max(@as(usize, 256), try mulChecked(max_slots, 4)),
        .weights = @max(@as(usize, 256), try mulChecked(max_slots, 4)),
        .act = @max(@as(usize, 256), try mul3Checked(max_slots, c.moe_intermediate_size, 2)),
        .out = @max(@as(usize, 256), try mul3Checked(max_slots, c.hidden_size, 2)),
        .offsets = @max(@as(usize, 256), if (has_moe_any) try mulChecked(c.n_routed_experts, 4) else 0),
        .counts = @max(@as(usize, 256), if (has_moe_any) try mulChecked(c.n_routed_experts, 4) else 0),
        .buckets = @max(@as(usize, 256), try mulChecked(max_slots, 4)),
        .x = @max(@as(usize, 256), try mul3Checked(max_slots, c.hidden_size, 2)),
        .sums = @max(@as(usize, 256), try mul3Checked(max_g, max_sums_stride, 4)),
        .shared_gate = @max(@as(usize, 256), try mulChecked(rows, 4)),
        .shared_out = @max(@as(usize, 256), if (has_shared_out) try mul3Checked(rows, c.hidden_size, 2) else 0),
    };
}

pub fn moeScratchWithShared(c: owner.ModelConfig, max_rows: u32, has_shared: bool) MoeScratchBytes {
    return moeScratchWithSharedChecked(c, max_rows, has_shared) catch unreachable;
}

pub fn moeScratchChecked(c: owner.ModelConfig, max_rows: u32) LayoutError!MoeScratchBytes {
    return moeScratchWithSharedChecked(c, max_rows, c.has_shared_expert);
}

pub fn moeScratch(c: owner.ModelConfig, max_rows: u32) MoeScratchBytes {
    return moeScratchWithShared(c, max_rows, c.has_shared_expert);
}

pub fn moeScratchForLayersChecked(
    c: owner.ModelConfig,
    max_rows: u32,
    layers: []const w_mod.LayerWeights,
) LayoutError!MoeScratchBytes {
    const shared = sharedMoeExtent(c, layers);
    return moeScratchWithSharedChecked(c, max_rows, shared.has_shared);
}

pub fn moeScratchForLayers(c: owner.ModelConfig, max_rows: u32, layers: []const w_mod.LayerWeights) MoeScratchBytes {
    const shared = sharedMoeExtent(c, layers);
    return moeScratchWithShared(c, max_rows, shared.has_shared);
}

/// Computes GDN verify/prefill workspace offsets identically to `gdn`, refusing any `usize` overflow.
pub fn gdnChecked(c: owner.ModelConfig, rows: u32) (LayoutError || error{UnsupportedGdnGeometry})!owner.GdnVerifyLayout {
    const r: usize = @as(usize, rows);
    const key_dim = try mulChecked(c.gdn_k_heads, c.gdn_k_dim);
    const val_dim = try mulChecked(c.gdn_v_heads, c.gdn_v_dim);
    const qkv_dim = try addChecked(try mulChecked(2, key_dim), val_dim);

    var off: usize = 0;
    const q = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, key_dim, 2)));
    const k = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, key_dim, 2)));
    const v = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, val_dim, 2)));
    const decay = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, c.gdn_v_heads, 4)));
    const mix = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, c.gdn_v_heads, 2)));
    const qkv = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, qkv_dim, 2)));
    const corr = off;
    off = try addChecked(off, try align256Checked(try mul3Checked(r, val_dim, 4)));
    // gdn_ops.metal hard-codes 128-wide K and V heads and reads value head h's key head as h / (nv / nk).
    if (c.gdn_k_heads != 0 or c.gdn_v_heads != 0) {
        if (c.gdn_k_dim != 128 or c.gdn_v_dim != 128 or c.gdn_k_heads == 0 or c.gdn_v_heads % c.gdn_k_heads != 0) return error.UnsupportedGdnGeometry;
    }
    return .{
        .q_off = q,
        .k_off = k,
        .v_off = v,
        .decay_off = decay,
        .mix_off = mix,
        .qkv_off = qkv,
        .corr_off = corr,
        .layer_stride = off,
    };
}

pub fn gdn(c: owner.ModelConfig, rows: u32) owner.GdnVerifyLayout {
    return gdnChecked(c, rows) catch unreachable;
}

fn testConfig() owner.ModelConfig {
    return .{
        .arch = .qwen35_hybrid,
        .hidden_size = 2048,
        .intermediate_size = 6144,
        .num_layers = 4,
        .vocab_size = 32000,
        .num_heads = 16,
        .num_kv_heads = 4,
        .head_dim = 128,
        .gdn_k_heads = 16,
        .gdn_v_heads = 32,
        .gdn_k_dim = 128,
        .gdn_v_dim = 128,
        .moe_style = .swiglu_softmax,
        .n_routed_experts = 128,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .has_shared_expert = true,
        .rms_eps = 1e-6,
        .rope_dims = 32,
        .rope_theta = 1_000_000.0,
    };
}

pub const KvScratchBytes = struct {
    kv_layer_stride: usize,
    kv_cache_bytes: usize,
    attn_q_bytes: usize,
    partial_acc_bytes: usize,
    partial_ml_bytes: usize,
    kv_tmp_bytes: usize,
    ergo_local_ring_size: u32,
    ergo_local_kv_stride: usize,
};

/// Computes checked KV cache and O(1) tiled FlashAttention scratch sizes, refusing zero context or usize overflow.
pub fn kvScratchChecked(
    c: owner.ModelConfig,
    max_context: u32,
    max_rows: u32,
    verify_rows: u32,
    max_splits: u32,
) LayoutError!KvScratchBytes {
    if (max_context == 0 or max_rows == 0) return error.LayoutOverflow;
    const kv_width = c.maxKvWidth();
    const kv_stride = try align256Checked(try mul3Checked(@as(usize, max_context), kv_width, 2));
    const n_full = if (c.arch == .ergo) c.numErgoGlobalLayers() else c.numFullLayers();
    const kv_cache = @max(@as(usize, 256), try mulChecked(n_full, kv_stride));
    const attn_q = try mul3Checked(@as(usize, max_rows), c.maxAttnOutDim(), 2);
    const partial_acc = try mul3Checked(@as(usize, max_splits), c.maxAttnOutDim(), 4);
    const partial_ml = try mul3Checked(@as(usize, max_splits), c.num_heads, 8);
    const kv_tmp = try mul3Checked(@as(usize, verify_rows), kv_width, 2);
    var ergo_ring: u32 = 0;
    var ergo_stride: usize = 0;
    if (c.arch == .ergo) {
        const ring_usize = try addChecked(c.local_attention_window, @as(usize, max_rows));
        ergo_ring = std.math.cast(u32, ring_usize) orelse return error.LayoutOverflow;
        ergo_stride = try align256Checked(try mul3Checked(ring_usize, c.kvProjOut(), 2));
    }
    return .{
        .kv_layer_stride = kv_stride,
        .kv_cache_bytes = kv_cache,
        .attn_q_bytes = attn_q,
        .partial_acc_bytes = partial_acc,
        .partial_ml_bytes = partial_ml,
        .kv_tmp_bytes = kv_tmp,
        .ergo_local_ring_size = ergo_ring,
        .ergo_local_kv_stride = ergo_stride,
    };
}

/// Refuses empty or out-of-bounds KV slot writes before dispatching Metal attention/KV-store kernels.
pub fn checkForwardContext(pos: u32, rows: u32, max_context: u32) error{ContextLengthExceeded}!void {
    if (rows == 0 or @as(u64, pos) + @as(u64, rows) > @as(u64, max_context)) {
        return error.ContextLengthExceeded;
    }
}

test "prefill layout: groupsForDim and align256Checked stay exact across usize extremes" {
    const max_u = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(usize, 0), groupsForDim(0));
    try std.testing.expectEqual(@as(usize, 1), groupsForDim(1));
    try std.testing.expectEqual(@as(usize, 1), groupsForDim(64));
    try std.testing.expectEqual(@as(usize, 2), groupsForDim(65));
    try std.testing.expectEqual((max_u - 1) / 64 + 1, groupsForDim(max_u));
    try std.testing.expectEqual((max_u - 64) / 64 + 1, groupsForDim(max_u - 63));
    try std.testing.expectEqual(@as(usize, 0), try align256Checked(0));
    try std.testing.expectEqual(@as(usize, 256), try align256Checked(1));
    try std.testing.expectEqual(@as(usize, 256), try align256Checked(256));
    try std.testing.expectEqual(@as(usize, 512), try align256Checked(257));
    try std.testing.expectEqual(max_u - 255, try align256Checked(max_u - 255));
    try std.testing.expectError(error.LayoutOverflow, align256Checked(max_u - 254));
    try std.testing.expectError(error.LayoutOverflow, align256Checked(max_u));
}

test "prefill layout: checked MoE and GDN layouts match baseline and refuse overflows" {
    const max_u = std.math.maxInt(usize);
    const base = testConfig();
    try std.testing.expectEqual(moeScratch(base, 128), try moeScratchChecked(base, 128));
    try std.testing.expectEqual(gdn(base, 128), try gdnChecked(base, 128));

    var bad_slots = base;
    bad_slots.num_experts_per_tok = max_u;
    try std.testing.expectError(error.LayoutOverflow, moeScratchChecked(bad_slots, 2));

    var bad_logits = base;
    bad_logits.n_routed_experts = max_u / 4 + 1;
    try std.testing.expectError(error.LayoutOverflow, moeScratchChecked(bad_logits, 1));

    var bad_hidden = base;
    bad_hidden.hidden_size = max_u / 2 + 1;
    try std.testing.expectError(error.LayoutOverflow, moeScratchChecked(bad_hidden, 1));

    var bad_stride = base;
    bad_stride.num_experts_per_tok = max_u - 7;
    try std.testing.expectError(error.LayoutOverflow, moeScratchChecked(bad_stride, 1));

    var bad_gdn_k = base;
    bad_gdn_k.gdn_k_heads = max_u;
    bad_gdn_k.gdn_k_dim = 2;
    try std.testing.expectError(error.LayoutOverflow, gdnChecked(bad_gdn_k, 1));

    var bad_gdn_off = base;
    bad_gdn_off.gdn_k_heads = 1;
    bad_gdn_off.gdn_k_dim = max_u / 8;
    bad_gdn_off.gdn_v_heads = 1;
    bad_gdn_off.gdn_v_dim = max_u / 8;
    try std.testing.expectError(error.LayoutOverflow, gdnChecked(bad_gdn_off, 4));
}

test "prefill layout: GDN geometry the 128-wide kernels cannot index refuses" {
    const base = testConfig();
    try std.testing.expectEqual(gdn(base, 128), try gdnChecked(base, 128));
    var dense = base;
    dense.gdn_k_heads = 0;
    dense.gdn_v_heads = 0;
    dense.gdn_k_dim = 64;
    _ = try gdnChecked(dense, 128);
    inline for (.{ .{ "gdn_k_dim", 64 }, .{ "gdn_v_dim", 256 }, .{ "gdn_k_heads", 0 }, .{ "gdn_k_heads", 3 }, .{ "gdn_k_heads", 64 } }) |bad| {
        var cfg = base;
        @field(cfg, bad[0]) = bad[1];
        try std.testing.expectError(error.UnsupportedGdnGeometry, gdnChecked(cfg, 128));
    }
}
