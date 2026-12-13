//! Separate prefill and verification GDN workspace layouts and MoE scratch sizing.
const owner = @import("model.zig");

pub const moe_bucket_max_experts: usize = 512;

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

pub fn moeScratch(c: owner.ModelConfig, max_rows: u32) MoeScratchBytes {
    const is_nem = (c.arch == .nemotron_h);
    const is_ergo = (c.arch == .ergo);
    const has_moe_any = is_nem or is_ergo or (c.moe_style == .swiglu_softmax);
    const rows: usize = @as(usize, max_rows);
    const max_slots: usize = if (has_moe_any) rows * c.num_experts_per_tok else 0;
    const max_sums_stride: usize = ((max_slots + 15) / 16) * 16;
    const max_g: usize = @max(c.hidden_size, c.moe_intermediate_size) / 64;
    const has_shared_out = (c.moe_style == .swiglu_softmax or is_ergo) and c.has_shared_expert;
    return .{
        .logits = @max(@as(usize, 256), if (has_moe_any) rows * c.n_routed_experts * 4 else 0),
        .inds = @max(@as(usize, 256), max_slots * 4),
        .weights = @max(@as(usize, 256), max_slots * 4),
        .act = @max(@as(usize, 256), max_slots * c.moe_intermediate_size * 2),
        .out = @max(@as(usize, 256), max_slots * c.hidden_size * 2),
        .offsets = @max(@as(usize, 256), if (has_moe_any) c.n_routed_experts * 4 else 0),
        .counts = @max(@as(usize, 256), if (has_moe_any) c.n_routed_experts * 4 else 0),
        .buckets = @max(@as(usize, 256), max_slots * 4),
        .x = @max(@as(usize, 256), max_slots * c.hidden_size * 2),
        .sums = @max(@as(usize, 256), max_g * max_sums_stride * 4),
        .shared_gate = @max(@as(usize, 256), rows * 4),
        .shared_out = @max(@as(usize, 256), if (has_shared_out) rows * c.hidden_size * 2 else 0),
    };
}

pub fn gdn(c: owner.ModelConfig, rows: u32) owner.GdnVerifyLayout {
    var off: usize = 0;
    const q = off;
    off += owner.align256(@as(usize, rows) * c.gdnKeyDim() * 2);
    const k = off;
    off += owner.align256(@as(usize, rows) * c.gdnKeyDim() * 2);
    const v = off;
    off += owner.align256(@as(usize, rows) * c.gdnValDim() * 2);
    const decay = off;
    off += owner.align256(@as(usize, rows) * c.gdn_v_heads * 4);
    const mix = off;
    off += owner.align256(@as(usize, rows) * c.gdn_v_heads * 2);
    const qkv = off;
    off += owner.align256(@as(usize, rows) * c.gdnQkvDim() * 2);
    const corr = off;
    off += owner.align256(@as(usize, rows) * c.gdnValDim() * 4);
    return .{ .q_off = q, .k_off = k, .v_off = v, .decay_off = decay, .mix_off = mix, .qkv_off = qkv, .corr_off = corr, .layer_stride = off };
}
