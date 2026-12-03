//! MLA attention layers, with kv_b assembled from an MLX checkpoint split embed_q and unembed_out.
const weights = @import("weights.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const LinearWeight = weights.LinearWeight;
const MlaLayerWeights = weights.MlaLayerWeights;
const ModelConfig = weights.ModelConfig;
const PackContext = weights.PackContext;
const WeightArena = weights.WeightArena;
const dequantAffineElem = weights.dequantAffineElem;
const f32ToBf16 = weights.f32ToBf16;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const loadLinearLayer = weights.loadLinearLayer;
const loadNorm = weights.loadNorm;
const readScalarF32 = weights.readScalarF32;

pub fn assembleMlaKvBFromMlx(arena: *WeightArena, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !LinearWeight {
    var nb: [160]u8 = undefined;
    const eq_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.embed_q.weight");
    const eq_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.scales");
    const eq_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.biases");
    const uo_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.unembed_out.weight");
    const uo_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.scales");
    const uo_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.biases");

    const nh = c.num_heads;
    const kv_lora = c.kv_lora_rank;
    const qk_nope = c.qk_nope_head_dim;
    const v_dim = c.v_head_dim;
    const head_rows = qk_nope + v_dim;
    const kv_b_out = nh * head_rows;

    const dst = try arena.a.alloc(u16, std.math.mul(usize, kv_b_out, kv_lora) catch return error.ShapeMismatch);
    defer arena.a.free(dst);

    if (eq_s != null and eq_b != null) {
        const eq_u32 = eq_w.asSlice(u32);
        if (eq_s.?.rank == 0) return error.ShapeMismatch;
        const eq_groups = eq_s.?.shape[eq_s.?.rank - 1];
        if (eq_groups == 0 or eq_groups > qk_nope or qk_nope % eq_groups != 0) return error.ShapeMismatch;
        const eq_gs = qk_nope / eq_groups;
        const eq_words = eq_w.bytes.len / (nh * kv_lora * 4);
        const eq_bits = (eq_words * 32) / qk_nope;
        if (eq_bits == 0 or eq_bits >= 32) return error.ShapeMismatch;
        const eq_need = std.math.mul(usize, nh * kv_lora, eq_groups) catch return error.ShapeMismatch;
        if (eq_s.?.elemCount() < eq_need or eq_b.?.elemCount() < eq_need) return error.ShapeMismatch;
        for (0..nh) |h| {
            for (0..kv_lora) |r| {
                const row_idx = h * kv_lora + r;
                for (0..qk_nope) |col| {
                    const val = dequantAffineElem(eq_u32, eq_s.?, eq_b.?, row_idx, col, qk_nope, eq_bits, eq_gs);
                    dst[(h * head_rows + col) * kv_lora + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        const eq_need = std.math.mul(usize, nh * kv_lora, qk_nope) catch return error.ShapeMismatch;
        if (eq_w.elemCount() < eq_need) return error.ShapeMismatch;
        for (0..nh) |h| {
            for (0..kv_lora) |r| {
                const base = (h * kv_lora + r) * qk_nope;
                for (0..qk_nope) |col| {
                    dst[(h * head_rows + col) * kv_lora + r] = f32ToBf16(readScalarF32(eq_w, base + col));
                }
            }
        }
    }

    if (uo_s != null and uo_b != null) {
        const uo_u32 = uo_w.asSlice(u32);
        if (uo_s.?.rank == 0) return error.ShapeMismatch;
        const uo_groups = uo_s.?.shape[uo_s.?.rank - 1];
        if (uo_groups == 0 or uo_groups > kv_lora or kv_lora % uo_groups != 0) return error.ShapeMismatch;
        const uo_gs = kv_lora / uo_groups;
        const uo_words = uo_w.bytes.len / (nh * v_dim * 4);
        const uo_bits = (uo_words * 32) / kv_lora;
        if (uo_bits == 0 or uo_bits >= 32) return error.ShapeMismatch;
        const uo_need = std.math.mul(usize, nh * v_dim, uo_groups) catch return error.ShapeMismatch;
        if (uo_s.?.elemCount() < uo_need or uo_b.?.elemCount() < uo_need) return error.ShapeMismatch;
        for (0..nh) |h| {
            for (0..v_dim) |v| {
                const row_idx = h * v_dim + v;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    const val = dequantAffineElem(uo_u32, uo_s.?, uo_b.?, row_idx, r, kv_lora, uo_bits, uo_gs);
                    dst[dst_row + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        const uo_need = std.math.mul(usize, nh * v_dim, kv_lora) catch return error.ShapeMismatch;
        if (uo_w.elemCount() < uo_need) return error.ShapeMismatch;
        for (0..nh) |h| {
            for (0..v_dim) |v| {
                const base = (h * v_dim + v) * kv_lora;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    dst[dst_row + r] = f32ToBf16(readScalarF32(uo_w, base + r));
                }
            }
        }
    }

    return .{
        .kind = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(dst)),
        .n = @intCast(kv_b_out),
        .k = @intCast(kv_lora),
    };
}

pub fn loadMlaLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !MlaLayerWeights {
    var nb: [160]u8 = undefined;
    const q_out = c.num_heads * c.mlaQHeadDim();
    const kv_a_out = c.mlaKvAOut();
    const kv_b_out = c.mlaKvBOut();
    const o_k = c.num_heads * c.v_head_dim;

    var out = MlaLayerWeights{ .has_q_lora = c.q_lora_rank > 0 };
    if (c.q_lora_rank > 0) {
        out.q_a_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_a_proj", c.q_lora_rank, c.hidden_size);
        out.q_a_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "self_attn.q_a_layernorm.weight"));
        out.q_b_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_b_proj", q_out, c.q_lora_rank);
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_a_proj.bias")) |qab| out.q_a_bias = try loadNorm(arena, qab);
    } else {
        out.q_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_proj", q_out, c.hidden_size);
    }

    out.kv_a_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.kv_a_proj_with_mqa", kv_a_out, c.hidden_size);
    out.kv_a_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "self_attn.kv_a_layernorm.weight"));
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.kv_a_proj_with_mqa.bias")) |kvab| out.kv_a_bias = try loadNorm(arena, kvab);

    const has_kv_b = (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.kv_b_proj.weight") != null) or
        pctx.hasTfq3Layer(li, "self_attn.kv_b_proj", kv_b_out, c.kv_lora_rank);
    if (has_kv_b) {
        out.kv_b_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.kv_b_proj", kv_b_out, c.kv_lora_rank);
    } else {
        out.kv_b_proj = try assembleMlaKvBFromMlx(arena, ckpt, prefix, li, c);
    }

    out.o_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.o_proj", c.hidden_size, o_k);
    return out;
}
