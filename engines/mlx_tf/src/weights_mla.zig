//! MLA kv_b assembled from an MLX checkpoint split embed_q and unembed_out.
const std = @import("std");
const weights = @import("weights.zig");
const st = @import("safetensors.zig");
const ModelConfig = weights.ModelConfig;
const f32ToBf16 = weights.f32ToBf16;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const readScalarAsF32 = weights.readScalarAsF32;

pub fn dequantAffineElem(w_u32: []align(1) const u32, s: st.Tensor, b: st.Tensor, row_idx: usize, col: usize, k: usize, bits: usize, gs: usize) f32 {
    const words_per_row = (k * bits) / 32;
    const bit_off = col * bits;
    const wi = row_idx * words_per_row + (bit_off >> 5);
    const rem: u5 = @intCast(bit_off & 31);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    var code: u32 = (w_u32[wi] >> rem) & mask;
    if (@as(usize, rem) + bits > 32) {
        const hi_shift: u5 = @intCast(32 - @as(usize, rem));
        code |= (w_u32[wi + 1] << hi_shift) & mask;
    }
    const groups = k / gs;
    const sb_idx = row_idx * groups + (col / gs);
    return @as(f32, @floatFromInt(code)) * readScalarAsF32(s, sb_idx) + readScalarAsF32(b, sb_idx);
}

/// Assemble BF16 `kv_b_proj` [num_heads * (qk_nope + v_dim), kv_lora] from MLX-Community split
/// `self_attn.embed_q` [num_heads, kv_lora, qk_nope] and `self_attn.unembed_out` [num_heads, v_dim, kv_lora].
pub fn assembleMlaKvBFromMlx(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig, dst_bf16: [*]u16) !void {
    var nb: [160]u8 = undefined;
    const eq_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.embed_q.weight");
    const eq_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.scales");
    const eq_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.biases");
    const uo_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.unembed_out.weight");
    const uo_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.scales");
    const uo_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.biases");

    const H = c.num_heads;
    const kv_lora = c.kv_lora_rank;
    const qk_nope = c.qk_nope_head_dim;
    const v_dim = c.v_head_dim;
    const head_rows = qk_nope + v_dim;

    if (eq_s != null and eq_b != null) {
        const eq_u32 = eq_w.asSlice(u32);
        if (eq_s.?.rank == 0) return error.InvalidCheckpoint;
        const eq_groups = eq_s.?.shape[eq_s.?.rank - 1];
        if (eq_groups == 0 or eq_groups > qk_nope or qk_nope % eq_groups != 0) return error.InvalidCheckpoint;
        const eq_gs = qk_nope / eq_groups;
        const eq_words = eq_w.bytes.len / (H * kv_lora * 4);
        const eq_bits = (eq_words * 32) / qk_nope;
        if (eq_bits == 0 or eq_bits >= 32) return error.InvalidCheckpoint;
        const eq_need = std.math.mul(usize, H * kv_lora, eq_groups) catch return error.InvalidCheckpoint;
        if (eq_s.?.elemCount() < eq_need or eq_b.?.elemCount() < eq_need) return error.InvalidCheckpoint;
        for (0..H) |h| {
            for (0..kv_lora) |r| {
                const row_idx = h * kv_lora + r;
                for (0..qk_nope) |col| {
                    const val = dequantAffineElem(eq_u32, eq_s.?, eq_b.?, row_idx, col, qk_nope, eq_bits, eq_gs);
                    dst_bf16[(h * head_rows + col) * kv_lora + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        const eq_need = std.math.mul(usize, H * kv_lora, qk_nope) catch return error.InvalidCheckpoint;
        if (eq_w.elemCount() < eq_need) return error.InvalidCheckpoint;
        for (0..H) |h| {
            for (0..kv_lora) |r| {
                const base = (h * kv_lora + r) * qk_nope;
                for (0..qk_nope) |col| {
                    dst_bf16[(h * head_rows + col) * kv_lora + r] = f32ToBf16(readScalarAsF32(eq_w, base + col));
                }
            }
        }
    }

    if (uo_s != null and uo_b != null) {
        const uo_u32 = uo_w.asSlice(u32);
        if (uo_s.?.rank == 0) return error.InvalidCheckpoint;
        const uo_groups = uo_s.?.shape[uo_s.?.rank - 1];
        if (uo_groups == 0 or uo_groups > kv_lora or kv_lora % uo_groups != 0) return error.InvalidCheckpoint;
        const uo_gs = kv_lora / uo_groups;
        const uo_words = uo_w.bytes.len / (H * v_dim * 4);
        const uo_bits = (uo_words * 32) / kv_lora;
        if (uo_bits == 0 or uo_bits >= 32) return error.InvalidCheckpoint;
        const uo_need = std.math.mul(usize, H * v_dim, uo_groups) catch return error.InvalidCheckpoint;
        if (uo_s.?.elemCount() < uo_need or uo_b.?.elemCount() < uo_need) return error.InvalidCheckpoint;
        for (0..H) |h| {
            for (0..v_dim) |v| {
                const row_idx = h * v_dim + v;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    const val = dequantAffineElem(uo_u32, uo_s.?, uo_b.?, row_idx, r, kv_lora, uo_bits, uo_gs);
                    dst_bf16[dst_row + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        const uo_need = std.math.mul(usize, H * v_dim, kv_lora) catch return error.InvalidCheckpoint;
        if (uo_w.elemCount() < uo_need) return error.InvalidCheckpoint;
        for (0..H) |h| {
            for (0..v_dim) |v| {
                const base = (h * v_dim + v) * kv_lora;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    dst_bf16[dst_row + r] = f32ToBf16(readScalarAsF32(uo_w, base + r));
                }
            }
        }
    }
}
