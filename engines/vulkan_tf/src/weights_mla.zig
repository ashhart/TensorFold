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

const AffineLayout = struct { bits: usize, gs: usize };

fn scalarCapacity(t: st.Tensor, count: usize) !void {
    const width: usize = switch (t.dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.ShapeMismatch,
    };
    if (t.rank == 0 or t.rank > t.shape.len) return error.ShapeMismatch;
    var declared: usize = 1;
    for (t.shape[0..t.rank]) |dim| declared = std.math.mul(usize, declared, dim) catch return error.ShapeMismatch;
    if (declared < count) return error.ShapeMismatch;
    const bytes = std.math.mul(usize, count, width) catch return error.ShapeMismatch;
    if (t.bytes.len % width != 0 or t.bytes.len < bytes) return error.ShapeMismatch;
}

fn affineLayout(w: st.Tensor, s: st.Tensor, b: st.Tensor, rows: usize, k: usize) !AffineLayout {
    if (rows == 0 or k == 0 or s.rank == 0 or s.rank > s.shape.len) return error.ShapeMismatch;
    const groups = s.shape[s.rank - 1];
    if (groups == 0 or groups > k or k % groups != 0) return error.ShapeMismatch;
    const row_words_bytes = std.math.mul(usize, rows, 4) catch return error.ShapeMismatch;
    if (w.bytes.len % row_words_bytes != 0) return error.ShapeMismatch;
    const words = w.bytes.len / row_words_bytes;
    const row_bits = std.math.mul(usize, words, 32) catch return error.ShapeMismatch;
    if (row_bits % k != 0) return error.ShapeMismatch;
    const bits = row_bits / k;
    if (bits == 0 or bits >= 32) return error.ShapeMismatch;
    const count = std.math.mul(usize, rows, groups) catch return error.ShapeMismatch;
    try scalarCapacity(s, count);
    try scalarCapacity(b, count);
    return .{ .bits = bits, .gs = k / groups };
}

pub fn assembleMlaKvBFromMlx(arena: *WeightArena, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !LinearWeight {
    const rows = std.math.mul(usize, c.num_heads, std.math.add(usize, c.qk_nope_head_dim, c.v_head_dim) catch return error.ShapeMismatch) catch return error.ShapeMismatch;
    const dst = try arena.a.alloc(u16, std.math.mul(usize, rows, c.kv_lora_rank) catch return error.ShapeMismatch);
    defer arena.a.free(dst);
    try assembleMlaKvBInto(ckpt, prefix, li, c, dst.ptr);
    return .{
        .kind = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(dst)),
        .n = @intCast(rows),
        .k = @intCast(c.kv_lora_rank),
    };
}

pub fn assembleMlaKvBInto(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig, dst: [*]u16) !void {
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
    const head_rows = std.math.add(usize, qk_nope, v_dim) catch return error.ShapeMismatch;
    const eq_rows = std.math.mul(usize, nh, kv_lora) catch return error.ShapeMismatch;
    _ = std.math.mul(usize, std.math.mul(usize, nh, head_rows) catch return error.ShapeMismatch, kv_lora) catch return error.ShapeMismatch;
    const uo_rows = std.math.mul(usize, nh, v_dim) catch return error.ShapeMismatch;

    if (eq_s != null and eq_b != null) {
        const eq_layout = try affineLayout(eq_w, eq_s.?, eq_b.?, eq_rows, qk_nope);
        const eq_u32 = eq_w.asSlice(u32);
        const eq_bits = eq_layout.bits;
        const eq_gs = eq_layout.gs;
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
        try scalarCapacity(eq_w, std.math.mul(usize, eq_rows, qk_nope) catch return error.ShapeMismatch);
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
        const uo_layout = try affineLayout(uo_w, uo_s.?, uo_b.?, uo_rows, kv_lora);
        const uo_u32 = uo_w.asSlice(u32);
        const uo_bits = uo_layout.bits;
        const uo_gs = uo_layout.gs;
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
        try scalarCapacity(uo_w, std.math.mul(usize, uo_rows, kv_lora) catch return error.ShapeMismatch);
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
}

/// The q_a/kv_a norms and biases are read at their projection's width: they must hold exactly that many values.
fn requireLen(t: st.Tensor, len: usize) !void {
    if ((t.checkedElemCount() catch return error.ShapeMismatch) != len) return error.ShapeMismatch;
}

pub fn loadMlaLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !MlaLayerWeights {
    var nb: [160]u8 = undefined;
    const q_out = c.num_heads * c.mlaQHeadDim();
    const kv_a_out = c.mlaKvAOut();
    const kv_b_out = c.mlaKvBOut();
    const o_k = c.num_heads * c.v_head_dim;

    if (c.q_lora_rank > 0) {
        try requireLen(try getLayer(ckpt, &nb, prefix, li, "self_attn.q_a_layernorm.weight"), c.q_lora_rank);
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_a_proj.bias")) |qab| try requireLen(qab, c.q_lora_rank);
    }
    try requireLen(try getLayer(ckpt, &nb, prefix, li, "self_attn.kv_a_layernorm.weight"), c.kv_lora_rank);
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.kv_a_proj_with_mqa.bias")) |kvab| try requireLen(kvab, kv_a_out);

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

test "weights_mla: MLA refuses fractional packed bit widths" {
    const w_buf: [2 * 16 * 4]u8 = @splat(0);
    const s_buf: [4]u8 = @splat(0);
    const b_buf: [4]u8 = @splat(0);
    const s: st.Tensor = .{ .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2, .bytes = &s_buf };
    const b: st.Tensor = .{ .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2, .bytes = &b_buf };

    for ([_]usize{ 3, 5, 7, 9, 11, 13, 15 }) |words_per_row| {
        const w: st.Tensor = .{
            .dtype = .u32,
            .shape = .{ 2, words_per_row, 0, 0, 0, 0 },
            .rank = 2,
            .bytes = w_buf[0 .. 2 * words_per_row * 4],
        };
        try std.testing.expectError(error.ShapeMismatch, affineLayout(w, s, b, 2, 64));
    }

    for ([_]usize{ 1, 2, 3, 4, 5, 6, 8 }) |bits| {
        const words_per_row = 2 * bits;
        const w: st.Tensor = .{
            .dtype = .u32,
            .shape = .{ 2, words_per_row, 0, 0, 0, 0 },
            .rank = 2,
            .bytes = w_buf[0 .. 2 * words_per_row * 4],
        };
        const layout = try affineLayout(w, s, b, 2, 64);
        try std.testing.expectEqual(bits, layout.bits);
        try std.testing.expectEqual(@as(usize, 64), layout.gs);
    }
}

const test_raw: [256]u8 = @splat(0);

fn putTest(ck: *st.Checkpoint, key: []const u8, dt: st.DType, len: usize) !void {
    const n = len * @as(usize, if (dt == .f32) 4 else 2);
    try ck.tensors.put(ck.a, key, .{ .bytes = test_raw[0..n], .dtype = dt, .shape = .{ len, 0, 0, 0, 0, 0 }, .rank = 1 });
}

test "loadMlaLayer refuses q_a/kv_a norms and biases that do not match their projection width before loading" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    // q_lora_rank 8, kv_lora_rank 16 and rope 4, so kv_a_proj_with_mqa is 20 wide.
    const c: ModelConfig = .{ .hidden_size = 32, .intermediate_size = 32, .num_layers = 1, .vocab_size = 8, .num_heads = 2, .num_kv_heads = 2, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 4, .rope_theta = 1e4, .q_lora_rank = 8, .kv_lora_rank = 16, .qk_nope_head_dim = 8, .qk_rope_head_dim = 4, .v_head_dim = 8 };
    const Bad = struct { key: []const u8, dt: st.DType = .bf16, len: usize };
    const bad = [_]Bad{
        .{ .key = "m.layers.0.self_attn.q_a_layernorm.weight", .len = 4 },
        .{ .key = "m.layers.0.self_attn.q_a_layernorm.weight", .dt = .f32, .len = 16 },
        .{ .key = "m.layers.0.self_attn.kv_a_layernorm.weight", .len = 8 },
        .{ .key = "m.layers.0.self_attn.kv_a_layernorm.weight", .len = 20 },
        .{ .key = "m.layers.0.self_attn.q_a_proj.bias", .len = 7 },
        .{ .key = "m.layers.0.self_attn.kv_a_proj_with_mqa.bias", .len = 16 },
        .{ .key = "m.layers.0.self_attn.kv_a_proj_with_mqa.bias", .dt = .f32, .len = 21 },
    };
    for (bad) |b| {
        ck.tensors.clearRetainingCapacity();
        try putTest(&ck, "m.layers.0.self_attn.q_a_layernorm.weight", .bf16, 8);
        try putTest(&ck, "m.layers.0.self_attn.kv_a_layernorm.weight", .bf16, 16);
        try putTest(&ck, b.key, b.dt, b.len);
        try std.testing.expectError(error.ShapeMismatch, loadMlaLayer(undefined, undefined, &ck, "m.", 0, c));
    }
}

test "requireLen accepts a norm or bias of exactly the projection width in any float dtype" {
    for ([_]st.DType{ .bf16, .f16, .f32 }) |dt| {
        const t: st.Tensor = .{ .bytes = test_raw[0 .. 20 * dt.byteSize()], .dtype = dt, .shape = .{ 20, 0, 0, 0, 0, 0 }, .rank = 1 };
        try requireLen(t, 20);
    }
}
