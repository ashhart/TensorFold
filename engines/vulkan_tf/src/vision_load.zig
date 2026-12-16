//! The vision encoder's weight uploads, bf16 conversion, and Qwen's 2D position and RoPE tables.

const std = @import("std");
const gpu = @import("gpu.zig");
const st = @import("safetensors.zig");
const Buffer = gpu.Buffer;
const Pipeline = gpu.Pipeline;
const VisionConfig = @import("vision_config.zig").VisionConfig;
const vision = @import("vision.zig");
const bf16ToF32 = vision.bf16ToF32;
const f32ToBf16 = vision.f32ToBf16;
const f16BitsToF32 = vision.f16BitsToF32;
const VisionEncoder = vision.VisionEncoder;

pub const VisionPipelines = struct {
    ln: Pipeline,
    lin: Pipeline,
    add: Pipeline,
    rope: Pipeline,
    attn: Pipeline,
    pool_norm: Pipeline,

    pub fn destroyWith(self: VisionPipelines, ctx: anytype, comptime destroy_fn: anytype) void {
        destroy_fn(ctx, self.ln);
        destroy_fn(ctx, self.lin);
        destroy_fn(ctx, self.add);
        destroy_fn(ctx, self.rope);
        destroy_fn(ctx, self.attn);
        destroy_fn(ctx, self.pool_norm);
    }

    pub fn destroy(self: VisionPipelines, ctx: *gpu.Context) void {
        self.destroyWith(ctx, gpu.Context.destroyPipeline);
    }
};

pub fn createPipelinesWith(
    a: std.mem.Allocator,
    ctx: anytype,
    comptime create_fn: anytype,
    comptime destroy_fn: anytype,
    caps: gpu.DeviceCaps,
    has_full_subgroups: bool,
) !VisionPipelines {
    const lin_spv = try vision.buildVitLinearAct(a);
    defer a.free(lin_spv);
    const add_spv = try vision.buildVitAddBf16(a);
    defer a.free(add_spv);
    const rope_spv = try vision.buildVitApplyRopeQk(a);
    defer a.free(rope_spv);
    const attn_spv = try vision.buildVitBidirAttn(a);
    defer a.free(attn_spv);

    const ln = try vision.createVisionNormPipelineWith(
        a,
        ctx,
        create_fn,
        destroy_fn,
        caps,
        has_full_subgroups,
        vision.buildVitLayerNormWave32,
        vision.buildVitLayerNorm,
        "vit_layer_norm",
    );
    errdefer destroy_fn(ctx, ln);
    const lin = try create_fn(ctx, lin_spv, "vit_linear_act", true);
    errdefer destroy_fn(ctx, lin);
    const add = try create_fn(ctx, add_spv, "vit_add_bf16", false);
    errdefer destroy_fn(ctx, add);
    const rope = try create_fn(ctx, rope_spv, "vit_apply_rope_qk", false);
    errdefer destroy_fn(ctx, rope);
    const attn = try create_fn(ctx, attn_spv, "vit_bidir_attn", true);
    errdefer destroy_fn(ctx, attn);
    const pool = try vision.createVisionNormPipelineWith(
        a,
        ctx,
        create_fn,
        destroy_fn,
        caps,
        has_full_subgroups,
        vision.buildVitGemma3PoolRmsNormWave32,
        vision.buildVitGemma3PoolRmsNorm,
        "vit_gemma3_pool_rmsnorm",
    );
    return .{ .ln = ln, .lin = lin, .add = add, .rope = rope, .attn = attn, .pool_norm = pool };
}

pub fn createPipelines(a: std.mem.Allocator, ctx: *gpu.Context) !VisionPipelines {
    return createPipelinesWith(a, ctx, gpu.Context.createPipeline, gpu.Context.destroyPipeline, ctx.caps, ctx.has_full_subgroups);
}

pub fn allocUploadBf16(self: *VisionEncoder, data: []const u16) !Buffer {
    const raw_bytes = std.math.mul(usize, data.len, 2) catch return error.InvalidCheckpoint;
    const byte_len = @max(raw_bytes, 16);
    const b = try self.ctx.allocDeviceBuffer(byte_len);
    errdefer self.ctx.freeBuffer(b);
    if (data.len > 0) try self.ctx.upload(b, 0, std.mem.sliceAsBytes(data));
    try self.bufs.append(self.a, b);
    return b;
}

pub fn allocZerosBf16(self: *VisionEncoder, count: usize) !Buffer {
    const n = @max(count, 8);
    const zeros = try self.a.alloc(u16, n);
    defer self.a.free(zeros);
    @memset(zeros, 0);
    return self.allocUploadBf16(zeros);
}

pub fn loadTensorBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8) ![]u16 {
    const t = try ckpt.get(name);
    return dequantOrConvertToBf16(self.a, ckpt, name, t);
}

pub fn uploadTensorBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8) !Buffer {
    const vals = try self.loadTensorBf16(ckpt, name);
    defer self.a.free(vals);
    return self.allocUploadBf16(vals);
}

pub fn uploadOptionalBiasBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8, len: usize) !Buffer {
    if (ckpt.getOptional(name)) |t| {
        try requireBiasLen(t, len);
        const vals = try dequantOrConvertToBf16(self.a, ckpt, name, t);
        defer self.a.free(vals);
        return self.allocUploadBf16(vals);
    }
    return self.allocZerosBf16(len);
}

/// The encoder reads `len` bias values whether or not the bias exists, so a present one must hold exactly `len`.
fn requireBiasLen(t: st.Tensor, len: usize) !void {
    if (t.dtype == .u32 or (t.checkedElemCount() catch return error.InvalidCheckpoint) != len) return error.InvalidCheckpoint;
}

pub fn collapseQwenPatchWeight(a: std.mem.Allocator, c: VisionConfig, pw_t: st.Tensor, pw_raw: []const u16) ![]u16 {
    if (c.hidden_size == 0 or c.patch_size == 0 or c.temporal_patch_size == 0) return error.InvalidCheckpoint;
    const p2 = std.math.mul(usize, c.patch_size, c.patch_size) catch return error.InvalidCheckpoint;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidCheckpoint;
    const out_elems = std.math.mul(usize, c.hidden_size, k_dim) catch return error.InvalidCheckpoint;

    if (pw_t.rank == 5) {
        const t_dim = c.temporal_patch_size;
        const ps = c.patch_size;
        const is_hf = (pw_t.shape[0] == c.hidden_size and pw_t.shape[1] == 3 and pw_t.shape[2] == t_dim and pw_t.shape[3] == ps and pw_t.shape[4] == ps);
        const is_nhwc = (pw_t.shape[0] == c.hidden_size and pw_t.shape[1] == t_dim and pw_t.shape[2] == ps and pw_t.shape[3] == ps and pw_t.shape[4] == 3);
        if (!is_hf and !is_nhwc) return error.InvalidCheckpoint;
        const need_elems = std.math.mul(usize, out_elems, t_dim) catch return error.InvalidCheckpoint;
        if (pw_raw.len < need_elems) return error.InvalidCheckpoint;

        const collapsed = try a.alloc(u16, out_elems);
        for (0..c.hidden_size) |o| {
            for (0..3) |ch| {
                for (0..ps) |ph| {
                    for (0..ps) |pw| {
                        var sum: f32 = 0.0;
                        for (0..t_dim) |ti| {
                            const src_idx = if (is_hf)
                                ((((o * 3 + ch) * t_dim + ti) * ps + ph) * ps + pw)
                            else
                                ((((o * t_dim + ti) * ps + ph) * ps + pw) * 3 + ch);
                            sum += bf16ToF32(pw_raw[src_idx]);
                        }
                        collapsed[o * k_dim + ch * p2 + ph * ps + pw] = f32ToBf16(sum);
                    }
                }
            }
        }
        return collapsed;
    }
    if (pw_t.rank == 2) {
        if (pw_raw.len < out_elems) return error.InvalidCheckpoint;
        const collapsed = try a.alloc(u16, out_elems);
        @memcpy(collapsed, pw_raw[0..out_elems]);
        return collapsed;
    }
    return error.InvalidCheckpoint;
}

pub fn loadQwenWeights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8) !void {
    const c = self.c;
    var nb: [256]u8 = undefined;

    const pw_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.weight", .{vp});
    const pw_t = try ckpt.get(pw_name);
    const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
    defer self.a.free(pw_raw);

    const collapsed = try collapseQwenPatchWeight(self.a, c, pw_t, pw_raw);
    defer self.a.free(collapsed);
    self.patch_w = try self.allocUploadBf16(collapsed);

    const pb_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.bias", .{vp});
    self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
    self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

    const pos_name = try std.fmt.bufPrint(&nb, "{s}.pos_embed.weight", .{vp});
    const pos_bf16 = try self.loadTensorBf16(ckpt, pos_name);
    defer self.a.free(pos_bf16);
    const expected_pos = std.math.mul(usize, c.num_position_embeddings, c.hidden_size) catch return error.InvalidCheckpoint;
    if (pos_bf16.len < expected_pos) return error.InvalidCheckpoint;
    self.qwen_pos_f32 = try self.a.alloc(f32, pos_bf16.len);
    for (pos_bf16, 0..) |v, idx| self.qwen_pos_f32[idx] = bf16ToF32(v);

    for (0..c.depth) |li| {
        self.blocks[li] = .{
            .norm1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm1.weight", .{ vp, li })),
            .norm1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm1.bias", .{ vp, li }), c.hidden_size),
            .qkv_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.qkv.weight", .{ vp, li })),
            .qkv_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.qkv.bias", .{ vp, li }), 3 * c.hidden_size),
            .proj_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.proj.weight", .{ vp, li })),
            .proj_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.proj.bias", .{ vp, li }), c.hidden_size),
            .norm2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm2.weight", .{ vp, li })),
            .norm2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm2.bias", .{ vp, li }), c.hidden_size),
            .fc1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc1.weight", .{ vp, li })),
            .fc1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc1.bias", .{ vp, li }), c.intermediate_size),
            .fc2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc2.weight", .{ vp, li })),
            .fc2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc2.bias", .{ vp, li }), c.hidden_size),
        };
    }

    const merged_dim = c.hidden_size * c.spatial_merge_size * c.spatial_merge_size;
    const mn_w_name = try std.fmt.bufPrint(&nb, "{s}.merger.norm.weight", .{vp});
    const mn_w_vals = try self.loadTensorBf16(ckpt, mn_w_name);
    defer self.a.free(mn_w_vals);
    self.merger_postshuffle = (mn_w_vals.len == merged_dim);
    self.merger_norm_w = try self.allocUploadBf16(mn_w_vals);
    self.merger_norm_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.norm.bias", .{vp}), mn_w_vals.len);
    self.merger_fc1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc1.weight", .{vp}));
    self.merger_fc1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc1.bias", .{vp}), merged_dim);
    self.merger_fc2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc2.weight", .{vp}));
    self.merger_fc2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc2.bias", .{vp}), c.out_hidden_size);
}

pub fn unpackGemmaPatchWeight(a: std.mem.Allocator, c: VisionConfig, pw_t: st.Tensor, pw_raw: []const u16) ![]u16 {
    if (c.hidden_size == 0 or c.patch_size == 0) return error.InvalidCheckpoint;
    const p2 = std.math.mul(usize, c.patch_size, c.patch_size) catch return error.InvalidCheckpoint;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidCheckpoint;
    const out_elems = std.math.mul(usize, c.hidden_size, k_dim) catch return error.InvalidCheckpoint;

    if (pw_t.rank == 4) {
        const ps = c.patch_size;
        const is_hf = (pw_t.shape[0] == c.hidden_size and pw_t.shape[1] == 3 and pw_t.shape[2] == ps and pw_t.shape[3] == ps);
        const is_nhwc = (pw_t.shape[0] == c.hidden_size and pw_t.shape[1] == ps and pw_t.shape[2] == ps and pw_t.shape[3] == 3);
        if (!is_hf and !is_nhwc) return error.InvalidCheckpoint;
        if (pw_raw.len < out_elems) return error.InvalidCheckpoint;
        const patch_out = try a.alloc(u16, out_elems);
        for (0..c.hidden_size) |o| {
            for (0..3) |ch| {
                for (0..ps) |ph| {
                    for (0..ps) |pw| {
                        const src_idx = if (is_hf)
                            (((o * 3 + ch) * ps + ph) * ps + pw)
                        else
                            (((o * ps + ph) * ps + pw) * 3 + ch);
                        patch_out[o * k_dim + ch * p2 + ph * ps + pw] = pw_raw[src_idx];
                    }
                }
            }
        }
        return patch_out;
    }
    if (pw_t.rank == 2) {
        if (pw_raw.len < out_elems) return error.InvalidCheckpoint;
        const patch_out = try a.alloc(u16, out_elems);
        @memcpy(patch_out, pw_raw[0..out_elems]);
        return patch_out;
    }
    return error.InvalidCheckpoint;
}

pub fn loadGemma3Weights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8, mp: []const u8) !void {
    const c = self.c;
    var nb: [256]u8 = undefined;

    const pw_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.weight", .{vp});
    const pw_t = try ckpt.get(pw_name);
    const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
    defer self.a.free(pw_raw);

    const patch_out = try unpackGemmaPatchWeight(self.a, c, pw_t, pw_raw);
    defer self.a.free(patch_out);
    self.patch_w = try self.allocUploadBf16(patch_out);
    const pb_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.bias", .{vp});
    self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
    self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

    self.siglip_pos_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.embeddings.position_embedding.weight", .{vp}));

    const qkv_w_tmp = try self.a.alloc(u16, 3 * c.hidden_size * c.hidden_size);
    defer self.a.free(qkv_w_tmp);
    const qkv_b_tmp = try self.a.alloc(u16, 3 * c.hidden_size);
    defer self.a.free(qkv_b_tmp);
    const mat_elems = c.hidden_size * c.hidden_size;

    for (0..c.depth) |li| {
        const qw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.q_proj.weight", .{ vp, li }));
        defer self.a.free(qw);
        const kw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.k_proj.weight", .{ vp, li }));
        defer self.a.free(kw);
        const vw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.v_proj.weight", .{ vp, li }));
        defer self.a.free(vw);
        if (qw.len != mat_elems or kw.len != mat_elems or vw.len != mat_elems) return error.InvalidCheckpoint;
        @memcpy(qkv_w_tmp[0..mat_elems], qw);
        @memcpy(qkv_w_tmp[mat_elems .. 2 * mat_elems], kw);
        @memcpy(qkv_w_tmp[2 * mat_elems .. 3 * mat_elems], vw);

        @memset(qkv_b_tmp, 0);
        inline for (.{ "q_proj", "k_proj", "v_proj" }, 0..) |proj_n, pi| {
            const bn = try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.{s}.bias", .{ vp, li, proj_n });
            if (ckpt.getOptional(bn)) |bt| {
                const bv = try dequantOrConvertToBf16(self.a, ckpt, bn, bt);
                defer self.a.free(bv);
                if (bv.len != c.hidden_size) return error.InvalidCheckpoint;
                @memcpy(qkv_b_tmp[pi * c.hidden_size ..][0..c.hidden_size], bv);
            }
        }

        self.blocks[li] = .{
            .norm1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm1.weight", .{ vp, li })),
            .norm1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm1.bias", .{ vp, li }), c.hidden_size),
            .qkv_w = try self.allocUploadBf16(qkv_w_tmp),
            .qkv_b = try self.allocUploadBf16(qkv_b_tmp),
            .proj_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.out_proj.weight", .{ vp, li })),
            .proj_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.out_proj.bias", .{ vp, li }), c.hidden_size),
            .norm2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm2.weight", .{ vp, li })),
            .norm2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm2.bias", .{ vp, li }), c.hidden_size),
            .fc1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc1.weight", .{ vp, li })),
            .fc1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc1.bias", .{ vp, li }), c.intermediate_size),
            .fc2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc2.weight", .{ vp, li })),
            .fc2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc2.bias", .{ vp, li }), c.hidden_size),
        };
    }

    self.post_ln_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.post_layernorm.weight", .{vp}));
    self.post_ln_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.post_layernorm.bias", .{vp}), c.hidden_size);

    const gn_raw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.mm_soft_emb_norm.weight", .{mp}));
    defer self.a.free(gn_raw);
    for (gn_raw) |*v| v.* = f32ToBf16(1.0 + bf16ToF32(v.*));
    self.gemma_norm_w_p1 = try self.allocUploadBf16(gn_raw);

    const mp_hf_name = try std.fmt.bufPrint(&nb, "{s}.mm_input_projection_weight", .{mp});
    var mp_alt_buf: [256]u8 = undefined;
    const mp_mlx_name = try std.fmt.bufPrint(&mp_alt_buf, "{s}.mm_input_projection.weight", .{mp});
    const mp_name = if (ckpt.getOptional(mp_hf_name) != null) mp_hf_name else mp_mlx_name;
    const mp_t = try ckpt.get(mp_name);
    const mp_vals = try dequantOrConvertToBf16(self.a, ckpt, mp_name, mp_t);
    defer self.a.free(mp_vals);

    if (mp_t.rank == 2 and mp_t.shape[0] == c.hidden_size and mp_t.shape[1] == c.out_hidden_size) {
        const proj_elems = std.math.mul(usize, c.out_hidden_size, c.hidden_size) catch return error.InvalidCheckpoint;
        if (mp_vals.len < proj_elems) return error.InvalidCheckpoint;
        const transp = try self.a.alloc(u16, proj_elems);
        defer self.a.free(transp);
        for (0..c.hidden_size) |k| {
            for (0..c.out_hidden_size) |n| {
                transp[n * c.hidden_size + k] = mp_vals[k * c.out_hidden_size + n];
            }
        }
        self.gemma_proj_w = try self.allocUploadBf16(transp);
    } else {
        self.gemma_proj_w = try self.allocUploadBf16(mp_vals);
    }
}

// Bilinear 2D position embedding interpolation in Qwen3.5-VL 2x2 merge-block order.
pub fn computeQwenPosEmbed(c: VisionConfig, qwen_pos_f32: []const f32, dst: []u16, grid_h: u32, grid_w: u32) void {
    const vh = c.hidden_size;
    const ms = c.spatial_merge_size;
    if (vh == 0 or ms == 0 or c.num_position_embeddings == 0) return;
    const side: usize = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(c.num_position_embeddings)))));
    if (side == 0 or qwen_pos_f32.len < side * side * vh) return;
    const side_f: f64 = @floatFromInt(side - 1);
    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;

    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py = bh * ms + ih;
                    const px = bw * ms + iw;
                    const hy: f64 = if (grid_h > 1) (@as(f64, @floatFromInt(py)) * side_f) / @as(f64, @floatFromInt(grid_h - 1)) else 0.0;
                    const wx: f64 = if (grid_w > 1) (@as(f64, @floatFromInt(px)) * side_f) / @as(f64, @floatFromInt(grid_w - 1)) else 0.0;
                    const h0: usize = @intFromFloat(@floor(hy));
                    const w0: usize = @intFromFloat(@floor(wx));
                    const h1: usize = @min(h0 + 1, side - 1);
                    const w1: usize = @min(w0 + 1, side - 1);
                    const dh: f32 = @floatCast(hy - @as(f64, @floatFromInt(h0)));
                    const dw: f32 = @floatCast(wx - @as(f64, @floatFromInt(w0)));

                    const w00 = (1.0 - dh) * (1.0 - dw);
                    const w01 = (1.0 - dh) * dw;
                    const w10 = dh * (1.0 - dw);
                    const w11 = dh * dw;

                    const p00 = qwen_pos_f32[(h0 * side + w0) * vh ..][0..vh];
                    const p01 = qwen_pos_f32[(h0 * side + w1) * vh ..][0..vh];
                    const p10 = qwen_pos_f32[(h1 * side + w0) * vh ..][0..vh];
                    const p11 = qwen_pos_f32[(h1 * side + w1) * vh ..][0..vh];
                    const out_row = dst[p_idx * vh ..][0..vh];

                    for (0..vh) |d| {
                        out_row[d] = f32ToBf16(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]);
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

// Qwen3.5-VL 2D Vision RoPE cos/sin tables [N, head_dim / 2] in 2x2 merge-block order.
pub fn computeQwenRopeTables(c: VisionConfig, cos_dst: []f32, sin_dst: []f32, grid_h: u32, grid_w: u32) void {
    const hd = c.headDim();
    const half_d = hd / 2;
    const q_d = hd / 4;
    const ms = c.spatial_merge_size;
    if (half_d == 0 or q_d == 0 or ms == 0) return;
    var inv_freq: [64]f64 = @splat(0.0);
    const cached_q = @min(q_d, inv_freq.len);
    for (0..cached_q) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half_d)));
    }

    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py: f64 = @floatFromInt(bh * ms + ih);
                    const px: f64 = @floatFromInt(bw * ms + iw);
                    const c_row = cos_dst[p_idx * half_d ..][0..half_d];
                    const s_row = sin_dst[p_idx * half_d ..][0..half_d];
                    for (0..q_d) |i| {
                        const freq = if (i < cached_q)
                            inv_freq[i]
                        else
                            1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half_d)));
                        const ay = py * freq;
                        const ax = px * freq;
                        c_row[i] = @floatCast(@cos(ay));
                        s_row[i] = @floatCast(@sin(ay));
                        c_row[q_d + i] = @floatCast(@cos(ax));
                        s_row[q_d + i] = @floatCast(@sin(ax));
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

fn readScaleBiasF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => f16BitsToF32(t.asSlice(u16)[idx]),
        .f32 => t.asSlice(f32)[idx],
        else => unreachable,
    };
}

fn isValidScaleBiasDType(dt: st.DType) bool {
    return dt == .bf16 or dt == .f16 or dt == .f32;
}

pub fn dequantOrConvertToBf16(a: std.mem.Allocator, ckpt: *const st.Checkpoint, name: []const u8, t: st.Tensor) ![]u16 {
    if (t.dtype == .bf16) {
        if (t.bytes.len % 2 != 0) return error.InvalidCheckpoint;
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        @memcpy(out, src);
        return out;
    }
    if (t.dtype == .f16) {
        if (t.bytes.len % 2 != 0) return error.InvalidCheckpoint;
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(f16BitsToF32(v));
        return out;
    }
    if (t.dtype == .f32) {
        if (t.bytes.len % 4 != 0) return error.InvalidCheckpoint;
        const src = t.asSlice(f32);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(v);
        return out;
    }
    if (t.dtype == .u32 and std.mem.endsWith(u8, name, ".weight")) {
        const stem = name[0 .. name.len - ".weight".len];
        var sb_buf: [256]u8 = undefined;
        const sc_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.scales", .{stem}));
        const bi_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.biases", .{stem}));

        if (t.rank != 2 or sc_t.rank != 2 or bi_t.rank != 2) return error.InvalidCheckpoint;
        const rows = t.shape[0];
        const packed_cols = t.shape[1];
        const g_cols = sc_t.shape[1];
        if (rows == 0 or packed_cols == 0 or g_cols == 0) return error.InvalidCheckpoint;
        if (sc_t.shape[0] != rows or bi_t.shape[0] != rows or bi_t.shape[1] != g_cols) return error.InvalidCheckpoint;
        if (!isValidScaleBiasDType(sc_t.dtype) or !isValidScaleBiasDType(bi_t.dtype)) return error.InvalidCheckpoint;

        var bits: usize = 0;
        var gs: usize = 0;
        var matched = false;
        const cand_bits = [_]usize{ 4, 8, 6, 3, 2, 5 };
        const cand_gs = [_]usize{ 64, 32, 128 };
        outer: for (cand_gs) |cg| {
            const k_cand = std.math.mul(usize, g_cols, cg) catch continue;
            for (cand_bits) |cb| {
                const kb = std.math.mul(usize, k_cand, cb) catch continue;
                const kb_pad = std.math.add(usize, kb, 31) catch continue;
                if (kb_pad / 32 == packed_cols) {
                    bits = cb;
                    gs = cg;
                    matched = true;
                    break :outer;
                }
            }
        }
        if (!matched) return error.InvalidCheckpoint;

        const k_dim = std.math.mul(usize, g_cols, gs) catch return error.InvalidCheckpoint;
        const out_elems = std.math.mul(usize, rows, k_dim) catch return error.InvalidCheckpoint;
        const word_count = std.math.mul(usize, rows, packed_cols) catch return error.InvalidCheckpoint;
        const need_word_bytes = std.math.mul(usize, word_count, 4) catch return error.InvalidCheckpoint;
        const sb_count = std.math.mul(usize, rows, g_cols) catch return error.InvalidCheckpoint;
        const need_sc_bytes = std.math.mul(usize, sb_count, sc_t.dtype.byteSize()) catch return error.InvalidCheckpoint;
        const need_bi_bytes = std.math.mul(usize, sb_count, bi_t.dtype.byteSize()) catch return error.InvalidCheckpoint;
        if (t.bytes.len % 4 != 0 or t.bytes.len < need_word_bytes) return error.InvalidCheckpoint;
        if (sc_t.bytes.len % sc_t.dtype.byteSize() != 0 or sc_t.bytes.len < need_sc_bytes) return error.InvalidCheckpoint;
        if (bi_t.bytes.len % bi_t.dtype.byteSize() != 0 or bi_t.bytes.len < need_bi_bytes) return error.InvalidCheckpoint;

        const out = try a.alloc(u16, out_elems);
        const words = t.asSlice(u32);
        const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
        for (0..rows) |r| {
            for (0..g_cols) |g| {
                const sc_idx = r * g_cols + g;
                const sc = readScaleBiasF32(sc_t, sc_idx);
                const bi = readScaleBiasF32(bi_t, sc_idx);
                for (0..gs) |j| {
                    const col = g * gs + j;
                    const bit_off = col * bits;
                    const wi = bit_off >> 5;
                    const sh: u5 = @intCast(bit_off & 31);
                    var raw_q: u32 = words[r * packed_cols + wi] >> sh;
                    if (@as(usize, sh) + bits > 32 and wi + 1 < packed_cols) {
                        const lo_bits: u5 = @intCast(32 - @as(usize, sh));
                        raw_q |= words[r * packed_cols + wi + 1] << lo_bits;
                    }
                    const q = raw_q & mask;
                    out[r * k_dim + col] = f32ToBf16(@as(f32, @floatFromInt(q)) * sc + bi);
                }
            }
        }
        return out;
    }
    return error.InvalidCheckpoint;
}

test "uploadOptionalBiasBf16 refuses a present bias whose length is not the one the encoder reads" {
    const a = std.testing.allocator;
    const raw: [64]u8 = @splat(0);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    var enc: VisionEncoder = undefined;
    enc.a = a;
    const bad = [_]st.Tensor{
        .{ .bytes = raw[0..6], .dtype = .bf16, .shape = .{ 3, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0..10], .dtype = .f16, .shape = .{ 5, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0..12], .dtype = .f32, .shape = .{ 3, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 2, 4, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0..16], .dtype = .u32, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 },
    };
    for (bad) |t| {
        try ck.tensors.put(a, "v.norm.bias", t);
        try std.testing.expectError(error.InvalidCheckpoint, uploadOptionalBiasBf16(&enc, &ck, "v.norm.bias", 4));
    }
}

test "requireBiasLen accepts a BF16, F16 or F32 bias of exactly len values" {
    const raw: [16]u8 = @splat(0);
    try requireBiasLen(.{ .bytes = raw[0..8], .dtype = .bf16, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 }, 4);
    try requireBiasLen(.{ .bytes = raw[0..8], .dtype = .f16, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 }, 4);
    try requireBiasLen(.{ .bytes = raw[0..16], .dtype = .f32, .shape = .{ 1, 4, 0, 0, 0, 0 }, .rank = 2 }, 4);
}
