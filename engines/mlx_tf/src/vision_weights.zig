//! vision: loadQwenWeights, loadGemma3Weights in their own module.
const owner_mod = @import("vision.zig");
const VisionEncoder = owner_mod.VisionEncoder;
const bf16ToF32 = owner_mod.bf16ToF32;
const dequantOrConvertToBf16 = owner_mod.dequantOrConvertToBf16;
const f32ToBf16 = owner_mod.f32ToBf16;
const st = owner_mod.st;
const std = owner_mod.std;
const allocUploadBf16 = owner_mod.VisionEncoder.allocUploadBf16;
const loadTensorBf16 = owner_mod.VisionEncoder.loadTensorBf16;
const uploadOptionalBiasBf16 = owner_mod.VisionEncoder.uploadOptionalBiasBf16;
const uploadTensorBf16 = owner_mod.VisionEncoder.uploadTensorBf16;

pub const Methods = struct {
    pub fn loadQwenWeights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8) !void {
        const c = self.c;
        const p2 = c.patch_size * c.patch_size;
        const k_dim = 3 * p2;
        var nb: [256]u8 = undefined;

        // 1. Patch embed Conv3d weight -> collapsed still-image [V_H, 3 * P * P] in [C, Ph, Pw] order
        const pw_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.weight", .{vp});
        const pw_t = try ckpt.get(pw_name);
        const t_dim = c.temporal_patch_size;
        const ps = c.patch_size;
        // HF [out, C, T, Ph, Pw] vs MLX [out, T, Ph, Pw, C]; a still-image [out, C * Ph * Pw] is copied as is.
        const is_hf = switch (pw_t.rank) {
            5 => try patchLayoutIsHf(pw_t, &.{ c.hidden_size, 3, t_dim, ps, ps }, &.{ c.hidden_size, t_dim, ps, ps, 3 }),
            2 => try patchLayoutIsHf(pw_t, &.{ c.hidden_size, k_dim }, &.{ c.hidden_size, k_dim }),
            else => return error.InvalidCheckpoint,
        };
        const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
        defer self.a.free(pw_raw);
        try requirePatchLen(pw_raw, c.hidden_size, k_dim, if (pw_t.rank == 5) t_dim else 1);

        const collapsed = try self.a.alloc(u16, c.hidden_size * k_dim);
        defer self.a.free(collapsed);

        if (pw_t.rank == 5) {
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
        } else {
            @memcpy(collapsed, pw_raw);
        }
        self.patch_w = try self.allocUploadBf16(collapsed);

        const pb_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.bias", .{vp});
        self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
        self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

        // 2. Learned 2D pos_embed [num_pos, V_H] kept on CPU in FP32 for exact bilinear interpolation
        const pos_name = try std.fmt.bufPrint(&nb, "{s}.pos_embed.weight", .{vp});
        const pos_bf16 = try self.loadTensorBf16(ckpt, pos_name);
        defer self.a.free(pos_bf16);
        self.qwen_pos_f32 = try self.a.alloc(f32, pos_bf16.len);
        for (pos_bf16, 0..) |v, idx| self.qwen_pos_f32[idx] = bf16ToF32(v);

        // 3. ViT blocks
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

        // 4. 2x2 Spatial Patch Merger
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

    pub fn loadGemma3Weights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8, mp: []const u8) !void {
        const c = self.c;
        const p2 = c.patch_size * c.patch_size;
        const k_dim = 3 * p2;
        var nb: [256]u8 = undefined;

        // 1. Patch embed Conv2d weight -> [V_H, 3 * P * P] in [C, Ph, Pw] order
        const pw_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.weight", .{vp});
        const pw_t = try ckpt.get(pw_name);
        const ps = c.patch_size;
        // HF: [out, C, Ph, Pw]; MLX: [out, Ph, Pw, C]; a flat [out, C * Ph * Pw] is copied as is.
        const is_hf = switch (pw_t.rank) {
            4 => try patchLayoutIsHf(pw_t, &.{ c.hidden_size, 3, ps, ps }, &.{ c.hidden_size, ps, ps, 3 }),
            2 => try patchLayoutIsHf(pw_t, &.{ c.hidden_size, k_dim }, &.{ c.hidden_size, k_dim }),
            else => return error.InvalidCheckpoint,
        };
        const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
        defer self.a.free(pw_raw);
        try requirePatchLen(pw_raw, c.hidden_size, k_dim, 1);

        const patch_out = try self.a.alloc(u16, c.hidden_size * k_dim);
        defer self.a.free(patch_out);
        if (pw_t.rank == 4) {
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
        } else {
            @memcpy(patch_out, pw_raw);
        }
        self.patch_w = try self.allocUploadBf16(patch_out);
        const pb_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.bias", .{vp});
        self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
        self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

        // 2. Fixed square position_embedding [grid*grid, V_H]
        self.siglip_pos_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.embeddings.position_embedding.weight", .{vp}));

        // 3. SigLIP encoder layers (fuse q_proj, k_proj, v_proj vertically into qkv [3*V_H, V_H])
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
            try copyVisionBf16(qkv_w_tmp[0..mat_elems], qw);
            try copyVisionBf16(qkv_w_tmp[mat_elems .. 2 * mat_elems], kw);
            try copyVisionBf16(qkv_w_tmp[2 * mat_elems .. 3 * mat_elems], vw);

            @memset(qkv_b_tmp, 0);
            inline for (.{ "q_proj", "k_proj", "v_proj" }, 0..) |proj_n, pi| {
                const bn = try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.{s}.bias", .{ vp, li, proj_n });
                if (ckpt.getOptional(bn)) |bt| {
                    const bv = try dequantOrConvertToBf16(self.a, ckpt, bn, bt);
                    defer self.a.free(bv);
                    try copyVisionBf16(qkv_b_tmp[pi * c.hidden_size ..][0..c.hidden_size], bv);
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

        // 4. SigLIP post_layernorm
        self.post_ln_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.post_layernorm.weight", .{vp}));
        self.post_ln_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.post_layernorm.bias", .{vp}), c.hidden_size);

        // 5. Gemma3MultiModalProjector: (+1)-centered Gemma3RMSNorm + linear projection [out_H, V_H]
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

        // vit_linear_act expects W shaped [out_H, V_H]; HF mm_input_projection_weight is [V_H, out_H] -> transpose!
        if (mp_t.rank == 2 and mp_t.shape[0] == c.hidden_size and mp_t.shape[1] == c.out_hidden_size) {
            const transp = try self.a.alloc(u16, c.out_hidden_size * c.hidden_size);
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
};

/// The patch loops index the config's `[out, C, (T,) P, P]` values; a packed U32 `[out, words]` is length-checked.
fn patchLayoutIsHf(t: st.Tensor, hf: []const usize, mlx: []const usize) error{InvalidCheckpoint}!bool {
    if (t.rank != hf.len or t.rank > t.shape.len) return error.InvalidCheckpoint;
    if (t.dtype == .u32 and t.rank == 2 and t.shape[0] == hf[0]) return false;
    if (std.mem.eql(usize, t.shape[0..t.rank], hf)) return true;
    if (std.mem.eql(usize, t.shape[0..t.rank], mlx)) return false;
    return error.InvalidCheckpoint;
}

fn requirePatchLen(vals: []const u16, hidden: usize, k_dim: usize, t_dim: usize) error{InvalidCheckpoint}!void {
    const per_out = std.math.mul(usize, k_dim, t_dim) catch return error.InvalidCheckpoint;
    const want = std.math.mul(usize, hidden, per_out) catch return error.InvalidCheckpoint;
    if (vals.len != want) return error.InvalidCheckpoint;
}

fn copyVisionBf16(dst: []u16, src: []const u16) error{InvalidCheckpoint}!void {
    if (dst.len != src.len) return error.InvalidCheckpoint;
    @memcpy(dst, src);
}

test "vision QKV copies refuse unequal lengths without writing" {
    const t = std.testing;
    var dst = [_]u16{ 0x1111, 0x2222, 0x3333, 0x4444 };
    const original = dst;
    try t.expectError(error.InvalidCheckpoint, copyVisionBf16(dst[1..3], &.{0x3f80}));
    try t.expectEqualSlices(u16, &original, &dst);
    try t.expectError(error.InvalidCheckpoint, copyVisionBf16(dst[1..3], &.{ 1, 2, 3 }));
    try t.expectEqualSlices(u16, &original, &dst);
    try copyVisionBf16(dst[1..3], &.{ 0x3f80, 0xbf80 });
    try t.expectEqualSlices(u16, &.{ 0x1111, 0x3f80, 0xbf80, 0x4444 }, &dst);
    try copyVisionBf16(dst[0..0], &.{});
}

test "vision patch-embed weights whose shape disagrees with the config refuse before any read" {
    const t = std.testing;
    const a = t.allocator;
    const raw: [512]u8 = @splat(0);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    // failing_allocator: a refused shape returns InvalidCheckpoint, an admitted one reaches the first allocation.
    var enc: VisionEncoder = undefined;
    enc.a = t.failing_allocator;
    const Case = struct { shape: []const usize, ok: bool };
    const qwen = [_]Case{
        .{ .shape = &.{ 4, 3, 2, 2, 2 }, .ok = true },
        .{ .shape = &.{ 4, 2, 2, 2, 3 }, .ok = true },
        .{ .shape = &.{ 4, 12 }, .ok = true },
        .{ .shape = &.{ 4, 3, 2, 1, 2 }, .ok = false },
        .{ .shape = &.{ 4, 1, 4, 2, 3 }, .ok = false },
        .{ .shape = &.{ 4, 6 }, .ok = false },
        .{ .shape = &.{ 2, 24 }, .ok = false },
        .{ .shape = &.{ 4, 3, 4 }, .ok = false },
    };
    enc.c = .{ .kind = .qwen35_vl, .hidden_size = 4, .num_heads = 1, .patch_size = 2, .temporal_patch_size = 2 };
    for (qwen) |cs| {
        var tn: st.Tensor = .{ .bytes = undefined, .dtype = .bf16, .rank = cs.shape.len };
        var n: usize = 1;
        for (cs.shape, 0..) |d, i| {
            tn.shape[i] = d;
            n *= d;
        }
        tn.bytes = raw[0 .. 2 * n];
        try ck.tensors.put(a, "v.patch_embed.proj.weight", tn);
        const want: anyerror = if (cs.ok) error.OutOfMemory else error.InvalidCheckpoint;
        try t.expectError(want, enc.loadQwenWeights(&ck, "v"));
    }
    const gemma = [_]Case{
        .{ .shape = &.{ 4, 3, 2, 2 }, .ok = true },
        .{ .shape = &.{ 4, 2, 2, 3 }, .ok = true },
        .{ .shape = &.{ 4, 12 }, .ok = true },
        .{ .shape = &.{ 4, 3, 1, 2 }, .ok = false },
        .{ .shape = &.{ 4, 1, 4, 3 }, .ok = false },
        .{ .shape = &.{ 4, 6 }, .ok = false },
        .{ .shape = &.{48}, .ok = false },
    };
    enc.c = .{ .kind = .gemma3_siglip, .hidden_size = 4, .num_heads = 1, .patch_size = 2 };
    for (gemma) |cs| {
        var tn: st.Tensor = .{ .bytes = undefined, .dtype = .f32, .rank = cs.shape.len };
        var n: usize = 1;
        for (cs.shape, 0..) |d, i| {
            tn.shape[i] = d;
            n *= d;
        }
        tn.bytes = raw[0 .. 4 * n];
        try ck.tensors.put(a, "v.embeddings.patch_embedding.weight", tn);
        const want: anyerror = if (cs.ok) error.OutOfMemory else error.InvalidCheckpoint;
        try t.expectError(want, enc.loadGemma3Weights(&ck, "v", "m"));
    }
}
