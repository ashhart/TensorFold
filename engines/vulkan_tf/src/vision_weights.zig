//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const st = @import("safetensors.zig");
const Buffer = owner.Buffer;
const bf16ToF32 = owner.bf16ToF32;
const f32ToBf16 = owner.f32ToBf16;
const VisionEncoder = owner.VisionEncoder;
const dequantOrConvertToBf16 = owner.dequantOrConvertToBf16;

pub const Methods = struct {
    pub fn allocUploadBf16(self: *VisionEncoder, data: []const u16) !Buffer {
        const byte_len = @max(data.len * 2, 16);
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
            const vals = try dequantOrConvertToBf16(self.a, ckpt, name, t);
            defer self.a.free(vals);
            return self.allocUploadBf16(vals);
        }
        return self.allocZerosBf16(len);
    }

    pub fn loadQwenWeights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8) !void {
        const c = self.c;
        const p2 = c.patch_size * c.patch_size;
        const k_dim = 3 * p2;
        var nb: [256]u8 = undefined;

        const pw_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.weight", .{vp});
        const pw_t = try ckpt.get(pw_name);
        const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
        defer self.a.free(pw_raw);

        const collapsed = try self.a.alloc(u16, c.hidden_size * k_dim);
        defer self.a.free(collapsed);

        if (pw_t.rank == 5) {
            const is_hf = (pw_t.shape[1] == 3 and pw_t.shape[2] == c.temporal_patch_size);
            const t_dim = c.temporal_patch_size;
            const ps = c.patch_size;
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
        } else if (pw_t.rank == 2) {
            @memcpy(collapsed, pw_raw[0 .. c.hidden_size * k_dim]);
        } else {
            return error.InvalidCheckpoint;
        }
        self.patch_w = try self.allocUploadBf16(collapsed);

        const pb_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.bias", .{vp});
        self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
        self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

        const pos_name = try std.fmt.bufPrint(&nb, "{s}.pos_embed.weight", .{vp});
        const pos_bf16 = try self.loadTensorBf16(ckpt, pos_name);
        defer self.a.free(pos_bf16);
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

    pub fn loadGemma3Weights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8, mp: []const u8) !void {
        const c = self.c;
        const p2 = c.patch_size * c.patch_size;
        const k_dim = 3 * p2;
        var nb: [256]u8 = undefined;

        const pw_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.weight", .{vp});
        const pw_t = try ckpt.get(pw_name);
        const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
        defer self.a.free(pw_raw);

        const patch_out = try self.a.alloc(u16, c.hidden_size * k_dim);
        defer self.a.free(patch_out);
        if (pw_t.rank == 4) {
            const is_hf = (pw_t.shape[1] == 3 and pw_t.shape[2] == c.patch_size);
            const ps = c.patch_size;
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
            @memcpy(patch_out, pw_raw[0 .. c.hidden_size * k_dim]);
        }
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
            @memcpy(qkv_w_tmp[0..mat_elems], qw);
            @memcpy(qkv_w_tmp[mat_elems .. 2 * mat_elems], kw);
            @memcpy(qkv_w_tmp[2 * mat_elems .. 3 * mat_elems], vw);

            @memset(qkv_b_tmp, 0);
            inline for (.{ "q_proj", "k_proj", "v_proj" }, 0..) |proj_n, pi| {
                const bn = try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.{s}.bias", .{ vp, li, proj_n });
                if (ckpt.getOptional(bn)) |bt| {
                    const bv = try dequantOrConvertToBf16(self.a, ckpt, bn, bt);
                    defer self.a.free(bv);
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

    // Decode, resize, patch-pack, and encode an image from a local file path, file://, or data URI.
};
