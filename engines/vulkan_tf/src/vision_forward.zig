//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const gpu = @import("gpu.zig");
const img = @import("image.zig");
const Buffer = owner.Buffer;
const ceilDiv = owner.ceilDiv;
const bf16ToF32 = owner.bf16ToF32;
const VitLinearParams = owner.VitLinearParams;
const VitAttnParams = owner.VitAttnParams;
const VitPoolNormParams = owner.VitPoolNormParams;
const EncodedImage = owner.EncodedImage;
const VisionEncoder = owner.VisionEncoder;
const computeQwenPosEmbed = owner.computeQwenPosEmbed;
const computeQwenRopeTables = owner.computeQwenRopeTables;

pub const Methods = struct {
    pub fn encodeImage(self: *VisionEncoder, a: std.mem.Allocator, source: []const u8) !EncodedImage {
        const raw_bytes = try img.loadImageSource(a, source);
        defer a.free(raw_bytes);

        const c = self.c;
        if (c.kind == .qwen35_vl) {
            const orig = try img.probeImageSize(raw_bytes);
            const factor: u32 = @intCast(c.patch_size * c.spatial_merge_size);
            const hw = img.smartResizeQwen(orig[1], orig[0], factor, c.min_pixels, c.max_pixels);
            const rgb = try img.decodeAndResize(a, raw_bytes, hw[1], hw[0]);
            defer rgb.deinit(a);
            const patches = try img.packQwenPatchesF32(a, rgb, @intCast(c.patch_size), @intCast(c.spatial_merge_size));
            defer a.free(patches);
            return self.encodePatches(a, patches, @intCast(hw[0] / c.patch_size), @intCast(hw[1] / c.patch_size));
        } else {
            const sz: u32 = @intCast(c.image_size);
            const rgb = try img.decodeAndResize(a, raw_bytes, sz, sz);
            defer rgb.deinit(a);
            const patches = try img.packSiglipPatchesF32(a, rgb, @intCast(c.patch_size));
            defer a.free(patches);
            const g: u32 = @intCast(c.image_size / c.patch_size);
            return self.encodePatches(a, patches, g, g);
        }
    }

    pub fn encodePatchesBf16(self: *VisionEncoder, a: std.mem.Allocator, patches_bf16: []const u16, grid_h: u32, grid_w: u32) !EncodedImage {
        const patches_f32 = try a.alloc(f32, patches_bf16.len);
        defer a.free(patches_f32);
        for (patches_bf16, 0..) |v, i| patches_f32[i] = bf16ToF32(v);
        return self.encodePatches(a, patches_f32, grid_h, grid_w);
    }

    // Run the Vulkan ViT pipeline on pre-packed F32 patches [grid_h * grid_w, 3 * P * P].
    pub fn encodePatches(self: *VisionEncoder, a: std.mem.Allocator, patches_f32: []const f32, grid_h: u32, grid_w: u32) !EncodedImage {
        const c = self.c;
        const n_patches: usize = @as(usize, grid_h) * grid_w;
        const vh = c.hidden_size;
        const vi = c.intermediate_size;
        const hd = c.headDim();
        const out_h = c.out_hidden_size;

        const out_tokens: usize = if (c.kind == .qwen35_vl)
            n_patches / (c.spatial_merge_size * c.spatial_merge_size)
        else
            c.mm_tokens_per_image;

        const patch_buf = try self.ctx.allocDeviceBuffer(patches_f32.len * 4);
        defer self.ctx.freeBuffer(patch_buf);
        try self.ctx.upload(patch_buf, 0, std.mem.sliceAsBytes(patches_f32));

        const x_buf = try self.ctx.allocDeviceBuffer(n_patches * vh * 4);
        defer self.ctx.freeBuffer(x_buf);
        const norm_buf = try self.ctx.allocDeviceBuffer(n_patches * vh * 4);
        defer self.ctx.freeBuffer(norm_buf);
        const qkv_buf = try self.ctx.allocDeviceBuffer(n_patches * 3 * vh * 4);
        defer self.ctx.freeBuffer(qkv_buf);
        const attn_buf = try self.ctx.allocDeviceBuffer(n_patches * vh * 4);
        defer self.ctx.freeBuffer(attn_buf);
        const mlp_buf = try self.ctx.allocDeviceBuffer(n_patches * vi * 4);
        defer self.ctx.freeBuffer(mlp_buf);
        const out_buf = try self.ctx.allocDeviceBuffer(out_tokens * out_h * 4);
        defer self.ctx.freeBuffer(out_buf);

        var pos_buf: ?Buffer = null;
        var cos_buf: ?Buffer = null;
        var sin_buf: ?Buffer = null;
        var merge_buf: ?Buffer = null;
        defer {
            if (pos_buf) |b| self.ctx.freeBuffer(b);
            if (cos_buf) |b| self.ctx.freeBuffer(b);
            if (sin_buf) |b| self.ctx.freeBuffer(b);
            if (merge_buf) |b| self.ctx.freeBuffer(b);
        }

        if (c.kind == .qwen35_vl) {
            const pos_host = try a.alloc(u16, n_patches * vh);
            defer a.free(pos_host);
            computeQwenPosEmbed(c, self.qwen_pos_f32, pos_host, grid_h, grid_w);
            const pb = try self.ctx.allocDeviceBuffer(pos_host.len * 2);
            pos_buf = pb;
            try self.ctx.upload(pb, 0, std.mem.sliceAsBytes(pos_host));

            const half_d = hd / 2;
            const cos_host = try a.alloc(f32, n_patches * half_d);
            defer a.free(cos_host);
            const sin_host = try a.alloc(f32, n_patches * half_d);
            defer a.free(sin_host);
            computeQwenRopeTables(c, cos_host, sin_host, grid_h, grid_w);

            const cb_dev = try self.ctx.allocDeviceBuffer(cos_host.len * 4);
            cos_buf = cb_dev;
            try self.ctx.upload(cb_dev, 0, std.mem.sliceAsBytes(cos_host));
            const sb_dev = try self.ctx.allocDeviceBuffer(sin_host.len * 4);
            sin_buf = sb_dev;
            try self.ctx.upload(sb_dev, 0, std.mem.sliceAsBytes(sin_host));

            const merged_dim = vh * c.spatial_merge_size * c.spatial_merge_size;
            merge_buf = try self.ctx.allocDeviceBuffer(out_tokens * merged_dim * 4);
        }

        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        self.dispatchLinear(&enc, patch_buf, self.patch_w, self.patch_b, x_buf, n_patches, vh, self.patch_k, self.patch_has_bias, 0, false);
        enc.barrier();

        const pos_src = if (c.kind == .qwen35_vl) pos_buf.? else self.siglip_pos_w.?;
        const total_x: u32 = @intCast(n_patches * vh);
        enc.setPipeline(self.p_add);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(pos_src, 0, 1);
        enc.setU32Pair(total_x, 0, 2);
        enc.dispatchGroups(ceilDiv(total_x, 256), 1, 1);
        enc.barrier();

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (self.blocks) |blk| {
            self.dispatchLayerNorm(&enc, x_buf, blk.norm1_w, blk.norm1_b, norm_buf, n_patches, vh);
            enc.barrier();

            self.dispatchLinear(&enc, norm_buf, blk.qkv_w, blk.qkv_b, qkv_buf, n_patches, 3 * vh, vh, true, 0, false);
            enc.barrier();

            if (c.kind == .qwen35_vl) {
                enc.setPipeline(self.p_rope);
                enc.setBuffer(qkv_buf, 0, 0);
                enc.setBuffer(cos_buf.?, 0, 1);
                enc.setBuffer(sin_buf.?, 0, 2);
                enc.setU32Pair(@intCast(n_patches), @intCast(c.num_heads), 3);
                enc.setU32Pair(@intCast(hd), 0, 4);
                enc.dispatchGroups(@intCast(c.num_heads), @intCast(n_patches), 1);
                enc.barrier();
            }

            enc.setPipeline(self.p_attn);
            enc.setBuffer(qkv_buf, 0, 0);
            enc.setBuffer(attn_buf, 0, 1);
            enc.setValue(VitAttnParams{
                .seq_len = @intCast(n_patches),
                .num_heads = @intCast(c.num_heads),
                .head_dim = @intCast(hd),
                .scale = attn_scale,
            }, 2);
            enc.dispatchGroups(@intCast(c.num_heads), @intCast(n_patches), 1);
            enc.barrier();

            self.dispatchLinear(&enc, attn_buf, blk.proj_w, blk.proj_b, x_buf, n_patches, vh, vh, true, 0, true);
            enc.barrier();

            self.dispatchLayerNorm(&enc, x_buf, blk.norm2_w, blk.norm2_b, norm_buf, n_patches, vh);
            enc.barrier();

            self.dispatchLinear(&enc, norm_buf, blk.fc1_w, blk.fc1_b, mlp_buf, n_patches, vi, vh, true, 1, false);
            enc.barrier();

            self.dispatchLinear(&enc, mlp_buf, blk.fc2_w, blk.fc2_b, x_buf, n_patches, vh, vi, true, 0, true);
            enc.barrier();
        }

        if (c.kind == .qwen35_vl) {
            const merged_dim = vh * c.spatial_merge_size * c.spatial_merge_size;
            if (self.merger_postshuffle) {
                self.dispatchLayerNorm(&enc, x_buf, self.merger_norm_w.?, self.merger_norm_b.?, norm_buf, out_tokens, merged_dim);
            } else {
                self.dispatchLayerNorm(&enc, x_buf, self.merger_norm_w.?, self.merger_norm_b.?, norm_buf, n_patches, vh);
            }
            enc.barrier();

            self.dispatchLinear(&enc, norm_buf, self.merger_fc1_w.?, self.merger_fc1_b.?, merge_buf.?, out_tokens, merged_dim, merged_dim, true, 2, false);
            enc.barrier();

            self.dispatchLinear(&enc, merge_buf.?, self.merger_fc2_w.?, self.merger_fc2_b.?, out_buf, out_tokens, out_h, merged_dim, true, 0, false);
            enc.barrier();
        } else {
            self.dispatchLayerNorm(&enc, x_buf, self.post_ln_w.?, self.post_ln_b.?, norm_buf, n_patches, vh);
            enc.barrier();

            const out_grid: u32 = @intFromFloat(@sqrt(@as(f64, @floatFromInt(out_tokens))));
            const k_pool: u32 = grid_h / out_grid;
            enc.setPipeline(self.p_pool_norm);
            enc.setBuffer(norm_buf, 0, 0);
            enc.setBuffer(self.gemma_norm_w_p1.?, 0, 1);
            enc.setBuffer(attn_buf, 0, 2);
            enc.setValue(VitPoolNormParams{
                .in_grid = grid_h,
                .out_grid = out_grid,
                .k_pool = k_pool,
                .dim = @intCast(vh),
                .eps = c.layer_norm_eps,
            }, 3);
            enc.dispatchGroups(@intCast(out_tokens), 1, 1);
            enc.barrier();

            self.dispatchLinear(&enc, attn_buf, self.gemma_proj_w.?, self.patch_b, out_buf, out_tokens, out_h, vh, false, 0, false);
            enc.barrier();
        }

        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        const embs = try a.alloc(f32, out_tokens * out_h);
        errdefer a.free(embs);
        try self.ctx.download(out_buf, 0, std.mem.sliceAsBytes(embs));
        return .{
            .embs = embs,
            .num_tokens = @intCast(out_tokens),
            .hidden_size = @intCast(out_h),
            .grid_h = grid_h,
            .grid_w = grid_w,
        };
    }

    pub fn dispatchLayerNorm(self: *const VisionEncoder, enc: *gpu.Encoder, x: Buffer, w: Buffer, b: Buffer, out: Buffer, rows: usize, dim: usize) void {
        enc.setPipeline(self.p_ln);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setU32Pair(@intCast(rows), @intCast(dim), 4);
        enc.setF32U32(self.c.layer_norm_eps, 0, 5);
        enc.dispatchGroups(@intCast(rows), 1, 1);
    }

    pub fn dispatchLinear(
        self: *const VisionEncoder,
        enc: *gpu.Encoder,
        x: Buffer,
        w: Buffer,
        b: Buffer,
        y: Buffer,
        rows: usize,
        n: usize,
        k: usize,
        has_bias: bool,
        act: u32,
        add_res: bool,
    ) void {
        enc.setPipeline(self.p_lin);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(VitLinearParams{
            .rows = @intCast(rows),
            .n = @intCast(n),
            .k = @intCast(k),
            .has_bias = if (has_bias) 1 else 0,
            .act = act,
            .add_res = if (add_res) 1 else 0,
        }, 4);
        enc.dispatchGroups(ceilDiv(@intCast(n), 4), ceilDiv(@intCast(rows), 4), 1);
    }
};
