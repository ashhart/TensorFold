//! vision: encodeImage, encodePatches, dispatchLayerNorm, dispatchLinear in their own module.
const owner_mod = @import("vision.zig");
const Buffer = owner_mod.Buffer;
const EncodedImage = owner_mod.EncodedImage;
const VisionEncoder = owner_mod.VisionEncoder;
const VitAddParams = owner_mod.VitAddParams;
const VitAttnParams = owner_mod.VitAttnParams;
const VitLinearParams = owner_mod.VitLinearParams;
const VitLnParams = owner_mod.VitLnParams;
const VitPoolNormParams = owner_mod.VitPoolNormParams;
const VitRopeParams = owner_mod.VitRopeParams;
const VisionConfig = owner_mod.VisionConfig;
const img = owner_mod.img;
const mtl = owner_mod.mtl;
const std = owner_mod.std;
const computeQwenPosEmbed = owner_mod.VisionEncoder.computeQwenPosEmbed;
const computeQwenRopeTables = owner_mod.VisionEncoder.computeQwenRopeTables;
const deinit = owner_mod.VisionEncoder.deinit;

pub const Methods = struct {
    pub fn encodeImage(self: *VisionEncoder, a: std.mem.Allocator, source: []const u8) !EncodedImage {
        const raw_bytes = try img.loadImageSource(a, source);
        defer a.free(raw_bytes);

        const c = self.c;
        if (c.kind == .qwen35_vl) {
            const orig = try img.probeImageSize(raw_bytes);
            const factor: u32 = @intCast(c.patch_size * c.spatial_merge_size);
            const hw = img.smartResizeQwen(orig[1], orig[0], factor, c.min_pixels, c.max_pixels);
            if (hw[0] == 0 or hw[1] == 0) return error.InvalidImage;
            const rgb = try img.decodeAndResize(a, raw_bytes, hw[1], hw[0]);
            defer rgb.deinit(a);
            const patches = try img.packQwenPatches(a, rgb, @intCast(c.patch_size), @intCast(c.spatial_merge_size));
            defer a.free(patches);
            return self.encodePatches(a, patches, @intCast(hw[0] / c.patch_size), @intCast(hw[1] / c.patch_size));
        } else {
            const sz: u32 = @intCast(c.image_size);
            const rgb = try img.decodeAndResize(a, raw_bytes, sz, sz);
            defer rgb.deinit(a);
            const patches = try img.packSiglipPatches(a, rgb, @intCast(c.patch_size));
            defer a.free(patches);
            const g: u32 = @intCast(c.image_size / c.patch_size);
            return self.encodePatches(a, patches, g, g);
        }
    }

    pub fn encodePatches(self: *VisionEncoder, a: std.mem.Allocator, patches_bf16: []const u16, grid_h: u32, grid_w: u32) !EncodedImage {
        try checkPatchGeometry(self.c, self.patch_k, patches_bf16.len, grid_h, grid_w);
        if (!self.ctx.canReset()) return error.ModelBusy;
        if (!owner_mod.releaseRetainedWorkSlots(self.ctx, &self.retained_work)) return error.ModelBusy;
        defer _ = owner_mod.releaseRetainedWorkSlots(self.ctx, &self.retained_work);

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

        // Retain temporary work buffers across unproven waits so GPU timeout never frees in-flight memory.
        const patch_buf = try allocWorkSlot(self.ctx, &self.retained_work[0], patches_bf16.len * 2);
        @memcpy(patch_buf.slice(u16, patches_bf16.len), patches_bf16);

        const x_buf = try allocWorkSlot(self.ctx, &self.retained_work[1], n_patches * vh * 2);
        const norm_buf = try allocWorkSlot(self.ctx, &self.retained_work[2], n_patches * vh * 2);
        const qkv_buf = try allocWorkSlot(self.ctx, &self.retained_work[3], n_patches * 3 * vh * 2);
        const attn_buf = try allocWorkSlot(self.ctx, &self.retained_work[4], n_patches * vh * 2);
        const mlp_buf = try allocWorkSlot(self.ctx, &self.retained_work[5], n_patches * vi * 2);
        const out_buf = try allocWorkSlot(self.ctx, &self.retained_work[6], out_tokens * out_h * 2);

        if (c.kind == .qwen35_vl) {
            const pb = try allocWorkSlot(self.ctx, &self.retained_work[7], n_patches * vh * 2);
            try self.computeQwenPosEmbed(pb.slice(u16, n_patches * vh), grid_h, grid_w);

            const half_d = hd / 2;
            try allocRopePair(self.ctx, n_patches * half_d * 4, &self.retained_work[8], &self.retained_work[9]);
            try self.computeQwenRopeTables(
                self.retained_work[8].?.slice(f32, n_patches * half_d),
                self.retained_work[9].?.slice(f32, n_patches * half_d),
                grid_h,
                grid_w,
            );

            const merged_dim = vh * c.spatial_merge_size * c.spatial_merge_size;
            _ = try allocWorkSlot(self.ctx, &self.retained_work[10], out_tokens * merged_dim * 2);
        }
        const pos_buf = self.retained_work[7];
        const cos_buf = self.retained_work[8];
        const sin_buf = self.retained_work[9];
        const merge_buf = self.retained_work[10];

        // Make temporary buffers visible to Metal 4 ResidencySet before encoding
        self.ctx.commitResidency();

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 1. Patch embedding linear projection -> x_buf [n_patches, vh]
        self.dispatchLinear(&enc, patch_buf, self.patch_w, self.patch_b, x_buf, n_patches, vh, self.patch_k, self.patch_has_bias, 0, false);
        enc.barrier();

        // 2. Add 2D positional embedding
        const pos_src = if (c.kind == .qwen35_vl) pos_buf.? else self.siglip_pos_w.?;
        const total_x: u32 = @intCast(n_patches * vh);
        enc.setPipeline(self.p_add);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(pos_src, 0, 1);
        enc.setValue(VitAddParams{ .count = total_x }, 2);
        enc.dispatchThreads(.{ .width = total_x, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // 3. ViT transformer blocks
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (self.blocks) |blk| {
            // norm1(x) -> norm_buf
            self.dispatchLayerNorm(&enc, x_buf, blk.norm1_w, blk.norm1_b, norm_buf, n_patches, vh);
            enc.barrier();

            // qkv(norm_buf) -> qkv_buf [N, 3 * vh]
            self.dispatchLinear(&enc, norm_buf, blk.qkv_w, blk.qkv_b, qkv_buf, n_patches, 3 * vh, vh, true, 0, false);
            enc.barrier();

            // Optional 2D Vision RoPE (Qwen3.5-VL)
            if (c.kind == .qwen35_vl) {
                enc.setPipeline(self.p_rope);
                enc.setBuffer(qkv_buf, 0, 0);
                enc.setBuffer(cos_buf.?, 0, 1);
                enc.setBuffer(sin_buf.?, 0, 2);
                enc.setValue(VitRopeParams{
                    .seq_len = @intCast(n_patches),
                    .num_heads = @intCast(c.num_heads),
                    .head_dim = @intCast(hd),
                }, 3);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = n_patches, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }

            // Bidirectional self-attention -> attn_buf [N, vh]
            enc.setPipeline(self.p_attn);
            enc.setBuffer(qkv_buf, 0, 0);
            enc.setBuffer(attn_buf, 0, 1);
            enc.setValue(VitAttnParams{
                .seq_len = @intCast(n_patches),
                .num_heads = @intCast(c.num_heads),
                .head_dim = @intCast(hd),
                .scale = attn_scale,
            }, 2);
            enc.dispatchGroups(.{ .width = c.num_heads, .height = n_patches, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            // proj(attn_buf) + residual -> x_buf
            self.dispatchLinear(&enc, attn_buf, blk.proj_w, blk.proj_b, x_buf, n_patches, vh, vh, true, 0, true);
            enc.barrier();

            // norm2(x) -> norm_buf
            self.dispatchLayerNorm(&enc, x_buf, blk.norm2_w, blk.norm2_b, norm_buf, n_patches, vh);
            enc.barrier();

            // fc1(norm_buf) + gelu_pytorch_tanh -> mlp_buf
            self.dispatchLinear(&enc, norm_buf, blk.fc1_w, blk.fc1_b, mlp_buf, n_patches, vi, vh, true, 1, false);
            enc.barrier();

            // fc2(mlp_buf) + residual -> x_buf
            self.dispatchLinear(&enc, mlp_buf, blk.fc2_w, blk.fc2_b, x_buf, n_patches, vh, vi, true, 0, true);
            enc.barrier();
        }

        // 4. Spatial merger / multimodal projector -> out_buf [out_tokens, out_h]
        if (c.kind == .qwen35_vl) {
            const merged_dim = vh * c.spatial_merge_size * c.spatial_merge_size;
            if (self.merger_postshuffle) {
                self.dispatchLayerNorm(&enc, x_buf, self.merger_norm_w.?, self.merger_norm_b.?, norm_buf, out_tokens, merged_dim);
            } else {
                self.dispatchLayerNorm(&enc, x_buf, self.merger_norm_w.?, self.merger_norm_b.?, norm_buf, n_patches, vh);
            }
            enc.barrier();

            // linear_fc1 + exact GELU (act = 2) -> merge_buf [out_tokens, merged_dim]
            self.dispatchLinear(&enc, norm_buf, self.merger_fc1_w.?, self.merger_fc1_b.?, merge_buf.?, out_tokens, merged_dim, merged_dim, true, 2, false);
            enc.barrier();

            // linear_fc2 -> out_buf [out_tokens, out_h]
            self.dispatchLinear(&enc, merge_buf.?, self.merger_fc2_w.?, self.merger_fc2_b.?, out_buf, out_tokens, out_h, merged_dim, true, 0, false);
            enc.barrier();
        } else {
            // SigLIP post_layernorm -> norm_buf [n_patches, vh]
            self.dispatchLayerNorm(&enc, x_buf, self.post_ln_w.?, self.post_ln_b.?, norm_buf, n_patches, vh);
            enc.barrier();

            // AvgPool2d + Gemma3RMSNorm (+1-centered) -> attn_buf [out_tokens, vh]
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
            enc.dispatchGroups(.{ .width = out_tokens, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // Multimodal linear projection -> out_buf [out_tokens, out_h] (no bias)
            self.dispatchLinear(&enc, attn_buf, self.gemma_proj_w.?, self.patch_b, out_buf, out_tokens, out_h, vh, false, 0, false);
            enc.barrier();
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        const embs = try a.alloc(u16, out_tokens * out_h);
        @memcpy(embs, out_buf.slice(u16, out_tokens * out_h));
        return .{
            .embs = embs,
            .num_tokens = @intCast(out_tokens),
            .hidden_size = @intCast(out_h),
            .grid_h = grid_h,
            .grid_w = grid_w,
        };
    }

    pub fn dispatchLayerNorm(self: *const VisionEncoder, enc: *mtl.Encoder, x: Buffer, w: Buffer, b: Buffer, out: Buffer, rows: usize, dim: usize) void {
        enc.setPipeline(self.p_ln);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(VitLnParams{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = self.c.layer_norm_eps }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn dispatchLinear(
        self: *const VisionEncoder,
        enc: *mtl.Encoder,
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
            .N = @intCast(n),
            .K = @intCast(k),
            .has_bias = if (has_bias) 1 else 0,
            .act = act,
            .add_res = if (add_res) 1 else 0,
        }, 4);
        enc.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
};

/// Refuses patches or a grid that the work buffers, position tables, merger or pooling were not sized for.
pub fn checkPatchGeometry(c: VisionConfig, patch_k: usize, patch_elems: usize, grid_h: u32, grid_w: u32) error{InvalidVisionGeometry}!void {
    const bad = error.InvalidVisionGeometry;
    if (grid_h == 0 or grid_w == 0) return bad;
    const n_patches = std.math.mul(usize, grid_h, grid_w) catch return bad;
    if ((std.math.mul(usize, n_patches, patch_k) catch return bad) != patch_elems) return bad;
    const widest = @max(std.math.mul(usize, 3, c.hidden_size) catch return bad, c.intermediate_size);
    _ = std.math.mul(usize, std.math.mul(usize, n_patches, widest) catch return bad, 2) catch return bad;
    if (std.math.cast(u32, std.math.mul(usize, n_patches, c.hidden_size) catch return bad) == null) return bad;
    switch (c.kind) {
        .qwen35_vl => {
            const ms = c.spatial_merge_size;
            if (ms == 0 or grid_h % ms != 0 or grid_w % ms != 0) return bad;
        },
        .gemma3_siglip => {
            if (c.patch_size == 0 or grid_h != c.image_size / c.patch_size or grid_w != grid_h) return bad;
            if (c.mm_tokens_per_image == 0) return bad;
            const out_grid = std.math.sqrt(c.mm_tokens_per_image);
            if (out_grid == 0 or out_grid * out_grid != c.mm_tokens_per_image or grid_h % out_grid != 0) return bad;
        },
        .none => return bad,
    }
}

pub fn allocWorkSlot(ctx: anytype, slot: *?Buffer, bytes: usize) !Buffer {
    const b = try ctx.allocBuffer(bytes);
    slot.* = b;
    return b;
}

fn allocRopePair(ctx: anytype, bytes: usize, cos_buf: *?Buffer, sin_buf: *?Buffer) !void {
    cos_buf.* = try ctx.allocBuffer(bytes);
    sin_buf.* = try ctx.allocBuffer(bytes);
}

test "vision RoPE pair cleanup sees every successful acquisition" {
    const t = std.testing;
    const Fake = struct {
        bytes: [2][16]u8 = @splat(@splat(0)),
        active: [2]bool = @splat(false),
        attempt: usize = 0,
        freed: usize = 0,
        fail_at: usize,
        pub fn allocBuffer(ctx: *@This(), len: usize) !Buffer {
            ctx.attempt += 1;
            if (ctx.attempt == ctx.fail_at) return error.BufferAllocFailed;
            const i = ctx.attempt - 1;
            ctx.active[i] = true;
            return .{ .id = @ptrCast(&ctx.bytes[i]), .gpu_addr = i, .ptr = &ctx.bytes[i], .len = len };
        }
        pub fn freeBuffer(ctx: *@This(), b: Buffer) void {
            std.debug.assert(ctx.active[b.gpu_addr]);
            ctx.active[b.gpu_addr] = false;
            ctx.freed += 1;
        }
    };
    for ([_]usize{ 1, 2, 3 }) |fail_at| {
        var ctx: Fake = .{ .fail_at = fail_at };
        {
            var cos_buf: ?Buffer = null;
            var sin_buf: ?Buffer = null;
            defer {
                if (cos_buf) |b| ctx.freeBuffer(b);
                if (sin_buf) |b| ctx.freeBuffer(b);
            }
            const result = allocRopePair(&ctx, 16, &cos_buf, &sin_buf);
            if (fail_at <= 2) try t.expectError(error.BufferAllocFailed, result) else try result;
            if (fail_at > 2) {
                try t.expectEqual(@as(usize, 16), cos_buf.?.len);
                try t.expectEqual(@as(usize, 16), sin_buf.?.len);
            }
        }
        try t.expect(!ctx.active[0] and !ctx.active[1]);
        try t.expectEqual(@min(fail_at - 1, 2), ctx.freed);
    }
}

test "vision encodePatches refuses patches that do not fill the grid before allocating" {
    const t = std.testing;
    const qwen: VisionConfig = .{ .kind = .qwen35_vl, .hidden_size = 32, .intermediate_size = 64, .num_heads = 2, .patch_size = 2 };
    const gemma: VisionConfig = .{ .kind = .gemma3_siglip, .hidden_size = 32, .intermediate_size = 64, .num_heads = 2, .patch_size = 2, .image_size = 8, .mm_tokens_per_image = 4 };
    const wide: VisionConfig = .{ .kind = .qwen35_vl, .hidden_size = 1 << 20, .intermediate_size = 64, .num_heads = 2, .patch_size = 2 };
    const patches = try t.allocator.alloc(u16, 64 * 64 * 12);
    defer t.allocator.free(patches);
    @memset(patches, 0);
    const Case = struct { c: VisionConfig, n: usize, gh: u32, gw: u32 };
    const cases = [_]Case{
        .{ .c = qwen, .n = 8 * 12 - 1, .gh = 4, .gw = 2 }, // short patch buffer
        .{ .c = qwen, .n = 8 * 12 + 1, .gh = 4, .gw = 2 }, // long patch buffer
        .{ .c = qwen, .n = 0, .gh = 0, .gw = 2 }, // empty grid
        .{ .c = qwen, .n = 6 * 12, .gh = 3, .gw = 2 }, // grid not a multiple of the 2x2 merge
        .{ .c = qwen, .n = 0, .gh = std.math.maxInt(u32), .gw = std.math.maxInt(u32) }, // patch count overflows
        .{ .c = wide, .n = 64 * 64 * 12, .gh = 64, .gw = 64 }, // n_patches * hidden past u32
        .{ .c = gemma, .n = 4 * 12, .gh = 2, .gw = 2 }, // SigLIP grid smaller than its 4x4 position table
        .{ .c = gemma, .n = 8 * 12, .gh = 4, .gw = 2 }, // SigLIP grid not square
    };
    for (cases) |case| {
        var enc: VisionEncoder = undefined;
        enc.c = case.c;
        enc.patch_k = 12;
        try t.expectError(error.InvalidVisionGeometry, enc.encodePatches(t.allocator, patches[0..case.n], case.gh, case.gw));
    }
    try checkPatchGeometry(qwen, 12, 8 * 12, 4, 2);
    try checkPatchGeometry(gemma, 12, 16 * 12, 4, 4);
}
