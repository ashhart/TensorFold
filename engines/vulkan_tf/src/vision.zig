// Cross-platform Vulkan SPIR-V Vision Encoders for Qwen3.5-VL and Gemma 3 SigLIP.
const std = @import("std");
const gpu = @import("gpu.zig");
const gpu_pipeline = @import("gpu_pipeline.zig");
const vk = @import("vk.zig");
const spv = @import("spv.zig");
const st = @import("safetensors.zig");
const img = @import("image.zig");
const kops = @import("kernels_ops.zig");
const Buffer = gpu.Buffer;
const Pipeline = gpu.Pipeline;
const ceilDiv = kops.ceilDiv;
pub const VisionKind = @import("vision_config.zig").VisionKind;
pub const VisionConfig = @import("vision_config.zig").VisionConfig;
pub const buildVitLayerNorm = @import("vision_spirv.zig").buildVitLayerNorm;
pub const buildVitLayerNormWave32 = @import("vision_spirv.zig").buildVitLayerNormWave32;
pub const buildVitLinearAct = @import("vision_spirv.zig").buildVitLinearAct;
pub const buildVitAddBf16 = @import("vision_spirv.zig").buildVitAddBf16;
pub const buildVitApplyRopeQk = @import("vision_spirv.zig").buildVitApplyRopeQk;
pub const buildVitBidirAttn = @import("vision_spirv.zig").buildVitBidirAttn;
pub const buildVitGemma3PoolRmsNorm = @import("vision_spirv.zig").buildVitGemma3PoolRmsNorm;
pub const buildVitGemma3PoolRmsNormWave32 = @import("vision_spirv.zig").buildVitGemma3PoolRmsNormWave32;
pub const computeQwenPosEmbed = @import("vision_load.zig").computeQwenPosEmbed;
pub const computeQwenRopeTables = @import("vision_load.zig").computeQwenRopeTables;
pub const buildMultimodalPrompt = @import("vision_prompt.zig").buildMultimodalPrompt;

test {
    _ = @import("vision_config.zig");
    _ = @import("vision_spirv.zig");
    _ = @import("vision_load.zig");
    _ = @import("vision_prompt.zig");
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub inline fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

pub const VitLinearParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    act: u32,
    add_res: u32,
};

pub const VitAttnParams = extern struct {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
};

pub const VitPoolNormParams = extern struct {
    in_grid: u32,
    out_grid: u32,
    k_pool: u32,
    dim: u32,
    eps: f32,
    _pad: u32 = 0,
};

const VitBlockWeights = struct {
    norm1_w: Buffer,
    norm1_b: Buffer,
    qkv_w: Buffer,
    qkv_b: Buffer,
    proj_w: Buffer,
    proj_b: Buffer,
    norm2_w: Buffer,
    norm2_b: Buffer,
    fc1_w: Buffer,
    fc1_b: Buffer,
    fc2_w: Buffer,
    fc2_b: Buffer,
};

pub const EncodedImage = struct {
    embs: []f32,
    num_tokens: u32,
    hidden_size: u32,
    grid_h: u32,
    grid_w: u32,

    pub fn deinit(self: EncodedImage, a: std.mem.Allocator) void {
        a.free(self.embs);
    }

    pub fn toBf16(self: EncodedImage, a: std.mem.Allocator) ![]u16 {
        const out = try a.alloc(u16, self.embs.len);
        for (self.embs, 0..) |v, i| out[i] = f32ToBf16(v);
        return out;
    }
};

// Preserve the baseline's native-32 reduction topology and require full 32-lane subgroups.
pub fn canAdmitFullWave32(caps: gpu.DeviceCaps, has_full_subgroups: bool) bool {
    if (!has_full_subgroups) return false;
    if (caps.subgroup_size != 32 or caps.min_subgroup_size != 32 or caps.max_subgroup_size != 32) return false;
    const cfg = gpu_pipeline.computeStageSubgroupConfig(caps, has_full_subgroups, true);
    return cfg.attach_required_wave32 and
        (cfg.flags & vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) != 0;
}

// Admit the 1-barrier wave32 shader only under full-wave32 Vulkan guarantees; fall back to legacy otherwise.
pub fn createVisionNormPipelineWith(
    a: std.mem.Allocator,
    ctx: anytype,
    comptime create_fn: anytype,
    comptime destroy_fn: anytype,
    caps: gpu.DeviceCaps,
    has_full_subgroups: bool,
    comptime build_wave32: fn (std.mem.Allocator) anyerror![]u32,
    comptime build_legacy: fn (std.mem.Allocator) anyerror![]u32,
    name: []const u8,
) !Pipeline {
    if (canAdmitFullWave32(caps, has_full_subgroups)) {
        const spv_w32 = try build_wave32(a);
        defer a.free(spv_w32);
        const p = try create_fn(ctx, spv_w32, name, true);
        if (p.wave32) return p;
        destroy_fn(ctx, p);
    }
    const spv_legacy = try build_legacy(a);
    defer a.free(spv_legacy);
    return try create_fn(ctx, spv_legacy, name, false);
}

fn createVisionNormPipeline(
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    comptime build_wave32: fn (std.mem.Allocator) anyerror![]u32,
    comptime build_legacy: fn (std.mem.Allocator) anyerror![]u32,
    name: []const u8,
) !Pipeline {
    return createVisionNormPipelineWith(
        a,
        ctx,
        gpu.Context.createPipeline,
        gpu.Context.destroyPipeline,
        ctx.caps,
        ctx.has_full_subgroups,
        build_wave32,
        build_legacy,
        name,
    );
}

pub const VisionEncoder = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: VisionConfig,
    p_ln: Pipeline,
    p_lin: Pipeline,
    p_add: Pipeline,
    p_rope: Pipeline,
    p_attn: Pipeline,
    p_pool_norm: Pipeline,

    bufs: std.ArrayList(Buffer) = .empty,
    blocks: []VitBlockWeights,
    patch_w: Buffer = .{},
    patch_b: Buffer = .{},
    patch_has_bias: bool = false,
    patch_k: usize = 0,

    qwen_pos_f32: []f32 = &.{},
    merger_norm_w: ?Buffer = null,
    merger_norm_b: ?Buffer = null,
    merger_postshuffle: bool = false,
    merger_fc1_w: ?Buffer = null,
    merger_fc1_b: ?Buffer = null,
    merger_fc2_w: ?Buffer = null,
    merger_fc2_b: ?Buffer = null,

    siglip_pos_w: ?Buffer = null,
    post_ln_w: ?Buffer = null,
    post_ln_b: ?Buffer = null,
    gemma_norm_w_p1: ?Buffer = null,
    gemma_proj_w: ?Buffer = null,

    // Attempt to load a vision tower from model_dir; returns null for text-only models.
    pub fn tryInit(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8) !?VisionEncoder {
        const vc = (try VisionConfig.load(a, model_dir)) orelse return null;

        var ckpt = st.Checkpoint.openDir(a, model_dir) catch return null;
        defer ckpt.close();

        const v_prefix: []const u8 = switch (vc.kind) {
            .qwen35_vl => blk: {
                if (ckpt.getOptional("vision_tower.patch_embed.proj.weight") != null) break :blk "vision_tower";
                if (ckpt.getOptional("model.visual.patch_embed.proj.weight") != null) break :blk "model.visual";
                if (ckpt.getOptional("visual.patch_embed.proj.weight") != null) break :blk "visual";
                return null;
            },
            .gemma3_siglip => blk: {
                if (ckpt.getOptional("vision_tower.vision_model.embeddings.patch_embedding.weight") != null) break :blk "vision_tower.vision_model";
                if (ckpt.getOptional("model.vision_tower.vision_model.embeddings.patch_embedding.weight") != null) break :blk "model.vision_tower.vision_model";
                return null;
            },
            .none => return null,
        };

        const m_prefix: []const u8 = if (ckpt.getOptional("multi_modal_projector.mm_soft_emb_norm.weight") != null)
            "multi_modal_projector"
        else
            "model.multi_modal_projector";

        const lin_spv = try buildVitLinearAct(a);
        defer a.free(lin_spv);
        const add_spv = try buildVitAddBf16(a);
        defer a.free(add_spv);
        const rope_spv = try buildVitApplyRopeQk(a);
        defer a.free(rope_spv);
        const attn_spv = try buildVitBidirAttn(a);
        defer a.free(attn_spv);

        const p_ln = try createVisionNormPipeline(a, ctx, buildVitLayerNormWave32, buildVitLayerNorm, "vit_layer_norm");
        errdefer ctx.destroyPipeline(p_ln);
        const p_lin = try ctx.createPipeline(lin_spv, "vit_linear_act", true);
        errdefer ctx.destroyPipeline(p_lin);
        const p_add = try ctx.createPipeline(add_spv, "vit_add_bf16", false);
        errdefer ctx.destroyPipeline(p_add);
        const p_rope = try ctx.createPipeline(rope_spv, "vit_apply_rope_qk", false);
        errdefer ctx.destroyPipeline(p_rope);
        const p_attn = try ctx.createPipeline(attn_spv, "vit_bidir_attn", true);
        errdefer ctx.destroyPipeline(p_attn);
        const p_pool = try createVisionNormPipeline(a, ctx, buildVitGemma3PoolRmsNormWave32, buildVitGemma3PoolRmsNorm, "vit_gemma3_pool_rmsnorm");
        errdefer ctx.destroyPipeline(p_pool);

        var enc = VisionEncoder{
            .a = a,
            .ctx = ctx,
            .c = vc,
            .p_ln = p_ln,
            .p_lin = p_lin,
            .p_add = p_add,
            .p_rope = p_rope,
            .p_attn = p_attn,
            .p_pool_norm = p_pool,
            .blocks = try a.alloc(VitBlockWeights, vc.depth),
            .patch_k = 3 * vc.patch_size * vc.patch_size,
        };
        errdefer enc.deinit();

        if (vc.kind == .qwen35_vl) {
            try enc.loadQwenWeights(&ckpt, v_prefix);
        } else {
            try enc.loadGemma3Weights(&ckpt, v_prefix, m_prefix);
        }

        return enc;
    }

    pub fn deinit(self: *VisionEncoder) void {
        self.ctx.waitIdle() catch {};
        if (self.qwen_pos_f32.len > 0) self.a.free(self.qwen_pos_f32);
        self.a.free(self.blocks);
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        self.ctx.destroyPipeline(self.p_ln);
        self.ctx.destroyPipeline(self.p_lin);
        self.ctx.destroyPipeline(self.p_add);
        self.ctx.destroyPipeline(self.p_rope);
        self.ctx.destroyPipeline(self.p_attn);
        self.ctx.destroyPipeline(self.p_pool_norm);
    }

    pub const allocUploadBf16 = @import("vision_load.zig").allocUploadBf16;

    pub const allocZerosBf16 = @import("vision_load.zig").allocZerosBf16;

    pub const loadTensorBf16 = @import("vision_load.zig").loadTensorBf16;

    pub const uploadTensorBf16 = @import("vision_load.zig").uploadTensorBf16;

    pub const uploadOptionalBiasBf16 = @import("vision_load.zig").uploadOptionalBiasBf16;

    pub const loadQwenWeights = @import("vision_load.zig").loadQwenWeights;

    pub const loadGemma3Weights = @import("vision_load.zig").loadGemma3Weights;

    // Decode, resize, patch-pack, and encode an image from a local file path, file://, or data URI.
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

    fn dispatchLayerNorm(self: *const VisionEncoder, enc: *gpu.Encoder, x: Buffer, w: Buffer, b: Buffer, out: Buffer, rows: usize, dim: usize) void {
        enc.setPipeline(self.p_ln);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setU32Pair(@intCast(rows), @intCast(dim), 4);
        enc.setF32U32(self.c.layer_norm_eps, 0, 5);
        enc.dispatchGroups(@intCast(rows), 1, 1);
    }

    fn dispatchLinear(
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

test "vision spirv kernels validate and qwen 2d pos/rope tables" {
    const a = std.testing.allocator;

    const k1 = try buildVitLayerNorm(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildVitLinearAct(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildVitAddBf16(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildVitApplyRopeQk(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const k5 = try buildVitBidirAttn(a);
    defer a.free(k5);
    try spv.validateModule(k5);

    const k6 = try buildVitGemma3PoolRmsNorm(a);
    defer a.free(k6);
    try spv.validateModule(k6);

    const vc = VisionConfig{
        .kind = .qwen35_vl,
        .hidden_size = 64,
        .num_heads = 4,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
    };
    const pos_f32 = try a.alloc(f32, 16 * 64);
    defer a.free(pos_f32);
    for (pos_f32, 0..) |*v, i| v.* = @floatFromInt(i % 17);
    const pos_out = try a.alloc(u16, 4 * 64);
    defer a.free(pos_out);
    computeQwenPosEmbed(vc, pos_f32, pos_out, 2, 2);

    const cos_t = try a.alloc(f32, 4 * 8);
    defer a.free(cos_t);
    const sin_t = try a.alloc(f32, 4 * 8);
    defer a.free(sin_t);
    computeQwenRopeTables(vc, cos_t, sin_t, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cos_t[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sin_t[0], 1e-6);
}
