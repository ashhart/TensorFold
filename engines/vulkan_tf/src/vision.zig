// Cross-platform Vulkan SPIR-V Vision Encoders for Qwen3.5-VL and Gemma 3 SigLIP.
pub const std = @import("std");
pub const gpu = @import("gpu.zig");
pub const spv = @import("spv.zig");
pub const st = @import("safetensors.zig");
pub const img = @import("image.zig");
pub const tok_mod = @import("tokenizer.zig");
pub const kops = @import("kernels_ops.zig");

pub const Builder = spv.Builder;
pub const Buffer = gpu.Buffer;
pub const Pipeline = gpu.Pipeline;
pub const ceilDiv = kops.ceilDiv;

pub const VisionKind = @import("vision_config.zig").VisionKind;
pub const VisionConfig = @import("vision_config.zig").VisionConfig;
pub const getUsize = @import("vision_config.zig").getUsize;
pub const getF32 = @import("vision_config.zig").getF32;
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

pub const VitLinearParams = @import("vision_norm.zig").VitLinearParams;
pub const VitAttnParams = @import("vision_norm.zig").VitAttnParams;
pub const VitPoolNormParams = @import("vision_norm.zig").VitPoolNormParams;
pub const loadParamU32 = @import("vision_norm.zig").loadParamU32;
pub const loadParamF32 = @import("vision_norm.zig").loadParamF32;
pub const emitWave32Sum = @import("vision_norm.zig").emitWave32Sum;
pub const emitWgSum = @import("vision_norm.zig").emitWgSum;
pub const emitGeluTanh = @import("vision_norm.zig").emitGeluTanh;
pub const emitGeluExact = @import("vision_norm.zig").emitGeluExact;
pub const buildVitLayerNorm = @import("vision_norm.zig").buildVitLayerNorm;
pub const buildVitLinearAct = @import("vision_linear.zig").buildVitLinearAct;
pub const buildVitAddBf16 = @import("vision_linear.zig").buildVitAddBf16;
pub const buildVitApplyRopeQk = @import("vision_linear.zig").buildVitApplyRopeQk;
pub const buildVitBidirAttn = @import("vision_attention.zig").buildVitBidirAttn;
pub const buildVitGemma3PoolRmsNorm = @import("vision_attention.zig").buildVitGemma3PoolRmsNorm;
pub const VitBlockWeights = struct {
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

        const ln_spv = try buildVitLayerNorm(a);
        defer a.free(ln_spv);
        const lin_spv = try buildVitLinearAct(a);
        defer a.free(lin_spv);
        const add_spv = try buildVitAddBf16(a);
        defer a.free(add_spv);
        const rope_spv = try buildVitApplyRopeQk(a);
        defer a.free(rope_spv);
        const attn_spv = try buildVitBidirAttn(a);
        defer a.free(attn_spv);
        const pool_spv = try buildVitGemma3PoolRmsNorm(a);
        defer a.free(pool_spv);

        const p_ln = try ctx.createPipeline(ln_spv, "vit_layer_norm", false);
        errdefer ctx.destroyPipeline(p_ln);
        const p_lin = try ctx.createPipeline(lin_spv, "vit_linear_act", true);
        errdefer ctx.destroyPipeline(p_lin);
        const p_add = try ctx.createPipeline(add_spv, "vit_add_bf16", false);
        errdefer ctx.destroyPipeline(p_add);
        const p_rope = try ctx.createPipeline(rope_spv, "vit_apply_rope_qk", false);
        errdefer ctx.destroyPipeline(p_rope);
        const p_attn = try ctx.createPipeline(attn_spv, "vit_bidir_attn", true);
        errdefer ctx.destroyPipeline(p_attn);
        const p_pool = try ctx.createPipeline(pool_spv, "vit_gemma3_pool_rmsnorm", false);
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

    pub const allocUploadBf16 = @import("vision_weights.zig").Methods.allocUploadBf16;
    pub const allocZerosBf16 = @import("vision_weights.zig").Methods.allocZerosBf16;
    pub const loadTensorBf16 = @import("vision_weights.zig").Methods.loadTensorBf16;
    pub const uploadTensorBf16 = @import("vision_weights.zig").Methods.uploadTensorBf16;
    pub const uploadOptionalBiasBf16 = @import("vision_weights.zig").Methods.uploadOptionalBiasBf16;
    pub const loadQwenWeights = @import("vision_weights.zig").Methods.loadQwenWeights;
    pub const loadGemma3Weights = @import("vision_weights.zig").Methods.loadGemma3Weights;
    pub const encodeImage = @import("vision_forward.zig").Methods.encodeImage;
    pub const encodePatchesBf16 = @import("vision_forward.zig").Methods.encodePatchesBf16;
    pub const encodePatches = @import("vision_forward.zig").Methods.encodePatches;
    pub const dispatchLayerNorm = @import("vision_forward.zig").Methods.dispatchLayerNorm;
    pub const dispatchLinear = @import("vision_forward.zig").Methods.dispatchLinear;
};

// Bilinear 2D position embedding interpolation in Qwen3.5-VL 2x2 merge-block order.
pub const computeQwenPosEmbed = @import("vision_positions.zig").computeQwenPosEmbed;
pub const computeQwenRopeTables = @import("vision_positions.zig").computeQwenRopeTables;
pub const dequantOrConvertToBf16 = @import("vision_positions.zig").dequantOrConvertToBf16;
pub const buildMultimodalPrompt = @import("vision_prompt.zig").buildMultimodalPrompt;
test {
    _ = @import("vision_test.zig");
}
