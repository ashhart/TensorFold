//! Clean-room Metal Vision Encoders for VLM inference (zero Apple MLX dependency).
//!
//! Supported VLM vision towers:
//!   - Qwen3.5-VL / Qwen3.8-VL (`vision_tower.*` MLX layout & `model.visual.*` HF layout):
//!     Still-image 3D-collapsed patch embed, 2D bilinear pos_embed interpolation, 2D Vision RoPE,
//!     LayerNorm + bidirectional MHA + gelu_pytorch_tanh MLP, 2x2 spatial patch merger (exact GELU).
//!   - Gemma 3-VL SigLIP (`vision_tower.vision_model.*` + `multi_modal_projector.*`):
//!     2D patch embed + learned pos_embed, LayerNorm + bidirectional MHA + gelu_pytorch_tanh MLP,
//!     post_layernorm, AvgPool2d + (+1)-centered Gemma3RMSNorm + multimodal linear projector.
pub const std = @import("std");
const shaders = @import("shaders");
pub const mtl = @import("metal4.zig");
const ledger_mod = @import("model_pipelines_ledger.zig");
pub const st = @import("safetensors.zig");
pub const img = @import("image.zig");

pub const Buffer = mtl.Buffer;
const Pipeline = mtl.Pipeline;

pub const VisionKind = @import("vision_config.zig").VisionKind;
pub const VisionConfig = @import("vision_config.zig").VisionConfig;
pub const buildMultimodalPrompt = @import("vision_prompt.zig").buildMultimodalPrompt;

test {
    _ = @import("vision_config.zig");
    _ = @import("vision_load.zig");
    _ = @import("vision_prompt.zig");
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub inline fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

pub const VitLnParams = extern struct {
    rows: u32,
    dim: u32,
    eps: f32,
};

pub const VitLinearParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    has_bias: u32,
    act: u32,
    add_res: u32,
};

pub const VitAddParams = extern struct {
    count: u32,
};

pub const VitRopeParams = extern struct {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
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
    /// Output vision embeddings [num_tokens * hidden_size] BF16 (in LLM hidden space).
    embs: []u16,
    num_tokens: u32,
    hidden_size: u32,
    grid_h: u32,
    grid_w: u32,

    pub fn deinit(self: EncodedImage, a: std.mem.Allocator) void {
        a.free(self.embs);
    }
};

pub const VisionEncoder = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    c: VisionConfig,
    lib: mtl.Library,
    p_ln: Pipeline,
    p_lin: Pipeline,
    p_add: Pipeline,
    p_rope: Pipeline,
    p_attn: Pipeline,
    p_pool_norm: Pipeline,

    bufs: std.ArrayList(Buffer) = .empty,
    blocks: []VitBlockWeights,
    patch_w: Buffer,
    patch_b: Buffer,
    patch_has_bias: bool = false,
    patch_k: usize,

    // Qwen3.5-VL specific
    qwen_pos_f32: []f32 = &.{},
    merger_norm_w: ?Buffer = null,
    merger_norm_b: ?Buffer = null,
    merger_postshuffle: bool = false,
    merger_fc1_w: ?Buffer = null,
    merger_fc1_b: ?Buffer = null,
    merger_fc2_w: ?Buffer = null,
    merger_fc2_b: ?Buffer = null,

    // Gemma 3-VL SigLIP specific
    siglip_pos_w: ?Buffer = null,
    post_ln_w: ?Buffer = null,
    post_ln_b: ?Buffer = null,
    gemma_norm_w_p1: ?Buffer = null,
    gemma_proj_w: ?Buffer = null,
    retained_work: [11]?Buffer = @splat(null),

    /// Attempt to load a vision tower from `model_dir`. Returns `null` cleanly for text-only models.
    pub fn tryInit(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8) !?VisionEncoder {
        const vc = (try VisionConfig.load(a, model_dir)) orelse return null;

        var ckpt = st.Checkpoint.openDir(a, model_dir) catch return null;
        defer ckpt.close();

        // Detect weight prefix (MLX vs HuggingFace)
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

        const built = try acquireVisionPipelines(ctx, mtl.Library, Pipeline, shaders.vision, .fast);
        var owned = false;
        errdefer if (!owned) {
            var i: usize = built.pipes.len;
            while (i > 0) {
                i -= 1;
                built.pipes[i].deinit();
            }
            built.lib.deinit();
        };

        const blocks = try a.alloc(VitBlockWeights, vc.depth);
        var enc = VisionEncoder{
            .a = a,
            .ctx = ctx,
            .c = vc,
            .lib = built.lib,
            .p_ln = built.pipes[0],
            .p_lin = built.pipes[1],
            .p_add = built.pipes[2],
            .p_rope = built.pipes[3],
            .p_attn = built.pipes[4],
            .p_pool_norm = built.pipes[5],
            .blocks = blocks,
            .patch_w = undefined,
            .patch_b = undefined,
            .patch_k = 3 * vc.patch_size * vc.patch_size,
        };
        owned = true;
        errdefer enc.deinit();

        if (vc.kind == .qwen35_vl) {
            try enc.loadQwenWeights(&ckpt, v_prefix);
        } else {
            try enc.loadGemma3Weights(&ckpt, v_prefix, m_prefix);
        }

        ctx.commitResidency();
        return enc;
    }

    pub fn deinit(self: *VisionEncoder) void {
        _ = releaseRetainedWorkSlots(self.ctx, &self.retained_work);
        if (self.qwen_pos_f32.len > 0) self.a.free(self.qwen_pos_f32);
        self.a.free(self.blocks);
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        self.p_ln.deinit();
        self.p_lin.deinit();
        self.p_add.deinit();
        self.p_rope.deinit();
        self.p_attn.deinit();
        self.p_pool_norm.deinit();
        self.lib.deinit();
    }

    pub const allocUploadBf16 = @import("vision_load.zig").allocUploadBf16;

    pub const allocZerosBf16 = @import("vision_load.zig").allocZerosBf16;

    pub const loadTensorBf16 = @import("vision_load.zig").loadTensorBf16;

    pub const uploadTensorBf16 = @import("vision_load.zig").uploadTensorBf16;

    pub const uploadOptionalBiasBf16 = @import("vision_load.zig").uploadOptionalBiasBf16;

    pub const loadQwenWeights = @import("vision_weights.zig").Methods.loadQwenWeights;

    pub const loadGemma3Weights = @import("vision_weights.zig").Methods.loadGemma3Weights;

    /// Decode, resize, patch-pack, and encode an image from a local file path, `file://`, or base64 data URI.
    pub const encodeImage = @import("vision_forward.zig").Methods.encodeImage;

    /// Run the Metal ViT pipeline directly on pre-packed BF16 patches `[grid_h * grid_w, 3 * P * P]`.
    pub const encodePatches = @import("vision_forward.zig").Methods.encodePatches;

    pub const dispatchLayerNorm = @import("vision_forward.zig").Methods.dispatchLayerNorm;

    pub const dispatchLinear = @import("vision_forward.zig").Methods.dispatchLinear;

    /// Exact Qwen3.5-VL `fast_pos_embed_interpolate` permuted into 2x2 merge-block order (bh, bw, ih, iw).
    pub const computeQwenPosEmbed = @import("vision_positions.zig").Methods.computeQwenPosEmbed;

    /// Exact Qwen3.5-VL 2D Vision RoPE cos/sin tables `[N, head_dim / 2]` in 2x2 merge-block order.
    pub const computeQwenRopeTables = @import("vision_positions.zig").Methods.computeQwenRopeTables;
};

/// Convert BF16/F16/F32 or MLX affine-quantized U32 tensor to flat BF16 `[]u16`.
pub const dequantOrConvertToBf16 = @import("vision_load.zig").dequantOrConvertToBf16;

pub fn VisionPipelines(comptime Lib: type, comptime Pipe: type) type {
    return struct { lib: Lib, pipes: [6]Pipe };
}

/// Acquires the vision shader library and all six pipelines, releasing prior resources on any error.
pub fn acquireVisionPipelines(
    ctx: anytype,
    comptime Lib: type,
    comptime Pipe: type,
    src: []const u8,
    prec: anytype,
) !VisionPipelines(Lib, Pipe) {
    var own = ledger_mod.Ledger(@TypeOf(ctx), Lib, Pipe){ .ctx = ctx };
    errdefer own.release();
    const lib = try own.compile(src, prec);
    const names = [6][]const u8{
        "vit_layer_norm",
        "vit_linear_act",
        "vit_add_bf16",
        "vit_apply_rope_qk",
        "vit_bidir_attn",
        "vit_gemma3_pool_rmsnorm",
    };
    var pipes: [6]Pipe = undefined;
    for (names, 0..) |name, i| pipes[i] = try own.make(lib, name);
    return .{ .lib = lib, .pipes = pipes };
}

/// Releases retained temporary vision work buffers only after GPU work is proven complete.
pub fn releaseRetainedWorkSlots(ctx: anytype, slots: *[11]?Buffer) bool {
    if (ctx.hasPendingWork()) return false;
    var freed_any = false;
    for (slots) |*slot| {
        if (slot.*) |b| {
            slot.* = null;
            ctx.freeBuffer(b);
            freed_any = true;
        }
    }
    if (freed_any) ctx.commitResidency();
    return true;
}

test "vision: BF16 conversion retains NaNs and finite rounding" {
    const Case = struct { in_bits: u32, out_bits: u16 };
    const cases = [_]Case{
        .{ .in_bits = 0x7f800001, .out_bits = 0x7fc0 },
        .{ .in_bits = 0xff800001, .out_bits = 0xffc0 },
        .{ .in_bits = 0x7fffffff, .out_bits = 0x7fff },
        .{ .in_bits = 0xffffffff, .out_bits = 0xffff },
        .{ .in_bits = 0x00000000, .out_bits = 0x0000 },
        .{ .in_bits = 0x80000000, .out_bits = 0x8000 },
        .{ .in_bits = 0x7f800000, .out_bits = 0x7f80 },
        .{ .in_bits = 0xff800000, .out_bits = 0xff80 },
        .{ .in_bits = 0x3f808000, .out_bits = 0x3f80 },
        .{ .in_bits = 0x3f818000, .out_bits = 0x3f82 },
        .{ .in_bits = 0xbf808000, .out_bits = 0xbf80 },
        .{ .in_bits = 0xbf818000, .out_bits = 0xbf82 },
    };
    for (cases) |c| {
        const got = f32ToBf16(@bitCast(c.in_bits));
        try std.testing.expectEqual(c.out_bits, got);
    }
}
