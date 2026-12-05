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
pub const st = @import("safetensors.zig");
pub const img = @import("image.zig");
const tok_mod = @import("tokenizer.zig");

pub const Buffer = mtl.Buffer;
const Pipeline = mtl.Pipeline;

pub const VisionKind = enum {
    none,
    qwen35_vl,
    gemma3_siglip,
};

pub const VisionConfig = struct {
    kind: VisionKind = .none,
    hidden_size: usize = 768,
    intermediate_size: usize = 3072,
    depth: usize = 12,
    num_heads: usize = 12,
    patch_size: usize = 16,
    temporal_patch_size: usize = 2,
    spatial_merge_size: usize = 2,
    num_position_embeddings: usize = 2304,
    image_size: usize = 896, // SigLIP fixed square size
    mm_tokens_per_image: usize = 256, // SigLIP pooled tokens
    out_hidden_size: usize = 1024,
    layer_norm_eps: f32 = 1e-6,
    image_token_id: u32 = 248056,
    vision_start_token_id: u32 = 248053,
    vision_end_token_id: u32 = 248054,
    min_pixels: u64 = 65536,
    max_pixels: u64 = 1_048_576, // default cap ~1024x1024 for fast, sharp local inference

    pub fn headDim(self: VisionConfig) usize {
        return self.hidden_size / self.num_heads;
    }

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !?VisionConfig {
        const cfg_path = try std.fs.path.join(a, &.{ model_dir, "config.json" });
        defer a.free(cfg_path);
        const raw = st.mapFile(a, cfg_path) catch return null;
        defer st.unmapFile(raw);

        const parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        const root = parsed.value.object;

        const vc_val = root.get("vision_config") orelse return null;
        if (vc_val != .object) return null;
        const vc = vc_val.object;

        const root_mt = if (root.get("model_type")) |v| (if (v == .string) v.string else "") else "";
        const vis_mt = if (vc.get("model_type")) |v| (if (v == .string) v.string else "") else "";

        const kind: VisionKind = if (std.mem.indexOf(u8, vis_mt, "siglip") != null or std.mem.indexOf(u8, root_mt, "gemma3") != null)
            .gemma3_siglip
        else if (std.mem.indexOf(u8, vis_mt, "qwen") != null or std.mem.indexOf(u8, root_mt, "qwen3_5") != null or std.mem.indexOf(u8, root_mt, "qwen3_vl") != null)
            .qwen35_vl
        else
            return null;

        const tc_obj: ?std.json.ObjectMap = if (root.get("text_config")) |tv| (if (tv == .object) tv.object else null) else null;
        const text_hidden = if (tc_obj) |tc| getUsize(tc, "hidden_size", 1024) else getUsize(root, "hidden_size", 1024);

        var out = VisionConfig{ .kind = kind };
        if (kind == .qwen35_vl) {
            out.hidden_size = getUsize(vc, "hidden_size", 768);
            out.intermediate_size = getUsize(vc, "intermediate_size", 3072);
            out.depth = getUsize(vc, "depth", getUsize(vc, "num_hidden_layers", 12));
            out.num_heads = getUsize(vc, "num_heads", getUsize(vc, "num_attention_heads", 12));
            out.patch_size = getUsize(vc, "patch_size", 16);
            out.temporal_patch_size = getUsize(vc, "temporal_patch_size", 2);
            out.spatial_merge_size = getUsize(vc, "spatial_merge_size", 2);
            out.num_position_embeddings = getUsize(vc, "num_position_embeddings", 2304);
            out.out_hidden_size = getUsize(vc, "out_hidden_size", text_hidden);
            out.layer_norm_eps = getF32(vc, "layer_norm_eps", 1e-6);
            if (std.math.cast(u32, getUsize(root, "image_token_id", 248056))) |id| out.image_token_id = id;
            if (std.math.cast(u32, getUsize(root, "vision_start_token_id", 248053))) |id| out.vision_start_token_id = id;
            if (std.math.cast(u32, getUsize(root, "vision_end_token_id", 248054))) |id| out.vision_end_token_id = id;

            // Optional preprocessor_config.json for min_pixels
            const pp_path = try std.fs.path.join(a, &.{ model_dir, "preprocessor_config.json" });
            defer a.free(pp_path);
            if (st.mapFile(a, pp_path)) |pp_raw| {
                defer st.unmapFile(pp_raw);
                if (std.json.parseFromSlice(std.json.Value, a, pp_raw, .{})) |pp_p| {
                    defer pp_p.deinit();
                    if (pp_p.value == .object) {
                        if (pp_p.value.object.get("size")) |sz| {
                            if (sz == .object) {
                                const se = getUsize(sz.object, "shortest_edge", 65536);
                                if (se > 0) out.min_pixels = se;
                            }
                        }
                    }
                } else |_| {}
            } else |_| {}
        } else {
            // Gemma 3-VL SigLIP
            out.hidden_size = getUsize(vc, "hidden_size", 1152);
            out.intermediate_size = getUsize(vc, "intermediate_size", 4304);
            out.depth = getUsize(vc, "num_hidden_layers", getUsize(vc, "depth", 27));
            out.num_heads = getUsize(vc, "num_attention_heads", getUsize(vc, "num_heads", 16));
            out.patch_size = getUsize(vc, "patch_size", 14);
            out.image_size = getUsize(vc, "image_size", 896);
            out.mm_tokens_per_image = getUsize(root, "mm_tokens_per_image", 256);
            out.out_hidden_size = text_hidden;
            out.layer_norm_eps = getF32(vc, "layer_norm_eps", 1e-6);
            if (std.math.cast(u32, getUsize(root, "image_token_index", getUsize(root, "image_token_id", 262144)))) |id| out.image_token_id = id;
            if (std.math.cast(u32, getUsize(root, "boi_token_index", 255999))) |id| out.vision_start_token_id = id;
            if (std.math.cast(u32, getUsize(root, "eoi_token_index", 256000))) |id| out.vision_end_token_id = id;
        }

        return out;
    }
};

fn getUsize(obj: std.json.ObjectMap, key: []const u8, default: usize) usize {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| std.math.cast(usize, i) orelse default,
        .float => |f| if (f >= 0 and f < 1.8446744073709552e19) @intFromFloat(f) else default,
        else => default,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

inline fn f16BitsToF32(b: u16) f32 {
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

        const lib = try ctx.compileSource(shaders.vision, .fast);
        errdefer lib.deinit();

        var enc = VisionEncoder{
            .a = a,
            .ctx = ctx,
            .c = vc,
            .lib = lib,
            .p_ln = try ctx.makePipeline(lib, "vit_layer_norm"),
            .p_lin = try ctx.makePipeline(lib, "vit_linear_act"),
            .p_add = try ctx.makePipeline(lib, "vit_add_bf16"),
            .p_rope = try ctx.makePipeline(lib, "vit_apply_rope_qk"),
            .p_attn = try ctx.makePipeline(lib, "vit_bidir_attn"),
            .p_pool_norm = try ctx.makePipeline(lib, "vit_gemma3_pool_rmsnorm"),
            .blocks = try a.alloc(VitBlockWeights, vc.depth),
            .patch_w = undefined,
            .patch_b = undefined,
            .patch_k = 3 * vc.patch_size * vc.patch_size,
        };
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

    pub fn allocUploadBf16(self: *VisionEncoder, data: []const u16) !Buffer {
        const b = try self.ctx.allocBuffer(data.len * 2);
        try self.bufs.append(self.a, b);
        @memcpy(b.slice(u16, data.len), data);
        return b;
    }

    fn allocZerosBf16(self: *VisionEncoder, count: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(count, 1) * 2);
        try self.bufs.append(self.a, b);
        @memset(b.ptr[0..b.len], 0);
        return b;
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
pub fn dequantOrConvertToBf16(a: std.mem.Allocator, ckpt: *const st.Checkpoint, name: []const u8, t: st.Tensor) ![]u16 {
    if (t.dtype == .bf16) {
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        @memcpy(out, src);
        return out;
    }
    if (t.dtype == .f16) {
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(f16BitsToF32(v));
        return out;
    }
    if (t.dtype == .f32) {
        const src = t.asSlice(f32);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(v);
        return out;
    }
    if (t.dtype == .u32 and std.mem.endsWith(u8, name, ".weight")) {
        // Fallback dequantize for MLX affine-quantized vision layers
        const stem = name[0 .. name.len - ".weight".len];
        var sb_buf: [256]u8 = undefined;
        const sc_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.scales", .{stem}));
        const bi_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.biases", .{stem}));

        const rows = t.shape[0];
        const packed_cols = t.shape[1];
        const g_cols = sc_t.shape[1];
        // Infer (bits, gs) from packed_cols & g_cols
        var bits: usize = 4;
        var gs: usize = 64;
        const cand_bits = [_]usize{ 4, 8, 6, 3, 2, 5 };
        const cand_gs = [_]usize{ 64, 32, 128 };
        outer: for (cand_gs) |cg| {
            const k_cand = g_cols * cg;
            for (cand_bits) |cb| {
                if ((k_cand * cb + 31) / 32 == packed_cols) {
                    bits = cb;
                    gs = cg;
                    break :outer;
                }
            }
        }
        const k_dim = g_cols * gs;
        const out = try a.alloc(u16, rows * k_dim);
        const words = t.asSlice(u32);
        const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
        for (0..rows) |r| {
            for (0..g_cols) |g| {
                const sc_idx = r * g_cols + g;
                const sc: f32 = switch (sc_t.dtype) {
                    .bf16 => bf16ToF32(sc_t.asSlice(u16)[sc_idx]),
                    .f16 => f16BitsToF32(sc_t.asSlice(u16)[sc_idx]),
                    .f32 => sc_t.asSlice(f32)[sc_idx],
                    else => 1.0,
                };
                const bi: f32 = switch (bi_t.dtype) {
                    .bf16 => bf16ToF32(bi_t.asSlice(u16)[sc_idx]),
                    .f16 => f16BitsToF32(bi_t.asSlice(u16)[sc_idx]),
                    .f32 => bi_t.asSlice(f32)[sc_idx],
                    else => 0.0,
                };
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

/// Build exact multimodal prompt token IDs with vision start/pad/end markers for Qwen3.5-VL & Gemma 3-VL.
pub fn buildMultimodalPrompt(
    a: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    vc: VisionConfig,
    user_text: []const u8,
    img_token_counts: []const u32,
    use_chat: bool,
    enable_thinking: bool,
) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);

    if (use_chat) {
        const prefix = switch (vc.kind) {
            .gemma3_siglip => "<bos><start_of_turn>user\n",
            else => "<|im_start|>user\n",
        };
        const p_ids = try tok.encode(a, prefix);
        defer a.free(p_ids);
        try ids.appendSlice(a, p_ids);
    }

    for (img_token_counts) |cnt| {
        try ids.append(a, vc.vision_start_token_id);
        for (0..cnt) |_| try ids.append(a, vc.image_token_id);
        try ids.append(a, vc.vision_end_token_id);
    }

    if (user_text.len > 0) {
        const t_ids = try tok.encode(a, user_text);
        defer a.free(t_ids);
        try ids.appendSlice(a, t_ids);
    }

    if (use_chat) {
        const suffix = switch (vc.kind) {
            .gemma3_siglip => "<end_of_turn>\n<start_of_turn>model\n",
            else => if (!tok.has_think_token)
                "<|im_end|>\n<|im_start|>assistant\n"
            else if (enable_thinking)
                "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            else
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        };
        const s_ids = try tok.encode(a, suffix);
        defer a.free(s_ids);
        try ids.appendSlice(a, s_ids);
    }

    return ids.toOwnedSlice(a);
}

test "vision config out-of-range numeric fields fall back instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // Token ids within u32 parse normally.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"image_token_id\":12345}" });
    const ok = (try VisionConfig.load(a, dir)).?;
    try std.testing.expectEqual(@as(u32, 12345), ok.image_token_id);

    const bad = [_][]const u8{
        // Token ids wider than u32 keep their defaults.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"image_token_id\":5000000000}",
        // Integers beyond usize on narrower targets fall back too.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":5000000000}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"vision_start_token_id\":5000000000}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"vision_end_token_id\":5000000000}",
        // Gemma3 spellings.
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\"},\"image_token_index\":5000000000}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\"},\"boi_token_index\":1e300}",
        // Numeric fields carrying out-of-range floats keep their defaults.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":1e300}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"hidden_size\":1e300}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        const cfg = (try VisionConfig.load(a, dir)).?;
        try std.testing.expect(cfg.kind != .none);
    }
}
