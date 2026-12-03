//! Mistral-Multimodal-Embed-1B (mistral_contrastive) config.json schema and geometry checks.
const std = @import("std");

pub const Spec = struct {
    eos_token_id: u32 = 2,
    ln_pre: bool = true,
    num_channels: u32 = 3,
    patch_size: u32 = 14,
    spatial_merge_size: u32 = 2,
    projection_dim: u32 = 1024,
    text_vocab_size: u32 = 131072,
    text_dim: u32 = 1792,
    text_layers: u32 = 14,
    text_heads: u32 = 14,
    text_head_dim: u32 = 128,
    text_intermediate: u32 = 4864,
    text_rope_theta: f32 = 1_000_000.0,
    text_norm_eps: f32 = 1e-5,
    vision_dim: u32 = 1024,
    vision_layers: u32 = 24,
    vision_heads: u32 = 8,
    vision_head_dim: u32 = 128,
    vision_intermediate: u32 = 4096,
    vision_rope_theta: f32 = 10_000.0,
    vision_norm_eps: f32 = 1e-5,
    temporal_layers: u32 = 4,
    temporal_heads: u32 = 8,
    temporal_mlp_ratio: f32 = 4.0,
    temporal_rope_theta: f32 = 10_000.0,
    temporal_norm_eps: f32 = 1e-5,

    pub fn gridUnit(s: Spec) u32 {
        return s.patch_size * s.spatial_merge_size;
    }

    pub fn patchCols(s: Spec) u32 {
        return s.num_channels * s.patch_size * s.patch_size;
    }

    pub fn mergeCols(s: Spec) u32 {
        return s.vision_dim * s.spatial_merge_size * s.spatial_merge_size;
    }

    pub fn temporalIntermediate(s: Spec) u32 {
        return @intFromFloat(@as(f64, @floatFromInt(s.vision_dim)) * s.temporal_mlp_ratio);
    }

    pub fn validate(s: Spec) !void {
        if (s.num_channels != 3 or s.patch_size != 14 or s.spatial_merge_size != 2 or
            s.text_head_dim != 128 or s.vision_head_dim != 128 or
            s.text_heads != 14 or s.vision_heads != 8 or
            s.text_dim != s.text_heads * s.text_head_dim or
            s.vision_dim != s.vision_heads * s.vision_head_dim or
            s.text_vocab_size == 0 or s.text_layers == 0 or s.vision_layers == 0 or
            s.text_intermediate == 0 or s.vision_intermediate == 0 or s.projection_dim == 0)
            return error.UnsupportedMistralContrastiveGeometry;
        if (s.text_norm_eps <= 0 or s.vision_norm_eps <= 0 or s.temporal_norm_eps <= 0)
            return error.UnsupportedMistralContrastiveGeometry;
        if (s.temporal_layers > 0 and (s.temporal_heads != s.vision_heads or s.temporalIntermediate() == 0))
            return error.UnsupportedMistralContrastiveGeometry;
    }
};

fn getU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |n| if (n > 0 and n <= std.math.maxInt(u32)) @intCast(n) else if (n == 0 and std.mem.eql(u8, key, "temporal_num_hidden_layers")) 0 else error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) !f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => error.InvalidConfig,
    };
}

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Spec {
    const doc = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer doc.deinit();
    if (doc.value != .object) return error.InvalidConfig;
    const o = doc.value.object;
    const mt = o.get("model_type") orelse return error.InvalidConfig;
    if (mt != .string or !std.mem.eql(u8, mt.string, "mistral_contrastive")) return error.UnsupportedModelType;
    const ln_pre = if (o.get("ln_pre")) |v| (if (v == .bool) v.bool else return error.InvalidConfig) else true;
    const s: Spec = .{
        .eos_token_id = try getU32(o, "eos_token_id", 2),
        .ln_pre = ln_pre,
        .num_channels = try getU32(o, "num_channels", 3),
        .patch_size = try getU32(o, "patch_size", 14),
        .spatial_merge_size = try getU32(o, "spatial_merge_size", 2),
        .projection_dim = try getU32(o, "projection_dim", 1024),
        .text_vocab_size = try getU32(o, "text_vocab_size", 131072),
        .text_dim = try getU32(o, "text_dim", 1792),
        .text_layers = try getU32(o, "text_num_hidden_layers", 14),
        .text_heads = try getU32(o, "text_num_attention_heads", 14),
        .text_head_dim = try getU32(o, "text_head_dim", 128),
        .text_intermediate = try getU32(o, "text_intermediate_size", 4864),
        .text_rope_theta = try getF32(o, "text_rope_theta", 1_000_000.0),
        .text_norm_eps = try getF32(o, "text_norm_eps", 1e-5),
        .vision_dim = try getU32(o, "vision_dim", 1024),
        .vision_layers = try getU32(o, "vision_num_hidden_layers", 24),
        .vision_heads = try getU32(o, "vision_num_attention_heads", 8),
        .vision_head_dim = try getU32(o, "vision_head_dim", 128),
        .vision_intermediate = try getU32(o, "vision_intermediate_size", 4096),
        .vision_rope_theta = try getF32(o, "vision_rope_theta", 10_000.0),
        .vision_norm_eps = try getF32(o, "vision_norm_eps", 1e-5),
        .temporal_layers = try getU32(o, "temporal_num_hidden_layers", 4),
        .temporal_heads = try getU32(o, "temporal_num_attention_heads", 8),
        .temporal_mlp_ratio = try getF32(o, "temporal_mlp_ratio", 4.0),
        .temporal_rope_theta = try getF32(o, "temporal_rope_theta", 10_000.0),
        .temporal_norm_eps = try getF32(o, "temporal_norm_eps", 1e-5),
    };
    try s.validate();
    return s;
}

pub fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Spec {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(bytes);
    return parse(a, bytes);
}

test "mistral_contrastive config parses shipped fields and refuses invalid heads" {
    const a = std.testing.allocator;
    const valid =
        \\{"model_type":"mistral_contrastive","eos_token_id":2,"ln_pre":true,"num_channels":3,
        \\"patch_size":14,"projection_dim":1024,"spatial_merge_size":2,"temporal_mlp_ratio":4,
        \\"temporal_num_attention_heads":8,"temporal_num_hidden_layers":4,"temporal_rope_theta":10000.0,
        \\"text_dim":1792,"text_head_dim":128,"text_intermediate_size":4864,"text_norm_eps":1e-5,
        \\"text_num_attention_heads":14,"text_num_hidden_layers":14,"text_rope_theta":1000000.0,
        \\"text_vocab_size":131072,"vision_dim":1024,"vision_head_dim":128,"vision_intermediate_size":4096,
        \\"vision_norm_eps":1e-5,"vision_num_attention_heads":8,"vision_num_hidden_layers":24,"vision_rope_theta":10000.0}
    ;
    const s = try parse(a, valid);
    try std.testing.expectEqual(@as(u32, 1792), s.text_dim);
    try std.testing.expectEqual(@as(u32, 4096), s.temporalIntermediate());
    try std.testing.expectEqual(@as(f32, 1e-5), s.temporal_norm_eps);
    const custom_eps = try parse(a, "{\"model_type\":\"mistral_contrastive\",\"temporal_norm_eps\":1e-6}");
    try std.testing.expectEqual(@as(f32, 1e-6), custom_eps.temporal_norm_eps);
    try std.testing.expectError(error.UnsupportedModelType, parse(a, "{\"model_type\":\"qwen3\"}"));
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"text_head_dim\":64}"));
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"temporal_norm_eps\":0.0}"));
}
