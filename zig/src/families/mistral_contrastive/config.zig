//! Mistral-Multimodal-Embed-1B (mistral_contrastive) config and HF processor schemas.
const std = @import("std");

pub const Transform = enum { keep_ratio, squash, center_crop };
pub const max_image_size: u32 = 4096;
pub const max_video_frames: u32 = 128;

pub const Processor = struct {
    image_size: u32 = 448,
    image_transform: Transform = .keep_ratio,
    video_size: u32 = 224,
    video_transform: Transform = .keep_ratio,
    video_num_frames: u32 = 16,
};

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
    processor: Processor = .{},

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
        const text_w = std.math.mul(u32, s.text_heads, s.text_head_dim) catch return error.UnsupportedMistralContrastiveGeometry;
        const vis_w = std.math.mul(u32, s.vision_heads, s.vision_head_dim) catch return error.UnsupportedMistralContrastiveGeometry;
        if (s.num_channels != 3 or s.patch_size != 14 or s.spatial_merge_size != 2 or
            s.text_head_dim != 128 or s.vision_head_dim != 128 or
            s.text_heads == 0 or s.vision_heads == 0 or
            s.text_dim != text_w or s.vision_dim != vis_w or
            s.text_vocab_size == 0 or s.text_layers == 0 or s.vision_layers == 0 or
            s.text_intermediate == 0 or s.vision_intermediate == 0 or s.projection_dim == 0)
            return error.UnsupportedMistralContrastiveGeometry;
        if (s.temporal_layers > 0) {
            if (!std.math.isFinite(s.temporal_mlp_ratio) or s.temporal_mlp_ratio <= 0) return error.UnsupportedMistralContrastiveGeometry;
            const ti = @as(f64, @floatFromInt(s.vision_dim)) * @as(f64, s.temporal_mlp_ratio);
            if (!std.math.isFinite(ti) or ti < 1.0 or ti > @as(f64, @floatFromInt(std.math.maxInt(u32)))) return error.UnsupportedMistralContrastiveGeometry;
            if (s.temporal_heads != s.vision_heads or s.temporalIntermediate() == 0) return error.UnsupportedMistralContrastiveGeometry;
        }
        if (!std.math.isFinite(s.temporal_norm_eps) or s.temporal_norm_eps <= 0) return error.UnsupportedMistralContrastiveGeometry;
        const p = s.processor;
        const unit = s.gridUnit();
        if (p.image_size == 0 or p.image_size > max_image_size or
            p.video_size == 0 or p.video_size > max_image_size or
            p.video_num_frames == 0 or p.video_num_frames > max_video_frames)
            return error.UnsupportedMistralContrastiveGeometry;
        if (p.image_transform != .keep_ratio and p.image_size % unit != 0)
            return error.UnsupportedMistralContrastiveGeometry;
        if (p.video_transform != .keep_ratio and p.video_size % unit != 0)
            return error.UnsupportedMistralContrastiveGeometry;
    }
};

fn positiveU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |n| if (n > 0 and n <= std.math.maxInt(u32)) @intCast(n) else error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

fn getU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
    const v = obj.get(key) orelse return fallback;
    if (v == .integer and v.integer == 0 and std.mem.eql(u8, key, "temporal_num_hidden_layers")) return 0;
    return positiveU32(v);
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) !f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => error.InvalidConfig,
    };
}

fn parseTransform(obj: std.json.ObjectMap, key: []const u8, fallback: Transform) !Transform {
    const v = obj.get(key) orelse return fallback;
    if (v != .string) return error.InvalidConfig;
    return std.meta.stringToEnum(Transform, v.string) orelse error.InvalidConfig;
}

fn parseSize(obj: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => positiveU32(v),
        .object => |so| if (so.get("longest_edge")) |edge|
            positiveU32(edge)
        else if (so.get("height")) |h|
            positiveU32(h)
        else
            error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

pub fn parseProcessor(a: std.mem.Allocator, pre_bytes: ?[]const u8, proc_bytes: ?[]const u8) !Processor {
    var p: Processor = .{};
    if (pre_bytes) |bytes| {
        const doc = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.InvalidConfig;
        const o = doc.value.object;
        p.image_size = try parseSize(o, "size", p.image_size);
        p.image_transform = try parseTransform(o, "transform", p.image_transform);
    }
    if (proc_bytes) |bytes| {
        const doc = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.InvalidConfig;
        if (doc.value.object.get("video_processor")) |vp| {
            if (vp != .object) return error.InvalidConfig;
            p.video_size = try parseSize(vp.object, "size", p.video_size);
            p.video_transform = try parseTransform(vp.object, "transform", p.video_transform);
            p.video_num_frames = try getU32(vp.object, "num_frames", p.video_num_frames);
        }
    }
    return p;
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

fn readOptional(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

pub fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Spec {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    var s = try parse(a, bytes);
    const pre = try readOptional(a, io, dir, "preprocessor_config.json");
    defer if (pre) |b| a.free(b);
    const proc = try readOptional(a, io, dir, "processor_config.json");
    defer if (proc) |b| a.free(b);
    s.processor = try parseProcessor(a, pre, proc);
    try s.validate();
    return s;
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
    try std.testing.expectError(error.UnsupportedModelType, parse(a, "{\"model_type\":\"qwen3\"}"));
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"text_head_dim\":64}"));
}

test "mistral_contrastive processor parses defaults, overrides, and rejects invalid grid sizes" {
    const a = std.testing.allocator;
    const shipped_pre = "{\"size\":448,\"transform\":\"keep_ratio\",\"use_cv2_resize\":true}";
    const shipped_proc = "{\"video_processor\":{\"num_frames\":16,\"size\":{\"longest_edge\":224}}}";
    const def_p = try parseProcessor(a, shipped_pre, shipped_proc);
    try std.testing.expectEqual(@as(u32, 448), def_p.image_size);
    try std.testing.expectEqual(Transform.keep_ratio, def_p.image_transform);
    try std.testing.expectEqual(@as(u32, 224), def_p.video_size);
    try std.testing.expectEqual(Transform.keep_ratio, def_p.video_transform);
    try std.testing.expectEqual(@as(u32, 16), def_p.video_num_frames);

    const custom_p = try parseProcessor(
        a,
        "{\"size\":672,\"transform\":\"center_crop\"}",
        "{\"video_processor\":{\"size\":{\"height\":336},\"transform\":\"squash\",\"num_frames\":8}}",
    );
    var s: Spec = .{ .processor = custom_p };
    try s.validate();
    try std.testing.expectEqual(@as(u32, 672), s.processor.image_size);
    try std.testing.expectEqual(Transform.center_crop, s.processor.image_transform);
    try std.testing.expectEqual(@as(u32, 336), s.processor.video_size);
    try std.testing.expectEqual(Transform.squash, s.processor.video_transform);
    try std.testing.expectEqual(@as(u32, 8), s.processor.video_num_frames);

    try std.testing.expectError(error.InvalidConfig, parseProcessor(a, "{\"transform\":\"bilinear\"}", null));
    s.processor = .{ .image_size = 450, .image_transform = .squash };
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, s.validate());
    s.processor = .{ .video_size = 250, .video_transform = .center_crop };
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, s.validate());
    s.processor = .{ .video_num_frames = 0 };
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, s.validate());
    s.processor = .{ .video_num_frames = max_video_frames + 1 };
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, s.validate());
}

test "mistral_contrastive dynamic heads and temporal epsilon survive rebase" {
    const a = std.testing.allocator;
    const s = try parse(a, "{\"model_type\":\"mistral_contrastive\",\"text_dim\":2048,\"text_num_attention_heads\":16,\"vision_dim\":1536,\"vision_num_attention_heads\":12,\"temporal_num_attention_heads\":12,\"temporal_norm_eps\":1e-6}");
    try std.testing.expectEqual(@as(u32, 16), s.text_heads);
    try std.testing.expectEqual(@as(u32, 12), s.vision_heads);
    try std.testing.expectEqual(@as(f32, 1e-6), s.temporal_norm_eps);
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"text_dim\":1024,\"text_num_attention_heads\":14}"));
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"temporal_norm_eps\":0}"));
}

test "mistral_contrastive: overflowing head width and negative or huge temporal_mlp_ratio refuse cleanly" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"text_num_attention_heads\":100000000}"));
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"temporal_mlp_ratio\":-1.0}"));
    try std.testing.expectError(error.UnsupportedMistralContrastiveGeometry, parse(a, "{\"model_type\":\"mistral_contrastive\",\"temporal_mlp_ratio\":1e20}"));
}
