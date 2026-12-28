//! The image tower of GLM-5.3-Flash and GLM-5.4: its shape and config reading, Metal-free (every backend's image.zig reads it).
const std = @import("std");

// The tower this file reads; `Config.parse` refuses a checkpoint whose vision_config differs.
pub const hidden = 1024;
pub const heads = 16;
pub const head_dim = 64;
pub const depth = 24;
pub const mlp_inter = 4096;
pub const out_hidden = 4096; // the language model's width
pub const loop_out_hidden = 6144; // GLM-5.4's
pub const merger_inter = 10240;
pub const patch = 14;
pub const temporal = 2;
pub const merge = 2;
pub const patch_width = 3 * temporal * patch * patch; // 1176: a patch's values, channel by frame by row by column
pub const patches_per_token = merge * merge;

/// --vision's limits: image tokens a prompt may hold in all (scratch and rows are sized for them), and images.
pub const Limits = struct { image_tokens: u32 = 4096, max_images: u32 = 4 };

pub const Config = struct {
    eps: f32 = 1e-5,
    out: u32 = out_hidden, // the merged rows' width
    axes: bool = false, // GLM-5.4: an image's rows sit at a time, a height and a width (cuda_axes.zig)
    limit: f32 = 10, // swiglu_limit; infinity: no clamp
    image_token: u32,
    image_start: u32,
    image_end: u32,
    video: ?[3]u32 = null, // video_start_token_id, video_token_id, video_end_token_id: the checkpoint reads videos
    mean: [3]f32,
    std: [3]f32,
    min_tokens: u32,
    max_tokens: u32,

    /// config.json's vision_config and image token ids, processor_config.json's image processor; null: no tower.
    pub fn parse(arena: std.mem.Allocator, config_json: []const u8, processor_json: ?[]const u8) !?Config {
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena, config_json, .{});
        if (doc != .object) return error.VisionConfig;
        const vc = doc.object.get("vision_config") orelse return null;
        if (vc != .object) return null;
        const loop = if (vc.object.get("model_type")) |v| v == .string and std.mem.eql(u8, v.string, "glm_loop_vision") else false;
        const out: u32 = if (loop) loop_out_hidden else out_hidden;
        const want = .{ .{ "depth", depth }, .{ "hidden_size", hidden }, .{ "num_heads", heads }, .{ "intermediate_size", mlp_inter }, .{ "out_hidden_size", out }, .{ "projection_intermediate_size", merger_inter }, .{ "patch_size", patch }, .{ "temporal_patch_size", temporal }, .{ "spatial_merge_size", merge }, .{ "in_channels", 3 } };
        inline for (want) |kv| {
            const v = vc.object.get(kv[0]) orelse return error.VisionConfig;
            if (v != .integer or v.integer != kv[1]) {
                std.log.err("glm vision: vision_config.{s} is {f}; this tower reads {d}", .{ kv[0], std.json.fmt(v, .{}), kv[1] });
                return error.VisionConfig;
            }
        }
        const act = vc.object.get("hidden_act") orelse return error.VisionConfig;
        if (act != .string or !std.mem.eql(u8, act.string, "silu")) return error.VisionConfig;
        var c: Config = .{ .out = out, .axes = loop, .limit = if (loop) std.math.inf(f32) else 10, .image_token = 0, .image_start = 0, .image_end = 0, .mean = .{ 0.48145466, 0.4578275, 0.40821073 }, .std = .{ 0.26862954, 0.26130258, 0.27577711 }, .min_tokens = 16, .max_tokens = 8000 };
        if (vc.object.get("rms_norm_eps")) |v| c.eps = @floatCast(number(v) orelse return error.VisionConfig);
        if (vc.object.get("swiglu_limit")) |v| if (!loop or v != .null) {
            c.limit = @floatCast(number(v) orelse return error.VisionConfig);
            if (loop and c.limit <= 0) c.limit = std.math.inf(f32); // the release's rule: zero or less is no clamp
        };
        const text = doc.object.get("text_config") orelse doc; // where config.zig reads the vocabulary
        const size = if (text == .object) text.object.get("vocab_size") else null;
        const vocab = if (size != null and size.? == .integer) size.?.integer else return error.VisionConfig;
        inline for (.{ .{ "image_token_id", "image_token" }, .{ "image_start_token_id", "image_start" }, .{ "image_end_token_id", "image_end" } }) |kv| {
            const v = doc.object.get(kv[0]) orelse return error.VisionConfig;
            if (v != .integer or v.integer < 0 or v.integer >= vocab) return error.VisionConfig; // a prompt row's id
            @field(c, kv[1]) = std.math.cast(u32, v.integer) orelse return error.VisionConfig;
        }
        if (doc.object.get("video_start_token_id")) |s| if (doc.object.get("video_token_id")) |t| if (doc.object.get("video_end_token_id")) |e| {
            if (s == .integer and t == .integer and e == .integer) {
                for ([_]i64{ s.integer, t.integer, e.integer }) |id| if (id < 0 or id >= vocab) return error.VisionConfig;
                c.video = .{
                    std.math.cast(u32, s.integer) orelse return error.VisionConfig,
                    std.math.cast(u32, t.integer) orelse return error.VisionConfig,
                    std.math.cast(u32, e.integer) orelse return error.VisionConfig,
                };
            }
        };
        const pj = processor_json orelse return c;
        const pdoc = try std.json.parseFromSliceLeaky(std.json.Value, arena, pj, .{});
        if (pdoc != .object) return error.VisionConfig;
        const ip = pdoc.object.get("image_processor") orelse return c;
        if (ip != .object) return error.VisionConfig;
        inline for (.{ .{ "patch_size", patch }, .{ "temporal_patch_size", temporal }, .{ "merge_size", merge } }) |kv| {
            if (ip.object.get(kv[0])) |v| if (v != .integer or v.integer != kv[1]) return error.VisionConfig;
        }
        if (ip.object.get("patch_expand_factor")) |v| if (v != .integer or v.integer != 1) return error.VisionConfig;
        inline for (.{ "image_mean", "image_std" }, .{ &c.mean, &c.std }) |key, dst| if (ip.object.get(key)) |v| {
            if (v != .array or v.array.items.len != 3) return error.VisionConfig;
            for (v.array.items, 0..) |x, i| dst[i] = @floatCast(number(x) orelse return error.VisionConfig);
        };
        if (ip.object.get("min_image_tokens")) |v| {
            if (v != .integer) return error.VisionConfig;
            c.min_tokens = std.math.cast(u32, v.integer) orelse return error.VisionConfig;
        }
        if (ip.object.get("max_image_tokens")) |v| {
            if (v != .integer) return error.VisionConfig;
            c.max_tokens = std.math.cast(u32, v.integer) orelse return error.VisionConfig;
        }
        return c;
    }

    fn number(v: std.json.Value) ?f64 {
        return switch (v) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => null,
        };
    }
};

test "glm vision config: hostile root, out-of-range u32 ids and malformed token bounds refuse cleanly" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.VisionConfig, Config.parse(a, "[]", null));
    const base =
        \\{"vocab_size":151552,"image_token_id":10,"image_start_token_id":11,"image_end_token_id":12,
        \\"vision_config":{"depth":24,"hidden_size":1024,"num_heads":16,"intermediate_size":4096,
        \\"out_hidden_size":4096,"projection_intermediate_size":10240,"patch_size":14,
        \\"temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,"hidden_act":"silu"}}
    ;
    try std.testing.expect((try Config.parse(a, base, null)) != null);
    try std.testing.expectError(error.VisionConfig, Config.parse(a, base, "[]"));
    const wide_img =
        \\{"vocab_size":5000000000,"image_token_id":4294967296,"image_start_token_id":11,"image_end_token_id":12,
        \\"vision_config":{"depth":24,"hidden_size":1024,"num_heads":16,"intermediate_size":4096,
        \\"out_hidden_size":4096,"projection_intermediate_size":10240,"patch_size":14,
        \\"temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,"hidden_act":"silu"}}
    ;
    try std.testing.expectError(error.VisionConfig, Config.parse(a, wide_img, null));
    const wide_vid =
        \\{"vocab_size":5000000000,"image_token_id":10,"image_start_token_id":11,"image_end_token_id":12,
        \\"video_start_token_id":13,"video_token_id":4294967296,"video_end_token_id":15,
        \\"vision_config":{"depth":24,"hidden_size":1024,"num_heads":16,"intermediate_size":4096,
        \\"out_hidden_size":4096,"projection_intermediate_size":10240,"patch_size":14,
        \\"temporal_patch_size":2,"spatial_merge_size":2,"in_channels":3,"hidden_act":"silu"}}
    ;
    try std.testing.expectError(error.VisionConfig, Config.parse(a, wide_vid, null));
    try std.testing.expectError(error.VisionConfig, Config.parse(a, base, "{\"image_processor\":{\"min_image_tokens\":\"bad\"}}"));
    try std.testing.expectError(error.VisionConfig, Config.parse(a, base, "{\"image_processor\":{\"min_image_tokens\":-1}}"));
    try std.testing.expectError(error.VisionConfig, Config.parse(a, base, "{\"image_processor\":{\"max_image_tokens\":4294967296}}"));
}
