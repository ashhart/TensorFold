//! Vision tower, projector, and media processor configuration for Muse Glimmer 1.5.
const std = @import("std");

pub const max_vision_layers: usize = 64;

pub const VisionConfig = struct {
    hidden_size: u32 = 1536,
    intermediate_size: u32 = 8960,
    num_attention_heads: u32 = 16,
    num_hidden_layers: u32 = 50,
    patch_size: u32 = 14,
    patch_temporal: u32 = 2,
    merge_size: u32 = 2,
    pos_emb_height: u32 = 32,
    pos_emb_width: u32 = 32,
    layer_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 10000.0,
    use_ij_pos_encoding: bool = true,
    video_compression_ratio: u32 = 4,

    out_hidden_size: u32 = 6144,
    projector_hidden_size: u32 = 4096,
    text_hidden_size: u32 = 6656,
    perception_norm_eps: f32 = 1e-5,

    image_token_id: u32 = 200092,
    video_token_id: u32 = 200091,

    // Processor defaults (overridden from processor_config.json when present).
    image_mean: [3]f32 = .{ 0.5, 0.5, 0.5 },
    image_std: [3]f32 = .{ 0.5, 0.5, 0.5 },
    max_image_tokens: u32 = 4096,
    max_video_frame_tokens: u32 = 256,
    video_fps: f64 = 2.0,
    video_num_frames: u32 = 600,

    is_full_layer: [max_vision_layers]bool = defaultFullMask(),

    fn defaultFullMask() [max_vision_layers]bool {
        var m: [max_vision_layers]bool = @splat(false);
        for (0..50) |i| {
            m[i] = ((i % 4 == 3) or (i == 49));
        }
        return m;
    }

    pub fn headDim(self: VisionConfig) u32 {
        return self.hidden_size / self.num_attention_heads;
    }

    pub fn patchInputDim(self: VisionConfig) u32 {
        return self.patch_temporal * 3 * self.patch_size * self.patch_size;
    }

    pub fn videoPoolFactor(self: VisionConfig) u32 {
        return std.math.sqrt(self.video_compression_ratio);
    }

    fn getU32(obj: std.json.ObjectMap, key: []const u8, default: u32) u32 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .integer => |i| std.math.cast(u32, i) orelse default,
            .float => |f| if (std.math.isFinite(f) and f >= 0.0 and f <= @as(f64, std.math.maxInt(u32))) @intFromFloat(f) else default,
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

    fn getF64(obj: std.json.ObjectMap, key: []const u8, default: f64) f64 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .float => |f| f,
            .integer => |i| @floatFromInt(i),
            else => default,
        };
    }

    fn getBool(obj: std.json.ObjectMap, key: []const u8, default: bool) bool {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .bool => |b| b,
            else => default,
        };
    }

    fn getTriple(obj: std.json.ObjectMap, key: []const u8, default: [3]f32) [3]f32 {
        const v = obj.get(key) orelse return default;
        if (v != .array or v.array.items.len != 3) return default;
        var out = default;
        for (v.array.items, 0..) |item, i| {
            out[i] = switch (item) {
                .float => |f| @floatCast(f),
                .integer => |iv| @floatFromInt(iv),
                else => return default,
            };
        }
        return out;
    }

    pub fn parse(a: std.mem.Allocator, cfg_bytes: []const u8) !?VisionConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, cfg_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfig;
        const root = parsed.value.object;
        const vc_val = root.get("vision_config") orelse return null;
        if (vc_val != .object) return null;
        const vc = vc_val.object;

        var c: VisionConfig = .{};
        c.image_token_id = getU32(root, "image_token_id", c.image_token_id);
        c.video_token_id = getU32(root, "video_token_id", c.video_token_id);
        c.out_hidden_size = getU32(root, "out_hidden_size", c.out_hidden_size);
        c.projector_hidden_size = getU32(root, "projector_hidden_size", c.projector_hidden_size);

        if (root.get("text_config")) |tc_val| if (tc_val == .object) {
            c.text_hidden_size = getU32(tc_val.object, "hidden_size", c.text_hidden_size);
            c.perception_norm_eps = getF32(tc_val.object, "rms_norm_eps", c.perception_norm_eps);
        };

        c.hidden_size = getU32(vc, "hidden_size", c.hidden_size);
        c.intermediate_size = getU32(vc, "intermediate_size", c.intermediate_size);
        c.num_attention_heads = getU32(vc, "num_attention_heads", c.num_attention_heads);
        c.num_hidden_layers = getU32(vc, "num_hidden_layers", c.num_hidden_layers);
        c.patch_size = getU32(vc, "patch_size", c.patch_size);
        c.patch_temporal = getU32(vc, "patch_temporal", c.patch_temporal);
        c.merge_size = getU32(vc, "merge_size", c.merge_size);
        c.pos_emb_height = getU32(vc, "pos_emb_height", c.pos_emb_height);
        c.pos_emb_width = getU32(vc, "pos_emb_width", c.pos_emb_width);
        c.layer_norm_eps = getF32(vc, "layer_norm_eps", c.layer_norm_eps);
        c.use_ij_pos_encoding = getBool(vc, "use_ij_pos_encoding", c.use_ij_pos_encoding);
        c.video_compression_ratio = getU32(vc, "video_compression_ratio", c.video_compression_ratio);

        if (vc.get("rope_parameters")) |rp| if (rp == .object) {
            c.rope_theta = getF32(rp.object, "rope_theta", c.rope_theta);
        };

        if (c.num_hidden_layers == 0 or c.num_hidden_layers > max_vision_layers) return error.InvalidConfig;
        if (c.num_attention_heads == 0) return error.InvalidConfig;
        const expected_hidden = std.math.mul(u32, c.num_attention_heads, 96) catch return error.UnsupportedVisionHeadDim;
        if (c.hidden_size != expected_hidden) return error.UnsupportedVisionHeadDim;
        const pf = c.videoPoolFactor();
        if (pf == 0 or pf * pf != c.video_compression_ratio) return error.InvalidConfig;

        if (vc.get("layer_types")) |lt| if (lt == .array) {
            if (lt.array.items.len != c.num_hidden_layers) return error.InvalidConfig;
            for (lt.array.items, 0..) |item, i| {
                if (item != .string) return error.InvalidConfig;
                c.is_full_layer[i] = std.mem.eql(u8, item.string, "full_attention");
            }
        };

        return c;
    }

    pub fn loadFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?VisionConfig {
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20));
        defer a.free(cfg_bytes);
        var c = (try parse(a, cfg_bytes)) orelse return null;

        // Optional processor_config.json overrides.
        const proc_path = try std.fs.path.join(a, &.{ dir, "processor_config.json" });
        defer a.free(proc_path);
        const proc_bytes: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, proc_path, a, .limited(512 * 1024)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        if (proc_bytes) |pb| {
            defer a.free(pb);
            if (std.json.parseFromSlice(std.json.Value, a, pb, .{})) |pp| {
                defer pp.deinit();
                if (pp.value == .object) {
                    if (pp.value.object.get("image_processor")) |ip| if (ip == .object) {
                        c.image_mean = getTriple(ip.object, "image_mean", c.image_mean);
                        c.image_std = getTriple(ip.object, "image_std", c.image_std);
                        c.max_image_tokens = getU32(ip.object, "max_image_tokens", c.max_image_tokens);
                    };
                    if (pp.value.object.get("video_processor")) |vp| if (vp == .object) {
                        c.max_video_frame_tokens = getU32(vp.object, "max_video_frame_tokens", c.max_video_frame_tokens);
                        c.video_fps = getF64(vp.object, "fps", c.video_fps);
                        c.video_num_frames = getU32(vp.object, "num_frames", c.video_num_frames);
                        c.video_compression_ratio = getU32(vp.object, "video_compression_ratio", c.video_compression_ratio);
                        const pf_proc = c.videoPoolFactor();
                        if (pf_proc == 0 or pf_proc * pf_proc != c.video_compression_ratio) return error.InvalidConfig;
                    };
                }
            } else |_| {}
        }

        return c;
    }
};

test "VisionConfig.parse handles oversized integer/float fields and head overflow without panicking" {
    const big_int =
        \\{"vision_config": {"hidden_size": 4294967296, "num_attention_heads": 16, "num_hidden_layers": 1}}
    ;
    const c1 = (try VisionConfig.parse(std.testing.allocator, big_int)).?;
    try std.testing.expectEqual(@as(u32, 1536), c1.hidden_size);
    const big_float =
        \\{"vision_config": {"hidden_size": 1e20, "num_attention_heads": 16, "num_hidden_layers": 1}}
    ;
    const c2 = (try VisionConfig.parse(std.testing.allocator, big_float)).?;
    try std.testing.expectEqual(@as(u32, 1536), c2.hidden_size);
    const over_heads =
        \\{"vision_config": {"hidden_size": 1536, "num_attention_heads": 50000000, "num_hidden_layers": 1}}
    ;
    try std.testing.expectError(error.UnsupportedVisionHeadDim, VisionConfig.parse(std.testing.allocator, over_heads));
    const zero_heads =
        \\{"vision_config": {"hidden_size": 0, "num_attention_heads": 0, "num_hidden_layers": 1}}
    ;
    try std.testing.expectError(error.InvalidConfig, VisionConfig.parse(std.testing.allocator, zero_heads));
}
