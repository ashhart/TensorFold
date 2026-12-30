//! A Qwen-VL checkpoint's image settings: its tower's shape, the image marker ids and the image processor's bounds.
const std = @import("std");

pub const Error = error{ OutOfMemory, VisionConfig };

pub const Config = struct {
    depth: u32,
    hidden: u32,
    heads: u32,
    intermediate: u32,
    out_hidden: u32, // the language model's width: the merger's output
    patch: u32,
    temporal: u32,
    merge: u32,
    positions: u32, // learned positions, a square grid
    image_token: u32,
    vision_start: u32,
    vision_end: u32,
    video_token: ?u32 = null, // the template's video placeholder; null: the checkpoint reads no video
    min_pixels: u64,
    max_pixels: u64,
    /// The video processor's own pixel bounds (video_preprocessor_config.json); null: the image processor's.
    video_min_pixels: ?u64 = null,
    video_max_pixels: ?u64 = null,
    video_pad_frames: bool = false, // explicit video processor counts the repeated last frame
    rescale: f64,
    mean: [3]f32,
    std: [3]f32,
    /// Qwen3-VL's DeepStack taps: the blocks, rising, after which a merger of its own reads the residual.
    deepstack: [max_deepstack]u32 = @splat(0),
    deepstack_len: u32 = 0,
    norm_eps: f32 = 1e-6,
    exact_gelu: bool = false, // the blocks' MLP takes the exact GELU, not its tanh form
    external_proj: bool = false, // Ling-3.2-flash: disable_merger_proj=true with root linear_proj.{0,2}

    pub const max_deepstack = 4;

    pub fn mergerMid(c: Config) u32 {
        return if (c.external_proj) c.out_hidden else c.merged();
    }

    /// The DeepStack taps, in block order.
    pub fn taps(c: *const Config) []const u32 {
        return c.deepstack[0..c.deepstack_len];
    }

    /// The processor's settings for core/picture/patches: Qwen2VLImageProcessorFast's (torchvision, fused).
    pub fn patches(c: Config) @import("../picture/patches.zig").Patches {
        return .{ .patch = c.patch, .temporal = c.temporal, .merge = c.merge, .min_pixels = c.min_pixels, .max_pixels = c.max_pixels, .rescale = c.rescale, .mean = c.mean, .std = c.std, .resize = .torch, .fused = true };
    }

    pub fn headDim(c: Config) u32 {
        return c.hidden / c.heads;
    }

    /// A patch's values: channel by frame by row by column.
    pub fn patchWidth(c: Config) u32 {
        return 3 * c.temporal * c.patch * c.patch;
    }

    /// Image sides are multiples of this many pixels.
    pub fn factor(c: Config) u32 {
        return c.patch * c.merge;
    }

    /// The learned grid's side.
    pub fn side(c: Config) u32 {
        return std.math.sqrt(c.positions);
    }

    /// A merged row's width: `merge` x `merge` patch rows side by side.
    pub fn merged(c: Config) u32 {
        return c.hidden * c.merge * c.merge;
    }

    /// config.json's vision_config and marker ids, then the image processor (preprocessor, then processor_config.json).
    pub fn parse(arena: std.mem.Allocator, config_json: []const u8, preprocessor_json: ?[]const u8, processor_json: ?[]const u8) Error!?Config {
        return parseWith(arena, config_json, preprocessor_json, processor_json, false);
    }

    /// `parse`, with DeepStack taps read too: rising block indexes below the depth, at most `max_deepstack`.
    pub fn parseDeepStack(arena: std.mem.Allocator, config_json: []const u8, preprocessor_json: ?[]const u8, processor_json: ?[]const u8) Error!?Config {
        return parseWith(arena, config_json, preprocessor_json, processor_json, true);
    }

    fn parseWith(arena: std.mem.Allocator, config_json: []const u8, preprocessor_json: ?[]const u8, processor_json: ?[]const u8, deep: bool) Error!?Config {
        const doc = std.json.parseFromSliceLeaky(std.json.Value, arena, config_json, .{}) catch return error.VisionConfig;
        if (doc != .object) return error.VisionConfig;
        const vc = doc.object.get("vision_config") orelse return null;
        if (vc != .object) return null;
        var c: Config = .{ .depth = 0, .hidden = 0, .heads = 0, .intermediate = 0, .out_hidden = 0, .patch = 0, .temporal = 0, .merge = 0, .positions = 0, .image_token = 0, .vision_start = 0, .vision_end = 0, .min_pixels = 56 * 56, .max_pixels = 28 * 28 * 1280, .rescale = 1.0 / 255.0, .mean = .{ 0.48145466, 0.4578275, 0.40821073 }, .std = .{ 0.26862954, 0.26130258, 0.27577711 } };
        inline for (.{ .{ "depth", "depth" }, .{ "hidden_size", "hidden" }, .{ "num_heads", "heads" }, .{ "intermediate_size", "intermediate" }, .{ "out_hidden_size", "out_hidden" }, .{ "patch_size", "patch" }, .{ "temporal_patch_size", "temporal" }, .{ "spatial_merge_size", "merge" }, .{ "num_position_embeddings", "positions" } }) |kv| {
            @field(c, kv[1]) = try positive(vc.object.get(kv[0]));
        }
        if (vc.object.get("disable_merger_proj")) |v| {
            if (v != .bool) return error.VisionConfig;
            if (v.bool) {
                c.external_proj = true;
                if (doc.object.get("text_config")) |tc| {
                    if (tc != .object) return error.VisionConfig;
                    c.out_hidden = try positive(tc.object.get("hidden_size"));
                }
            }
        }
        inline for (.{ .{ "image_token_id", "image_token" }, .{ "vision_start_token_id", "vision_start" }, .{ "vision_end_token_id", "vision_end" } }) |kv| {
            @field(c, kv[1]) = try positive(doc.object.get(kv[0]));
        }
        if (doc.object.get("video_token_id")) |v| c.video_token = try positive(v);
        if (vc.object.get("in_channels")) |v| if (try positive(v) != 3) return error.VisionConfig;
        const act = vc.object.get("hidden_act") orelse return error.VisionConfig;
        if (act != .string or !std.mem.eql(u8, act.string, "gelu_pytorch_tanh")) return error.VisionConfig;
        if (vc.object.get("deepstack_visual_indexes")) |d| {
            if (d != .array or (!deep and d.array.items.len != 0) or d.array.items.len > max_deepstack) return error.VisionConfig;
            for (d.array.items, 0..) |v, i| {
                const at = if (v == .integer and v.integer >= 0 and v.integer < c.depth) @as(u32, @intCast(v.integer)) else return error.VisionConfig;
                if (i > 0 and at <= c.deepstack[i - 1]) return error.VisionConfig;
                c.deepstack[i] = at;
            }
            c.deepstack_len = @intCast(d.array.items.len);
        }
        const s = c.side();
        if (s * s != c.positions or s < 2 or c.hidden % c.heads != 0 or c.headDim() % 4 != 0) return error.VisionConfig;
        for ([_]?[]const u8{ preprocessor_json, processor_json }, 0..) |text, i| if (text) |t| {
            const p = std.json.parseFromSliceLeaky(std.json.Value, arena, t, .{}) catch return error.VisionConfig;
            if (p != .object) return error.VisionConfig;
            const ip = if (i == 0) p else p.object.get("image_processor") orelse continue;
            if (ip != .object) return error.VisionConfig;
            try c.processor(ip.object);
        };
        if (c.min_pixels > c.max_pixels or c.rescale <= 0) return error.VisionConfig;
        return c;
    }

    /// video_preprocessor_config.json's pixel bounds over the image processor's, for video frames alone.
    pub fn videoProcessor(c: *Config, arena: std.mem.Allocator, text: []const u8) Error!void {
        const p = std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{}) catch return error.VisionConfig;
        if (p != .object) return error.VisionConfig;
        inline for (.{ .{ "patch_size", c.patch }, .{ "temporal_patch_size", c.temporal }, .{ "merge_size", c.merge } }) |kv| {
            if (p.object.get(kv[0])) |v| if (try positive(v) != kv[1]) return error.VisionConfig;
        }
        if (p.object.get("size")) |size| if (size == .object) {
            if (size.object.get("shortest_edge")) |v| c.video_min_pixels = try positive(v);
            if (size.object.get("longest_edge")) |v| c.video_max_pixels = try positive(v);
        };
        if ((c.video_min_pixels orelse c.min_pixels) > (c.video_max_pixels orelse c.max_pixels)) return error.VisionConfig;
        c.video_pad_frames = true;
    }

    /// One processor object's fields over the defaults; its patch geometry must be the tower's.
    fn processor(c: *Config, o: std.json.ObjectMap) Error!void {
        inline for (.{ .{ "patch_size", c.patch }, .{ "temporal_patch_size", c.temporal }, .{ "merge_size", c.merge } }) |kv| {
            if (o.get(kv[0])) |v| if (try positive(v) != kv[1]) return error.VisionConfig;
        }
        if (o.get("size")) |size| if (size == .object) {
            if (size.object.get("shortest_edge")) |v| c.min_pixels = try positive(v);
            if (size.object.get("longest_edge")) |v| c.max_pixels = try positive(v);
        };
        if (o.get("min_pixels")) |v| c.min_pixels = try positive(v);
        if (o.get("max_pixels")) |v| c.max_pixels = try positive(v);
        if (o.get("rescale_factor")) |v| c.rescale = number(v) orelse return error.VisionConfig;
        inline for (.{ "image_mean", "image_std" }, .{ &c.mean, &c.std }) |key, dst| if (o.get(key)) |v| {
            if (v != .array or v.array.items.len != 3) return error.VisionConfig;
            for (v.array.items, 0..) |x, i| dst[i] = @floatCast(number(x) orelse return error.VisionConfig);
        };
        for (c.std) |x| if (x == 0) return error.VisionConfig;
    }
};

fn positive(v: ?std.json.Value) Error!u32 {
    const x = v orelse return error.VisionConfig;
    if (x != .integer or x.integer <= 0 or x.integer > std.math.maxInt(u32)) return error.VisionConfig;
    return @intCast(x.integer);
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// The 27B's own files, trimmed: its vision_config, marker ids and image processor.
pub const sample_config =
    \\{"image_token_id": 248056, "video_token_id": 248057, "vision_start_token_id": 248053, "vision_end_token_id": 248054,
    \\ "vision_config": {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
    \\  "in_channels": 3, "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 5120,
    \\  "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}}
;
pub const sample_preprocessor =
    \\{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
    \\ "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}
;
pub const sample_processor =
    \\{"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "max_pixels": 16777216,
    \\ "merge_size": 2, "min_pixels": 65536, "patch_size": 16, "rescale_factor": 0.00392156862745098, "temporal_patch_size": 2}}
;

test "the 27B's files parse to its tower, markers and pixel bounds" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = (try Config.parse(a, sample_config, sample_preprocessor, sample_processor)).?;
    try std.testing.expectEqual(@as(u32, 27), c.depth);
    try std.testing.expectEqual(@as(u32, 72), c.headDim());
    try std.testing.expectEqual(@as(u32, 1536), c.patchWidth());
    try std.testing.expectEqual(@as(u32, 48), c.side());
    try std.testing.expectEqual(@as(u32, 4608), c.merged());
    try std.testing.expectEqual(@as(u32, 5120), c.out_hidden);
    try std.testing.expectEqual(@as(u32, 248056), c.image_token);
    try std.testing.expectEqual(@as(u64, 65536), c.min_pixels);
    try std.testing.expectEqual(@as(u64, 16777216), c.max_pixels);
    try std.testing.expectEqual(@as(f64, 1.0 / 255.0), c.rescale); // the JSON's shortest repr of 1/255
    try std.testing.expectEqual([3]f32{ 0.5, 0.5, 0.5 }, c.mean);
    // picture/patches_test.zig's goldens: transformers 5.19's Qwen2VLImageProcessor on these files gives the same bits
    try std.testing.expectEqual(.torch, c.patches().resize);
    try std.testing.expect(c.patches().fused);
    try std.testing.expect((try Config.parse(a, "{\"model_type\": \"qwen3_5\"}", null, null)) == null);
}

test "a tower these kernels do not read is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const swaps = [_][2][]const u8{
        .{ "\"deepstack_visual_indexes\": []", "\"deepstack_visual_indexes\": [8]" },
        .{ "gelu_pytorch_tanh", "silu" },
        .{ "\"num_position_embeddings\": 2304", "\"num_position_embeddings\": 2300" },
        .{ "\"num_heads\": 16", "\"num_heads\": 0" },
    };
    for (swaps) |s| {
        const text = try std.mem.replaceOwned(u8, a, sample_config, s[0], s[1]);
        try std.testing.expectError(error.VisionConfig, Config.parse(a, text, null, null));
    }
    const other_patch = try std.mem.replaceOwned(u8, a, sample_preprocessor, "\"patch_size\": 16", "\"patch_size\": 14");
    try std.testing.expectError(error.VisionConfig, Config.parse(a, sample_config, other_patch, null));
}

test "DeepStack taps: the opt-in reads Qwen3-VL's [8, 16, 24], parse still refuses them, bad lists are refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const deep = try std.mem.replaceOwned(u8, a, sample_config, "\"deepstack_visual_indexes\": []", "\"deepstack_visual_indexes\": [8, 16, 24]");
    const c = (try Config.parseDeepStack(a, deep, sample_preprocessor, null)).?;
    try std.testing.expectEqualSlices(u32, &.{ 8, 16, 24 }, c.taps());
    try std.testing.expectEqual(@as(u64, 65536), c.min_pixels);
    try std.testing.expectError(error.VisionConfig, Config.parse(a, deep, null, null));
    // no list, or an empty one: no taps either way, and both parses agree
    const plain = (try Config.parseDeepStack(a, sample_config, sample_preprocessor, null)).?;
    try std.testing.expectEqual(@as(usize, 0), plain.taps().len);
    try std.testing.expectEqual(try Config.parse(a, sample_config, sample_preprocessor, null), plain);
    const absent = try std.mem.replaceOwned(u8, a, sample_config, "\"deepstack_visual_indexes\": [], ", "");
    try std.testing.expectEqual(@as(usize, 0), (try Config.parseDeepStack(a, absent, null, null)).?.taps().len);
    for ([_][]const u8{ "[16, 8]", "[8, 8]", "[27]", "[-1]", "[1, 2, 3, 4, 5]", "[8.0]", "8", "[\"8\"]" }) |list| {
        const text = try std.mem.replaceOwned(u8, a, sample_config, "[]", list);
        try std.testing.expectError(error.VisionConfig, Config.parseDeepStack(a, text, null, null));
    }
    const four = try std.mem.replaceOwned(u8, a, sample_config, "[]", "[0, 1, 2, 26]");
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 26 }, (try Config.parseDeepStack(a, four, null, null)).?.taps());
}

test "the video processor's own pixel bounds apply to video alone" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = (try Config.parse(a, sample_config, null, null)).?;
    const image_max = c.max_pixels;
    try c.videoProcessor(a, "{\"size\": {\"longest_edge\": 25165824, \"shortest_edge\": 4096}, \"patch_size\": 16}");
    try std.testing.expectEqual(@as(?u64, 25165824), c.video_max_pixels);
    try std.testing.expectEqual(@as(?u64, 4096), c.video_min_pixels);
    try std.testing.expectEqual(image_max, c.max_pixels);
    try std.testing.expectError(error.VisionConfig, c.videoProcessor(a, "{\"patch_size\": 14}"));
}

test "Qwen4-35B-A3B's published video processor file sets the video bounds" {
    // RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3 and Qwen/Qwen4-35B-A3B@c06f0c19 ship these same bytes (git blob 99c30fc9)
    const text = @embedFile("fixtures/qwen4_35b_video_preprocessor_config.json");
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    try std.testing.expectEqualStrings("c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a", &std.fmt.bytesToHex(digest, .lower));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = (try Config.parse(a, sample_config, sample_preprocessor, null)).?;
    try std.testing.expectEqual(@as(?u64, null), c.video_max_pixels);
    try c.videoProcessor(a, text);
    try std.testing.expectEqual(@as(u32, 16), c.patch);
    try std.testing.expectEqual(@as(u32, 2), c.temporal);
    try std.testing.expectEqual(@as(u32, 2), c.merge);
    try std.testing.expectEqual(@as(?u64, 4096), c.video_min_pixels);
    try std.testing.expectEqual(@as(?u64, 25165824), c.video_max_pixels);
    try std.testing.expectEqual(@as(u64, 65536), c.min_pixels);
    try std.testing.expectEqual(@as(u64, 16777216), c.max_pixels);
}

test "disable_merger_proj enables external_proj, derives out_hidden from text_config, and refuses bad values" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const with_ext = try std.mem.replaceOwned(
        u8,
        a,
        sample_config,
        "\"out_hidden_size\": 5120,",
        "\"out_hidden_size\": 5120, \"disable_merger_proj\": true,",
    );
    try std.testing.expect(!std.mem.eql(u8, with_ext, sample_config));
    const with_tc = try std.mem.replaceOwned(
        u8,
        a,
        with_ext,
        "\"vision_end_token_id\": 248054",
        "\"vision_end_token_id\": 248054, \"text_config\": {\"hidden_size\": 4096}",
    );
    try std.testing.expect(!std.mem.eql(u8, with_tc, with_ext));
    const c = (try Config.parse(a, with_tc, null, null)).?;
    try std.testing.expect(c.external_proj);
    try std.testing.expectEqual(@as(u32, 4096), c.out_hidden);
    try std.testing.expectEqual(@as(u32, 4096), c.mergerMid());
    const disabled = try std.mem.replaceOwned(u8, a, with_tc, "\"disable_merger_proj\": true", "\"disable_merger_proj\": false");
    const c_off = (try Config.parse(a, disabled, null, null)).?;
    try std.testing.expect(!c_off.external_proj);
    try std.testing.expectEqual(@as(u32, 5120), c_off.out_hidden);
    try std.testing.expectEqual(@as(u32, 4608), c_off.mergerMid());
    const bad_flag = try std.mem.replaceOwned(u8, a, with_tc, "\"disable_merger_proj\": true", "\"disable_merger_proj\": 1");
    try std.testing.expectError(error.VisionConfig, Config.parse(a, bad_flag, null, null));
    const bad_tc = try std.mem.replaceOwned(u8, a, with_tc, "\"hidden_size\": 4096", "\"hidden_size\": 0");
    try std.testing.expectError(error.VisionConfig, Config.parse(a, bad_tc, null, null));
}
