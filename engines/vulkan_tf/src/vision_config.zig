//! Vision tower configs read from config.json: Qwen ViT and Gemma 3 SigLIP geometry, refused when a divisor is zero.

const std = @import("std");
const st = @import("safetensors.zig");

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
    image_size: usize = 896,
    mm_tokens_per_image: usize = 256,
    out_hidden_size: usize = 1024,
    layer_norm_eps: f32 = 1e-6,
    image_token_id: u32 = 248056,
    vision_start_token_id: u32 = 248053,
    vision_end_token_id: u32 = 248054,
    min_pixels: u64 = 65536,
    max_pixels: u64 = 1_048_576,

    pub fn headDim(self: VisionConfig) usize {
        return self.hidden_size / self.num_heads;
    }

    /// Checks grid bounds, family divisibility, patch budget and u32/byte-size limits before GPU upload.
    pub fn validatePatchShape(self: VisionConfig, patches_len: usize, grid_h: u32, grid_w: u32) error{InvalidPatchShape}!usize {
        if (self.kind == .none or grid_h == 0 or grid_w == 0) return error.InvalidPatchShape;
        if (self.patch_size == 0 or self.hidden_size == 0 or self.intermediate_size == 0 or self.out_hidden_size == 0) {
            return error.InvalidPatchShape;
        }
        if (self.num_heads == 0 or self.headDim() == 0) return error.InvalidPatchShape;
        const n_patches = std.math.mul(usize, @as(usize, grid_h), @as(usize, grid_w)) catch return error.InvalidPatchShape;
        const p2 = std.math.mul(usize, self.patch_size, self.patch_size) catch return error.InvalidPatchShape;
        const patch_k = std.math.mul(usize, 3, p2) catch return error.InvalidPatchShape;
        const expected = std.math.mul(usize, n_patches, patch_k) catch return error.InvalidPatchShape;
        if (patches_len != expected) return error.InvalidPatchShape;
        if (std.math.cast(u32, n_patches) == null or std.math.cast(u32, patch_k) == null) return error.InvalidPatchShape;
        if (std.math.cast(u32, self.intermediate_size) == null or std.math.cast(u32, self.out_hidden_size) == null) {
            return error.InvalidPatchShape;
        }
        const total_x = std.math.mul(usize, n_patches, self.hidden_size) catch return error.InvalidPatchShape;
        if (std.math.cast(u32, total_x) == null) return error.InvalidPatchShape;
        _ = std.math.mul(usize, total_x, 12) catch return error.InvalidPatchShape;
        const total_mlp = std.math.mul(usize, n_patches, self.intermediate_size) catch return error.InvalidPatchShape;
        _ = std.math.mul(usize, total_mlp, 4) catch return error.InvalidPatchShape;
        _ = std.math.mul(usize, expected, 4) catch return error.InvalidPatchShape;
        switch (self.kind) {
            .qwen35_vl => {
                if (self.spatial_merge_size == 0) return error.InvalidPatchShape;
                if (@as(usize, grid_h) % self.spatial_merge_size != 0 or @as(usize, grid_w) % self.spatial_merge_size != 0) {
                    return error.InvalidPatchShape;
                }
                if (self.max_pixels > 0 and n_patches > self.max_pixels / p2) return error.InvalidPatchShape;
                const merge_sq = std.math.mul(usize, self.spatial_merge_size, self.spatial_merge_size) catch return error.InvalidPatchShape;
                const out_tokens = n_patches / merge_sq;
                if (out_tokens == 0 or std.math.cast(u32, out_tokens) == null) return error.InvalidPatchShape;
                const merged_dim = std.math.mul(usize, self.hidden_size, merge_sq) catch return error.InvalidPatchShape;
                _ = std.math.mul(usize, out_tokens, merged_dim) catch return error.InvalidPatchShape;
                _ = std.math.mul(usize, out_tokens, self.out_hidden_size) catch return error.InvalidPatchShape;
            },
            .gemma3_siglip => {
                if (self.image_size == 0 or self.image_size % self.patch_size != 0) return error.InvalidPatchShape;
                const side = self.image_size / self.patch_size;
                if (@as(usize, grid_h) != side or @as(usize, grid_w) != side) return error.InvalidPatchShape;
                if (self.mm_tokens_per_image == 0 or std.math.cast(u32, self.mm_tokens_per_image) == null) {
                    return error.InvalidPatchShape;
                }
                _ = std.math.mul(usize, self.mm_tokens_per_image, self.out_hidden_size) catch return error.InvalidPatchShape;
            },
            .none => return error.InvalidPatchShape,
        }
        return n_patches;
    }

    /// Refuses zero denominators, non-square grids, misaligned pooling, and u32/patch-size overflows.
    pub fn hasValidGeometry(self: VisionConfig) bool {
        if (self.kind == .none) return false;
        if (self.hidden_size == 0 or self.intermediate_size == 0 or self.out_hidden_size == 0 or self.depth == 0) return false;
        if (self.num_heads == 0 or self.patch_size == 0 or self.headDim() == 0) return false;
        if (self.hidden_size % self.num_heads != 0) return false;
        if (!std.math.isFinite(self.layer_norm_eps) or self.layer_norm_eps < 0.0) return false;
        if (std.math.cast(u32, self.patch_size) == null) return false;
        const p2 = std.math.mul(usize, self.patch_size, self.patch_size) catch return false;
        _ = std.math.mul(usize, 3, p2) catch return false;

        return switch (self.kind) {
            .qwen35_vl => blk: {
                if (self.temporal_patch_size == 0 or self.spatial_merge_size == 0) break :blk false;
                // The 2D RoPE tables fill head_dim / 4 height and width pairs: any remainder is left unwritten.
                if (self.headDim() % 4 != 0) break :blk false;
                const factor = std.math.mul(usize, self.patch_size, self.spatial_merge_size) catch break :blk false;
                if (std.math.cast(u32, factor) == null) break :blk false;
                const side = exactSquareRoot(self.num_position_embeddings) orelse break :blk false;
                break :blk side > 0;
            },
            .gemma3_siglip => blk: {
                if (self.image_size == 0 or std.math.cast(u32, self.image_size) == null) break :blk false;
                if (self.image_size < self.patch_size or self.image_size % self.patch_size != 0) break :blk false;
                const in_grid = self.image_size / self.patch_size;
                const out_grid = exactSquareRoot(self.mm_tokens_per_image) orelse break :blk false;
                if (out_grid == 0 or out_grid > in_grid or in_grid % out_grid != 0) break :blk false;
                break :blk true;
            },
            .none => false,
        };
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
            out.hidden_size = getUsize(vc, "hidden_size", 1152);
            out.intermediate_size = getUsize(vc, "intermediate_size", 4304);
            out.depth = getUsize(vc, "num_hidden_layers", getUsize(vc, "depth", 27));
            out.num_heads = getUsize(vc, "num_attention_heads", getUsize(vc, "num_heads", 16));
            out.patch_size = getUsize(vc, "patch_size", 14);
            out.image_size = getUsize(vc, "image_size", 896);
            out.mm_tokens_per_image = getUsize(root, "mm_tokens_per_image", 256);
            out.out_hidden_size = text_hidden;
            out.layer_norm_eps = getF32(vc, "layer_norm_eps", 1e-6);
            // Gemma's markers first: a value the casts skip keeps Gemma's ID, not Qwen's struct default.
            out.image_token_id = 262144;
            out.vision_start_token_id = 255999;
            out.vision_end_token_id = 256000;
            if (std.math.cast(u32, getUsize(root, "image_token_index", getUsize(root, "image_token_id", out.image_token_id)))) |id| out.image_token_id = id;
            if (std.math.cast(u32, getUsize(root, "boi_token_index", out.vision_start_token_id))) |id| out.vision_start_token_id = id;
            if (std.math.cast(u32, getUsize(root, "eoi_token_index", out.vision_end_token_id))) |id| out.vision_end_token_id = id;
        }

        if (!out.hasValidGeometry()) return null;

        return out;
    }
};

fn exactSquareRoot(n: usize) ?usize {
    if (n == 0) return null;
    const s = std.math.sqrt(n);
    const sq = std.math.mul(usize, s, s) catch return null;
    return if (sq == n) s else null;
}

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

test "vision config with zero head or patch dims is refused" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"}}" });
    try std.testing.expect((try VisionConfig.load(a, dir)) != null);

    const bad = [_][]const u8{
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"num_heads\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"patch_size\":0}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"num_attention_heads\":0}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"patch_size\":0}}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        try std.testing.expect((try VisionConfig.load(a, dir)) == null);
    }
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

test "Gemma3 vision markers keep Gemma's IDs when a value is absent, too wide or not an integer" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const Case = struct { extra: []const u8, image: u32, boi: u32, eoi: u32 };
    const cases = [_]Case{
        .{ .extra = "", .image = 262144, .boi = 255999, .eoi = 256000 },
        .{ .extra = ",\"image_token_index\":7,\"boi_token_index\":8,\"eoi_token_index\":9", .image = 7, .boi = 8, .eoi = 9 },
        .{ .extra = ",\"image_token_id\":11", .image = 11, .boi = 255999, .eoi = 256000 },
        .{ .extra = ",\"image_token_index\":5000000000", .image = 262144, .boi = 255999, .eoi = 256000 },
        .{ .extra = ",\"image_token_id\":5000000000", .image = 262144, .boi = 255999, .eoi = 256000 },
        .{ .extra = ",\"boi_token_index\":5000000000,\"eoi_token_index\":9", .image = 262144, .boi = 255999, .eoi = 9 },
        .{ .extra = ",\"boi_token_index\":8,\"eoi_token_index\":5000000000", .image = 262144, .boi = 8, .eoi = 256000 },
        .{ .extra = ",\"boi_token_index\":1e300,\"eoi_token_index\":-1", .image = 262144, .boi = 255999, .eoi = 256000 },
    };
    for (cases) |c| {
        const body = try std.fmt.allocPrint(a, "{{\"model_type\":\"gemma3\",\"vision_config\":{{\"model_type\":\"siglip\"}}{s}}}", .{c.extra});
        defer a.free(body);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        const cfg = (try VisionConfig.load(a, dir)).?;
        try std.testing.expectEqual(c.image, cfg.image_token_id);
        try std.testing.expectEqual(c.boi, cfg.vision_start_token_id);
        try std.testing.expectEqual(c.eoi, cfg.vision_end_token_id);
    }
}

test "the published Gemma-3-4b-it config parses to the pinned geometry" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    // google/gemma-3-4b-it config.json (vision + text fields verbatim; mlx-community mirror pinned).
    const published = "{\"architectures\":[\"Gemma3ForConditionalGeneration\"],\"boi_token_index\":255999,\"eoi_token_index\":256000,\"eos_token_id\":[1,106],\"image_token_index\":262144,\"initializer_range\":0.02,\"mm_tokens_per_image\":256,\"model_type\":\"gemma3\",\"text_config\":{\"hidden_size\":2560,\"intermediate_size\":10240,\"model_type\":\"gemma3_text\",\"num_hidden_layers\":34,\"rope_scaling\":{\"factor\":8.0,\"rope_type\":\"linear\"},\"sliding_window\":1024},\"torch_dtype\":\"bfloat16\",\"transformers_version\":\"4.50.0.dev0\",\"vision_config\":{\"hidden_size\":1152,\"image_size\":896,\"intermediate_size\":4304,\"model_type\":\"siglip_vision_model\",\"num_attention_heads\":16,\"num_hidden_layers\":27,\"patch_size\":14,\"vision_use_head\":false}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = published });
    const cfg = (try VisionConfig.load(a, dir)).?;
    try std.testing.expectEqual(VisionKind.gemma3_siglip, cfg.kind);
    try std.testing.expectEqual(@as(usize, 1152), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 4304), cfg.intermediate_size);
    try std.testing.expectEqual(@as(usize, 27), cfg.depth);
    try std.testing.expectEqual(@as(usize, 16), cfg.num_heads);
    try std.testing.expectEqual(@as(usize, 14), cfg.patch_size);
    try std.testing.expectEqual(@as(usize, 896), cfg.image_size);
    try std.testing.expectEqual(@as(usize, 256), cfg.mm_tokens_per_image);
    try std.testing.expectEqual(@as(usize, 2560), cfg.out_hidden_size);
    try std.testing.expectEqual(@as(u32, 262144), cfg.image_token_id);
    try std.testing.expectEqual(@as(u32, 255999), cfg.vision_start_token_id);
    try std.testing.expectEqual(@as(u32, 256000), cfg.vision_end_token_id);
}

test "vision config refuses a negative or non-finite layer norm epsilon" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const Case = struct { eps: []const u8, accepted: bool };
    const cases = [_]Case{
        .{ .eps = "-1", .accepted = false },
        .{ .eps = "-1e-6", .accepted = false },
        .{ .eps = "1e300", .accepted = false },
        .{ .eps = "-1e300", .accepted = false },
        .{ .eps = "0", .accepted = true },
        .{ .eps = "0.000001", .accepted = true },
    };
    for ([_][]const u8{ "qwen3_vl", "gemma3" }) |model_type| for (cases) |c| {
        const fmt = "{{\"model_type\":\"{s}\",\"vision_config\":{{\"layer_norm_eps\":{s}}}}}";
        const body = try std.fmt.allocPrint(a, fmt, .{ model_type, c.eps });
        defer a.free(body);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        try std.testing.expectEqual(c.accepted, (try VisionConfig.load(a, dir)) != null);
    };
}

test "vision config refuses invalid head partitioning, zero dims, patch overflow, and Gemma3 grid mismatches" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const rejected = [_][]const u8{
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":25,\"num_heads\":3}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"depth\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"intermediate_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"out_hidden_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"patch_size\":4294967296}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"patch_size\":65536,\"spatial_merge_size\":65536}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"hidden_size\":25,\"num_attention_heads\":3}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":0}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":15,\"patch_size\":14}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":0,\"vision_config\":{\"model_type\":\"siglip\"}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":12,\"vision_config\":{\"model_type\":\"siglip\"}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":9,\"vision_config\":{\"model_type\":\"siglip\"}}",
    };
    for (rejected) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        try std.testing.expect((try VisionConfig.load(a, dir)) == null);
    }

    const accepted = [_][]const u8{
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":24,\"num_heads\":3}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":256,\"vision_config\":{\"model_type\":\"siglip\",\"hidden_size\":24,\"num_attention_heads\":3,\"image_size\":896,\"patch_size\":14}}",
    };
    for (accepted) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        const cfg = (try VisionConfig.load(a, dir)).?;
        try std.testing.expectEqual(@as(usize, 8), cfg.headDim());
    }
}

test "Qwen vision config refuses a head_dim the 2D RoPE tables cannot fill" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    // head_dim 98, 6 and 7: [h | w] quarters leave cos/sin[half_d - 1] unwritten in every row.
    for ([_][]const u8{ "1176,\"num_heads\":12", "18,\"num_heads\":3", "21,\"num_heads\":3", "1280,\"num_heads\":16" }, [_]bool{ false, false, false, true }) |geom, ok| {
        const body = try std.fmt.allocPrint(a, "{{\"model_type\":\"qwen3_vl\",\"vision_config\":{{\"model_type\":\"qwen3_vl\",\"hidden_size\":{s}}}}}", .{geom});
        defer a.free(body);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = body });
        try std.testing.expectEqual(ok, (try VisionConfig.load(a, dir)) != null);
    }
}

test {
    _ = @import("vision_config_shape_test.zig");
}
