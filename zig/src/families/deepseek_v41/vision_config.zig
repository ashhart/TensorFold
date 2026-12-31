//! Backend-neutral DeepSeek-V4.1 vision config, tensor manifest budget, and text-only draft fallback.
const std = @import("std");
const Pack = @import("pack.zig").Pack;
const DType = @import("pack.zig").DType;
const prep = @import("vision_prep.zig");

const align_raw: u64 = 8;

/// Release vision_config and target text width (defaults match DeepSeek-V4.1-Flash).
pub const Config = struct {
    layers: u32 = 32,
    dim: u32 = 1024,
    heads: u32 = 16,
    inter: u32 = 2816,
    patch: u32 = 14,
    theta: f64 = 10000,
    ratio: u32 = 3,
    max_tokens: u32 = 1024,
    min_pixels: u32 = 295936,
    max_wh_ratio: ?u32 = null,
    out_dim: u32 = 5120,
    image_token_id: u32 = 129264,
    eps: f32 = 1e-6,

    pub fn headDim(c: Config) u32 {
        return c.dim / c.heads;
    }

    /// Values in one flattened RGB patch: 3 * patch * patch.
    pub fn patchValues(c: Config) u32 {
        return 3 * c.patch * c.patch;
    }

    /// Values in one aligner input row: ratio * ratio patches of width dim.
    pub fn alignIn(c: Config) u32 {
        return c.dim * c.ratio * c.ratio;
    }

    /// Maximum ViT patches allowed by the image token budget.
    pub fn maxPatches(c: Config) u32 {
        return c.max_tokens * c.ratio * c.ratio;
    }

    /// Parse vision_config and image_token_id from config.json (null when no vision_config exists).
    pub fn parse(a: std.mem.Allocator, text: []const u8, out_dim: u32) !?Config {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{});
        if (root != .object) return error.BadConfig;
        const v = root.object.get("vision_config") orelse return null;
        if (v != .object) return error.BadConfig;
        var c: Config = .{ .out_dim = out_dim };
        if (try optU32(v.object, "num_hidden_layers")) |x| c.layers = x;
        if (try optU32(v.object, "hidden_size")) |x| c.dim = x;
        if (try optU32(v.object, "num_attention_heads")) |x| c.heads = x;
        if (try optU32(v.object, "intermediate_size")) |x| c.inter = x;
        if (try optU32(v.object, "patch_size")) |x| c.patch = x;
        if (try optF64(v.object, "rope_theta")) |x| c.theta = x;
        if (try optU32(v.object, "downsample_ratio")) |x| c.ratio = x;
        if (try optU32(v.object, "max_image_tokens")) |x| c.max_tokens = x;
        if (try optU32(v.object, "min_pixels")) |x| c.min_pixels = x;
        if (try optU32(v.object, "max_wh_ratio")) |x| c.max_wh_ratio = x;
        if (try optU32(root.object, "image_token_id")) |x| c.image_token_id = x;
        try c.check();
        return c;
    }

    pub fn check(c: Config) !void {
        if (c.heads == 0) return error.ZeroHeads;
        if (c.dim == 0 or c.dim % c.heads != 0 or c.headDim() != 64) return error.UnsupportedVision;
        if (c.layers == 0 or c.patch == 0 or c.inter == 0 or c.out_dim == 0) return error.UnsupportedVision;
        if (c.max_tokens < 5 or c.min_pixels == 0) return error.UnsupportedVision;
        if (!std.math.isFinite(c.theta) or c.theta <= 0.0) return error.UnsupportedVision;
        if (c.ratio < 2) return error.LowDownsampleRatio;
        if (c.max_wh_ratio != null and c.max_wh_ratio.? == 0) return error.ZeroMaxWhRatio;
    }
};

fn optU32(obj: std.json.ObjectMap, key: []const u8) !?u32 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .null => null,
        .integer => |i| std.math.cast(u32, i) orelse error.BadConfig,
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f < 0.0 or @floor(f) != f or f > @as(f64, std.math.maxInt(u32))) {
                return error.BadConfig;
            }
            break :blk @intFromFloat(f);
        },
        else => error.BadConfig,
    };
}

fn optF64(obj: std.json.ObjectMap, key: []const u8) !?f64 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .null => null,
        .integer => |i| @floatFromInt(i),
        .float => |f| if (std.math.isFinite(f)) f else error.BadConfig,
        else => error.BadConfig,
    };
}

/// Device byte budget and tensor count for a validated DeepSeek-V4.1 vision tower pack.
pub const ManifestBytes = struct {
    arena_bytes: u64,
    delim_bytes: u64,
    tensor_count: usize,

    pub fn totalBytes(m: ManifestBytes) u64 {
        return m.arena_bytes + m.delim_bytes;
    }
};

/// Whether the checkpoint pack declares the DeepSeek-V4.1 vision tower.
pub fn present(pack: *const Pack) bool {
    return pack.has("vision.patch_embed.proj.weight");
}

fn addTensor(arena: *u64, count: *usize, pack: *const Pack, name: []const u8, dtype: DType, shape: []const usize, elem_bytes: u64) !void {
    const info = try pack.need(name);
    if (!info.is(dtype, shape)) return error.BadVisionTensor;
    var elems: u64 = 1;
    for (shape) |d| elems = try std.math.mul(u64, elems, d);
    const bytes = try std.math.mul(u64, elems, elem_bytes);
    arena.* = try std.math.add(u64, std.mem.alignForward(u64, arena.*, align_raw), bytes);
    count.* += 1;
}

/// Verify every vision, aligner, delimiter, and VL-routing tensor in `pack` and return exact arena bytes.
pub fn validatePack(pack: *const Pack, cfg: Config, text_layers: u32, text_experts: u32) !ManifestBytes {
    try cfg.check();
    var arena: u64 = 0;
    var count: usize = 0;
    var buf: [96]u8 = undefined;
    const d: usize = cfg.dim;
    const pv: usize = cfg.patchValues();
    try addTensor(&arena, &count, pack, "vision.patch_embed.proj.weight", .bf16, &.{ d, pv }, 2);
    try addTensor(&arena, &count, pack, "vision.patch_embed.proj.bias", .bf16, &.{d}, 2);
    for (0..cfg.layers) |i| {
        const k: u32 = @intCast(i);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm1.weight", .{k}), .bf16, &.{d}, 4);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.weight", .{k}), .bf16, &.{ 3 * d, d }, 2);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.bias", .{k}), .bf16, &.{3 * d}, 2);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.weight", .{k}), .bf16, &.{ d, d }, 2);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.bias", .{k}), .bf16, &.{d}, 2);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm2.weight", .{k}), .bf16, &.{d}, 4);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w1.weight", .{k}), .bf16, &.{ 2 * @as(usize, cfg.inter), d }, 2);
        try addTensor(&arena, &count, pack, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w2.weight", .{k}), .bf16, &.{ d, cfg.inter }, 2);
    }
    try addTensor(&arena, &count, pack, "vision.norm.weight", .bf16, &.{d}, 4);
    const out_d: usize = cfg.out_dim;
    try addTensor(&arena, &count, pack, "aligner.w1.weight", .bf16, &.{ out_d, cfg.alignIn() }, 2);
    try addTensor(&arena, &count, pack, "aligner.w1.bias", .bf16, &.{out_d}, 2);
    try addTensor(&arena, &count, pack, "aligner.w2.weight", .bf16, &.{ out_d, out_d }, 2);
    try addTensor(&arena, &count, pack, "aligner.w2.bias", .bf16, &.{out_d}, 2);
    for ([_][]const u8{ "image_start", "image_end", "image_newline" }) |name| {
        try addTensor(&arena, &count, pack, name, .bf16, &.{out_d}, 2);
    }
    for (0..text_layers) |i| {
        const name = try std.fmt.bufPrint(&buf, "layers.{d}.ffn.gate.bias_vl", .{@as(u32, @intCast(i))});
        try addTensor(&arena, &count, pack, name, .f32, &.{text_experts}, 4);
    }
    const delim_bytes = try std.math.mul(u64, 3 * @as(u64, cfg.out_dim), 2);
    return .{ .arena_bytes = @max(arena, 256), .delim_bytes = delim_bytes, .tensor_count = count };
}

/// Map virtual image token IDs to the checkpoint image_token_id for text-only speculative draft inputs.
pub fn textDraftToken(id: u32, image_token_id: u32) u32 {
    return if (prep.isVid(id)) image_token_id else id;
}

/// Copy `ids` into `out`, mapping virtual image IDs to `image_token_id`; returns true if any token changed.
pub fn sanitizeDraftTokens(ids: []const u32, image_token_id: u32, out: []u32) bool {
    std.debug.assert(out.len == ids.len);
    var changed = false;
    for (ids, out) |id, *dst| {
        const mapped = textDraftToken(id, image_token_id);
        if (mapped != id) changed = true;
        dst.* = mapped;
    }
    return changed;
}

fn putInfo(p: *Pack, name: []const u8, dtype: DType, shape: []const usize) !void {
    const a = p.arena.allocator();
    const key = try a.dupe(u8, name);
    var dims: [@import("core").safetensors.max_rank]usize = @splat(0);
    for (shape, 0..) |d, i| dims[i] = d;
    try p.names.put(a, key, .{ .file = 0, .dtype = dtype, .rank = @intCast(shape.len), .shape = dims, .start = 0, .nbytes = 0 });
}

fn makeTinyVisionPack(gpa: std.mem.Allocator, cfg: Config, text_layers: u32, text_experts: u32) !Pack {
    var p = Pack.init(gpa);
    errdefer p.deinit();
    var buf: [96]u8 = undefined;
    const d: usize = cfg.dim;
    const out_d: usize = cfg.out_dim;
    try putInfo(&p, "vision.patch_embed.proj.weight", .bf16, &.{ d, cfg.patchValues() });
    try putInfo(&p, "vision.patch_embed.proj.bias", .bf16, &.{d});
    for (0..cfg.layers) |i| {
        const k: u32 = @intCast(i);
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm1.weight", .{k}), .bf16, &.{d});
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.weight", .{k}), .bf16, &.{ 3 * d, d });
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.bias", .{k}), .bf16, &.{3 * d});
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.weight", .{k}), .bf16, &.{ d, d });
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.bias", .{k}), .bf16, &.{d});
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm2.weight", .{k}), .bf16, &.{d});
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w1.weight", .{k}), .bf16, &.{ 2 * @as(usize, cfg.inter), d });
        try putInfo(&p, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w2.weight", .{k}), .bf16, &.{ d, cfg.inter });
    }
    try putInfo(&p, "vision.norm.weight", .bf16, &.{d});
    try putInfo(&p, "aligner.w1.weight", .bf16, &.{ out_d, cfg.alignIn() });
    try putInfo(&p, "aligner.w1.bias", .bf16, &.{out_d});
    try putInfo(&p, "aligner.w2.weight", .bf16, &.{ out_d, out_d });
    try putInfo(&p, "aligner.w2.bias", .bf16, &.{out_d});
    for ([_][]const u8{ "image_start", "image_end", "image_newline" }) |name| try putInfo(&p, name, .bf16, &.{out_d});
    for (0..text_layers) |i| {
        try putInfo(&p, try std.fmt.bufPrint(&buf, "layers.{d}.ffn.gate.bias_vl", .{@as(u32, @intCast(i))}), .f32, &.{text_experts});
    }
    return p;
}

test "dsv41 vision config: strict parse rejects malformed numbers and validates shipped defaults" {
    const t = std.testing;
    try t.expect((try Config.parse(t.allocator, "{\"model_type\":\"deepseek_v41\"}", 5120)) == null);
    const cfg = (try Config.parse(t.allocator,
        \\{"image_token_id":129264,"vision_config":{"num_hidden_layers":32,"hidden_size":1024,"num_attention_heads":16,"intermediate_size":2816,"patch_size":14,"rope_theta":10000,"downsample_ratio":3,"max_image_tokens":1024,"min_pixels":295936}}
    , 5120)).?;
    try t.expectEqual(@as(u32, 32), cfg.layers);
    try t.expectEqual(@as(u32, 64), cfg.headDim());
    try t.expectEqual(@as(u32, 588), cfg.patchValues());
    try t.expectEqual(@as(u32, 9216), cfg.alignIn());
    try t.expectEqual(@as(u32, 9216), cfg.maxPatches());

    const bad_cases = [_][]const u8{
        "{\"vision_config\":{\"num_hidden_layers\":-1}}",
        "{\"vision_config\":{\"num_hidden_layers\":1.5}}",
        "{\"vision_config\":{\"num_hidden_layers\":1e20}}",
        "{\"vision_config\":{\"num_hidden_layers\":\"32\"}}",
        "{\"vision_config\":{\"rope_theta\":0}}",
        "{\"vision_config\":{\"rope_theta\":-10000}}",
        "{\"vision_config\":{\"downsample_ratio\":1}}",
        "{\"vision_config\":{\"max_image_tokens\":4}}",
        "{\"vision_config\":{\"min_pixels\":0}}",
        "{\"vision_config\":{\"num_attention_heads\":0}}",
        "{\"vision_config\":{\"max_wh_ratio\":0}}",
    };
    for (bad_cases) |bad| {
        try t.expect(if (Config.parse(t.allocator, bad, 5120)) |_| false else |_| true);
    }
    try t.expectError(error.UnsupportedVision, Config.parse(t.allocator, "{\"vision_config\":{}}", 0));
}

test "dsv41 vision config: validatePack counts all vision tensors and rejects missing or bad shapes" {
    const t = std.testing;
    const cfg: Config = .{ .layers = 2, .dim = 64, .heads = 1, .inter = 128, .patch = 4, .ratio = 2, .out_dim = 32 };
    var p = try makeTinyVisionPack(t.allocator, cfg, 3, 8);
    defer p.deinit();
    try t.expect(present(&p));
    const got = try validatePack(&p, cfg, 3, 8);
    // 2 patch + 2*8 blocks + 1 norm + 4 aligner + 3 delims + 3 bias_vl = 29 tensors.
    try t.expectEqual(@as(usize, 29), got.tensor_count);
    try t.expectEqual(@as(u64, 3 * 32 * 2), got.delim_bytes);
    try t.expect(got.totalBytes() > got.delim_bytes);

    // Wrong dtype on a required tensor must fail closed.
    p.names.getPtr("image_start").?.dtype = .f32;
    try t.expectError(error.BadVisionTensor, validatePack(&p, cfg, 3, 8));
    p.names.getPtr("image_start").?.dtype = .bf16;

    // Missing tensor must fail closed.
    _ = p.names.swapRemove("aligner.w2.bias");
    try t.expectError(error.MissingTensor, validatePack(&p, cfg, 3, 8));
}

test "dsv41 vision config: text-only draft sanitization replaces virtual image IDs and preserves text" {
    const t = std.testing;
    const v0 = prep.vid(0x1234, 0);
    const v1 = prep.vid(0x1234, 1);
    const input = [_]u32{ 1, 42, v0, v1, 99 };
    var out: [input.len]u32 = undefined;
    try t.expect(sanitizeDraftTokens(&input, 129264, &out));
    try t.expectEqualSlices(u32, &.{ 1, 42, 129264, 129264, 99 }, &out);
    const text_only = [_]u32{ 1, 42, 99 };
    var text_out: [text_only.len]u32 = undefined;
    try t.expect(!sanitizeDraftTokens(&text_only, 129264, &text_out));
    try t.expectEqualSlices(u32, &text_only, &text_out);
}
