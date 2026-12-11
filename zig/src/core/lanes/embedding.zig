//! Embedding batches borrow request storage until completion and declare each independent input's token boundary.
const std = @import("std");

pub const Info = struct {
    dimensions: u32,
    vocabulary: u32,
    max_batch_tokens: u32,
    max_inputs: u32 = 128,
    mrl_dimensions: []const u32 = &.{},
    /// Every width from this one to `dimensions` crops (a model trained for any MRL width); 0: only the list's.
    mrl_min: u32 = 0,
    /// True when items in Batch may carry image or video tower inputs alongside text token spans.
    multimodal: bool = false,

    pub fn dimension(i: Info, requested: ?u32) !u32 {
        const n = requested orelse return i.dimensions;
        if (n == 0 or n > i.dimensions) return error.UnsupportedEmbeddingDimension;
        if (i.mrl_dimensions.len == 0 and i.mrl_min == 0) return error.MrlNotDeclared;
        if (n == i.dimensions or std.mem.indexOfScalar(u32, i.mrl_dimensions, n) != null) return n;
        if (i.mrl_min > 0 and n >= i.mrl_min) return n;
        return error.UnsupportedEmbeddingDimension;
    }
};

pub const TextSpan = struct { start: u32, end: u32 };
pub const ImageItem = struct { pixels: []const f32, gh: u32, gw: u32 };
pub const VideoItem = struct { pixels: []const f32, frames: u32, gh: u32, gw: u32 };
pub const Item = union(enum) { text: TextSpan, image: ImageItem, video: VideoItem };

pub const Batch = struct {
    ends: []const u32,
    items: []const Item = &.{},
    dimensions: u32,
    output: []f32,
    /// Optional caller-owned per-item token counts written by the engine (length count()).
    tokens_out: ?[]u32 = null,

    pub fn count(b: Batch) usize {
        return if (b.items.len > 0) b.items.len else b.ends.len;
    }

    pub fn validate(b: Batch, info: Info, tokens: []const u32, context: u32) !void {
        if (info.dimensions == 0 or info.vocabulary == 0 or info.max_batch_tokens == 0 or
            b.dimensions != info.dimensions) return error.InvalidEmbeddingBatch;
        const n_items = b.count();
        if (n_items == 0 or n_items > info.max_inputs or tokens.len > info.max_batch_tokens)
            return error.InvalidEmbeddingBatch;
        const values = try std.math.mul(usize, n_items, info.dimensions);
        if (b.output.len != values) return error.InvalidEmbeddingBatch;
        const bytes = std.mem.sliceAsBytes(b.output);
        if (overlap(bytes, std.mem.sliceAsBytes(tokens)) or
            overlap(bytes, std.mem.sliceAsBytes(b.ends))) return error.EmbeddingOutputAliasesInput;
        const tok_bytes: []const u8 = if (b.tokens_out) |tout| blk: {
            if (tout.len != n_items) return error.InvalidEmbeddingBatch;
            const tb = std.mem.sliceAsBytes(tout);
            if (overlap(tb, bytes) or overlap(tb, std.mem.sliceAsBytes(tokens)) or
                overlap(tb, std.mem.sliceAsBytes(b.ends))) return error.EmbeddingOutputAliasesInput;
            break :blk tb;
        } else &.{};

        if (b.items.len == 0) {
            if (tokens.len == 0) return error.InvalidEmbeddingBatch;
            var at: usize = 0;
            for (b.ends) |end| {
                if (end <= at or end > tokens.len or (context > 0 and end - at > context))
                    return error.InvalidEmbeddingBatch;
                at = end;
            }
            if (at != tokens.len) return error.InvalidEmbeddingBatch;
            for (tokens) |token| if (token >= info.vocabulary) return error.InvalidEmbeddingToken;
            return;
        }

        if (overlap(bytes, std.mem.sliceAsBytes(b.items)) or
            overlap(tok_bytes, std.mem.sliceAsBytes(b.items))) return error.EmbeddingOutputAliasesInput;
        var text_tokens: usize = 0;
        for (b.items) |item| switch (item) {
            .text => |span| {
                if (span.end <= span.start or span.end > tokens.len) return error.InvalidEmbeddingBatch;
                const len = span.end - span.start;
                if (context > 0 and len > context) return error.InvalidEmbeddingBatch;
                text_tokens += len;
                for (tokens[span.start..span.end]) |token| {
                    if (token >= info.vocabulary) return error.InvalidEmbeddingToken;
                }
            },
            .image => |img| {
                if (!info.multimodal or img.pixels.len == 0 or img.gh == 0 or img.gw == 0)
                    return error.InvalidEmbeddingBatch;
                if (overlap(bytes, std.mem.sliceAsBytes(img.pixels)) or
                    overlap(tok_bytes, std.mem.sliceAsBytes(img.pixels))) return error.EmbeddingOutputAliasesInput;
            },
            .video => |vid| {
                if (!info.multimodal or vid.pixels.len == 0 or vid.frames == 0 or vid.gh == 0 or vid.gw == 0)
                    return error.InvalidEmbeddingBatch;
                if (overlap(bytes, std.mem.sliceAsBytes(vid.pixels)) or
                    overlap(tok_bytes, std.mem.sliceAsBytes(vid.pixels))) return error.EmbeddingOutputAliasesInput;
            },
        };
        if (text_tokens > info.max_batch_tokens) return error.InvalidEmbeddingBatch;
    }
};

fn overlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const ap = @intFromPtr(a.ptr);
    const bp = @intFromPtr(b.ptr);
    return if (ap <= bp) bp - ap < a.len else ap - bp < b.len;
}

test "an MRL range takes every width from its least to the full one; a list takes its own widths" {
    const range: Info = .{ .dimensions = 4096, .vocabulary = 10, .max_batch_tokens = 8, .mrl_min = 32 };
    for ([_]u32{ 32, 384, 2049, 4096 }) |n| try std.testing.expectEqual(n, try range.dimension(n));
    for ([_]u32{ 0, 31, 4097 }) |n| try std.testing.expectError(error.UnsupportedEmbeddingDimension, range.dimension(n));
    try std.testing.expectEqual(@as(u32, 4096), try range.dimension(null));
    const list: Info = .{ .dimensions = 8, .vocabulary = 10, .max_batch_tokens = 8, .mrl_dimensions = &.{ 2, 4 } };
    try std.testing.expectEqual(@as(u32, 4), try list.dimension(4));
    try std.testing.expectError(error.UnsupportedEmbeddingDimension, list.dimension(3));
    const none: Info = .{ .dimensions = 8, .vocabulary = 10, .max_batch_tokens = 8 };
    try std.testing.expectError(error.MrlNotDeclared, none.dimension(4));
    try std.testing.expectEqual(@as(u32, 8), try none.dimension(null));
}

test "multimodal embedding batches validate text spans, images, videos and reject aliasing" {
    const mm: Info = .{ .dimensions = 4, .vocabulary = 10, .max_batch_tokens = 8, .multimodal = true };
    const text_only: Info = .{ .dimensions = 4, .vocabulary = 10, .max_batch_tokens = 8, .multimodal = false };
    var out: [12]f32 = undefined;
    var img_px: [6]f32 = .{ 0, 1, 2, 3, 4, 5 };
    var vid_px: [12]f32 = @splat(0);
    const mixed_items = [_]Item{
        .{ .text = .{ .start = 0, .end = 3 } },
        .{ .image = .{ .pixels = &img_px, .gh = 2, .gw = 2 } },
        .{ .video = .{ .pixels = &vid_px, .frames = 2, .gh = 2, .gw = 2 } },
    };
    const batch: Batch = .{ .ends = &.{}, .items = &mixed_items, .dimensions = 4, .output = &out };
    try batch.validate(mm, &.{ 1, 2, 3 }, 8);
    try std.testing.expectError(error.InvalidEmbeddingBatch, batch.validate(text_only, &.{ 1, 2, 3 }, 8));

    var img_only_out: [4]f32 = undefined;
    const img_only_items = [_]Item{.{ .image = .{ .pixels = &img_px, .gh = 2, .gw = 2 } }};
    const img_only: Batch = .{ .ends = &.{}, .items = &img_only_items, .dimensions = 4, .output = &img_only_out };
    try img_only.validate(mm, &.{}, 8);

    const alias_items = [_]Item{.{ .image = .{ .pixels = img_only_out[0..4], .gh = 2, .gw = 2 } }};
    const aliased: Batch = .{ .ends = &.{}, .items = &alias_items, .dimensions = 4, .output = &img_only_out };
    try std.testing.expectError(error.EmbeddingOutputAliasesInput, aliased.validate(mm, &.{}, 8));

    var tok_out: [3]u32 = undefined;
    const with_toks: Batch = .{ .ends = &.{}, .items = &mixed_items, .dimensions = 4, .output = &out, .tokens_out = &tok_out };
    try with_toks.validate(mm, &.{ 1, 2, 3 }, 8);

    var short_toks: [2]u32 = undefined;
    const bad_len: Batch = .{ .ends = &.{}, .items = &mixed_items, .dimensions = 4, .output = &out, .tokens_out = &short_toks };
    try std.testing.expectError(error.InvalidEmbeddingBatch, bad_len.validate(mm, &.{ 1, 2, 3 }, 8));

    const tok_alias_out: Batch = .{ .ends = &.{}, .items = &mixed_items, .dimensions = 4, .output = &out, .tokens_out = @as([*]u32, @ptrCast(out[0..3].ptr))[0..3] };
    try std.testing.expectError(error.EmbeddingOutputAliasesInput, tok_alias_out.validate(mm, &.{ 1, 2, 3 }, 8));

    var shared_toks = [_]u32{ 1, 2, 3 };
    const tok_alias_in: Batch = .{ .ends = &.{}, .items = &mixed_items, .dimensions = 4, .output = &out, .tokens_out = &shared_toks };
    try std.testing.expectError(error.EmbeddingOutputAliasesInput, tok_alias_in.validate(mm, &shared_toks, 8));
}
