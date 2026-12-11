//! Borrow Gemma 4 embedding tables from an admitted GGUF and decode only the requested token rows.
const std = @import("std");
const bf16_round = @import("bf16_round");
const gguf = @import("core").gguf;

const block = gguf.TensorKind.q6_k.block();

fn rowWidth(tensor: gguf.Tensor) !usize {
    if (tensor.kind != .q6_k) return error.UnsupportedGemmaEmbeddingKind;
    const first = tensor.row(0) catch return error.InvalidGemmaEmbeddingShape;
    return @intCast(first.shape[0]);
}

pub const Table = struct {
    tensor: gguf.Tensor,
    scale: f32,

    /// Decode unscaled F32 rows in token order. The caller owns the output and applies the table scale.
    pub fn read(t: Table, ids: []const u32, output: []f32) !void {
        const width = try rowWidth(t.tensor);
        const size = std.math.mul(usize, ids.len, width) catch return error.InvalidGemmaEmbeddingOutput;
        if (output.len != size) return error.InvalidGemmaEmbeddingOutput;
        for (ids) |id| if (id >= t.tensor.shape[1]) return error.InvalidGemmaEmbeddingToken;
        for (ids, 0..) |id, i| {
            const row = try t.tensor.row(id);
            const dst = output[i * width ..][0..width];
            for (0..width / block.values) |j| {
                try gguf.affine.decodeBlock(
                    .q6_k,
                    row.bytes[j * block.bytes ..][0..block.bytes],
                    dst[j * block.values ..][0..block.values],
                );
            }
        }
    }
};

fn table(doc: *const gguf.Document, name: []const u8, width: u64, vocab: usize, scale_width: u64) !Table {
    const tensor = doc.getTensor(name) orelse return error.MissingGemmaEmbeddingTensor;
    if (try rowWidth(tensor) != width or tensor.shape[1] != vocab) return error.InvalidGemmaEmbeddingShape;
    const scale = bf16_round.round32(@sqrt(@as(f32, @floatFromInt(scale_width))));
    return .{ .tensor = tensor, .scale = scale };
}

/// Return the main and per-layer tables in that order. Both borrow the GGUF mapping.
pub fn tables(doc: *const gguf.Document) ![2]Table {
    const config = try doc.config();
    if (!std.mem.eql(u8, config.architecture, "gemma4")) return error.InvalidGemmaEmbeddingMetadata;
    const hidden = config.embedding orelse return error.InvalidGemmaEmbeddingMetadata;
    const layers = config.layers orelse return error.InvalidGemmaEmbeddingMetadata;
    const val = doc.get("gemma4.embedding_length_per_layer_input") orelse return error.InvalidGemmaEmbeddingMetadata;
    const per_layer = try val.unsigned();
    const stacked = std.math.mul(u64, layers, per_layer) catch return error.InvalidGemmaEmbeddingShape;
    const tokens = doc.get("tokenizer.ggml.tokens") orelse return error.InvalidGemmaEmbeddingMetadata;
    if (tokens != .array or tokens.array.kind != .string) return error.InvalidGemmaEmbeddingMetadata;
    return .{
        try table(doc, "token_embd.weight", hidden, tokens.array.len, hidden),
        try table(doc, "per_layer_token_embd.weight", stacked, tokens.array.len, per_layer),
    };
}

test "Gemma GGUF tables decode ordered Q6_K rows and use the E4B scalars" {
    const a = std.testing.allocator;
    var metadata = [_]gguf.Entry{
        .{ .key = "general.architecture", .value = .{ .string = "gemma4" } },
        .{ .key = "gemma4.embedding_length", .value = .{ .uint32 = 2560 } },
        .{ .key = "gemma4.block_count", .value = .{ .uint32 = 2 } },
        .{ .key = "gemma4.embedding_length_per_layer_input", .value = .{ .uint32 = 256 } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .array = .{
            .kind = .string,
            .len = 2,
            .bytes = &@as([16]u8, @splat(0)),
            .limits = .{},
        } } },
    };
    var bytes: [24 * block.bytes]u8 = @splat(0);
    const scales = [_]u16{ 0x3c00, 0x4000, 0xbc00, 0xc000 };
    for (0..24) |i| {
        const scale: u16 = if (i < 20) scales[i / 5] else if (i < 22) 0x3800 else 0xb800;
        const src = bytes[i * block.bytes ..][0..block.bytes];
        @memset(src[192..208], 1);
        std.mem.writeInt(u16, src[208..][0..2], scale, .little);
    }
    var tensors = [_]gguf.Tensor{
        .{ .name = "token_embd.weight", .kind = .q6_k, .rank = 2, .shape = .{ 2560, 2, 1, 1 }, .offset = 0, .len = 20 * block.bytes, .bytes = bytes[0 .. 20 * block.bytes] },
        .{ .name = "per_layer_token_embd.weight", .kind = .q6_k, .rank = 2, .shape = .{ 512, 2, 1, 1 }, .offset = 20 * block.bytes, .len = 4 * block.bytes, .bytes = bytes[20 * block.bytes ..] },
    };
    var doc: gguf.Document = .{
        .gpa = a,
        .bytes = &bytes,
        .metadata = &metadata,
        .tensors = &tensors,
        .data_offset = 0,
        .alignment = 32,
    };
    defer doc.keys.deinit(a);
    defer doc.names.deinit(a);
    for (metadata, 0..) |entry, i| try doc.keys.put(a, entry.key, i);
    for (tensors, 0..) |tensor, i| try doc.names.put(a, tensor.name, i);

    const loaded = try tables(&doc);
    try std.testing.expectEqual(@as(f32, 50.5), loaded[0].scale);
    try std.testing.expectEqual(@as(f32, 16), loaded[1].scale);
    var main: [3 * 2560]f32 = undefined;
    try loaded[0].read(&.{ 1, 0, 1 }, &main);
    const values = [_]f32{ 32, 64, -32, -64, 32, 64 };
    for (values, 0..) |value, i| {
        for (main[i * 1280 ..][0..1280]) |item| try std.testing.expectEqual(value, item);
    }
    var side: [512]f32 = undefined;
    try loaded[1].read(&.{1}, &side);
    for (side) |value| try std.testing.expectEqual(@as(f32, 16), value);

    try std.testing.expectEqual(@as(f32, 1616), main[0] * loaded[0].scale);
    try std.testing.expectEqual(@as(f32, 256), side[0] * loaded[1].scale);

    @memset(&main, 123);
    try std.testing.expectError(error.InvalidGemmaEmbeddingToken, loaded[0].read(&.{ 1, 0, 2 }, &main));
    try std.testing.expectError(error.InvalidGemmaEmbeddingOutput, loaded[0].read(&.{1}, main[0..2559]));
    for (main) |value| try std.testing.expectEqual(@as(f32, 123), value);
    tensors[1].shape[0] = 1024;
    try std.testing.expectError(error.InvalidGemmaEmbeddingShape, tables(&doc));
    tensors[1].shape[0] = 512;
    tensors[1].kind = .q4_0;
    try std.testing.expectError(error.UnsupportedGemmaEmbeddingKind, tables(&doc));
}
