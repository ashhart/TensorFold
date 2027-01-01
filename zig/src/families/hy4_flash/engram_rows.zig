//! Gather Hy4-flash's selected Engram rows (affine, BF16 or EXL3) from the mapped checkpoint.
const std = @import("std");
const core = @import("core");
const engram = @import("engram.zig");
const loader = @import("loader.zig");
const codec = @import("engram_trellis.zig");

const group = 32;
/// The embedding table's name in a layer, before its `.weight` or `.trellis`.
pub const table_name = "engram_layer.multi_head_embedding.embedding";

/// Borrows the loader's checkpoint mapping. The large embedding table can stay in file-backed memory.
fn willNeed(t: core.checkpoint_host.Tensor, spans: []const core.quant.Span) void {
    const os = @import("builtin").os.tag;
    if (os != .macos and os != .linux) return;
    if (t.shape[0] == 0 or t.bytes.len == 0) return;
    const row = t.bytes.len / t.shape[0];
    const page = std.heap.pageSize();
    for (spans) |span| {
        const lo = std.mem.alignBackward(usize, @intFromPtr(t.bytes.ptr) + span.from * row, page);
        const hi = std.mem.alignForward(usize, @intFromPtr(t.bytes.ptr) + span.to * row, page);
        _ = std.c.madvise(@ptrFromInt(lo), hi - lo, std.c.MADV.WILLNEED);
    }
}

pub const Storage = union(enum) {
    affine: core.quant.mlx.Host,
    bf16: core.checkpoint_host.Tensor,
    trellis: Trellis,
};

/// EXL3 n-gram rows: a scale and 96 five-bit symbols a row, and each head's bias.
pub const Trellis = struct {
    rows: core.checkpoint_host.Tensor,
    bias: [engram.columns][codec.width]f16,

    pub fn read(ck: *core.Checkpoint, base: []const u8, rows: usize, width: usize) !Trellis {
        if (width != codec.width) return error.BadEngramGeometry;
        var name: [160]u8 = undefined;
        const bias = try ck.expect(try std.fmt.bufPrint(&name, "{s}.head_bias", .{base}), .f16, &.{ engram.columns, width });
        var out: Trellis = .{
            .rows = try ck.expect(try std.fmt.bufPrint(&name, "{s}.trellis", .{base}), .i16, &.{ rows, codec.words_per_row }),
            .bias = undefined,
        };
        @memcpy(std.mem.asBytes(&out.bias), bias.bytes);
        return out;
    }

    /// The table must have been cut with this model's hash: its head offsets and multipliers travel with it.
    fn checkHash(ck: *core.Checkpoint, base: []const u8, hash: engram.Layer) !void {
        var name: [160]u8 = undefined;
        const offsets = try ck.expect(try std.fmt.bufPrint(&name, "{s}.head_offsets", .{base}), .i64, &.{engram.columns});
        for (hash.offsets, 0..) |want, i| if (std.mem.readInt(u64, offsets.bytes[8 * i ..][0..8], .little) != want) return error.UnknownEngramHash;
        const multipliers = try ck.expect(try std.fmt.bufPrint(&name, "{s}.layer_multipliers", .{base}), .i64, &.{engram.order});
        for (hash.multipliers, 0..) |want, i| if (std.mem.readInt(u64, multipliers.bytes[8 * i ..][0..8], .little) != want) return error.UnknownEngramHash;
    }
};

pub const Table = struct {
    map: engram.TokenMap,
    hash: engram.Layer,
    storage: Storage,
    width: usize,

    pub fn open(model: *loader.Loaded, layer_number: u32) !Table {
        const text = model.config.value.text_config;
        if (std.mem.indexOfScalar(u32, text.engram_layer_ids, layer_number) == null) return error.UnknownEngramLayer;
        const hash = try engram.Layer.open(text, layer_number);
        const rows = try text.engramRows(layer_number);
        const width = text.engram_n_embed_per_ngram / engram.heads;
        if (width == 0 or width % group != 0) return error.BadEngramGeometry;

        var buffer: [160]u8 = undefined;
        var name = try std.fmt.bufPrint(&buffer, "model.layers.{d}.engram_layer.lookup_table", .{layer_number - 1});
        const map = try engram.TokenMap.open((try model.checkpoint.expect(name, .i32, &.{text.engram_lookup_table_size})).bytes, text);
        const prefix = "model.layers.{d}." ++ table_name;
        if (model.bits == 16) {
            var base_buffer: [160]u8 = undefined;
            const base = try std.fmt.bufPrint(&base_buffer, prefix, .{layer_number - 1});
            name = try std.fmt.bufPrint(&buffer, "{s}.trellis", .{base});
            if (model.checkpoint.has(name)) {
                try model.checkpoint.adviseRandom(name);
                try Trellis.checkHash(&model.checkpoint, base, hash);
                return .{ .map = map, .hash = hash, .storage = .{ .trellis = try Trellis.read(&model.checkpoint, base, rows, width) }, .width = width };
            }
            name = try std.fmt.bufPrint(&buffer, prefix ++ ".weight", .{layer_number - 1});
            const raw = try model.checkpoint.expect(name, .bf16, &.{ rows, width });
            try model.checkpoint.adviseRandom(name);
            return .{ .map = map, .hash = hash, .storage = .{ .bf16 = raw }, .width = width };
        }
        name = try std.fmt.bufPrint(&buffer, prefix ++ ".weight", .{layer_number - 1});
        const words = try model.checkpoint.expect(name, .u32, &.{ rows, @as(usize, width) * model.bits / 32 });
        try model.checkpoint.adviseRandom(name);
        name = try std.fmt.bufPrint(&buffer, prefix ++ ".scales", .{layer_number - 1});
        const scales = try model.checkpoint.expect(name, .bf16, &.{ rows, width / group });
        try model.checkpoint.adviseRandom(name);
        name = try std.fmt.bufPrint(&buffer, prefix ++ ".biases", .{layer_number - 1});
        const biases = try model.checkpoint.expect(name, .bf16, &.{ rows, width / group });
        try model.checkpoint.adviseRandom(name);
        return .{
            .map = map,
            .hash = hash,
            .storage = .{ .affine = .{ .words = words, .scales = scales, .biases = biases, .bits = model.bits, .group = group } },
            .width = width,
        };
    }

    /// The table rows a token window reads, one a column (the gather's spans).
    pub fn windowRows(self: Table, window: [engram.order]u32) [engram.columns]u32 {
        return self.hash.hash(self.map, window);
    }

    pub fn elementsPerToken(self: Table) usize {
        return engram.columns * self.width;
    }

    /// Each window is current token first, then older tokens, padded by the caller for a new stream.
    pub fn gather(self: Table, a: std.mem.Allocator, windows: []const [engram.order]u32, output: []u16) !void {
        const cells = try std.math.mul(usize, windows.len, self.elementsPerToken());
        if (output.len != cells) return error.BadEngramOutput;
        if (windows.len == 0) return;
        const spans = try a.alloc(core.quant.Span, windows.len * engram.columns);
        defer a.free(spans);
        for (windows, 0..) |window, token| {
            for (self.hash.hash(self.map, window), 0..) |row, head| {
                const index: usize = row;
                spans[token * engram.columns + head] = .{ .from = index, .to = index + 1 };
            }
        }

        switch (self.storage) {
            .bf16 => |table| {
                willNeed(table, spans);
                const row_bytes = self.width * 2;
                const total_rows = table.shape[0];
                const out_bytes = std.mem.sliceAsBytes(output);
                for (spans, 0..) |span, i| {
                    if (span.from >= total_rows) return error.BadEngramOutput;
                    @memcpy(out_bytes[i * row_bytes ..][0..row_bytes], table.bytes[span.from * row_bytes ..][0..row_bytes]);
                }
            },
            .trellis => |*table| {
                willNeed(table.rows, spans);
                for (spans, 0..) |span, i| {
                    if (span.from >= table.rows.shape[0]) return error.BadEngramOutput;
                    const row = table.rows.bytes[span.from * codec.row_bytes ..][0..codec.row_bytes];
                    codec.decodeRow(row, &table.bias[i % engram.columns], output[i * codec.width ..][0..codec.width]);
                }
            },
            .affine => |aff| {
                // Ask for every row's pages at once (asynchronous read-ahead)
                for ([_]core.checkpoint_host.Tensor{ aff.words, aff.scales, aff.biases }) |t| willNeed(t, spans);
                const words = try core.quant.slice.takeRows(a, aff.words, spans);
                defer a.free(words.bytes);
                const scales = try core.quant.slice.takeRows(a, aff.scales, spans);
                defer a.free(scales.bytes);
                const biases = try core.quant.slice.takeRows(a, aff.biases, spans);
                defer a.free(biases.bytes);
                const values = try core.quant.mlx.dequant(a, words, scales, biases, group);
                defer a.free(values);
                for (output, values) |*word, v| word.* = core.quant.convert.bf16(v);
            },
        }
    }
};
