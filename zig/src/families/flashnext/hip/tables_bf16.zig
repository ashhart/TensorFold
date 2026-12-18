//! The n-gram tables as the source stores them, BF16 rows with no group tables (an EXL3 checkpoint's own file).
const std = @import("std");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const tables = @import("tables.zig");

/// The file beside an EXL3 checkpoint's shards that holds the source's n-gram tables unquantized.
pub const file = "ngram_embedding.safetensors";

/// Shard `i`'s stem: the source's `shard_N` spelling under the layer's stem.
fn shardStem(a: std.mem.Allocator, layer_stem: []const u8, i: usize) ![]const u8 {
    var nb: [256]u8 = undefined;
    return a.dupe(u8, try tensors.ple.table(&nb, layer_stem, "shard_", i));
}

/// The tables of PLE layer `layer` under `prefix`, BF16 rows of `ple_dim / heads` values, split as the reference does.
pub fn init(
    a: std.mem.Allocator,
    ck: *core.checkpoint.Checkpoint,
    io: std.Io,
    c: *const config.Config,
    layer: usize,
    prefix: tensors.Prefix,
) !tables.Tables {
    const heads = try c.ngramHeadCount();
    const ref = try config.pleRef(c);
    var lb: [128]u8 = undefined;
    const stem = try prefix.layerName(&lb, layer);
    try sameOffsets(a, ck, stem, ref);
    var total: usize = 0;
    for (ref.sizes) |s| total += @intCast(s);
    const rows = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
    const base = rows / c.ngram_shards;
    const extra = rows % c.ngram_shards;
    const dims = c.ple_dim / heads;
    const shards = try a.alloc(tables.Shard, c.ngram_shards);
    const starts = try a.alloc(usize, c.ngram_shards + 1);
    starts[0] = 0;
    for (shards, 0..) |*s, i| {
        const name = try std.fmt.allocPrint(a, "{s}.weight", .{try shardStem(a, stem, i)});
        const n = base + @intFromBool(i < extra);
        starts[i + 1] = starts[i] + n;
        const w = try ck.get(name);
        if (w.dtype != .bf16 or w.rank != 2 or w.shape[0] != n or w.shape[1] != dims) return error.UnexpectedNgramTable;
        // a gather reads these rows in no order: readahead per row would fetch a window for it
        try ck.adviseRandom(name);
        s.* = .{ .words = w.bytes, .scales = &.{}, .biases = &.{} };
    }
    const sizes = tables.Rows.split(starts);
    const r: tables.Rows = .{
        .shards = shards,
        .starts = starts,
        .wide = sizes.wide,
        .narrow = sizes.narrow,
        .extra = sizes.extra,
        .dims = dims,
        .bits = 16,
        .group = dims,
        .raw = true,
    };
    return tables.Tables.finish(a, io, c, r, null, try r.spans(a));
}

/// The file's head offsets and table sizes, where it keeps them, are the ones the config derives.
fn sameOffsets(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, stem: []const u8, ref: config.PleRef) !void {
    for ([_]struct { []const u8, []const i64 }{
        .{ "ngram_heads_offsets", &ref.offsets },
        .{ "ngram_heads_vocab_sizes", &ref.sizes },
    }) |pair| {
        const name = try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.{s}", .{ stem, pair[0] });
        if (!ck.has(name)) continue;
        const t = try ck.get(name);
        if (t.dtype != .i64 or t.bytes.len != pair[1].len * 8) return error.UnexpectedNgramTable;
        for (pair[1], 0..) |want, i| {
            if (std.mem.readInt(i64, t.bytes[i * 8 ..][0..8], .little) != want) return error.UnexpectedNgramTable;
        }
    }
}

test "a BF16 table's rows carry no group tables: a row's bytes are its 2-byte values" {
    const r: tables.Rows = .{
        .shards = &.{},
        .starts = &.{0},
        .wide = 0,
        .narrow = 0,
        .extra = 0,
        .dims = 128,
        .bits = 16,
        .group = 128,
        .raw = true,
    };
    try std.testing.expectEqual(@as(usize, 256), r.wordBytes());
    try std.testing.expectEqual(@as(usize, 0), r.tableBytes());
}
