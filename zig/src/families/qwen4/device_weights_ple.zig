//! Inline SIOQPLE1 NF4_ROW PLE table cache builder for Qwen4 device_weights.
const std = @import("std");
const batch_lookup = @import("batch_lookup.zig");

pub fn buildNf4Cache(self: anytype, name: []const u8, dim: usize) !batch_lookup.CachedPle {
    const mem = self.storage.allocator();
    const shards = try mem.alloc([]const u8, self.c.ngram_parts);
    var buf: [96]u8 = undefined;
    const first = try self.tensor(name, "shard_0.weight");
    if (first.rank != 1 or first.dtype != .u8) return error.Qwen4MoeTableShardShape;
    const p0 = try batch_lookup.validateSioqPleBlob(first.bytes, dim);
    shards[0] = p0.data;
    for (1..self.c.ngram_parts) |s| {
        const part = try self.tensor(name, try std.fmt.bufPrint(&buf, "shard_{d}.weight", .{s}));
        if (part.rank != 1 or part.dtype != .u8) return error.Qwen4MoeTableShardShape;
        const ps = try batch_lookup.validateSioqPleBlob(part.bytes, dim);
        if (ps.rows != p0.rows or ps.stride != p0.stride) return error.Qwen4MoeTableShardShape;
        shards[s] = ps.data;
    }
    const entry: batch_lookup.CachedPle = .{
        .shards = shards,
        .rows_per_shard = p0.rows,
        .cols = dim,
        .kind = .nf4_row,
        .row_stride = p0.stride,
        .fp8_lut = @splat(0),
    };
    try self.ple_cache.put(mem, try mem.dupe(u8, name), entry);
    return entry;
}
