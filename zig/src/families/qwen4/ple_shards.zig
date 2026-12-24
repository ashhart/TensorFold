//! The mapped shards and FP8 conversion table of a packed PLE table, resolved once per name on its owner.
const std = @import("std");
const quant = @import("core").quant;
const batch_lookup = @import("batch_lookup.zig");
const scalar = @import("device_weights.zig").scalar;

/// Resolve the mapped shards and conversion table on the owner, without reading a selected row.
pub fn cached(self: anytype, name: []const u8, width: usize) !batch_lookup.CachedPle {
    if (self.ple_cache.get(name)) |entry| return entry;
    const first = try self.tensor(name, "shard_0.weight");
    if (first.rank != 2 or first.shape[0] == 0 or first.shape[1] != width) return error.Qwen4MoeTableShardShape;
    const is_bf16 = self.reader.stats.packed_ple == .bf16;
    const scale: f32 = if (is_bf16) 1 else scalar(try self.tensor(name, "weight_scale"), 0);
    if (!is_bf16 and (!std.math.isFinite(scale) or scale <= 0)) return error.Qwen4ScaleStorage;
    const mem = self.storage.allocator();
    const shards = try mem.alloc([]const u8, self.c.ngram_parts);
    var buf: [96]u8 = undefined;
    for (0..self.c.ngram_parts) |s| {
        const part = try self.tensor(name, try std.fmt.bufPrint(&buf, "shard_{d}.weight", .{s}));
        if (part.rank != 2 or part.shape[0] != first.shape[0] or part.shape[1] != width) return error.Qwen4MoeTableShardShape;
        if (is_bf16 and part.dtype != .bf16) return error.Qwen4MoeTableShardShape;
        if (!is_bf16 and part.dtype != .f8_e4m3) return error.Qwen4MoeTableShardShape;
        shards[s] = part.bytes;
    }
    var lut: [256]u16 = @splat(0);
    if (!is_bf16) for (&lut, 0..) |*dst, code| {
        dst.* = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(@intCast(code)))) * scale);
    };
    const entry: batch_lookup.CachedPle = .{ .shards = shards, .rows_per_shard = first.shape[0], .cols = width, .is_bf16 = is_bf16, .fp8_lut = lut };
    try self.ple_cache.put(mem, try mem.dupe(u8, name), entry);
    return entry;
}

/// The mapped FP8 shards of a packed PLE table; null for lazy maps, BF16 or EXL3 tables.
pub fn mapped(self: anytype, name: []const u8, width: usize) !?batch_lookup.CachedPle {
    if (self.reader.lazy or !self.packedTable(name) or self.reader.stats.packed_ple != .scaled_fp8) return null;
    return try cached(self, name, width);
}
