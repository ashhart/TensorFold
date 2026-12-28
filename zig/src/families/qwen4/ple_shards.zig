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

/// True when `self` has no FITQ container or every packed PLE shard in it is an exact mapped tensor.
fn allExactMapped(self: anytype, name: []const u8) !bool {
    if (comptime !@hasField(@TypeOf(self.reader.*), "checkpoint")) return true;
    const index = self.reader.checkpoint.fitq orelse return true;
    var buf: [320]u8 = undefined;
    for (0..self.c.ngram_parts) |s| {
        const full = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, s });
        const rec = (try index.lookup(full, null)) orelse return false;
        if (rec.kind != .exact) return false;
    }
    return true;
}

/// The mapped shards of a packed FP8 or BF16 PLE table; null for lazy, coded FITQ, EXL3 or UTQ tables.
pub fn mapped(self: anytype, name: []const u8, width: usize) !?batch_lookup.CachedPle {
    const kind = self.reader.stats.packed_ple;
    if (self.reader.lazy or !self.packedTable(name) or (kind != .scaled_fp8 and kind != .bf16)) return null;
    if (!try allExactMapped(self, name)) return null;
    return try cached(self, name, width);
}

test "Qwen4 PLE populate: mapped admits exact BF16 and scaled FP8 packed shards and skips others" {
    const t = std.testing;
    const st = @import("core").safetensors;
    const PackedPle = @import("weights.zig").PackedPle;
    const FitqRec = struct { kind: enum { exact, coded } };
    const FitqIdx = struct {
        kinds: [2]FitqRec = .{ .{ .kind = .exact }, .{ .kind = .exact } },
        pub fn lookup(idx: *const @This(), full: []const u8, _: anytype) !?*const FitqRec {
            if (std.mem.endsWith(u8, full, ".shard_0.weight")) return &idx.kinds[0];
            if (std.mem.endsWith(u8, full, ".shard_1.weight")) return &idx.kinds[1];
            return null;
        }
    };
    const Owner = struct {
        storage: std.heap.ArenaAllocator,
        ple_cache: std.StringHashMapUnmanaged(batch_lookup.CachedPle) = .empty,
        c: struct { ngram_parts: usize = 2 } = .{},
        packed_ok: bool = true,
        tensor_calls: usize = 0,
        bf16_s0: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 },
        bf16_s1: [8]u8 = .{ 9, 10, 11, 12, 13, 14, 15, 16 },
        fp8_s0: [4]u8 = .{ 0x38, 0x38, 0x38, 0x38 },
        fp8_s1: [4]u8 = .{ 0x3c, 0x3c, 0x3c, 0x3c },
        scale: [4]u8 = @bitCast(@as(f32, 0.5)),
        reader: *Reader,
        const Reader = struct {
            lazy: bool = false,
            stats: struct { packed_ple: PackedPle = .bf16 } = .{},
            checkpoint: struct { fitq: ?FitqIdx = null } = .{},
        };
        pub fn packedTable(self: *const @This(), _: []const u8) bool {
            return self.packed_ok;
        }
        pub fn tensor(self: *@This(), _: []const u8, suffix: []const u8) !st.Tensor {
            self.tensor_calls += 1;
            const is_bf16 = self.reader.stats.packed_ple == .bf16;
            if (std.mem.eql(u8, suffix, "weight_scale")) {
                return .{ .dtype = .f32, .rank = 1, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = &self.scale };
            }
            if (std.mem.eql(u8, suffix, "shard_0.weight")) {
                return .{ .dtype = if (is_bf16) .bf16 else .f8_e4m3, .rank = 2, .shape = .{ 2, 2, 1, 1, 1 }, .bytes = if (is_bf16) &self.bf16_s0 else &self.fp8_s0 };
            }
            if (std.mem.eql(u8, suffix, "shard_1.weight")) {
                return .{ .dtype = if (is_bf16) .bf16 else .f8_e4m3, .rank = 2, .shape = .{ 2, 2, 1, 1, 1 }, .bytes = if (is_bf16) &self.bf16_s1 else &self.fp8_s1 };
            }
            return error.MissingTensor;
        }
    };
    const table = "model.layers.1.ple.ple_embedding.ngram_embedding";
    // Exact BF16 packed PLE table returns both mapped shards without requiring weight_scale.
    {
        var r: Owner.Reader = .{ .stats = .{ .packed_ple = .bf16 } };
        var o: Owner = .{ .storage = .init(t.allocator), .reader = &r };
        defer o.storage.deinit();
        const got = (try mapped(&o, table, 2)) orelse return error.TestUnexpectedResult;
        try t.expect(got.is_bf16);
        try t.expectEqual(@as(usize, 2), got.shards.len);
        try t.expectEqualSlices(u8, &o.bf16_s0, got.shards[0]);
        try t.expectEqualSlices(u8, &o.bf16_s1, got.shards[1]);
    }
    // Scaled FP8 packed PLE table continues to return both mapped shards.
    {
        var r: Owner.Reader = .{ .stats = .{ .packed_ple = .scaled_fp8 } };
        var o: Owner = .{ .storage = .init(t.allocator), .reader = &r };
        defer o.storage.deinit();
        const got = (try mapped(&o, table, 2)) orelse return error.TestUnexpectedResult;
        try t.expect(!got.is_bf16);
        try t.expectEqual(@as(usize, 2), got.shards.len);
        try t.expectEqualSlices(u8, &o.fp8_s0, got.shards[0]);
        try t.expectEqualSlices(u8, &o.fp8_s1, got.shards[1]);
    }
    // FITQ container with exact BF16 shards returns mapped shards; coded FITQ returns null without decoding.
    {
        var r: Owner.Reader = .{ .stats = .{ .packed_ple = .bf16 }, .checkpoint = .{ .fitq = .{} } };
        var o: Owner = .{ .storage = .init(t.allocator), .reader = &r };
        defer o.storage.deinit();
        const exact = (try mapped(&o, table, 2)) orelse return error.TestUnexpectedResult;
        try t.expect(exact.is_bf16);
        try t.expectEqual(@as(usize, 2), exact.shards.len);
        o.ple_cache = .empty;
        o.tensor_calls = 0;
        r.checkpoint.fitq.?.kinds[1].kind = .coded;
        try t.expectEqual(@as(?batch_lookup.CachedPle, null), try mapped(&o, table, 2));
        try t.expectEqual(@as(usize, 0), o.tensor_calls);
    }
    // Lazy maps, non-packed tables, EXL3 and UTQ NF4 tables remain null without touching shards.
    for ([_]struct { lazy: bool = false, packed_ok: bool = true, kind: PackedPle = .bf16 }{
        .{ .lazy = true, .kind = .bf16 },
        .{ .lazy = true, .kind = .scaled_fp8 },
        .{ .packed_ok = false, .kind = .bf16 },
        .{ .kind = .exl3 },
        .{ .kind = .utq_nf4_gs64 },
    }) |case| {
        var r: Owner.Reader = .{ .lazy = case.lazy, .stats = .{ .packed_ple = case.kind } };
        var o: Owner = .{ .storage = .init(t.allocator), .packed_ok = case.packed_ok, .reader = &r };
        defer o.storage.deinit();
        try t.expectEqual(@as(?batch_lookup.CachedPle, null), try mapped(&o, table, 2));
        try t.expectEqual(@as(usize, 0), o.tensor_calls);
    }
}
