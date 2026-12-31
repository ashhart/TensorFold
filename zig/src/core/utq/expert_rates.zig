//! Validated per-expert tables and word offsets for ragged MoE projections.
const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");
const Allocator = std.mem.Allocator;

pub fn pairBit(cb: luts.CodebookId, rate: u8) ?u5 {
    if (!luts.validRateCodebook(rate, cb)) return null;
    return @intCast(switch (cb) {
        .gauss128_i8 => if (rate == 2) @as(u8, 15) else rate - 3,
        .gauss512_i8 => if (rate <= 12) 5 + (rate - 8) else 16 + (rate - 13),
        .gauss1024_i8 => if (rate <= 12) 10 + (rate - 8) else 20 + (rate - 13),
    });
}

pub const Rates = struct {
    bpw_x2: []const u8,
    codebook: []const luts.CodebookId,
    word_offsets: []const u64,
    pair_mask: u32,

    pub fn clone(self: Rates, arena: Allocator) !Rates {
        return .{
            .bpw_x2 = try arena.dupe(u8, self.bpw_x2),
            .codebook = try arena.dupe(luts.CodebookId, self.codebook),
            .word_offsets = try arena.dupe(u64, self.word_offsets),
            .pair_mask = self.pair_mask,
        };
    }
};

/// Header-only callers cannot certify an expert table without its payload.
pub const Source = union(enum) {
    header,
    bytes: []const u8,
    disk: struct { io: std.Io, file: std.Io.File, start: u64 },

    fn table(self: Source, a: Allocator, tensors: anytype, prefix: []const u8, suffix: []const u8, count: usize) ![]u8 {
        const key = try std.mem.concat(a, u8, &.{ prefix, suffix });
        const t = tensors.get(key) orelse return error.MissingCompanionTensor;
        if (t.dtype != .u8 or t.rank != 1 or t.shape[0] != count) return error.InvalidRateMetadata;
        switch (self) {
            .header => return error.MissingExpertPayload,
            .bytes => |raw| return a.dupe(u8, raw[@intCast(t.begin)..@intCast(t.end)]),
            .disk => |d| {
                const buf = try a.alloc(u8, count);
                if (try d.file.readPositionalAll(d.io, buf, d.start + t.begin) != count) return error.PayloadLengthMismatch;
                return buf;
            },
        }
    }

    pub fn read(self: Source, a: Allocator, tensors: anytype, prefix: []const u8, count: usize, n_rt: usize, n_cb: usize, words: usize) !Rates {
        const tiles = try std.math.mul(u64, n_rt, n_cb);
        const min_words = try std.math.mul(u64, try std.math.mul(u64, tiles, count), fmt.tileWords(2));
        if (words < min_words or words > std.math.maxInt(u32)) return error.InvalidTrellisTensor;
        const rates = try self.table(a, tensors, prefix, ".expert_bpw_x2", count);
        const ids = try self.table(a, tensors, prefix, ".expert_codebook_id", count);
        const books = try a.alloc(luts.CodebookId, count);
        const offsets = try a.alloc(u64, count);
        var mask: u32 = 0;
        var total: u64 = 0;
        for (rates, ids, books, offsets) |rate, id, *cb, *offset| {
            cb.* = luts.CodebookId.fromInt(id) orelse return error.InvalidRateCodebook;
            const bit = pairBit(cb.*, rate) orelse return error.InvalidRateCodebook;
            mask |= @as(u32, 1) << bit;
            offset.* = total;
            total = try std.math.add(u64, total, try std.math.mul(u64, tiles, fmt.tileWords(rate)));
        }
        if (total != words) return error.InvalidTrellisTensor;
        return .{ .bpw_x2 = rates, .codebook = books, .word_offsets = offsets, .pair_mask = mask };
    }
};
