//! Exact packed TFPW tensor-parallel cuts: rows of gate/up, columns of down.
const std = @import("std");
const f = @import("tfq3_format.zig");

pub const Cut = struct {
    dims: usize,
    whole_inter: usize,
    first: usize,
    count: usize,

    pub fn init(dims: usize, inter: usize, first: usize, count: usize) !Cut {
        if (dims > std.math.maxInt(u32) or inter > std.math.maxInt(u32) or dims == 0 or inter == 0 or count == 0 or dims % 128 != 0 or inter % 128 != 0 or first % 128 != 0 or count % 128 != 0 or first > inter or count > inter - first) return error.Tfq3Partition;
        return .{ .dims = dims, .whole_inter = inter, .first = first, .count = count };
    }

    pub fn words(c: Cut, bits: u32) !usize {
        if (!f.validBits(bits)) return error.Tfq3Partition;
        return std.math.mul(usize, try std.math.mul(usize, c.dims, c.count), bits) catch error.Tfq3Partition;
    }

    pub fn wordCount(c: Cut, bits: u32) !usize {
        const packed_bits = try std.math.mul(usize, 3, try c.words(bits));
        const seed = if (c.first == 0) @as(usize, 0) else try std.math.mul(usize, c.dims / 16, 32);
        return std.math.add(usize, packed_bits / 32, seed) catch error.Tfq3Partition;
    }

    pub fn scaleCount(c: Cut) !usize {
        return std.math.mul(usize, try std.math.mul(usize, c.dims / 128, c.count / 128), 3) catch error.Tfq3Partition;
    }
};

pub const Expert = struct {
    meta: f.TfpwExpertMeta,
    words: []u8,
    scales: []u8,

    pub fn deinit(e: Expert, a: std.mem.Allocator) void {
        a.free(e.words);
        a.free(e.scales);
    }
};

fn copy(out: []u8, at: *usize, input: []const u8, from: usize, count: usize) !void {
    if (from > input.len or count > input.len - from or at.* > out.len or count > out.len - at.*) return error.Tfq3Partition;
    @memcpy(out[at.*..][0..count], input[from..][0..count]);
    at.* += count;
}

/// The output record's offsets are local to this expert's buffers, rebased at upload.
pub fn repack(a: std.mem.Allocator, c: Cut, meta: f.TfpwExpertMeta, words: []const u8, scales: []const u8) !Expert {
    _ = try Cut.init(c.dims, c.whole_inter, c.first, c.count);
    const nwords = try c.wordCount(meta.b_bits);
    const ws = try a.alloc(u8, try std.math.mul(usize, nwords, 4));
    errdefer a.free(ws);
    const ss = try a.alloc(u8, try std.math.mul(usize, try c.scaleCount(), 2));
    errdefer a.free(ss);
    var out = meta;
    var wp: usize = 0;
    var sp: usize = 0;
    const packed_col: usize = @as(usize, meta.b_bits) * 64;
    inline for (.{ "gate", "up" }) |name| {
        @field(out, name ++ "_word_off") = @intCast(wp / 4);
        @field(out, name ++ "_sc_off") = @intCast(sp / 2);
        const wfirst: usize = @intCast(@field(meta, name ++ "_word_off"));
        const sfirst: usize = @intCast(@field(meta, name ++ "_sc_off"));
        try copy(ws, &wp, words, (wfirst + (c.first / 16) * (c.dims / 128) * packed_col) * 4, (c.count / 16) * (c.dims / 128) * packed_col * 4);
        try copy(ss, &sp, scales, (sfirst + (c.first / 128) * (c.dims / 128)) * 2, (c.count / 128) * (c.dims / 128) * 2);
    }
    out.down_word_off = @intCast(wp / 4);
    out.down_sc_off = @intCast(sp / 2);
    const full_cols = c.whole_inter / 128;
    const first_col = c.first / 128;
    const cols = c.count / 128;
    for (0..c.dims / 16) |strip| {
        const start = @as(usize, @intCast(meta.down_word_off)) + (strip * full_cols + first_col) * packed_col;
        try copy(ws, &wp, words, start * 4, cols * packed_col * 4);
    }
    for (0..c.dims / 128) |block| {
        const start = @as(usize, meta.down_sc_off) + block * full_cols + first_col;
        try copy(ss, &sp, scales, start * 2, cols * 2);
    }
    // One predecessor word per lane and 16-row strip resumes the affine-coset decoder at a column cut.
    out.reserved = .{ 0, 0 };
    if (first_col != 0) {
        out.reserved = .{ @intCast(wp / 4), 1 };
        for (0..c.dims / 16) |strip| for (0..32) |lane| {
            const strip_start = @as(usize, @intCast(meta.down_word_off)) + strip * full_cols * packed_col;
            const prev = if (meta.b_bits == 4)
                ((first_col * 2 - 1) * 32 + lane) * 4 + 3
            else
                (first_col * (@as(usize, meta.b_bits) * 2) - 1) * 32 + lane;
            try copy(ws, &wp, words, (strip_start + prev) * 4, 4);
        };
    }
    if (wp != ws.len or sp != ss.len) return error.Tfq3Partition;
    return .{ .meta = out, .words = ws, .scales = ss };
}

test "CUDA TFQ3: TP gate/up rows and down columns preserve every packed word and scale at 3/4/5 bits" {
    const a = std.testing.allocator;
    const dims = 256;
    const inter = 512;
    inline for (.{ 3, 4, 5 }) |bits| {
        const one = dims * inter * bits / 32;
        const sc = (dims / 128) * (inter / 128);
        const words = try a.alloc(u8, 3 * one * 4);
        defer a.free(words);
        const scales = try a.alloc(u8, 3 * sc * 2);
        defer a.free(scales);
        for (0..3 * one) |i| std.mem.writeInt(u32, words[i * 4 ..][0..4], @intCast(i), .little);
        for (0..3 * sc) |i| std.mem.writeInt(u16, scales[i * 2 ..][0..2], @intCast(i), .little);
        const meta: f.TfpwExpertMeta = .{ .b_bits = bits, .heat_rank = 7, .gate_word_off = 0, .up_word_off = one, .down_word_off = 2 * one, .gate_sc_off = 0, .up_sc_off = sc, .down_sc_off = 2 * sc, .gate_snr_db = 1, .up_snr_db = 2, .down_snr_db = 3, .reserved = .{ 0, 0 } };
        for (0..4) |rank| {
            const c = try Cut.init(dims, inter, rank * 128, 128);
            const out = try repack(a, c, meta, words, scales);
            defer out.deinit(a);
            try std.testing.expectEqual(@as(u32, bits), out.meta.b_bits);
            try std.testing.expectEqual(@as(u32, 7), out.meta.heat_rank);
            inline for (.{ "gate", "up" }, 0..) |name, mi| {
                const off: usize = @intCast(@field(out.meta, name ++ "_word_off"));
                for (0..one / 4) |j| {
                    const expected = mi * one + rank * (one / 4) + j;
                    try std.testing.expectEqual(@as(u32, @intCast(expected)), std.mem.readInt(u32, out.words[(off + j) * 4 ..][0..4], .little));
                }
            }
            const down: usize = @intCast(out.meta.down_word_off);
            const block_words = bits * 64;
            for (0..dims / 16) |strip| for (0..block_words) |j| {
                const expected = 2 * one + strip * 4 * block_words + rank * block_words + j;
                try std.testing.expectEqual(@as(u32, @intCast(expected)), std.mem.readInt(u32, out.words[(down + strip * block_words + j) * 4 ..][0..4], .little));
            };
            if (rank > 0) {
                const seed: usize = out.meta.reserved[0];
                try std.testing.expectEqual(@as(u32, 1), out.meta.reserved[1]);
                for (0..dims / 16) |strip| for (0..32) |lane| {
                    const prev = if (bits == 4) ((rank * 2 - 1) * 32 + lane) * 4 + 3 else (rank * bits * 2 - 1) * 32 + lane;
                    const expected = 2 * one + strip * 4 * block_words + prev;
                    try std.testing.expectEqual(@as(u32, @intCast(expected)), std.mem.readInt(u32, out.words[(seed + strip * 32 + lane) * 4 ..][0..4], .little));
                };
            }
            for (0..dims / 128) |block| try std.testing.expectEqual(@as(u16, @intCast(2 * sc + block * 4 + rank)), std.mem.readInt(u16, out.scales[(@as(usize, out.meta.down_sc_off) + block) * 2 ..][0..2], .little));
        }
    }
    try std.testing.expectError(error.Tfq3Partition, Cut.init(256, 512, 64, 128));
    try std.testing.expectError(error.Tfq3Partition, Cut.init(256, 512, 384, 256));
}
