//! Receiving-base tokenizer method retained as the allocation and token-ID oracle.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const packPair = @import("tokenizer.zig").packPair;

pub fn encodeChunkBpe(self: *const Tokenizer, a: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
    if (chunk.len == 0) return;

    // Check if entire ByteLevel chunk is already in vocab
    var bl_buf: std.ArrayList(u8) = .empty;
    defer bl_buf.deinit(a);
    try bl_buf.ensureTotalCapacity(a, chunk.len * 2);
    for (chunk) |b| {
        try bl_buf.appendSlice(a, self.byte_to_u8[b][0..self.byte_to_len[b]]);
    }
    if (self.piece_to_id.get(bl_buf.items)) |whole_id| {
        try out.append(a, whole_id);
        return;
    }

    const Sym = struct { id: u32, start: usize, len: usize };
    var syms: std.ArrayList(Sym) = .empty;
    defer syms.deinit(a);
    try syms.ensureTotalCapacity(a, chunk.len);

    var off: usize = 0;
    for (chunk) |b| {
        const l = self.byte_to_len[b];
        try syms.append(a, .{ .id = self.byte_token_id[b], .start = off, .len = l });
        off += l;
    }

    while (syms.items.len >= 2) {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_idx: usize = std.math.maxInt(usize);

        for (0..syms.items.len - 1) |k| {
            const key = packPair(syms.items[k].id, syms.items[k + 1].id);
            if (self.merges.get(key)) |rank| {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_idx = k;
                }
            }
        }
        if (best_idx == std.math.maxInt(usize)) break;

        const merged_start = syms.items[best_idx].start;
        const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
        const merged_str = bl_buf.items[merged_start .. merged_start + merged_len];
        const merged_id = self.piece_to_id.get(merged_str) orelse break;

        syms.items[best_idx] = .{ .id = merged_id, .start = merged_start, .len = merged_len };
        _ = syms.orderedRemove(best_idx + 1);
    }

    for (syms.items) |s| try out.append(a, s.id);
}
