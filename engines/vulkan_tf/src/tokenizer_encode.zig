//! Encode paths: special-token split, Metaspace and ByteLevel BPE; rank merges run in tokenizer_bpe.zig.
const owner = @import("tokenizer.zig");
const std = @import("std");
const SpecialToken = owner.SpecialToken;
const Tokenizer = owner.Tokenizer;
const nextPreToken = owner.nextPreToken;
const bpe = @import("tokenizer_bpe.zig");
const score = @import("tokenizer_score.zig");

/// ByteLevel chunks up to this many bytes keep their byte and symbol scratch on the stack.
pub const stack_chunk_max = 128;

pub const Methods = struct {
    pub fn encode(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);

        var pos: usize = 0;
        var plain_start: usize = 0;
        while (pos < text.len) {
            const matched = self.added_index.match(text[pos..]);
            if (matched) |sp| {
                if (pos > plain_start) {
                    try self.encodePlain(a, text[plain_start..pos], &ids);
                }
                try ids.append(a, sp.id);
                pos += sp.content.len;
                plain_start = pos;
            } else {
                pos += 1;
            }
        }
        if (plain_start < text.len) {
            try self.encodePlain(a, text[plain_start..], &ids);
        }
        return ids.toOwnedSlice(a);
    }

    pub fn encodePlain(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (self.is_metaspace) {
            try self.encodeMetaspaceBpe(a, text, out);
            return;
        }
        var i: usize = 0;
        while (i < text.len) {
            const end = nextPreToken(text, i, self.max_digit_run);
            try self.encodeChunkBpe(a, text[i..end], out);
            i = end;
        }
    }

    pub fn encodeMetaspaceBpe(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (text.len == 0) return;
        const meta = "\xE2\x96\x81";
        const spaces = std.mem.count(u8, text, " ");
        const add_prefix = self.add_prefix_space and text[0] != ' ';
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.ensureTotalCapacity(a, text.len + spaces * 2 + @as(usize, if (add_prefix) meta.len else 0));
        if (add_prefix) buf.appendSliceAssumeCapacity(meta);
        for (text) |c| {
            if (c == ' ') {
                buf.appendSliceAssumeCapacity(meta);
            } else {
                buf.appendAssumeCapacity(c);
            }
        }
        var syms: std.ArrayList(bpe.Sym) = .empty;
        defer syms.deinit(a);
        try syms.ensureTotalCapacity(a, buf.items.len);
        var i: usize = 0;
        while (i < buf.items.len) {
            const clen = std.unicode.utf8ByteSequenceLength(buf.items[i]) catch 1;
            const slen = @min(clen, buf.items.len - i);
            const slice = buf.items[i .. i + slen];
            if (self.piece_to_id.get(slice)) |id| {
                syms.appendAssumeCapacity(.{ .id = id, .start = i, .len = slen });
            } else {
                for (0..slen) |bi| {
                    syms.appendAssumeCapacity(.{ .id = self.byte_token_id[buf.items[i + bi]], .start = i + bi, .len = 1 });
                }
            }
            i += slen;
        }
        const use_scores = self.merges.count() == 0 and self.scores.len > 0 and self.scores.len == self.vocab_size;
        if (!use_scores) {
            if (syms.items.len <= bpe.small_threshold) {
                try bpe.mergeSmall(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
            } else {
                try bpe.mergeHeap(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
            }
            return;
        }
        if (syms.items.len > score.scan_max) {
            return score.mergeByScore(a, buf.items, syms.items, &self.piece_to_id, self.scores, out);
        }
        while (syms.items.len >= 2) {
            var best_score: f32 = -std.math.inf(f32);
            var best_idx: usize = std.math.maxInt(usize);
            var best_id: u32 = 0;
            for (0..syms.items.len - 1) |k| {
                const m_start = syms.items[k].start;
                const m_len = syms.items[k].len + syms.items[k + 1].len;
                if (self.piece_to_id.get(buf.items[m_start .. m_start + m_len])) |mid| {
                    if (mid < self.scores.len) {
                        const sc = self.scores[mid];
                        if (best_idx == std.math.maxInt(usize) or sc > best_score) {
                            best_score = sc;
                            best_idx = k;
                            best_id = mid;
                        }
                    }
                }
            }
            if (best_idx == std.math.maxInt(usize)) break;
            const merged_start = syms.items[best_idx].start;
            const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
            syms.items[best_idx] = .{ .id = best_id, .start = merged_start, .len = merged_len };
            _ = syms.orderedRemove(best_idx + 1);
        }
        for (syms.items) |s| try out.append(a, s.id);
    }

    pub fn encodeChunkBpe(self: *const Tokenizer, a: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;

        // Short chunks fit two encoded bytes and one symbol per input byte; larger chunks retain heap scratch.
        var stack_bl: [2 * stack_chunk_max]u8 = undefined;
        const heap_bl: ?[]u8 = if (chunk.len <= stack_chunk_max) null else try a.alloc(u8, chunk.len * 2);
        defer if (heap_bl) |hb| a.free(hb);
        const bl_dst: []u8 = heap_bl orelse &stack_bl;
        var bl_len: usize = 0;
        for (chunk) |b| {
            const l = self.byte_to_len[b];
            @memcpy(bl_dst[bl_len .. bl_len + l], self.byte_to_u8[b][0..l]);
            bl_len += l;
        }
        const bl = bl_dst[0..bl_len];
        if (self.piece_to_id.get(bl)) |whole_id| {
            try out.append(a, whole_id);
            return;
        }

        var stack_syms: [stack_chunk_max]bpe.Sym = undefined;
        const heap_syms: ?[]bpe.Sym = if (chunk.len <= stack_chunk_max) null else try a.alloc(bpe.Sym, chunk.len);
        defer if (heap_syms) |hs| a.free(hs);
        const syms: []bpe.Sym = if (heap_syms) |hs| hs else stack_syms[0..chunk.len];
        var off: usize = 0;
        for (chunk, syms) |b, *sym| {
            const l = self.byte_to_len[b];
            sym.* = .{ .id = self.byte_token_id[b], .start = off, .len = l };
            off += l;
        }
        if (syms.len <= bpe.small_threshold) {
            try bpe.mergeSmall(a, bl, syms, &self.merges, &self.piece_to_id, out);
        } else {
            try bpe.mergeHeap(a, bl, syms, &self.merges, &self.piece_to_id, out);
        }
    }
};

test "added tokens match without angle or bracket prefix" {
    const a = std.testing.allocator;
    const json =
        \\{"model":{"vocab":{"Z":0,"x":1},"merges":[]},"added_tokens":[
        \\{"id":2,"content":"ZZ","special":true},
        \\{"id":3,"content":"ZZZ","special":true},
        \\{"id":4,"content":"<X>","special":true}]}
    ;
    var tok = try Tokenizer.loadFromSlice(a, json);
    defer tok.deinit();
    const cases = [_]struct { text: []const u8, want: []const u32 }{
        .{ .text = "xZZx", .want = &.{ 1, 2, 1 } },
        .{ .text = "ZZZ", .want = &.{3} },
        .{ .text = "<X>", .want = &.{4} },
        .{ .text = "xZ", .want = &.{ 1, 0 } },
    };
    for (cases) |c| {
        const got = try tok.encode(a, c.text);
        defer a.free(got);
        try std.testing.expectEqualSlices(u32, c.want, got);
    }
}
