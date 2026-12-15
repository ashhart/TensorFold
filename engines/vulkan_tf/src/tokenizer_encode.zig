//! Operations moved from tokenizer.zig; bodies are unchanged.
const owner = @import("tokenizer.zig");
const std = @import("std");
const SpecialToken = owner.SpecialToken;
const packPair = owner.packPair;
const Tokenizer = owner.Tokenizer;
const nextPreToken = owner.nextPreToken;

pub const Methods = struct {
    pub fn encode(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);

        var pos: usize = 0;
        var plain_start: usize = 0;
        while (pos < text.len) {
            var matched: ?SpecialToken = null;
            if (text[pos] == '<' or text[pos] == '[') {
                for (self.specials.items) |sp| {
                    if (std.mem.startsWith(u8, text[pos..], sp.content)) {
                        matched = sp;
                        break;
                    }
                }
            }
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
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        if (self.add_prefix_space and text[0] != ' ') try buf.appendSlice(a, meta);
        for (text) |c| {
            if (c == ' ') {
                try buf.appendSlice(a, meta);
            } else {
                try buf.append(a, c);
            }
        }
        const Sym = struct { id: u32, start: usize, len: usize };
        var syms: std.ArrayList(Sym) = .empty;
        defer syms.deinit(a);
        var i: usize = 0;
        while (i < buf.items.len) {
            const clen = std.unicode.utf8ByteSequenceLength(buf.items[i]) catch 1;
            const slen = @min(clen, buf.items.len - i);
            const slice = buf.items[i .. i + slen];
            if (self.piece_to_id.get(slice)) |id| {
                try syms.append(a, .{ .id = id, .start = i, .len = slen });
            } else {
                for (0..slen) |bi| {
                    try syms.append(a, .{ .id = self.byte_token_id[buf.items[i + bi]], .start = i + bi, .len = 1 });
                }
            }
            i += slen;
        }
        const use_scores = self.merges.count() == 0 and self.scores.len > 0 and self.scores.len == self.vocab_size;
        while (syms.items.len >= 2) {
            if (use_scores) {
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
            } else {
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
                const merged_id = self.piece_to_id.get(buf.items[merged_start .. merged_start + merged_len]) orelse break;
                syms.items[best_idx] = .{ .id = merged_id, .start = merged_start, .len = merged_len };
                _ = syms.orderedRemove(best_idx + 1);
            }
        }
        for (syms.items) |s| try out.append(a, s.id);
    }

    pub fn encodeChunkBpe(self: *const Tokenizer, a: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;

        // Short chunks fit two encoded bytes and one symbol per input byte; larger chunks retain heap scratch.
        const small = chunk.len <= 128;
        var stack_bl: [256]u8 = undefined;
        var bl_buf: std.ArrayList(u8) = if (small) std.ArrayList(u8).initBuffer(&stack_bl) else .empty;
        defer if (!small) bl_buf.deinit(a);
        if (!small) try bl_buf.ensureTotalCapacity(a, chunk.len * 2);
        for (chunk) |b| {
            bl_buf.appendSliceAssumeCapacity(self.byte_to_u8[b][0..self.byte_to_len[b]]);
        }
        if (self.piece_to_id.get(bl_buf.items)) |whole_id| {
            try out.append(a, whole_id);
            return;
        }

        const Sym = struct { id: u32, start: usize, len: usize };
        var stack_syms: [128]Sym = undefined;
        var syms: std.ArrayList(Sym) = if (small) std.ArrayList(Sym).initBuffer(&stack_syms) else .empty;
        defer if (!small) syms.deinit(a);
        if (!small) try syms.ensureTotalCapacity(a, chunk.len);

        var off: usize = 0;
        for (chunk) |b| {
            const l = self.byte_to_len[b];
            syms.appendAssumeCapacity(.{ .id = self.byte_token_id[b], .start = off, .len = l });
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
};
