//! Receiving-base tokenizer method retained as the allocation and token-ID oracle.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const bpe = @import("tokenizer_bpe.zig");

pub fn encodeMetaspaceBpe(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
    if (text.len == 0) return;
    const meta = "\xE2\x96\x81";
    var spaces: usize = 0;
    for (text) |c| {
        if (c == ' ') spaces += 1;
    }
    const add_prefix = self.add_prefix_space and text[0] != ' ';
    const buf_cap = text.len + spaces * 2 + @as(usize, if (add_prefix) meta.len else 0);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.ensureTotalCapacity(a, buf_cap);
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
    if (syms.items.len <= bpe.small_threshold) {
        try bpe.mergeSmall(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
    } else {
        try bpe.mergeHeap(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
    }
}
