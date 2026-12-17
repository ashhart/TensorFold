//! Allocation-free UTF-8 decoding with one replacement code point per invalid input byte.
const std = @import("std");

pub fn next(text: []const u8, index: *usize) ?[]const u8 {
    if (index.* == text.len) return null;
    const start = index.*;
    index.* += 1;
    const len = std.unicode.utf8ByteSequenceLength(text[start]) catch return "�";
    if (len > text.len - start) return "�";
    const bytes = text[start .. start + len];
    _ = std.unicode.utf8Decode(bytes) catch return "�";
    index.* = start + len;
    return bytes;
}

pub fn copyBounded(dest: []u8, text: []const u8) usize {
    var index: usize = 0;
    var written: usize = 0;
    while (next(text, &index)) |bytes| {
        if (bytes.len > dest.len - written) break;
        @memcpy(dest[written .. written + bytes.len], bytes);
        written += bytes.len;
    }
    return written;
}
