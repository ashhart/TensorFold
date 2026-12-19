//! Shared UTF-8 draft shortlist filter (ASCII + Latin-1/Ext + Punctuation/Arrows/Math).
const std = @import("std");

/// Accepts ASCII (<0x80), Latin-1/Extended (U+00A0..024F), and Punctuation/Arrows/Math (U+2000..22FF).
pub fn isDraftShortlistUtf8(bytes: []const u8) bool {
    if (bytes.len == 0) return false;
    var i: usize = 0;
    while (i < bytes.len) {
        const b0 = bytes[i];
        if (b0 < 0x80) {
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(b0) catch return false;
        if (i + len > bytes.len) return false;
        const cp = std.unicode.utf8Decode(bytes[i .. i + len]) catch return false;
        const ok = (cp >= 0x00A0 and cp <= 0x024F) or (cp >= 0x2000 and cp <= 0x22FF);
        if (!ok) return false;
        i += len;
    }
    return true;
}

/// Decodes a Base64 tokenizer piece into a stack buffer and applies `isDraftShortlistUtf8`.
pub fn isDraftShortlistBase64(b64: []const u8) bool {
    var dec: [256]u8 = undefined;
    const n = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return false;
    if (n == 0 or n > dec.len) return false;
    std.base64.standard.Decoder.decode(dec[0..n], b64) catch return false;
    return isDraftShortlistUtf8(dec[0..n]);
}

test "shortlist: accepts ASCII, Latin-1, curly quotes, em-dash, arrows, math; rejects CJK and emoji" {
    try std.testing.expect(isDraftShortlistUtf8("hello world 123"));
    try std.testing.expect(isDraftShortlistUtf8("don\u{2019}t"));
    try std.testing.expect(isDraftShortlistUtf8("\u{2014}"));
    try std.testing.expect(isDraftShortlistUtf8("\u{00E9}"));
    try std.testing.expect(isDraftShortlistUtf8("\u{2192}\u{2264}\u{2211}"));
    try std.testing.expect(!isDraftShortlistUtf8(""));
    try std.testing.expect(!isDraftShortlistUtf8("\u{4E2D}"));
    try std.testing.expect(!isDraftShortlistUtf8("\u{1F680}"));
    try std.testing.expect(!isDraftShortlistUtf8("\xff\xfe"));

    var b64: [32]u8 = undefined;
    const enc_ok = std.base64.standard.Encoder.encode(&b64, "it\u{2019}s");
    try std.testing.expect(isDraftShortlistBase64(enc_ok));
    const enc_cjk = std.base64.standard.Encoder.encode(&b64, "\u{4E2D}");
    try std.testing.expect(!isDraftShortlistBase64(enc_cjk));
}
