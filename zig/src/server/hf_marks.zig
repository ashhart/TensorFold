//! A family's marker tokens read as the spellings the server parses: Hy4-flash's (hf_hy4.zig) and ERNIE 5.5's.
const std = @import("std");
const hy4 = @import("hf_hy4.zig");

/// ERNIE 5.5's think and tool-call tokens, and the Qwen spellings the reply parser reads (tool_ernie.zig, the calls).
const ernie = [_][2][]const u8{
    .{ "<ernie:think>", "<think>" },
    .{ "</ernie:think>", "</think>" },
    .{ "<ernie:tool_call>", "<tool_call>" },
    .{ "</ernie:tool_call>", "</tool_call>" },
};

/// Whether a tokenizer holds ERNIE 5.5's marker tokens.
pub fn ernieActive(tok: anytype) bool {
    return tok.specialTokenId("</ernie:think>") != null and tok.specialTokenId("<ernie:tool_call>") != null;
}

/// The token a server spelling stands for in `tok`'s family, else `piece` as it is.
pub fn spelled(tok: anytype, piece: []const u8) []const u8 {
    if (hy4.active(tok)) return hy4.spelling(piece) orelse piece;
    if (ernieActive(tok)) for (ernie) |pair| if (std.mem.eql(u8, piece, pair[1])) return pair[0];
    return piece;
}

/// `raw` decoded text with the family's marker tokens in the server's spellings.
pub fn mapped(tok: anytype, a: std.mem.Allocator, raw: []u8) std.mem.Allocator.Error![]u8 {
    if (hy4.active(tok)) return hy4.decode(a, raw);
    return if (ernieActive(tok)) decodeErnie(a, raw) else raw;
}

/// Decoded text with each ERNIE 5.5 marker in its server spelling.
pub fn decodeErnie(a: std.mem.Allocator, raw: []u8) std.mem.Allocator.Error![]u8 {
    if (std.mem.indexOf(u8, raw, "<ernie:") == null and std.mem.indexOf(u8, raw, "</ernie:") == null) return raw;
    var out: std.ArrayList(u8) = .empty;
    var at: usize = 0;
    outer: while (at < raw.len) {
        if (raw[at] == '<') for (ernie) |pair| if (std.mem.startsWith(u8, raw[at..], pair[0])) {
            try out.appendSlice(a, pair[1]);
            at += pair[0].len;
            continue :outer;
        };
        try out.append(a, raw[at]);
        at += 1;
    }
    return out.toOwnedSlice(a);
}

test "ERNIE 5.5 chat: markers decode as the server's spellings and map back" {
    const a = std.testing.allocator;
    const src = try a.dupe(u8, "<ernie:think>r</ernie:think>ok<ernie:tool_call>\n<invoke name=\"f\"></invoke>\n</ernie:tool_call>");
    defer a.free(src);
    const text = try decodeErnie(a, src);
    defer a.free(text);
    try std.testing.expectEqualStrings("<think>r</think>ok<tool_call>\n<invoke name=\"f\"></invoke>\n</tool_call>", text);
    const Tok = struct {
        pub fn specialTokenId(_: @This(), piece: []const u8) ?u32 {
            return if (std.mem.startsWith(u8, piece, "<ernie:") or std.mem.startsWith(u8, piece, "</ernie:")) 1 else null;
        }
    };
    try std.testing.expectEqualStrings("</ernie:think>", spelled(Tok{}, "</think>"));
    try std.testing.expectEqualStrings("plain", spelled(Tok{}, "plain"));
}
