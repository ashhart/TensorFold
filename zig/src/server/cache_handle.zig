//! Opaque prompt-cache handles bound to the issuing process and principal.
const std = @import("std");
const ids = @import("ids.zig");
const Allocator = std.mem.Allocator;

const prefix = "tfc1_";
const domain = "tensorfold cache handle v1\x00";
const len = prefix.len + 64 + 1 + 64;

/// The ticket authenticated for this principal; a keyless principal uses zero bytes.
pub fn encode(a: Allocator, key: *const ids.Key, principal: ?[32]u8, ticket: [32]u8) Allocator.Error![]u8 {
    const p: [32]u8 = principal orelse @as([32]u8, @splat(0));
    const tag = key.sign(&.{ domain, &p, &ticket });
    const ticket_hex = std.fmt.bytesToHex(ticket, .lower);
    const tag_hex = std.fmt.bytesToHex(tag, .lower);
    const out = try a.alloc(u8, len);
    @memcpy(out[0..prefix.len], prefix);
    @memcpy(out[prefix.len .. prefix.len + 64], &ticket_hex);
    out[prefix.len + 64] = '.';
    @memcpy(out[prefix.len + 65 ..], &tag_hex);
    return out;
}

/// The authenticated ticket, or null for malformed handles, another process or another principal.
pub fn decode(key: *const ids.Key, principal: ?[32]u8, text: []const u8) ?[32]u8 {
    if (text.len != len) return null;
    if (!std.mem.eql(u8, text[0..prefix.len], prefix)) return null;
    if (text[prefix.len + 64] != '.') return null;
    var ticket: [32]u8 = undefined;
    var tag: [32]u8 = undefined;
    if (!hexLower(text[prefix.len .. prefix.len + 64], &ticket)) return null;
    if (!hexLower(text[prefix.len + 65 ..], &tag)) return null;
    const p: [32]u8 = principal orelse @as([32]u8, @splat(0));
    const expected = key.sign(&.{ domain, &p, &ticket });
    if (!std.crypto.timing_safe.eql([32]u8, expected, tag)) return null;
    return ticket;
}

fn hexLower(hex: []const u8, out: *[32]u8) bool {
    if (hex.len != 64) return false;
    for (0..32) |i| {
        const hi = nibble(hex[2 * i]) orelse return false;
        const lo = nibble(hex[2 * i + 1]) orelse return false;
        out[i] = (hi << 4) | lo;
    }
    return true;
}

fn nibble(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        else => null,
    };
}

test {
    _ = @import("cache_handle_test.zig");
}
