//! Cache handles round-trip only under their key and principal, with exact framing and lowercase hex.
const std = @import("std");
const ids = @import("ids.zig");
const handle = @import("cache_handle.zig");

const a = std.testing.allocator;

fn key() ids.Key {
    return .of("cache handle test key");
}

/// A mutable copy of a handle, so a test can tamper with one character without freeing the original.
fn copy_of(text: []const u8) [134]u8 {
    var out: [134]u8 = undefined;
    @memcpy(&out, text);
    return out;
}

test "cache handle: round-trip under the same key and principal, null principal bound to zero bytes" {
    const k = key();
    const principal: [32]u8 = @splat(7);
    const ticket: [32]u8 = @splat(0xab);
    const text = try handle.encode(a, &k, principal, ticket);
    defer a.free(text);
    try std.testing.expectEqualStrings("tfc1_", text[0..5]);
    try std.testing.expectEqual(@as(u8, '.'), text[69]);
    try std.testing.expectEqual(@as(usize, 134), text.len);
    try std.testing.expectEqual(ticket, handle.decode(&k, principal, text).?);

    const bare = try handle.encode(a, &k, null, ticket);
    defer a.free(bare);
    try std.testing.expectEqual(ticket, handle.decode(&k, null, bare).?); // null is the zero principal, not "any principal"
    try std.testing.expect(handle.decode(&k, principal, bare) == null);
    try std.testing.expectEqual(ticket, handle.decode(&k, @as(?[32]u8, @splat(0)), bare).?);
}

test "cache handle: a wrong principal or wrong key decodes to null" {
    const k = key();
    const other = ids.Key.of("cache handle test key.");
    const principal: [32]u8 = @splat(7);
    const other_principal: [32]u8 = @splat(8);
    const ticket: [32]u8 = @splat(0x11);
    const text = try handle.encode(a, &k, principal, ticket);
    defer a.free(text);
    try std.testing.expect(handle.decode(&k, other_principal, text) == null);
    try std.testing.expect(handle.decode(&other, principal, text) == null);
    try std.testing.expect(handle.decode(&other, other_principal, text) == null);
    try std.testing.expectEqual(ticket, handle.decode(&k, principal, text).?);
}

test "cache handle: a tampered tag or ticket decodes to null" {
    const k = key();
    const principal: [32]u8 = @splat(3);
    const ticket: [32]u8 = @splat(0x22);
    const text = try handle.encode(a, &k, principal, ticket);
    defer a.free(text);

    var bad_tag = copy_of(text);
    bad_tag[70] = if (bad_tag[70] == '0') '1' else '0'; // first tag hex digit, still lowercase hex
    try std.testing.expect(handle.decode(&k, principal, &bad_tag) == null);

    var bad_ticket = copy_of(text);
    bad_ticket[5] = if (bad_ticket[5] == '0') '1' else '0'; // first ticket hex digit: the tag no longer covers it
    try std.testing.expect(handle.decode(&k, principal, &bad_ticket) == null);
}

test "cache handle: malformed prefix, length, dot, or hex decodes to null" {
    const k = key();
    const principal: [32]u8 = @splat(5);
    const ticket: [32]u8 = @splat(0x33);
    const text = try handle.encode(a, &k, principal, ticket);
    defer a.free(text);

    var wrong_prefix = copy_of(text);
    wrong_prefix[3] = '2'; // tfc2_ : an unknown version, not a new spelling of tfc1_
    try std.testing.expect(handle.decode(&k, principal, &wrong_prefix) == null);

    try std.testing.expect(handle.decode(&k, principal, text[0 .. text.len - 1]) == null); // one byte short
    try std.testing.expect(handle.decode(&k, principal, "") == null);
    const longer = try a.alloc(u8, text.len + 1);
    defer a.free(longer);
    @memcpy(longer[0..text.len], text);
    longer[text.len] = 0; // one byte long: the length check rejects it before any hex is read
    try std.testing.expect(handle.decode(&k, principal, longer) == null);

    var wrong_dot = copy_of(text);
    wrong_dot[69] = '-'; // the separator is a dot, at offset 69 only
    try std.testing.expect(handle.decode(&k, principal, &wrong_dot) == null);

    var upper = copy_of(text);
    upper[5] = 'A'; // uppercase hex is malformed here, not a case variant of a valid handle
    try std.testing.expect(handle.decode(&k, principal, &upper) == null);

    var non_hex = copy_of(text);
    non_hex[70] = 'g'; // outside 0-9a-f
    try std.testing.expect(handle.decode(&k, principal, &non_hex) == null);
}
