//! Query parameters: the one match, a repeated name, form decoding, malformed escapes and pydantic booleans.
const std = @import("std");
const query = @import("query.zig");
const t = std.testing;

test "ocr query: the one match after the question mark" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = "/ocr?det_arch=db_resnet50&resolve_blocks=true&flag&empty=";
    try t.expectEqualStrings("true", (try query.get(a, path, "resolve_blocks")).?);
    try t.expectEqualStrings("db_resnet50", (try query.get(a, path, "det_arch")).?);
    try t.expectEqualStrings("", (try query.get(a, path, "flag")).?);
    try t.expectEqualStrings("", (try query.get(a, path, "empty")).?);
    try t.expect(try query.get(a, path, "missing") == null);
    try t.expect(try query.get(a, path, "resolve") == null);
    try t.expect(try query.get(a, "/ocr", "format") == null);
    try t.expect(try query.get(a, "/ocr?", "format") == null);
    try t.expectEqualStrings("doctr", (try query.get(a, "/ocr/?&&format=doctr", "format")).?);
}

test "ocr query: plus and percent escapes decode in names and values" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = "/ocr?a+b=c+d&path=x%2Fy%2fz&n%61me=%41%20B&raw=plain";
    try t.expectEqualStrings("c d", (try query.get(a, path, "a b")).?);
    try t.expectEqualStrings("x/y/z", (try query.get(a, path, "path")).?);
    try t.expectEqualStrings("A B", (try query.get(a, path, "name")).?);
    const raw = (try query.get(a, path, "raw")).?;
    try t.expect(@intFromPtr(raw.ptr) == @intFromPtr(path.ptr) + path.len - "plain".len);
}

test "ocr query: a malformed escape in the matched value is malformed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectError(error.Malformed, query.get(a, "/ocr?x=%G1", "x"));
    try t.expectError(error.Malformed, query.get(a, "/ocr?x=ab%4", "x"));
    try t.expectError(error.Malformed, query.get(a, "/ocr?x=%", "x"));
    try t.expectEqualStrings("1", (try query.get(a, "/ocr?y=%G1&x=1", "x")).?);
    try t.expect(try query.get(a, "/ocr?x%G1=1", "x") == null);
}

test "ocr query: a name sent twice is refused, whatever the values or their spelling" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "/ocr?resolve_lines=true&resolve_lines=false", "resolve_lines" },
        .{ "/ocr?x=1&y=2&x=1", "x" },
        .{ "/ocr?x&x=", "x" },
        .{ "/ocr?x=1&%78=1", "x" },
        .{ "/ocr?x=%G1&x=1", "x" },
    };
    for (cases) |c| try t.expectError(error.Repeated, query.get(a, c[0], c[1]));
    try t.expectEqualStrings("2", (try query.get(a, "/ocr?x=1&y=2&x=1", "y")).?);
}

test "ocr query: pydantic boolean words" {
    const yes = [_][]const u8{ "true", "TRUE", "True", "t", "T", "1", "yes", "YeS", "y", "on", "ON" };
    const no = [_][]const u8{ "false", "False", "f", "F", "0", "no", "NO", "n", "off", "Off" };
    const neither = [_][]const u8{ "", "2", "tru", "truee", " true", "maybe", "none", "null" };
    for (yes) |w| try t.expectEqual(true, query.boolean(w).?);
    for (no) |w| try t.expectEqual(false, query.boolean(w).?);
    for (neither) |w| try t.expect(query.boolean(w) == null);
}

test "ocr query: plain lookups and malformed escapes allocate nothing; escaped values make one exact allocation" {
    var fail = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectEqualStrings("plain_val", (try query.get(fail.allocator(), "/ocr?a=1&key=plain_val&b=2", "key")).?);
    try t.expectError(error.Malformed, query.get(fail.allocator(), "/ocr?key=abc%2Gdef", "key"));
    try t.expectError(error.Malformed, query.get(fail.allocator(), "/ocr?key=abc%2", "key"));
    try t.expectEqual(@as(usize, 0), fail.alloc_index);

    var one = t.FailingAllocator.init(t.allocator, .{ .fail_index = 1 });
    const decoded = (try query.get(one.allocator(), "/ocr?key=hello+world%21%2Ftail", "key")).?;
    defer one.allocator().free(decoded);
    try t.expectEqualStrings("hello world!/tail", decoded);
    try t.expectEqual(@as(usize, 1), one.alloc_index);

    // Exhaustive 256-byte percent decode check (upper and lower hex).
    const hex_hi = "0123456789ABCDEF";
    const hex_lo = "0123456789abcdef";
    for (0..256) |v| {
        const b: u8 = @intCast(v);
        const hi = b >> 4;
        const lo = b & 0x0f;
        var up = "/q?k=%00".*;
        up[6] = hex_hi[hi];
        up[7] = hex_hi[lo];
        const got_up = (try query.get(t.allocator, &up, "k")).?;
        defer t.allocator.free(got_up);
        try t.expectEqualSlices(u8, &.{b}, got_up);

        var dn = "/q?k=%00".*;
        dn[6] = hex_lo[hi];
        dn[7] = hex_lo[lo];
        const got_dn = (try query.get(t.allocator, &dn, "k")).?;
        defer t.allocator.free(got_dn);
        try t.expectEqualSlices(u8, &.{b}, got_dn);
    }
}
