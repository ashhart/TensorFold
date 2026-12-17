//! Word, word-set and comma-list shapes that environment.zig's parse checks for a registry row.
const std = @import("std");
const Rule = @import("environment.zig").Rule;
const Error = @import("environment.zig").Error;

pub fn equal(r: Rule, a: []const u8, b: []const u8) bool {
    return if (r.fold or r.ignore_case) std.ascii.eqlIgnoreCase(a, b) else std.mem.eql(u8, a, b);
}

pub fn wordSet(r: Rule, text: []const u8) Error!u64 {
    if (r.set_switch) {
        if (std.mem.eql(u8, text, "0")) return 0;
        if (std.mem.eql(u8, text, "1")) return (@as(u64, 1) << @intCast(r.words.len)) - 1;
    }
    var it = std.mem.tokenizeAny(u8, text, r.split);
    var bits: u64 = 0;
    var count: usize = 0;
    while (it.next()) |token| {
        const v = std.mem.trim(u8, token, " ");
        var found = false;
        for (r.words, 0..) |word, i| if (equal(r, v, word)) {
            bits |= @as(u64, 1) << @intCast(i);
            found = true;
            break;
        };
        if (!found) return error.InvalidEnvironment;
        count += 1;
    }
    if (r.items != 0 and count != r.items) return error.InvalidEnvironment;
    return bits;
}

/// A comma-separated list's nonblank entries, from one to the row's `max`, without control characters: their count.
pub fn nameCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |w| n += @intFromBool(std.mem.trim(u8, w, " ").len != 0);
    return if (n == 0 or n > r.max) error.InvalidEnvironment else n;
}

/// A comma-separated `a:b` list's shape: one to `max` entries, each a colon between nonblank sides.
pub fn pairCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |w| {
        n += 1;
        const at = std.mem.indexOfScalar(u8, w, ':') orelse return error.InvalidEnvironment;
        if (std.mem.indexOfScalarPos(u8, w, at + 1, ':') != null) return error.InvalidEnvironment;
        if (std.mem.trim(u8, w[0..at], " ").len == 0 or std.mem.trim(u8, w[at + 1 ..], " ").len == 0) return error.InvalidEnvironment;
    }
    return if (n > r.max) error.InvalidEnvironment else n;
}

/// A list's entry count: `host:port` (port 1 to 65535) or `first:end` layers, at most 64 entries.
pub fn listed(kind: anytype, text: []const u8) Error!u64 {
    for (text) |c| if (c < 0x20 or c > 0x7e) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |entry| : (n += 1) {
        const colon = std.mem.lastIndexOfScalar(u8, entry, ':') orelse return error.InvalidEnvironment;
        if (n == 64 or colon == 0) return error.InvalidEnvironment;
        if (kind == .peers) {
            const port = std.fmt.parseInt(u16, entry[colon + 1 ..], 10) catch return error.InvalidEnvironment;
            if (port == 0 or entry[colon + 1] == '+') return error.InvalidEnvironment;
        } else for ([_][]const u8{ entry[0..colon], entry[colon + 1 ..] }) |v| {
            if (v.len == 0 or v[0] < '0' or v[0] > '9') return error.InvalidEnvironment;
            _ = std.fmt.parseInt(u32, v, 10) catch return error.InvalidEnvironment;
        }
    }
    return n;
}

/// Eight verifier widths followed by one complete DFlash2 block, all in milliseconds.
pub fn dflashPrices(text: []const u8) Error![9]f64 {
    var fields = std.mem.splitScalar(u8, text, ',');
    var values: [9]f64 = undefined;
    for (&values) |*value| {
        const field = fields.next() orelse return error.InvalidEnvironment;
        value.* = std.fmt.parseFloat(f64, field) catch return error.InvalidEnvironment;
        if (!(value.* > 0) or !std.math.isFinite(value.*)) return error.InvalidEnvironment;
    }
    if (fields.next() != null or values[8] / 7 == 0) return error.InvalidEnvironment;
    for (values[0..8]) |ms| if (!std.math.isFinite(ms + values[8])) return error.InvalidEnvironment;
    return values;
}
