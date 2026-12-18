//! Strict TOML 1.0 bare-scalar validation and hierarchical namespace conflict checking.
const std = @import("std");
const Allocator = std.mem.Allocator;

fn isHexDigit(c: u8) bool {
    return std.ascii.isHex(c);
}

fn isOctDigit(c: u8) bool {
    return c >= '0' and c <= '7';
}

fn isBinDigit(c: u8) bool {
    return c == '0' or c == '1';
}

fn isDecDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isDigitsWithUnderscores(s: []const u8, pred: *const fn (u8) bool) bool {
    if (s.len == 0 or s[0] == '_' or s[s.len - 1] == '_') return false;
    var prev_us = false;
    for (s) |c| {
        if (c == '_') {
            if (prev_us) return false;
            prev_us = true;
        } else if (pred(c)) {
            prev_us = false;
        } else return false;
    }
    return true;
}

fn isValidDecIntBody(s: []const u8) bool {
    if (s.len == 0) return false;
    if (s.len == 1) return isDecDigit(s[0]);
    if (s[0] == '0') return false;
    return isDigitsWithUnderscores(s, isDecDigit);
}

fn isValidInt(s: []const u8) bool {
    if (std.mem.startsWith(u8, s, "0x")) return isDigitsWithUnderscores(s[2..], isHexDigit);
    if (std.mem.startsWith(u8, s, "0o")) return isDigitsWithUnderscores(s[2..], isOctDigit);
    if (std.mem.startsWith(u8, s, "0b")) return isDigitsWithUnderscores(s[2..], isBinDigit);
    var body = s;
    if (body.len > 0 and (body[0] == '+' or body[0] == '-')) body = body[1..];
    return isValidDecIntBody(body);
}

fn isValidFloat(s: []const u8) bool {
    if (std.mem.eql(u8, s, "inf") or std.mem.eql(u8, s, "+inf") or std.mem.eql(u8, s, "-inf")) return true;
    if (std.mem.eql(u8, s, "nan") or std.mem.eql(u8, s, "+nan") or std.mem.eql(u8, s, "-nan")) return true;
    var body = s;
    if (body.len > 0 and (body[0] == '+' or body[0] == '-')) body = body[1..];
    if (body.len == 0) return false;
    const exp_pos = std.mem.indexOfAny(u8, body, "eE");
    const mantissa = if (exp_pos) |ep| body[0..ep] else body;
    const dot_pos = std.mem.indexOfScalar(u8, mantissa, '.');
    if (dot_pos == null and exp_pos == null) return false;
    if (dot_pos) |dp| {
        const int_part = mantissa[0..dp];
        const frac_part = mantissa[dp + 1 ..];
        if (!isValidDecIntBody(int_part)) return false;
        if (!isDigitsWithUnderscores(frac_part, isDecDigit)) return false;
    } else {
        if (!isValidDecIntBody(mantissa)) return false;
    }
    if (exp_pos) |ep| {
        var exp_part = body[ep + 1 ..];
        if (exp_part.len > 0 and (exp_part[0] == '+' or exp_part[0] == '-')) exp_part = exp_part[1..];
        if (!isDigitsWithUnderscores(exp_part, isDecDigit)) return false;
    }
    return true;
}

fn parseTwoDigits(s: []const u8) ?u8 {
    if (s.len != 2 or !isDecDigit(s[0]) or !isDecDigit(s[1])) return null;
    return (s[0] - '0') * 10 + (s[1] - '0');
}

fn parseFourDigits(s: []const u8) ?u16 {
    if (s.len != 4) return null;
    var n: u16 = 0;
    for (s) |c| {
        if (!isDecDigit(c)) return null;
        n = n * 10 + (c - '0');
    }
    return n;
}

fn daysInMonth(year: u16, month: u8) u8 {
    return switch (month) {
        1, 3, 5, 7, 8, 10, 12 => 31,
        4, 6, 9, 11 => 30,
        2 => if ((year % 4 == 0 and year % 100 != 0) or year % 400 == 0) 29 else 28,
        else => 0,
    };
}

/// Returns true if `s` is an exact RFC 3339 local date (`YYYY-MM-DD`).
pub fn isValidLocalDate(s: []const u8) bool {
    if (s.len != 10 or s[4] != '-' or s[7] != '-') return false;
    const year = parseFourDigits(s[0..4]) orelse return false;
    const month = parseTwoDigits(s[5..7]) orelse return false;
    const day = parseTwoDigits(s[8..10]) orelse return false;
    if (month < 1 or month > 12) return false;
    return day >= 1 and day <= daysInMonth(year, month);
}

fn isValidLocalTime(s: []const u8) bool {
    if (s.len < 8 or s[2] != ':' or s[5] != ':') return false;
    const hour = parseTwoDigits(s[0..2]) orelse return false;
    const min = parseTwoDigits(s[3..5]) orelse return false;
    const sec = parseTwoDigits(s[6..8]) orelse return false;
    if (hour > 23 or min > 59 or sec > 60) return false;
    if (s.len == 8) return true;
    if (s[8] != '.' or s.len == 9) return false;
    for (s[9..]) |c| if (!isDecDigit(c)) return false;
    return true;
}

fn isValidDateTime(s: []const u8) bool {
    if (isValidLocalDate(s) or isValidLocalTime(s)) return true;
    if (s.len < 19) return false;
    if (!isValidLocalDate(s[0..10])) return false;
    const sep = s[10];
    if (sep != 'T' and sep != 't' and sep != ' ') return false;
    const rest = s[11..];
    if (isValidLocalTime(rest)) return true;
    if (rest.len >= 9 and (rest[rest.len - 1] == 'Z' or rest[rest.len - 1] == 'z')) {
        return isValidLocalTime(rest[0 .. rest.len - 1]);
    }
    if (rest.len >= 14) {
        const off = rest[rest.len - 6 ..];
        if ((off[0] == '+' or off[0] == '-') and off[3] == ':') {
            const oh = parseTwoDigits(off[1..3]) orelse return false;
            const om = parseTwoDigits(off[4..6]) orelse return false;
            if (oh <= 23 and om <= 59) return isValidLocalTime(rest[0 .. rest.len - 6]);
        }
    }
    return false;
}

/// Validates a TOML 1.0 bare scalar token (boolean, integer, float, or RFC 3339 date/time).
pub fn isValidBareScalar(raw: []const u8) bool {
    if (raw.len == 0) return false;
    if (std.mem.eql(u8, raw, "true") or std.mem.eql(u8, raw, "false")) return true;
    if (isValidInt(raw)) return true;
    if (isValidFloat(raw)) return true;
    return isValidDateTime(raw);
}

pub const NodeKind = enum {
    root,
    explicit_table,
    implicit_table,
    dotted_table,
    inline_table,
    array_of_tables,
    value,
};

pub const NsNode = struct {
    kind: NodeKind,
    children: std.StringArrayHashMapUnmanaged(*NsNode) = .empty,
    array_items: std.ArrayList(*NsNode) = .empty,

    pub fn create(a: Allocator, kind: NodeKind) !*NsNode {
        const n = try a.create(NsNode);
        n.* = .{ .kind = kind };
        return n;
    }
};

fn latestArrayTable(node: *NsNode) !*NsNode {
    if (node.array_items.items.len == 0) return error.MalformedToml;
    return node.array_items.items[node.array_items.items.len - 1];
}

/// Opens a `[table]` or `[[array_of_tables]]` header path in the namespace tree, rejecting conflicts.
pub fn openTable(a: Allocator, root: *NsNode, path: []const []const u8, is_array: bool) !*NsNode {
    if (path.len == 0) return error.MalformedToml;
    var cur = root;
    for (path[0 .. path.len - 1]) |seg| {
        if (cur.children.get(seg)) |existing| {
            cur = switch (existing.kind) {
                .explicit_table, .implicit_table, .dotted_table => existing,
                .array_of_tables => try latestArrayTable(existing),
                .inline_table, .value, .root => return error.MalformedToml,
            };
        } else {
            const sub = try NsNode.create(a, .implicit_table);
            try cur.children.put(a, seg, sub);
            cur = sub;
        }
    }
    const last = path[path.len - 1];
    if (is_array) {
        if (cur.children.get(last)) |existing| {
            if (existing.kind != .array_of_tables) return error.MalformedToml;
            const elem = try NsNode.create(a, .explicit_table);
            try existing.array_items.append(a, elem);
            return elem;
        }
        const arr = try NsNode.create(a, .array_of_tables);
        const elem = try NsNode.create(a, .explicit_table);
        try arr.array_items.append(a, elem);
        try cur.children.put(a, last, arr);
        return elem;
    }
    if (cur.children.get(last)) |existing| {
        if (existing.kind != .implicit_table) return error.MalformedToml;
        existing.kind = .explicit_table;
        return existing;
    }
    const tbl = try NsNode.create(a, .explicit_table);
    try cur.children.put(a, last, tbl);
    return tbl;
}

/// Inserts a simple or dotted key into `table`, enforcing scalar/table and duplicate-key rules.
pub fn insertKey(a: Allocator, table: *NsNode, key_path: []const []const u8, val_node: *NsNode) !void {
    if (key_path.len == 0) return error.MalformedToml;
    var cur = table;
    for (key_path[0 .. key_path.len - 1]) |seg| {
        if (cur.children.get(seg)) |existing| {
            if (existing.kind != .dotted_table) return error.MalformedToml;
            cur = existing;
        } else {
            const sub = try NsNode.create(a, .dotted_table);
            try cur.children.put(a, seg, sub);
            cur = sub;
        }
    }
    const last = key_path[key_path.len - 1];
    if (cur.children.contains(last)) return error.MalformedToml;
    try cur.children.put(a, last, val_node);
}
