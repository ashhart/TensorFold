//! Canonical JSON, strict admission and hashing for v0 session receipts.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const domain = "tensorfold-session-receipt-v0";
pub const sign_prefix = "tensorfold-session-receipt-v0\n";

pub const ParseError = error{
    InvalidJson,
    DuplicateJsonKey,
    NonFiniteNumber,
    OutOfMemory,
};

pub const ParseOutcome = union(enum) {
    ok: std.json.Parsed(std.json.Value),
    fail: []const u8,
};

/// Maximum container nesting depth admitted in a chain document and canonicalised value.
pub const max_nesting_depth: usize = 256;

pub const CanonError = Allocator.Error || error{
    NestingTooDeep,
    InvalidFloat,
    InvalidUtf8,
};

fn strLessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

pub fn isIntLexeme(s: []const u8) bool {
    return std.mem.indexOfAny(u8, s, ".eE") == null;
}

pub fn isIntValue(v: std.json.Value) bool {
    return v == .number_string and isIntLexeme(v.number_string);
}

pub fn isNumberValue(v: std.json.Value) bool {
    if (isIntValue(v)) return true;
    if (v != .number_string) return false;
    const f = std.fmt.parseFloat(f64, v.number_string) catch return false;
    return std.math.isFinite(f);
}

const Problem = union(enum) {
    ok,
    non_finite: []const u8,
    too_deep,
};

fn findProblem(v: std.json.Value, depth: usize) Problem {
    if (depth > max_nesting_depth) return .too_deep;
    switch (v) {
        .number_string => |s| {
            if (isIntLexeme(s)) return .ok;
            const f = std.fmt.parseFloat(f64, s) catch return .{ .non_finite = s };
            if (!std.math.isFinite(f)) return .{ .non_finite = s };
            return .ok;
        },
        .array => |arr| {
            for (arr.items) |item| {
                switch (findProblem(item, depth + 1)) {
                    .ok => {},
                    .non_finite => |bad| return .{ .non_finite = bad },
                    .too_deep => return .too_deep,
                }
            }
            return .ok;
        },
        .object => |obj| {
            var it = obj.iterator();
            while (it.next()) |entry| {
                switch (findProblem(entry.value_ptr.*, depth + 1)) {
                    .ok => {},
                    .non_finite => |bad| return .{ .non_finite = bad },
                    .too_deep => return .too_deep,
                }
            }
            return .ok;
        },
        else => return .ok,
    }
}

/// Raw-byte scan: true when container nesting outside strings exceeds max_nesting_depth.
fn exceedsNestingLimit(bytes: []const u8) bool {
    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    for (bytes) |ch| {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
        } else switch (ch) {
            '"' => in_string = true,
            '[', '{' => {
                depth += 1;
                if (depth > max_nesting_depth) return true;
            },
            ']', '}' => if (depth > 0) {
                depth -= 1;
            },
            else => {},
        }
    }
    return false;
}

/// Strictly parses: refuses duplicate keys, NaN/Infinity, non-finite floats and deep nesting.
pub fn parseDocument(gpa: Allocator, bytes: []const u8) ParseError!std.json.Parsed(std.json.Value) {
    const outcome = try parseForVerify(gpa, bytes);
    return switch (outcome) {
        .ok => |parsed| parsed,
        .fail => |detail| if (std.mem.startsWith(u8, detail, "duplicate")) error.DuplicateJsonKey else if (std.mem.startsWith(u8, detail, "non-finite")) error.NonFiniteNumber else error.InvalidJson,
    };
}

/// Parses a document for verification, mapping parse failure to the stdlib checker's detail text.
pub fn parseForVerify(a: Allocator, bytes: []const u8) Allocator.Error!ParseOutcome {
    if (exceedsNestingLimit(bytes)) return .{ .fail = "JSON nesting too deep" };
    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{ .parse_numbers = false }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateField => return .{ .fail = "duplicate JSON key" },
        else => return .{ .fail = "invalid JSON" },
    };
    switch (findProblem(parsed.value, 0)) {
        .ok => return .{ .ok = parsed },
        .too_deep => {
            var owned = parsed;
            owned.deinit();
            return .{ .fail = "JSON nesting too deep" };
        },
        .non_finite => |bad| {
            var owned = parsed;
            owned.deinit();
            return .{ .fail = try std.fmt.allocPrint(a, "non-finite JSON number {s}", .{bad}) };
        },
    }
}

pub fn appendPythonFloatRepr(gpa: Allocator, out: *std.ArrayList(u8), value: f64) CanonError!void {
    var buf: [400]u8 = undefined;
    const sci = std.fmt.float.render(&buf, value, .{ .mode = .scientific }) catch return error.InvalidFloat;
    var rest = sci;
    var negative = false;
    if (rest.len > 0 and rest[0] == '-') {
        negative = true;
        rest = rest[1..];
    }
    const e_idx = std.mem.indexOfScalar(u8, rest, 'e') orelse return error.InvalidFloat;
    const mantissa = rest[0..e_idx];
    const exp = std.fmt.parseInt(i32, rest[e_idx + 1 ..], 10) catch return error.InvalidFloat;

    var digits_buf: [64]u8 = undefined;
    var digits_len: usize = 0;
    for (mantissa) |ch| {
        if (ch == '.') continue;
        if (digits_len >= digits_buf.len) return error.InvalidFloat;
        digits_buf[digits_len] = ch;
        digits_len += 1;
    }
    const digits = digits_buf[0..digits_len];

    if (digits_len == 0) return error.InvalidFloat;
    var all_zero = true;
    for (digits) |ch| {
        if (ch != '0') {
            all_zero = false;
            break;
        }
    }
    if (negative) try out.append(gpa, '-');
    if (all_zero) {
        try out.appendSlice(gpa, "0.0");
        return;
    }

    const decpt: i32 = exp + 1;
    const len_i: i32 = @intCast(digits.len);
    if (decpt <= -4 or decpt > 16) {
        try out.append(gpa, digits[0]);
        if (digits.len > 1) {
            try out.append(gpa, '.');
            try out.appendSlice(gpa, digits[1..]);
        }
        try out.append(gpa, 'e');
        var e = decpt - 1;
        if (e < 0) {
            try out.append(gpa, '-');
            e = -e;
        } else {
            try out.append(gpa, '+');
        }
        if (e < 10) try out.append(gpa, '0');
        try out.print(gpa, "{d}", .{e});
    } else if (decpt <= 0) {
        try out.appendSlice(gpa, "0.");
        var z: i32 = 0;
        while (z < -decpt) : (z += 1) try out.append(gpa, '0');
        try out.appendSlice(gpa, digits);
    } else if (decpt >= len_i) {
        try out.appendSlice(gpa, digits);
        var z: i32 = len_i;
        while (z < decpt) : (z += 1) try out.append(gpa, '0');
        try out.appendSlice(gpa, ".0");
    } else {
        const cut: usize = @intCast(decpt);
        try out.appendSlice(gpa, digits[0..cut]);
        try out.append(gpa, '.');
        try out.appendSlice(gpa, digits[cut..]);
    }
}

fn appendJsonString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) CanonError!void {
    try out.append(gpa, '"');
    var i: usize = 0;
    while (i < s.len) {
        const ch = s[i];
        if (ch < 0x80) {
            switch (ch) {
                '"' => try out.appendSlice(gpa, "\\\""),
                '\\' => try out.appendSlice(gpa, "\\\\"),
                0x08 => try out.appendSlice(gpa, "\\b"),
                0x0c => try out.appendSlice(gpa, "\\f"),
                '\n' => try out.appendSlice(gpa, "\\n"),
                '\r' => try out.appendSlice(gpa, "\\r"),
                '\t' => try out.appendSlice(gpa, "\\t"),
                else => if (ch < 0x20 or ch >= 0x7f) {
                    try out.print(gpa, "\\u{x:0>4}", .{ch});
                } else try out.append(gpa, ch),
            }
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(ch) catch return error.InvalidUtf8;
            const cp = std.unicode.utf8Decode(s[i .. i + seq_len]) catch return error.InvalidUtf8;
            if (cp <= 0xffff) {
                try out.print(gpa, "\\u{x:0>4}", .{cp});
            } else {
                const v = cp - 0x10000;
                const hi: u16 = @intCast(0xd800 + (v >> 10));
                const lo: u16 = @intCast(0xdc00 + (v & 0x3ff));
                try out.print(gpa, "\\u{x:0>4}\\u{x:0>4}", .{ hi, lo });
            }
            i += seq_len;
        }
    }
    try out.append(gpa, '"');
}

fn appendCanonicalNumber(gpa: Allocator, out: *std.ArrayList(u8), lexeme: []const u8) CanonError!void {
    if (isIntLexeme(lexeme)) {
        if (std.mem.eql(u8, lexeme, "-0")) {
            try out.append(gpa, '0');
        } else {
            try out.appendSlice(gpa, lexeme);
        }
    } else {
        const f = std.fmt.parseFloat(f64, lexeme) catch return error.InvalidFloat;
        try appendPythonFloatRepr(gpa, out, f);
    }
}

fn appendCanonicalValue(gpa: Allocator, out: *std.ArrayList(u8), value: std.json.Value, skip_receipt_fields: bool, depth: usize) CanonError!void {
    if (depth > max_nesting_depth) return error.NestingTooDeep;
    switch (value) {
        .null => try out.appendSlice(gpa, "null"),
        .bool => |b| try out.appendSlice(gpa, if (b) "true" else "false"),
        .integer => |i| try out.print(gpa, "{d}", .{i}),
        .float => |f| try appendPythonFloatRepr(gpa, out, f),
        .number_string => |s| try appendCanonicalNumber(gpa, out, s),
        .string => |s| try appendJsonString(gpa, out, s),
        .array => |arr| {
            try out.append(gpa, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(gpa, ',');
                try appendCanonicalValue(gpa, out, item, false, depth + 1);
            }
            try out.append(gpa, ']');
        },
        .object => |obj| {
            try out.append(gpa, '{');
            var keys: std.ArrayList([]const u8) = .empty;
            defer keys.deinit(gpa);
            var it = obj.iterator();
            while (it.next()) |entry| {
                const k = entry.key_ptr.*;
                if (skip_receipt_fields and (std.mem.eql(u8, k, "notes") or std.mem.eql(u8, k, "signature"))) continue;
                try keys.append(gpa, k);
            }
            std.mem.sort([]const u8, keys.items, {}, strLessThan);
            for (keys.items, 0..) |k, idx| {
                if (idx > 0) try out.append(gpa, ',');
                try appendJsonString(gpa, out, k);
                try out.append(gpa, ':');
                const v = obj.get(k).?;
                try appendCanonicalValue(gpa, out, v, false, depth + 1);
            }
            try out.append(gpa, '}');
        },
    }
}

/// Canonical JSON bytes: sorted keys, compact separators, ASCII escaping, Python float repr.
pub fn canonicalJson(gpa: Allocator, value: std.json.Value) CanonError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try appendCanonicalValue(gpa, &out, value, false, 0);
    return out.toOwnedSlice(gpa);
}

fn sha256Hex(gpa: Allocator, bytes: []const u8) Allocator.Error![]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    return gpa.dupe(u8, &hex);
}

pub fn sha256Canonical(gpa: Allocator, value: std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try appendCanonicalValue(gpa, &out, value, false, 0);
    return sha256Hex(gpa, out.items);
}

/// sha256(canonical_json(turn minus "notes" and "signature")) as lowercase hex.
pub fn receiptSha256(gpa: Allocator, turn: std.json.Value) CanonError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try appendCanonicalValue(gpa, &out, turn, true, 0);
    return sha256Hex(gpa, out.items);
}

pub fn tokenSha256(gpa: Allocator, tokens: []const std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.append(gpa, '[');
    for (tokens, 0..) |tok, idx| {
        if (idx > 0) try out.append(gpa, ',');
        const lex = tok.number_string;
        if (std.mem.eql(u8, lex, "-0")) try out.append(gpa, '0') else try out.appendSlice(gpa, lex);
    }
    try out.append(gpa, ']');
    return sha256Hex(gpa, out.items);
}
