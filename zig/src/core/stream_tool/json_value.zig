//! Byte-at-a-time JSON value checker: finds where one value ends without buffering it, refusing deep nesting.

const std = @import("std");

/// Deepest object/array nesting accepted inside streamed tool arguments.
pub const max_depth = 64;
const max_scalar = 40;

pub const Step = enum {
    /// The byte belongs to the value, which continues.
    more,
    /// The byte completed the value.
    done,
    /// The value (a top-level number or literal) ended just before this byte, which is not part of it.
    done_before,
    bad,
};

const State = enum {
    value,
    value_or_close,
    key_or_close,
    key,
    colon,
    after,
    string,
    escape,
    hex,
    scalar,
    finished,
};

pub const Scanner = struct {
    objects: u64 = 0,
    depth: u8 = 0,
    state: State = .value,
    in_key: bool = false,
    hex_left: u8 = 0,
    scalar: [max_scalar]u8 = undefined,
    scalar_len: u8 = 0,

    pub fn step(self: *Scanner, b: u8) Step {
        switch (self.state) {
            .value, .value_or_close => {
                if (isSpace(b)) return .more;
                if (b == ']' and self.state == .value_or_close) return self.close();
                return self.open(b);
            },
            .key_or_close, .key => {
                if (isSpace(b)) return .more;
                if (b == '}' and self.state == .key_or_close) return self.close();
                if (b != '"') return .bad;
                self.in_key = true;
                self.state = .string;
                return .more;
            },
            .colon => {
                if (isSpace(b)) return .more;
                if (b != ':') return .bad;
                self.state = .value;
                return .more;
            },
            .after => {
                if (isSpace(b)) return .more;
                const in_object = self.topIsObject();
                if (b == ',') {
                    self.state = if (in_object) .key else .value;
                    return .more;
                }
                const closer: u8 = if (in_object) '}' else ']';
                return if (b == closer) self.close() else .bad;
            },
            .string => {
                if (b == '"') {
                    if (!self.in_key) return self.valueEnd();
                    self.in_key = false;
                    self.state = .colon;
                } else if (b == '\\') {
                    self.state = .escape;
                } else if (b < 0x20) {
                    return .bad;
                }
                return .more;
            },
            .escape => {
                switch (b) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => self.state = .string,
                    'u' => {
                        self.state = .hex;
                        self.hex_left = 4;
                    },
                    else => return .bad,
                }
                return .more;
            },
            .hex => {
                if (!hex_table[b]) return .bad;
                self.hex_left -= 1;
                if (self.hex_left == 0) self.state = .string;
                return .more;
            },
            .scalar => {
                if (isScalarByte(b)) {
                    if (self.scalar_len == max_scalar) return .bad;
                    self.scalar[self.scalar_len] = b;
                    self.scalar_len += 1;
                    return .more;
                }
                if (!validScalar(self.scalar[0..self.scalar_len])) return .bad;
                if (self.depth == 0) {
                    self.state = .finished;
                    return .done_before;
                }
                self.state = .after;
                return self.step(b);
            },
            .finished => return .bad,
        }
    }

    /// End of input for a top-level number or literal that no delimiter followed.
    pub fn finishScalar(self: *Scanner) bool {
        if (self.state != .scalar or self.depth != 0) return false;
        if (!validScalar(self.scalar[0..self.scalar_len])) return false;
        self.state = .finished;
        return true;
    }

    fn open(self: *Scanner, b: u8) Step {
        switch (b) {
            '{', '[' => {
                if (self.depth == max_depth) return .bad;
                const bit = @as(u64, 1) << @intCast(self.depth);
                if (b == '{') self.objects |= bit else self.objects &= ~bit;
                self.depth += 1;
                self.state = if (b == '{') .key_or_close else .value_or_close;
            },
            '"' => {
                self.in_key = false;
                self.state = .string;
            },
            '-', '0'...'9', 't', 'f', 'n' => {
                self.scalar[0] = b;
                self.scalar_len = 1;
                self.state = .scalar;
            },
            else => return .bad,
        }
        return .more;
    }

    fn close(self: *Scanner) Step {
        self.depth -= 1;
        return self.valueEnd();
    }

    fn valueEnd(self: *Scanner) Step {
        if (self.depth == 0) {
            self.state = .finished;
            return .done;
        }
        self.state = .after;
        return .more;
    }

    fn topIsObject(self: *const Scanner) bool {
        return (self.objects >> @intCast(self.depth - 1)) & 1 == 1;
    }
};

const space_table: [256]bool = blk: {
    var tbl: [256]bool = @splat(false);
    tbl[' '] = true;
    tbl['\t'] = true;
    tbl['\n'] = true;
    tbl['\r'] = true;
    break :blk tbl;
};

const scalar_table: [256]bool = blk: {
    var tbl: [256]bool = @splat(false);
    for ('0'..'9' + 1) |c| tbl[c] = true;
    for ('a'..'z' + 1) |c| tbl[c] = true;
    for ('A'..'Z' + 1) |c| tbl[c] = true;
    tbl['+'] = true;
    tbl['-'] = true;
    tbl['.'] = true;
    break :blk tbl;
};

const hex_table: [256]bool = blk: {
    var tbl: [256]bool = @splat(false);
    for ('0'..'9' + 1) |c| tbl[c] = true;
    for ('a'..'f' + 1) |c| tbl[c] = true;
    for ('A'..'F' + 1) |c| tbl[c] = true;
    break :blk tbl;
};

pub fn isSpace(b: u8) bool {
    return space_table[b];
}

fn isScalarByte(b: u8) bool {
    return scalar_table[b];
}

fn validScalar(s: []const u8) bool {
    if (s.len == 0) return false;
    switch (s[0]) {
        't' => return std.mem.eql(u8, s, "true"),
        'f' => return std.mem.eql(u8, s, "false"),
        'n' => return std.mem.eql(u8, s, "null"),
        else => {},
    }
    var i: usize = 0;
    if (i < s.len and s[i] == '-') i += 1;
    if (i == s.len) return false;
    if (s[i] == '0') {
        i += 1;
    } else if (std.ascii.isDigit(s[i])) {
        i = digits(s, i);
    } else return false;
    if (i < s.len and s[i] == '.') {
        const start = i + 1;
        i = digits(s, start);
        if (i == start) return false;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        const start = i;
        i = digits(s, start);
        if (i == start) return false;
    }
    return i == s.len;
}

fn digits(s: []const u8, from: usize) usize {
    var i = from;
    while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    return i;
}

fn scanAll(text: []const u8) struct { step: Step, used: usize } {
    var s: Scanner = .{};
    for (text, 0..) |b, i| {
        const r = s.step(b);
        if (r != .more) return .{ .step = r, .used = i + @intFromBool(r == .done) };
    }
    return .{ .step = .more, .used = text.len };
}

test "scanner finds the end of nested values and ignores brackets inside strings" {
    const doc = "{\"a\": [1, -2.5e+3, {\"b\": \"x}]\\\"\\u00e9\"}], \"c\": null} tail";
    const r = scanAll(doc);
    try std.testing.expectEqual(Step.done, r.step);
    try std.testing.expectEqualStrings(" tail", doc[r.used..]);
    try std.testing.expectEqual(Step.done_before, scanAll("123 ").step);
    try std.testing.expectEqual(Step.done, scanAll("\"s\"").step);
}

test "scanner refuses malformed JSON and nesting past max_depth" {
    const bad = [_][]const u8{
        "{a",      "[1,]",     "{\"a\" 1}", "tru ",      "01 ",
        "\"\\x\"", "\"\\u12g", "[1 2]",     "{\"a\":1]", "-. ",
    };
    for (bad) |text| try std.testing.expectEqual(Step.bad, scanAll(text).step);
    const deep: [max_depth + 1]u8 = @splat('[');
    try std.testing.expectEqual(Step.bad, scanAll(&deep).step);
    const ok: [max_depth]u8 = @splat('[');
    try std.testing.expectEqual(Step.more, scanAll(&ok).step);
    var s: Scanner = .{};
    for ("2.5") |b| _ = s.step(b);
    try std.testing.expect(s.finishScalar());
}

test "scanner lookup tables match scalar classifiers across all 256 byte values" {
    for (0..256) |v| {
        const b: u8 = @intCast(v);
        try std.testing.expectEqual(b == ' ' or b == '\t' or b == '\n' or b == '\r', isSpace(b));
        try std.testing.expectEqual(std.ascii.isAlphanumeric(b) or b == '+' or b == '-' or b == '.', isScalarByte(b));
        try std.testing.expectEqual(std.ascii.isHex(b), hex_table[b]);
    }
    try std.testing.expect(validScalar("true") and validScalar("false") and validScalar("null"));
    try std.testing.expect(!validScalar("") and !validScalar("tru") and !validScalar("00") and !validScalar("1e"));
    try std.testing.expect(validScalar("0") and validScalar("-0.25e+12"));
}
