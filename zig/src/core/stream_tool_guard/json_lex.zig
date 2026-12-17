//! Byte-at-a-time JSON string and number lexers shared by the stream assembler and the schema guard.
const std = @import("std");

pub const LexError = error{ BadEscape, LoneSurrogate, InvalidUtf8, ControlChar, BadNumber };

pub fn isSpace(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

/// What one string byte produced: the closing quote, a raw byte, a decoded escape, or nothing yet.
pub const StrOut = union(enum) { done, raw: u8, char: u21, none };

/// Inside a JSON string: strict UTF-8 (no overlongs or surrogates); `\u` surrogates must come as a pair.
pub const Str = struct {
    esc: enum { none, backslash, hex, want_backslash, want_u } = .none,
    hex_n: u3 = 0,
    hex: u16 = 0,
    high: u16 = 0,
    need: u2 = 0,
    lo: u8 = 0x80,
    hi: u8 = 0xBF,

    pub fn byte(s: *Str, b: u8) LexError!StrOut {
        if (s.need > 0) {
            if (b < s.lo or b > s.hi) return error.InvalidUtf8;
            s.need -= 1;
            s.lo = 0x80;
            s.hi = 0xBF;
            return .{ .raw = b };
        }
        switch (s.esc) {
            .none => return s.plain(b),
            .backslash => {
                s.esc = .none;
                return switch (b) {
                    '"', '\\', '/' => .{ .char = b },
                    'b' => .{ .char = 8 },
                    'f' => .{ .char = 12 },
                    'n' => .{ .char = '\n' },
                    'r' => .{ .char = '\r' },
                    't' => .{ .char = '\t' },
                    'u' => blk: {
                        s.esc = .hex;
                        s.hex_n = 0;
                        s.hex = 0;
                        break :blk .none;
                    },
                    else => error.BadEscape,
                };
            },
            .hex => {
                const d = std.fmt.charToDigit(b, 16) catch return error.BadEscape;
                s.hex = s.hex * 16 + d;
                s.hex_n += 1;
                if (s.hex_n < 4) return .none;
                return s.unit(s.hex);
            },
            .want_backslash => {
                if (b != '\\') return error.LoneSurrogate;
                s.esc = .want_u;
                return .none;
            },
            .want_u => {
                if (b != 'u') return error.LoneSurrogate;
                s.esc = .hex;
                s.hex_n = 0;
                s.hex = 0;
                return .none;
            },
        }
    }

    fn unit(s: *Str, u: u16) LexError!StrOut {
        s.esc = .none;
        if (s.high != 0) {
            if (u < 0xDC00 or u > 0xDFFF) return error.LoneSurrogate;
            const cp = 0x10000 + ((@as(u21, s.high) - 0xD800) << 10) + (u - 0xDC00);
            s.high = 0;
            return .{ .char = cp };
        }
        if (u >= 0xD800 and u <= 0xDBFF) {
            s.high = u;
            s.esc = .want_backslash;
            return .none;
        }
        if (u >= 0xDC00 and u <= 0xDFFF) return error.LoneSurrogate;
        return .{ .char = u };
    }

    fn plain(s: *Str, b: u8) LexError!StrOut {
        switch (b) {
            '"' => return .done,
            '\\' => {
                s.esc = .backslash;
                return .none;
            },
            0...0x1F => return error.ControlChar,
            0x20...0x21, 0x23...0x5B, 0x5D...0x7F => return .{ .raw = b },
            0xC2...0xDF => s.need = 1,
            0xE0 => {
                s.need = 2;
                s.lo = 0xA0;
            },
            0xE1...0xEC, 0xEE...0xEF => s.need = 2,
            0xED => {
                s.need = 2;
                s.hi = 0x9F;
            },
            0xF0 => {
                s.need = 3;
                s.lo = 0x90;
            },
            0xF1...0xF3 => s.need = 3,
            0xF4 => {
                s.need = 3;
                s.hi = 0x8F;
            },
            else => return error.InvalidUtf8,
        }
        return .{ .raw = b };
    }
};

/// Appends a decoded string byte or escape to `out` (UTF-8). Returns true on the closing quote.
pub fn decodeInto(gpa: std.mem.Allocator, out: *std.ArrayList(u8), o: StrOut) error{OutOfMemory}!bool {
    switch (o) {
        .done => return true,
        .none => {},
        .raw => |b| try out.append(gpa, b),
        .char => |cp| {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
            try out.appendSlice(gpa, buf[0..n]);
        },
    }
    return false;
}

/// JSON number grammar `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`, one byte at a time.
pub const Num = struct {
    at: enum { start, minus, zero, int, dot, frac, e, e_sign, exp } = .start,

    /// Returns false when `b` cannot extend the number: the caller ends it (if `complete`) and reprocesses `b`.
    pub fn byte(n: *Num, b: u8) LexError!bool {
        const digit = b >= '0' and b <= '9';
        switch (n.at) {
            .start => n.at = if (b == '-') .minus else return n.byteAfterSign(b),
            .minus => return n.byteAfterSign(b),
            .zero => {
                if (digit) return error.BadNumber;
                n.at = if (b == '.') .dot else if (b == 'e' or b == 'E') .e else return false;
            },
            .int => {
                if (digit) return true;
                n.at = if (b == '.') .dot else if (b == 'e' or b == 'E') .e else return false;
            },
            .dot => n.at = if (digit) .frac else return error.BadNumber,
            .frac => n.at = if (b == 'e' or b == 'E') .e else if (digit) .frac else return false,
            .e => n.at = if (b == '+' or b == '-') .e_sign else if (digit) .exp else return error.BadNumber,
            .e_sign => n.at = if (digit) .exp else return error.BadNumber,
            .exp => if (!digit) return false,
        }
        return true;
    }

    fn byteAfterSign(n: *Num, b: u8) LexError!bool {
        n.at = if (b == '0') .zero else if (b >= '1' and b <= '9') .int else return error.BadNumber;
        return true;
    }

    pub fn complete(n: Num) bool {
        return switch (n.at) {
            .zero, .int, .frac, .exp => true,
            else => false,
        };
    }
};

/// Exact decimal for exponent magnitudes up to 10^15; larger exponents are explicitly unsupported.
pub const Decimal = struct {
    neg: bool,
    mantissa: []const u8,
    first: usize,
    last: usize,
    exp10: i128,
    supported: bool = true,

    pub fn parse(lex: []const u8) Decimal {
        var i: usize = 0;
        const neg = lex.len > 0 and lex[0] == '-';
        if (neg) i = 1;
        const m0 = i;
        while (i < lex.len and lex[i] != 'e' and lex[i] != 'E') i += 1;
        const mantissa = lex[m0..i];
        var exp: i64 = 0;
        var supported = true;
        if (i < lex.len) {
            i += 1;
            var sign: i64 = 1;
            if (lex[i] == '+' or lex[i] == '-') {
                if (lex[i] == '-') sign = -1;
                i += 1;
            }
            while (i < lex.len) : (i += 1) {
                const next = exp * 10 + (lex[i] - '0');
                if (next > 1_000_000_000_000_000) supported = false;
                exp = @min(next, 1_000_000_000_000_000);
            }
            exp *= sign;
        }
        const int_len: i128 = @intCast(std.mem.indexOfScalar(u8, mantissa, '.') orelse mantissa.len);
        var d = Decimal{ .neg = neg, .mantissa = mantissa, .first = 0, .last = 0, .exp10 = 0 };
        var pos: i128 = 0;
        var seen = false;
        for (mantissa, 0..) |c, j| {
            if (c == '.') continue;
            if (c != '0') {
                if (!seen) d.first = j;
                seen = true;
                d.last = j;
                d.exp10 = int_len - 1 - pos + exp;
            }
            pos += 1;
        }
        if (!seen) d = .{ .neg = false, .mantissa = mantissa[0..0], .first = 0, .last = 0, .exp10 = 0 };
        d.supported = supported;
        return d;
    }

    pub fn isZero(d: Decimal) bool {
        return d.mantissa.len == 0;
    }

    /// True when the value is a whole number, whatever its spelling (`2`, `2.0`, `2e0`, `0.2e1`).
    pub fn integral(d: Decimal) bool {
        return d.supported and (d.isZero() or d.exp10 >= 0);
    }

    pub fn eql(a: Decimal, b: Decimal) bool {
        if (!a.supported or !b.supported) return false;
        if (a.isZero() or b.isZero()) return a.isZero() and b.isZero();
        if (a.neg != b.neg or a.exp10 != b.exp10) return false;
        var i = a.first;
        var j = b.first;
        while (true) {
            while (a.mantissa[i] == '.') i += 1;
            while (b.mantissa[j] == '.') j += 1;
            if (a.mantissa[i] != b.mantissa[j]) return false;
            if (i == a.last or j == b.last) return i == a.last and j == b.last;
            i += 1;
            j += 1;
        }
    }
};

test "decimal spelling does not change value" {
    const P = Decimal.parse;
    try std.testing.expect(P("2").eql(P("2.0")));
    try std.testing.expect(P("2e0").eql(P("0.2e1")));
    try std.testing.expect(P("-0").eql(P("0.000e9")));
    try std.testing.expect(!P("2").eql(P("-2")));
    try std.testing.expect(!P("10").eql(P("1")));
    try std.testing.expect(!P("1").eql(P("11")) and !P("11").eql(P("1")));
    try std.testing.expect(P("1.5").eql(P("15e-1")));
    try std.testing.expect(P("120").integral() and P("1.20e1").integral() and !P("1.25e1").integral());
}
