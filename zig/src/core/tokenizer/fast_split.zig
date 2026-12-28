//! Extensible streaming pre-tokenizer scanners; currently implements o200k / Inkling-2 Split bit-identically.
const std = @import("std");
const unicode = @import("unicode.zig");
const regex = @import("regex.zig");

/// Supported fast pre-tokenizer regex families.
pub const Kind = enum { o200k };

/// The exact Split regex used by Inkling 2 Mini and o200k checkpoints.
pub const o200k_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?" ++
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?" ++
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Returns the matching fast scanner kind if `pattern` has an exact verified fast implementation.
pub fn detect(pattern: []const u8) ?Kind {
    if (std.mem.eql(u8, pattern, o200k_pattern)) return .o200k;
    return null;
}

const Flags = packed struct(u8) {
    letter: bool = false,
    number: bool = false,
    space: bool = false,
    head: bool = false, // Lu, Lt, Lm, Lo, M
    tail: bool = false, // Ll, Lm, Lo, M
    newline: bool = false, // \r or \n
    _pad: u2 = 0,
};

const AsciiClass = enum(u8) { lower, upper, digit, space, hws, newline, punct };

const ascii_class: [128]AsciiClass = blk: {
    var tbl: [128]AsciiClass = undefined;
    for (0..128) |b| {
        tbl[b] = if (b >= 'a' and b <= 'z')
            .lower
        else if (b >= 'A' and b <= 'Z')
            .upper
        else if (b >= '0' and b <= '9')
            .digit
        else if (b == ' ')
            .space
        else if (b == '\r' or b == '\n')
            .newline
        else if (b >= 9 and b <= 13)
            .hws
        else
            .punct;
    }
    break :blk tbl;
};

const ascii_table: [128]Flags = blk: {
    var tbl: [128]Flags = undefined;
    for (0..128) |b| {
        const is_upper = b >= 'A' and b <= 'Z';
        const is_lower = b >= 'a' and b <= 'z';
        const is_num = b >= '0' and b <= '9';
        const is_sp = (b >= 9 and b <= 13) or b == ' ';
        tbl[b] = .{
            .letter = is_upper or is_lower,
            .number = is_num,
            .space = is_sp,
            .head = is_upper,
            .tail = is_lower,
            .newline = b == '\r' or b == '\n',
        };
    }
    break :blk tbl;
};

const CharInfo = struct { len: usize, cp: u21, f: Flags };

inline fn classify(s: []const u8, i: usize) CharInfo {
    const b = s[i];
    if (b < 0x80) return .{ .len = 1, .cp = b, .f = ascii_table[b] };
    const d = unicode.decodeAt(s, i);
    const cat = unicode.category(d.cp);
    const m = unicode.bit(cat);
    return .{
        .len = d.len,
        .cp = d.cp,
        .f = .{
            .letter = (m & unicode.letter) != 0,
            .number = (m & unicode.number) != 0,
            .space = unicode.isSpace(d.cp),
            .head = (m & (unicode.bit(.Lu) | unicode.bit(.Lt) | unicode.bit(.Lm) | unicode.bit(.Lo) | unicode.mark)) != 0,
            .tail = (m & (unicode.bit(.Ll) | unicode.bit(.Lm) | unicode.bit(.Lo) | unicode.mark)) != 0,
        },
    };
}

inline fn isAsciiLower(b: u8) bool {
    return (b -% 'a') < 26;
}

inline fn isAsciiUpper(b: u8) bool {
    return (b -% 'A') < 26;
}

inline fn isAsciiDigit(b: u8) bool {
    return (b -% '0') < 10;
}

/// Case-insensitive `(?i:'s|'t|'re|'ve|'m|'ll|'d)?` matching regex.zig (`unicode.asciiCaseVariants`).
inline fn matchContraction(s: []const u8, at: usize) usize {
    if (at + 1 >= s.len or s[at] != '\'') return 0;
    const b = s[at + 1];
    if (b < 0x80) {
        const bl = b | 0x20;
        if (bl == 's' or bl == 't' or bl == 'm' or bl == 'd') return 2;
        if (at + 2 < s.len) {
            const cl = s[at + 2] | 0x20;
            if ((bl == 'r' and cl == 'e') or (bl == 'v' and cl == 'e') or (bl == 'l' and cl == 'l')) return 3;
        }
        return 0;
    }
    const d = unicode.decodeAt(s, at + 1);
    return if (d.cp == 0x017F) 1 + d.len else 0;
}

const WordMatch = struct { branch1: ?usize = null, branch2: ?usize = null };

/// Single-pass UTF-8 matcher for Branch 1 (`head* tail+`) and Branch 2 (`head+ tail*`) starting at `p1`.
fn scanWordAt(s: []const u8, p1: usize) WordMatch {
    var i = p1;
    var had_head = false;
    var last_tail_end: ?usize = null;
    while (i < s.len) {
        const ch = classify(s, i);
        if (!ch.f.head) {
            if (ch.f.tail) {
                var end = i + ch.len;
                while (end < s.len) {
                    const t = classify(s, end);
                    if (!t.f.tail) break;
                    end += t.len;
                }
                return .{ .branch1 = end + matchContraction(s, end) };
            }
            break;
        }
        had_head = true;
        i += ch.len;
        if (ch.f.tail) last_tail_end = i;
    }
    if (last_tail_end) |lt_end| return .{ .branch1 = lt_end + matchContraction(s, lt_end) };
    if (had_head) return .{ .branch2 = i + matchContraction(s, i) };
    return .{};
}

/// Next match span `[start, end]` starting at `pos.*` for `kind`, advancing `pos.*` to `end`; null at EOF.
pub fn next(kind: Kind, s: []const u8, pos: *usize) ?[2]usize {
    return switch (kind) {
        .o200k => nextO200k(s, pos),
    };
}

inline fn scanTailFrom(s: []const u8, start_i: usize) usize {
    var i = start_i;
    while (i < s.len and isAsciiLower(s[i])) : (i += 1) {}
    if (i < s.len and s[i] >= 0x80) {
        while (i < s.len) {
            const ch = classify(s, i);
            if (!ch.f.tail) break;
            i += ch.len;
        }
    }
    return i + matchContraction(s, i);
}

inline fn scanPunctFrom(s: []const u8, start_i: usize) usize {
    var i = start_i;
    while (i < s.len and s[i] < 0x80 and ascii_class[s[i]] == .punct) : (i += 1) {}
    if (i < s.len and s[i] >= 0x80) {
        while (i < s.len) {
            const ch = classify(s, i);
            if (ch.f.space or ch.f.letter or ch.f.number) break;
            i += ch.len;
        }
    }
    while (i < s.len and (s[i] == '\r' or s[i] == '\n' or s[i] == '/')) : (i += 1) {}
    return i;
}

inline fn scanSpace(s: []const u8, start: usize) usize {
    var end = start + 1;
    var last_rn_end: ?usize = if (s[start] == '\r' or s[start] == '\n') end else null;
    var prev_start = start;
    if (last_rn_end == null) {
        while (end < s.len and s[end] == ' ') : (end += 1) {}
        if (end > start + 1) prev_start = end - 1;
    }
    while (end < s.len) {
        const b = s[end];
        if (b < 0x80) {
            const k = ascii_class[b];
            if (k == .space or k == .hws) {
                prev_start = end;
                end += 1;
            } else if (k == .newline) {
                prev_start = end;
                end += 1;
                last_rn_end = end;
            } else break;
        } else {
            const ch = classify(s, end);
            if (!ch.f.space) break;
            prev_start = end;
            end += ch.len;
            if (ch.f.newline) last_rn_end = end;
        }
    }
    if (last_rn_end) |rn| return rn;
    return if (end < s.len and prev_start > start) prev_start else end;
}

inline fn scanUpperAscii(s: []const u8, start: usize, word_start: usize, pos: *usize) ?[2]usize {
    var i = word_start + 1;
    while (i < s.len and isAsciiUpper(s[i])) : (i += 1) {}
    if (i < s.len and s[i] >= 0x80) return nextO200kUtf8(s, pos);
    const end = scanTailFrom(s, i);
    pos.* = end;
    return .{ start, end };
}

fn nextO200k(s: []const u8, pos: *usize) ?[2]usize {
    const start = pos.*;
    if (start >= s.len) return null;
    const b0 = s[start];
    if (b0 >= 0x80) return nextO200kUtf8(s, pos);
    switch (ascii_class[b0]) {
        .lower => {
            const end = scanTailFrom(s, start + 1);
            pos.* = end;
            return .{ start, end };
        },
        .upper => return scanUpperAscii(s, start, start, pos),
        .digit => {
            var end = start + 1;
            if (end < s.len) {
                if (s[end] < 0x80) {
                    if (isAsciiDigit(s[end])) {
                        end += 1;
                        if (end < s.len) {
                            if (s[end] < 0x80) {
                                if (isAsciiDigit(s[end])) end += 1;
                            } else {
                                const ch = classify(s, end);
                                if (ch.f.number) end += ch.len;
                            }
                        }
                    }
                } else {
                    const ch1 = classify(s, end);
                    if (ch1.f.number) {
                        end += ch1.len;
                        if (end < s.len) {
                            const ch2 = classify(s, end);
                            if (ch2.f.number) end += ch2.len;
                        }
                    }
                }
            }
            pos.* = end;
            return .{ start, end };
        },
        .newline => {
            const end = scanSpace(s, start);
            pos.* = end;
            return .{ start, end };
        },
        .space => {
            if (start + 1 >= s.len) {
                pos.* = start + 1;
                return .{ start, start + 1 };
            }
            const b1 = s[start + 1];
            if (b1 >= 0x80) return nextO200kUtf8(s, pos);
            switch (ascii_class[b1]) {
                .lower => {
                    const end = scanTailFrom(s, start + 2);
                    pos.* = end;
                    return .{ start, end };
                },
                .upper => return scanUpperAscii(s, start, start + 1, pos),
                .punct => {
                    const end = scanPunctFrom(s, start + 2);
                    pos.* = end;
                    return .{ start, end };
                },
                .digit => {
                    pos.* = start + 1;
                    return .{ start, start + 1 };
                },
                .space, .hws, .newline => {
                    const end = scanSpace(s, start);
                    pos.* = end;
                    return .{ start, end };
                },
            }
        },
        .hws => {
            if (start + 1 >= s.len) {
                pos.* = start + 1;
                return .{ start, start + 1 };
            }
            const b1 = s[start + 1];
            if (b1 >= 0x80) return nextO200kUtf8(s, pos);
            switch (ascii_class[b1]) {
                .lower => {
                    const end = scanTailFrom(s, start + 2);
                    pos.* = end;
                    return .{ start, end };
                },
                .upper => return scanUpperAscii(s, start, start + 1, pos),
                .digit, .punct => {
                    pos.* = start + 1;
                    return .{ start, start + 1 };
                },
                .space, .hws, .newline => {
                    const end = scanSpace(s, start);
                    pos.* = end;
                    return .{ start, end };
                },
            }
        },
        .punct => {
            if (start + 1 < s.len) {
                const b1 = s[start + 1];
                if (b1 >= 0x80) return nextO200kUtf8(s, pos);
                if (ascii_class[b1] == .lower) {
                    const end = scanTailFrom(s, start + 2);
                    pos.* = end;
                    return .{ start, end };
                }
                if (ascii_class[b1] == .upper) return scanUpperAscii(s, start, start + 1, pos);
            }
            const end = scanPunctFrom(s, start + 1);
            pos.* = end;
            return .{ start, end };
        },
    }
}

fn nextO200kUtf8(s: []const u8, pos: *usize) ?[2]usize {
    const start = pos.*;
    if (start >= s.len) return null;
    const ch0 = classify(s, start);

    // Branches 1 and 2: letters/marks with optional non-letter/number/newline prefix and contraction.
    const can_prefix = !ch0.f.newline and !ch0.f.letter and !ch0.f.number;
    if (can_prefix) {
        const pref = if (start + ch0.len < s.len) scanWordAt(s, start + ch0.len) else WordMatch{};
        if (pref.branch1) |end| {
            pos.* = end;
            return .{ start, end };
        }
        if (ch0.f.head or ch0.f.tail) {
            const bare = scanWordAt(s, start);
            if (bare.branch1) |end| {
                pos.* = end;
                return .{ start, end };
            }
            if (pref.branch2) |end| {
                pos.* = end;
                return .{ start, end };
            }
            if (bare.branch2) |end| {
                pos.* = end;
                return .{ start, end };
            }
        } else if (pref.branch2) |end| {
            pos.* = end;
            return .{ start, end };
        }
    } else if (ch0.f.head or ch0.f.tail) {
        const bare = scanWordAt(s, start);
        if (bare.branch1 orelse bare.branch2) |end| {
            pos.* = end;
            return .{ start, end };
        }
    }

    // Branch 3: `\p{N}{1,3}`.
    if (ch0.f.number) {
        var end = start + ch0.len;
        var n: usize = 1;
        while (n < 3 and end < s.len) : (n += 1) {
            const ch = classify(s, end);
            if (!ch.f.number) break;
            end += ch.len;
        }
        pos.* = end;
        return .{ start, end };
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`.
    if (ch0.cp == ' ') {
        if (start + 1 < s.len) {
            const c4 = classify(s, start + 1);
            if (!c4.f.space and !c4.f.letter and !c4.f.number) {
                const end = scanPunctFrom(s, start + 1 + c4.len);
                pos.* = end;
                return .{ start, end };
            }
        }
    } else if (!ch0.f.space and !ch0.f.letter and !ch0.f.number) {
        const end = scanPunctFrom(s, start + ch0.len);
        pos.* = end;
        return .{ start, end };
    }

    // Branches 5, 6, 7: `\s*[\r\n]+ | \s+(?!\S) | \s+`.
    if (ch0.f.space) {
        var end = start + ch0.len;
        var last_rn_end: ?usize = if (ch0.f.newline) end else null;
        var prev_start = start;
        while (end < s.len) {
            const ch = classify(s, end);
            if (!ch.f.space) break;
            prev_start = end;
            end += ch.len;
            if (ch.f.newline) last_rn_end = end;
        }
        if (last_rn_end) |rn| {
            pos.* = rn;
            return .{ start, rn };
        }
        const split_end = if (end < s.len and prev_start > start) prev_start else end;
        pos.* = split_end;
        return .{ start, split_end };
    }

    // Every valid UTF-8 codepoint belongs to \p{L}, \p{N}, \s, or [^\s\p{L}\p{N}].
    pos.* = start + ch0.len;
    return .{ start, start + ch0.len };
}

/// Finds a safe parallel-chunk split `i` in `[min_pos, max_pos]` for `kind`, else null.
pub fn findSafeCut(kind: Kind, s: []const u8, target: usize, min_pos: usize, max_pos: usize) ?usize {
    return switch (kind) {
        .o200k => findSafeCutO200k(s, target, min_pos, max_pos),
    };
}

fn findSafeCutO200k(s: []const u8, target: usize, min_pos: usize, max_pos: usize) ?usize {
    const lo = @max(min_pos, 1);
    const hi = @min(max_pos, s.len -| 1);
    if (lo > hi) return null;
    const t = std.math.clamp(target, lo, hi);
    var delta: usize = 0;
    while (t + delta <= hi or t >= lo + delta) : (delta += 1) {
        if (t + delta <= hi) {
            const p = t + delta;
            if (s[p - 1] == '\n' and isAsciiAlnum(s[p])) return p;
        }
        if (delta > 0 and t >= lo + delta) {
            const p = t - delta;
            if (s[p - 1] == '\n' and isAsciiAlnum(s[p])) return p;
        }
    }
    return null;
}

inline fn isAsciiAlnum(b: u8) bool {
    return (b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z') or (b >= '0' and b <= '9');
}

fn checkParity(a: std.mem.Allocator, re: *const regex.Regex, m: *regex.Matcher, s: []const u8) !void {
    var expected: std.ArrayList([2]usize) = .empty;
    defer expected.deinit(m.a);
    try re.findAll(m, s, &expected);
    var got: std.ArrayList([2]usize) = .empty;
    defer got.deinit(a);
    var pos: usize = 0;
    while (next(.o200k, s, &pos)) |span| try got.append(a, span);
    try std.testing.expectEqualSlices([2]usize, expected.items, got.items);
}

test "fast_split matches regex.zig across edge cases and 20k fuzzed strings" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var m = regex.Matcher{ .a = arena.allocator() };
    var prog_arena = std.heap.ArenaAllocator.init(a);
    defer prog_arena.deinit();
    const compiled = try regex.Regex.compile(prog_arena.allocator(), o200k_pattern);

    const fixed = [_][]const u8{
        "",
        "hello world",
        "   foo   bar  ",
        "  \r\n  \n  baz",
        "foo's bar'T baz'RE qux've I'm we'll He'd it'\u{017F} ",
        "AbCDeF1234567!@#   ///\r\n\n\t ",
        "cafe\u{0301} あいうA \u{0301}b \u{0301} A\u{3042}B \u{0661}\u{0662}\u{0663}\u{0664}",
        " ! ? \r\n/// !a !A !1 ! ",
        "\"Hello\" (world) [1234] \t\n\n  \n ",
        "HTTP API's A\u{0301}B  \u{00A0}x !🚀\r\n/ \tfoo \tBAR \t123 \t! a'\u{017F} 1\u{0661}2\u{0662} \r\n\t \n ",
        "a b\u{0301}c A B\u{0301}C _a _A _\u{0301} !a !A !\u{00A0}  \u{00A0}  ! ",
    };
    for (fixed) |s| try checkParity(a, &compiled, &m, s);

    const pool = [_][]const u8{
        "a",         "A",        "z", "Z",  "0", "9", " ", "\t", "\r", "\n", "/", "'", "s", "S", "t", "r", "e", "v", "m", "l", "d",
        "!",         ".",        ",", "\"", "(", ")",
        "é",
        "e\u{0301}", "\u{0301}",
        "あ",
        "漢",
        "\u{017F}",  "\u{00A0}",
        "🚀",
        "\u{0661}",
    };
    var prng = std.Random.DefaultPrng.init(0x5eed1234);
    const rng = prng.random();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    for (0..20_000) |_| {
        buf.clearRetainingCapacity();
        const pieces = rng.uintLessThan(usize, 18);
        for (0..pieces) |_| try buf.appendSlice(a, pool[rng.uintLessThan(usize, pool.len)]);
        try checkParity(a, &compiled, &m, buf.items);
    }
}
