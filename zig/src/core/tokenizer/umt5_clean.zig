//! UMT5 prompt cleaning for Wan prompts: HTML unescaped twice, trimmed, space runs collapsed (no ftfy repair).
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

/// Python's str.strip and re's \s also treat the four ASCII separators as whitespace.
fn isSpace(cp: u21) bool {
    return unicode.isSpace(cp) or (cp >= 0x1c and cp <= 0x1f);
}

fn appendCodepoint(out: *std.ArrayList(u8), a: Allocator, cp: u21) Allocator.Error!void {
    if (cp == 0 or (cp >= 0xd800 and cp <= 0xdfff) or cp > 0x10ffff) return out.appendSlice(a, "\u{fffd}");
    // Python's html.unescape drops these controls and the last two code points of every plane.
    switch (cp) {
        1...8, 11, 14...31, 0x7f, 0xfdd0...0xfdef => return,
        else => if (cp & 0xffff >= 0xfffe) return,
    }
    try unicode.appendCodepoint(out, a, cp);
}

/// HTML5's replacements for numeric references to C1 controls.
fn windows1252(cp: u21) u21 {
    return switch (cp) {
        0x80 => 0x20ac,
        0x82 => 0x201a,
        0x83 => 0x0192,
        0x84 => 0x201e,
        0x85 => 0x2026,
        0x86 => 0x2020,
        0x87 => 0x2021,
        0x88 => 0x02c6,
        0x89 => 0x2030,
        0x8a => 0x0160,
        0x8b => 0x2039,
        0x8c => 0x0152,
        0x8e => 0x017d,
        0x91 => 0x2018,
        0x92 => 0x2019,
        0x93 => 0x201c,
        0x94 => 0x201d,
        0x95 => 0x2022,
        0x96 => 0x2013,
        0x97 => 0x2014,
        0x98 => 0x02dc,
        0x99 => 0x2122,
        0x9a => 0x0161,
        0x9b => 0x203a,
        0x9c => 0x0153,
        0x9e => 0x017e,
        0x9f => 0x0178,
        else => cp,
    };
}

const Entity = struct { name: []const u8, text: []const u8 };

/// The named references a prompt plausibly carries; an unknown name is left as written, as html.unescape does.
const entities = [_]Entity{
    .{ .name = "amp", .text = "&" },           .{ .name = "lt", .text = "<" },            .{ .name = "gt", .text = ">" },
    .{ .name = "quot", .text = "\"" },         .{ .name = "apos", .text = "'" },          .{ .name = "nbsp", .text = "\u{a0}" },
    .{ .name = "copy", .text = "\u{a9}" },     .{ .name = "reg", .text = "\u{ae}" },      .{ .name = "trade", .text = "\u{2122}" },
    .{ .name = "hellip", .text = "\u{2026}" }, .{ .name = "mdash", .text = "\u{2014}" },  .{ .name = "ndash", .text = "\u{2013}" },
    .{ .name = "lsquo", .text = "\u{2018}" },  .{ .name = "rsquo", .text = "\u{2019}" },  .{ .name = "ldquo", .text = "\u{201c}" },
    .{ .name = "rdquo", .text = "\u{201d}" },  .{ .name = "sbquo", .text = "\u{201a}" },  .{ .name = "bdquo", .text = "\u{201e}" },
    .{ .name = "dagger", .text = "\u{2020}" }, .{ .name = "Dagger", .text = "\u{2021}" }, .{ .name = "bull", .text = "\u{2022}" },
    .{ .name = "permil", .text = "\u{2030}" }, .{ .name = "prime", .text = "\u{2032}" },  .{ .name = "Prime", .text = "\u{2033}" },
    .{ .name = "euro", .text = "\u{20ac}" },   .{ .name = "pound", .text = "\u{a3}" },    .{ .name = "yen", .text = "\u{a5}" },
    .{ .name = "cent", .text = "\u{a2}" },     .{ .name = "sect", .text = "\u{a7}" },     .{ .name = "para", .text = "\u{b6}" },
    .{ .name = "middot", .text = "\u{b7}" },   .{ .name = "laquo", .text = "\u{ab}" },    .{ .name = "raquo", .text = "\u{bb}" },
    .{ .name = "lsaquo", .text = "\u{2039}" }, .{ .name = "rsaquo", .text = "\u{203a}" }, .{ .name = "shy", .text = "\u{ad}" },
    .{ .name = "ensp", .text = "\u{2002}" },   .{ .name = "emsp", .text = "\u{2003}" },   .{ .name = "thinsp", .text = "\u{2009}" },
    .{ .name = "zwnj", .text = "\u{200c}" },   .{ .name = "zwj", .text = "\u{200d}" },    .{ .name = "lrm", .text = "\u{200e}" },
    .{ .name = "rlm", .text = "\u{200f}" },    .{ .name = "deg", .text = "\u{b0}" },      .{ .name = "plusmn", .text = "\u{b1}" },
    .{ .name = "sup2", .text = "\u{b2}" },     .{ .name = "sup3", .text = "\u{b3}" },     .{ .name = "frac12", .text = "\u{bd}" },
    .{ .name = "frac14", .text = "\u{bc}" },   .{ .name = "frac34", .text = "\u{be}" },   .{ .name = "times", .text = "\u{d7}" },
    .{ .name = "divide", .text = "\u{f7}" },   .{ .name = "micro", .text = "\u{b5}" },    .{ .name = "not", .text = "\u{ac}" },
    .{ .name = "iexcl", .text = "\u{a1}" },    .{ .name = "iquest", .text = "\u{bf}" },   .{ .name = "ordf", .text = "\u{aa}" },
    .{ .name = "ordm", .text = "\u{ba}" },     .{ .name = "uml", .text = "\u{a8}" },      .{ .name = "acute", .text = "\u{b4}" },
    .{ .name = "cedil", .text = "\u{b8}" },    .{ .name = "macr", .text = "\u{af}" },     .{ .name = "brvbar", .text = "\u{a6}" },
    .{ .name = "curren", .text = "\u{a4}" },   .{ .name = "szlig", .text = "\u{df}" },    .{ .name = "agrave", .text = "\u{e0}" },
    .{ .name = "aacute", .text = "\u{e1}" },   .{ .name = "eacute", .text = "\u{e9}" },   .{ .name = "egrave", .text = "\u{e8}" },
    .{ .name = "iacute", .text = "\u{ed}" },   .{ .name = "oacute", .text = "\u{f3}" },   .{ .name = "uacute", .text = "\u{fa}" },
    .{ .name = "ntilde", .text = "\u{f1}" },   .{ .name = "ccedil", .text = "\u{e7}" },   .{ .name = "Auml", .text = "\u{c4}" },
    .{ .name = "Ouml", .text = "\u{d6}" },     .{ .name = "Uuml", .text = "\u{dc}" },     .{ .name = "auml", .text = "\u{e4}" },
    .{ .name = "ouml", .text = "\u{f6}" },     .{ .name = "uuml", .text = "\u{fc}" },     .{ .name = "alpha", .text = "\u{3b1}" },
    .{ .name = "acirc", .text = "\u{e2}" },    .{ .name = "atilde", .text = "\u{e3}" },   .{ .name = "aring", .text = "\u{e5}" },
    .{ .name = "aelig", .text = "\u{e6}" },    .{ .name = "ecirc", .text = "\u{ea}" },    .{ .name = "euml", .text = "\u{eb}" },
    .{ .name = "igrave", .text = "\u{ec}" },   .{ .name = "icirc", .text = "\u{ee}" },    .{ .name = "iuml", .text = "\u{ef}" },
    .{ .name = "ograve", .text = "\u{f2}" },   .{ .name = "ocirc", .text = "\u{f4}" },    .{ .name = "otilde", .text = "\u{f5}" },
    .{ .name = "oslash", .text = "\u{f8}" },   .{ .name = "ugrave", .text = "\u{f9}" },   .{ .name = "ucirc", .text = "\u{fb}" },
    .{ .name = "yacute", .text = "\u{fd}" },   .{ .name = "thorn", .text = "\u{fe}" },    .{ .name = "eth", .text = "\u{f0}" },
    .{ .name = "Acirc", .text = "\u{c2}" },    .{ .name = "Atilde", .text = "\u{c3}" },   .{ .name = "Aring", .text = "\u{c5}" },
    .{ .name = "AElig", .text = "\u{c6}" },    .{ .name = "Ccedil", .text = "\u{c7}" },   .{ .name = "Ecirc", .text = "\u{ca}" },
    .{ .name = "Euml", .text = "\u{cb}" },     .{ .name = "Igrave", .text = "\u{cc}" },   .{ .name = "Icirc", .text = "\u{ce}" },
    .{ .name = "Iuml", .text = "\u{cf}" },     .{ .name = "Ntilde", .text = "\u{d1}" },   .{ .name = "Ograve", .text = "\u{d2}" },
    .{ .name = "Ocirc", .text = "\u{d4}" },    .{ .name = "Otilde", .text = "\u{d5}" },   .{ .name = "Oslash", .text = "\u{d8}" },
    .{ .name = "Ugrave", .text = "\u{d9}" },   .{ .name = "Ucirc", .text = "\u{db}" },    .{ .name = "Yacute", .text = "\u{dd}" },
    .{ .name = "Thorn", .text = "\u{de}" },    .{ .name = "ETH", .text = "\u{d0}" },      .{ .name = "beta", .text = "\u{3b2}" },
    .{ .name = "gamma", .text = "\u{3b3}" },   .{ .name = "delta", .text = "\u{3b4}" },   .{ .name = "pi", .text = "\u{3c0}" },
    .{ .name = "sigma", .text = "\u{3c3}" },   .{ .name = "omega", .text = "\u{3c9}" },   .{ .name = "Omega", .text = "\u{3a9}" },
    .{ .name = "Tab", .text = "\t" },          .{ .name = "NewLine", .text = "\n" },
};

const entity_map = blk: {
    @setEvalBranchQuota(50_000);
    const Entry = struct { []const u8, []const u8 };
    var kvs: [entities.len]Entry = undefined;
    for (entities, 0..) |e, idx| kvs[idx] = .{ e.name, e.text };
    break :blk std.StaticStringMap([]const u8).initComptime(kvs);
};

const hex_lut: [256]u8 = blk: {
    var tbl: [256]u8 = @splat(0xff);
    for ('0'..'9' + 1) |c| tbl[c] = @intCast(c - '0');
    for ('a'..'f' + 1) |c| tbl[c] = @intCast(c - 'a' + 10);
    for ('A'..'F' + 1) |c| tbl[c] = @intCast(c - 'A' + 10);
    break :blk tbl;
};

const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn named(name: []const u8) ?[]const u8 {
    return entity_map.get(name);
}

/// One html.unescape pass: every reference replaces its spelling, and anything unrecognised stays literal.
fn unescape(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    const first = std.mem.indexOfScalar(u8, s, '&') orelse return a.dupe(u8, s);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, s.len);
    out.appendSliceAssumeCapacity(s[0..first]);
    var i: usize = first;
    while (i < s.len) {
        if (s[i] != '&') {
            const next = std.mem.indexOfScalarPos(u8, s, i + 1, '&') orelse s.len;
            try out.appendSlice(a, s[i..next]);
            i = next;
            continue;
        }
        const parsed = parseRef(s, i);
        if (parsed == null) {
            try out.append(a, '&');
            i += 1;
            continue;
        }
        const ref = parsed.?;
        switch (ref.ref) {
            .code => |cp| try appendCodepoint(&out, a, windows1252(cp)),
            .text => |text| try out.appendSlice(a, text),
        }
        i = ref.end;
    }
    return out.toOwnedSlice(a);
}

const Ref = union(enum) { code: u21, text: []const u8 };
const Parsed = struct { ref: Ref, end: usize };

fn parseRef(s: []const u8, at: usize) ?Parsed {
    var i = at + 1;
    if (i >= s.len) return null;
    if (s[i] != '#') {
        const start = i;
        while (i < s.len and std.ascii.isAlphanumeric(s[i])) i += 1;
        if (i == start or i >= s.len or s[i] != ';') return null;
        const text = named(s[start..i]) orelse return null;
        return .{ .ref = .{ .text = text }, .end = i + 1 };
    }
    i += 1;
    const hex = i < s.len and (s[i] == 'x' or s[i] == 'X');
    if (hex) i += 1;
    const start = i;
    const limit: u8 = if (hex) 16 else 10;
    const base: u64 = limit;
    var value: u64 = 0;
    while (i < s.len) : (i += 1) {
        const digit = hex_lut[s[i]];
        if (digit >= limit) break;
        if (value <= 0x10ffff) value = value * base + digit;
    }
    if (i == start) return null;
    const end = i + @intFromBool(i < s.len and s[i] == ';');
    if (value > 0x10ffff) return .{ .ref = .{ .code = 0xfffd }, .end = end };
    return .{ .ref = .{ .code = @intCast(value) }, .end = end };
}

fn strip(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    var start: usize = 0;
    while (start < s.len) {
        const step = unicode.scan(s, start);
        if (step.cp == null) break;
        if (!isSpace(step.cp.?)) break;
        start += step.len;
    }
    var end = s.len;
    while (end > start) {
        var at = end - 1;
        while (at > start and s[at] & 0xc0 == 0x80) at -= 1;
        const step = unicode.scan(s, at);
        if (step.cp == null or at + step.len != end) break;
        if (!isSpace(step.cp.?)) break;
        end = at;
    }
    return a.dupe(u8, s[start..end]);
}

/// HTML unescapes twice (so double-encoded text becomes plain) and trims the result, like basic_clean.
pub fn basicClean(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    if (std.mem.indexOfScalar(u8, s, '&') == null) return strip(a, s);
    const once = try unescape(a, s);
    defer a.free(once);
    if (std.mem.indexOfScalar(u8, once, '&') == null) return strip(a, once);
    const twice = try unescape(a, once);
    defer a.free(twice);
    return strip(a, twice);
}

fn scanPlainAsciiWordEnd(s: []const u8, start: usize) usize {
    var i = start;
    while (s.len - i >= simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const stop = (blk <= @as(SimdVec, @splat(0x20))) | (blk >= @as(SimdVec, @splat(0x80)));
        const bits: u16 = @bitCast(stop);
        if (bits != 0) return i + @ctz(bits);
        i += simd_lanes;
    }
    while (i < s.len and s[i] > 0x20 and s[i] < 0x80) : (i += 1) {}
    return i;
}

/// Collapses every whitespace run to one ASCII space and trims both ends, like whitespace_clean.
pub fn whitespaceClean(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (s.len > 0) try out.ensureTotalCapacity(a, s.len);
    var pending_space = false;
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b > 0x20 and b < 0x80) {
            const end = scanPlainAsciiWordEnd(s, i);
            if (pending_space) out.appendAssumeCapacity(' ');
            pending_space = false;
            out.appendSliceAssumeCapacity(s[i..end]);
            i = end;
            continue;
        }
        const step = unicode.scan(s, i);
        if (step.cp) |cp| if (isSpace(cp)) {
            pending_space = out.items.len > 0;
            i += step.len;
            continue;
        };
        if (pending_space) out.appendAssumeCapacity(' ');
        pending_space = false;
        out.appendSliceAssumeCapacity(s[i..][0..step.len]);
        i += step.len;
    }
    return out.toOwnedSlice(a);
}
