//! FITQ header JSON: a parser that admits only the canonical spelling (SPEC §3.2) and keeps every value's bytes.

const std = @import("std");

/// One JSON value and the bytes it occupies in the header text.
pub const Node = struct {
    begin: usize,
    end: usize,
    v: Value,

    pub fn object(n: Node) ?[]const Member {
        return if (n.v == .object) n.v.object else null;
    }

    /// The member named `key`, if this is an object that has one (members are sorted, so a binary search).
    pub fn get(n: Node, key: []const u8) ?Node {
        const members = n.object() orelse return null;
        var lo: usize = 0;
        var hi = members.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            switch (std.mem.order(u8, members[mid].key, key)) {
                .eq => return members[mid].node,
                .lt => lo = mid + 1,
                .gt => hi = mid,
            }
        }
        return null;
    }

    pub fn string(n: Node) ?[]const u8 {
        return if (n.v == .string) n.v.string else null;
    }

    /// A non-negative integer that fits a u64 (null for any other value, real numbers included).
    pub fn uint(n: Node) ?u64 {
        if (n.v != .int) return null;
        return std.fmt.parseInt(u64, n.v.int, 10) catch null;
    }

    /// An integer that fits an i64.
    pub fn int(n: Node) ?i64 {
        if (n.v != .int) return null;
        return std.fmt.parseInt(i64, n.v.int, 10) catch null;
    }

    pub fn real(n: Node) ?f64 {
        return if (n.v == .real) n.v.real else null;
    }
};

pub const Value = union(enum) {
    null,
    boolean: bool,
    /// The digits as written (integers of any size occur, SPEC §3.2).
    int: []const u8,
    real: f64,
    /// The unescaped text as WTF-8 (a lone surrogate escape stays one code point), so byte order is code-point order.
    string: []const u8,
    array: []const Node,
    object: []const Member,
};

pub const Member = struct {
    key: []const u8,
    /// The offset of the key's opening quote.
    at: usize,
    node: Node,
};

/// Where and why a text broke the canonical form.
pub const Fail = struct {
    at: usize = 0,
    what: []const u8 = "",
};

pub const Error = error{ HeaderNotCanonical, DuplicateKey, OutOfMemory };

/// The text's one value; anything but the canonical spelling of it is refused.
pub fn parse(arena: std.mem.Allocator, text: []const u8, fail: *Fail) Error!Node {
    var p: Parser = .{ .arena = arena, .text = text, .fail = fail };
    const n = try p.value(0);
    if (p.at != text.len) return p.refuse("text after the value");
    return n;
}

const max_depth = 256;
const simd_width = 16;
const SimdVec = @Vector(simd_width, u8);
const SimdMask = u16;

fn scanPlainString(text: []const u8, start: usize) usize {
    var i = start;
    while (text.len - i >= simd_width) {
        const blk: SimdVec = text[i..][0..simd_width].*;
        const m_lo: SimdMask = @bitCast(blk < @as(SimdVec, @splat(0x20)));
        const m_hi: SimdMask = @bitCast(blk > @as(SimdVec, @splat(0x7E)));
        const m_q: SimdMask = @bitCast(blk == @as(SimdVec, @splat('"')));
        const m_bs: SimdMask = @bitCast(blk == @as(SimdVec, @splat('\\')));
        const mask = m_lo | m_hi | m_q | m_bs;
        if (mask != 0) return i + @ctz(mask);
        i += simd_width;
    }
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c < 0x20 or c > 0x7E or c == '"' or c == '\\') break;
    }
    return i;
}

const Parser = struct {
    arena: std.mem.Allocator,
    text: []const u8,
    at: usize = 0,
    fail: *Fail,

    fn refuse(p: *Parser, what: []const u8) error{HeaderNotCanonical} {
        p.fail.* = .{ .at = p.at, .what = what };
        return error.HeaderNotCanonical;
    }

    fn peek(p: *Parser) ?u8 {
        return if (p.at < p.text.len) p.text[p.at] else null;
    }

    fn value(p: *Parser, depth: usize) Error!Node {
        if (depth > max_depth) return p.refuse("nested too deeply");
        const begin = p.at;
        const c = p.peek() orelse return p.refuse("value expected");
        const v: Value = switch (c) {
            '{' => .{ .object = try p.members(depth) },
            '[' => .{ .array = try p.items(depth) },
            '"' => .{ .string = try p.str() },
            't' => try p.word("true", .{ .boolean = true }),
            'f' => try p.word("false", .{ .boolean = false }),
            'n' => try p.word("null", .null),
            '-', '0'...'9' => try p.number(),
            else => return p.refuse("not a JSON value (whitespace or a non-JSON constant)"),
        };
        return .{ .begin = begin, .end = p.at, .v = v };
    }

    fn word(p: *Parser, comptime w: []const u8, v: Value) error{HeaderNotCanonical}!Value {
        if (!std.mem.startsWith(u8, p.text[p.at..], w)) return p.refuse("not a JSON value");
        p.at += w.len;
        return v;
    }

    fn expect(p: *Parser, c: u8) error{HeaderNotCanonical}!void {
        if (p.peek() != c) return p.refuse(switch (c) {
            ':' => "':' expected",
            ',' => "',' expected",
            else => "a delimiter expected",
        });
        p.at += 1;
    }

    fn members(p: *Parser, depth: usize) Error![]const Member {
        p.at += 1;
        if (p.peek() == '}') {
            p.at += 1;
            return &.{};
        }
        var stack: [16]Member = undefined;
        var stack_len: usize = 0;
        var heap: std.ArrayList(Member) = .empty;
        while (true) {
            if (p.peek() != '"') return p.refuse("a key expected");
            const at = p.at;
            const key = try p.str();
            const prev_key: ?[]const u8 = if (heap.items.len != 0)
                heap.items[heap.items.len - 1].key
            else if (stack_len != 0)
                stack[stack_len - 1].key
            else
                null;
            if (prev_key) |pk| switch (std.mem.order(u8, pk, key)) {
                .lt => {},
                .eq => {
                    p.fail.* = .{ .at = at, .what = "duplicate key" };
                    return error.DuplicateKey;
                },
                .gt => {
                    p.at = at;
                    return p.refuse("keys not sorted");
                },
            };
            try p.expect(':');
            const m: Member = .{ .key = key, .at = at, .node = try p.value(depth + 1) };
            if (heap.items.len == 0 and stack_len < stack.len) {
                stack[stack_len] = m;
                stack_len += 1;
            } else {
                if (heap.items.len == 0) {
                    try heap.ensureTotalCapacity(p.arena, stack.len * 2);
                    heap.appendSliceAssumeCapacity(stack[0..stack_len]);
                }
                try heap.append(p.arena, m);
            }
            if (p.peek() == '}') {
                p.at += 1;
                if (heap.items.len == 0) return p.arena.dupe(Member, stack[0..stack_len]);
                return heap.toOwnedSlice(p.arena);
            }
            try p.expect(',');
        }
    }

    fn items(p: *Parser, depth: usize) Error![]const Node {
        p.at += 1;
        if (p.peek() == ']') {
            p.at += 1;
            return &.{};
        }
        var stack: [16]Node = undefined;
        var stack_len: usize = 0;
        var heap: std.ArrayList(Node) = .empty;
        while (true) {
            const n = try p.value(depth + 1);
            if (heap.items.len == 0 and stack_len < stack.len) {
                stack[stack_len] = n;
                stack_len += 1;
            } else {
                if (heap.items.len == 0) {
                    try heap.ensureTotalCapacity(p.arena, stack.len * 2);
                    heap.appendSliceAssumeCapacity(stack[0..stack_len]);
                }
                try heap.append(p.arena, n);
            }
            if (p.peek() == ']') {
                p.at += 1;
                if (heap.items.len == 0) return p.arena.dupe(Node, stack[0..stack_len]);
                return heap.toOwnedSlice(p.arena);
            }
            try p.expect(',');
        }
    }

    /// A string in its one canonical spelling, unescaped to WTF-8.
    fn str(p: *Parser) Error![]const u8 {
        p.at += 1;
        const start = p.at;
        const first_stop = scanPlainString(p.text, start);
        p.at = first_stop;
        const first_c = p.peek() orelse return p.refuse("unterminated string");
        if (first_c == '"') {
            p.at += 1;
            return p.text[start..first_stop];
        }
        if (first_c != '\\') return p.refuse("a character a canonical string escapes");
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(p.arena, p.text[start..first_stop]);
        while (true) {
            const c = p.peek() orelse return p.refuse("unterminated string");
            switch (c) {
                '"' => {
                    p.at += 1;
                    return out.toOwnedSlice(p.arena);
                },
                '\\' => try p.escape(&out),
                0x20...0x21, 0x23...0x5B, 0x5D...0x7E => {
                    const run_end = scanPlainString(p.text, p.at);
                    try out.appendSlice(p.arena, p.text[p.at..run_end]);
                    p.at = run_end;
                },
                else => return p.refuse("a character a canonical string escapes"),
            }
        }
    }

    fn escape(p: *Parser, out: *std.ArrayList(u8)) Error!void {
        const e = if (p.at + 1 < p.text.len) p.text[p.at + 1] else return p.refuse("unterminated escape");
        const short: ?u8 = switch (e) {
            '"' => '"',
            '\\' => '\\',
            'b' => 0x08,
            't' => 0x09,
            'n' => 0x0A,
            'f' => 0x0C,
            'r' => 0x0D,
            'u' => null,
            else => return p.refuse("an escape the canonical form does not use"),
        };
        if (short) |s| {
            p.at += 2;
            return out.append(p.arena, s);
        }
        var cp: u21 = try p.hex4();
        if (cp >= 0x20 and cp <= 0x7E) return p.refuse("an escaped printable ASCII character");
        if (cp == 0x08 or cp == 0x09 or cp == 0x0A or cp == 0x0C or cp == 0x0D) return p.refuse("\\u for a short escape");
        if (cp >= 0xD800 and cp <= 0xDBFF and std.mem.startsWith(u8, p.text[p.at..], "\\u")) {
            const save = p.at;
            const lo = try p.hex4();
            if (lo >= 0xDC00 and lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00) else p.at = save;
        }
        var buf: [4]u8 = undefined;
        const n = std.unicode.wtf8Encode(cp, &buf) catch unreachable;
        try out.appendSlice(p.arena, buf[0..n]);
    }

    /// `\uXXXX` with four lowercase hex digits.
    fn hex4(p: *Parser) error{HeaderNotCanonical}!u21 {
        if (p.at + 6 > p.text.len) return p.refuse("short \\u escape");
        var cp: u21 = 0;
        for (p.text[p.at + 2 .. p.at + 6]) |h| {
            const d: u21 = switch (h) {
                '0'...'9' => h - '0',
                'a'...'f' => h - 'a' + 10,
                else => return p.refuse("\\u escape not four lowercase hex digits"),
            };
            cp = cp * 16 + d;
        }
        p.at += 6;
        return cp;
    }

    fn number(p: *Parser) Error!Value {
        const begin = p.at;
        if (p.peek() == '-') p.at += 1;
        const int_at = p.at;
        p.digits();
        if (p.at == int_at) return p.refuse("a number without digits");
        if (p.text[int_at] == '0' and p.at - int_at > 1) return p.refuse("a leading zero");
        var is_real = false;
        if (p.peek() == '.') {
            p.at += 1;
            const at = p.at;
            p.digits();
            if (p.at == at) return p.refuse("no digit after the point");
            is_real = true;
        }
        if (p.peek() == 'e' or p.peek() == 'E') {
            p.at += 1;
            if (p.peek() == '+' or p.peek() == '-') p.at += 1;
            const at = p.at;
            p.digits();
            if (p.at == at) return p.refuse("no digit in the exponent");
            is_real = true;
        }
        const tok = p.text[begin..p.at];
        if (!is_real) {
            if (std.mem.eql(u8, tok, "-0")) {
                p.at = begin;
                return p.refuse("integer -0 (canonical 0)");
            }
            return .{ .int = tok };
        }
        const x = std.fmt.parseFloat(f64, tok) catch {
            p.at = begin;
            return p.refuse("a real that cannot be parsed");
        };
        if (!std.math.isFinite(x)) {
            p.at = begin;
            return p.refuse("a real that is not finite");
        }
        var buf: [32]u8 = undefined;
        if (!std.mem.eql(u8, encodeReal(&buf, x), tok)) {
            p.at = begin;
            return p.refuse("a real not in its shortest canonical spelling");
        }
        return .{ .real = x };
    }

    fn digits(p: *Parser) void {
        while (p.peek()) |c| : (p.at += 1) if (c < '0' or c > '9') return;
    }
};

/// The canonical spelling of a finite fp64 (SPEC §3.2; Python's `repr` placement): shortest round-trip digits.
pub fn encodeReal(buf: *[32]u8, x: f64) []const u8 {
    std.debug.assert(std.math.isFinite(x));
    if (x == 0) return if (std.math.signbit(x)) "-0.0" else "0.0";
    var sci_buf: [std.fmt.float.min_buffer_size]u8 = undefined;
    // shortest digits d.ddd and exponent E: value = 0.dddd * 10^(E + 1)
    const sci = std.fmt.float.render(&sci_buf, @abs(x), .{ .mode = .scientific }) catch unreachable;
    const e_at = std.mem.indexOfScalar(u8, sci, 'e').?;
    var ds_buf: [24]u8 = undefined;
    var n: usize = 0;
    for (sci[0..e_at]) |c| if (c != '.') {
        ds_buf[n] = c;
        n += 1;
    };
    while (n > 1 and ds_buf[n - 1] == '0') n -= 1;
    const ds = ds_buf[0..n];
    const xe = (std.fmt.parseInt(i32, sci[e_at + 1 ..], 10) catch unreachable) + 1;
    var w: std.Io.Writer = .fixed(buf);
    if (x < 0) w.writeByte('-') catch unreachable;
    if (xe > -4 and xe <= 16) {
        if (xe <= 0) {
            w.writeAll("0.") catch unreachable;
            w.splatByteAll('0', @intCast(-xe)) catch unreachable;
            w.writeAll(ds) catch unreachable;
        } else if (xe >= n) {
            w.writeAll(ds) catch unreachable;
            w.splatByteAll('0', @as(usize, @intCast(xe)) - n) catch unreachable;
            w.writeAll(".0") catch unreachable;
        } else {
            const k: usize = @intCast(xe);
            w.print("{s}.{s}", .{ ds[0..k], ds[k..] }) catch unreachable;
        }
    } else {
        const e = xe - 1;
        w.writeByte(ds[0]) catch unreachable;
        if (n > 1) w.print(".{s}", .{ds[1..]}) catch unreachable;
        w.print("e{c}{d:0>2}", .{ @as(u8, if (e < 0) '-' else '+'), @abs(e) }) catch unreachable;
    }
    return w.buffered();
}

fn expectReal(want: []const u8, x: f64) !void {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings(want, encodeReal(&buf, x));
}

test "FITQ header: reals are spelled as Python's repr places shortest round-trip digits" {
    try expectReal("118.0", 118.0);
    try expectReal("0.0001", 0.0001);
    try expectReal("1e-05", 0.00001);
    try expectReal("10000000.0", 1e7);
    try expectReal("1000000000000000.0", 1e15);
    try expectReal("1e+16", 1e16);
    try expectReal("1.5e+300", 1.5e300);
    try expectReal("-0.0", -0.0);
    try expectReal("0.0", 0.0);
    try expectReal("126.8203125", 126.8203125);
    try expectReal("0.023777538910508156", 0.023777538910508156);
    try expectReal("0.12472518999343822", 0.12472518999343822);
    try expectReal("-2.5e-07", -2.5e-7);
    try expectReal("5e-324", 5e-324);
    try expectReal("1.7976931348623157e+308", std.math.floatMax(f64));
    try expectReal("0.1", 0.1);
    try expectReal("123456789012345.67", 123456789012345.67);
    try expectReal("1.2345678901234568e+16", 12345678901234567.0);
}

fn expectRefused(text: []const u8, want: Error) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var fail: Fail = .{};
    try std.testing.expectError(want, parse(arena.allocator(), text, &fail));
}

test "FITQ header: only the canonical spelling parses" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var fail: Fail = .{};
    const ok =
        \\{"a":[1,-2,30.0,1e-05,true,false,null],"b":"x\"\\\n\u00e9\ud83d\ude00\ud800/","c":{},"d":123456789012345678901234567890}
    ;
    const n = try parse(arena.allocator(), ok, &fail);
    try std.testing.expectEqualStrings("x\"\\\n\u{e9}\u{1F600}\xed\xa0\x80/", n.get("b").?.string().?);
    try std.testing.expectEqual(@as(?u64, null), n.get("d").?.uint());
    try std.testing.expectEqual(@as(?i64, -2), n.get("a").?.v.array[1].int());
    try std.testing.expectEqual(@as(?f64, 30.0), n.get("a").?.v.array[2].real());
    const bad = [_][]const u8{
        "{\"a\": 1}",          "{\"b\":1,\"a\":2}",    "{\"a\":1.50}",    "{\"a\":1E-05}",       "{\"a\":0.00001}",
        "{\"a\":-0}",          "{\"a\":01}",           "{\"a\":\"\\/\"}", "{\"a\":\"\\u0041\"}", "{\"a\":\"\\u00E9\"}",
        "{\"a\":\"\\u000a\"}", "{\"a\":\"\xc3\xa9\"}", "{\"a\":NaN}",     "{\"a\":1e400}",       "{\"a\":1} ",
        "{\"a\":1.0e+16}",     "{\"a\":\"\x7f\"}",
    };
    for (bad) |t| try expectRefused(t, error.HeaderNotCanonical);
    try expectRefused("{\"a\":1,\"a\":1}", error.DuplicateKey);
}

test "FITQ header: SIMD unescaped string borrows zero-alloc, large objects/arrays spill, and OOM cleans up" {
    const gpa = std.testing.allocator;
    // Unescaped top-level string allocates zero bytes in the arena.
    var zero = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var fail: Fail = .{};
    const plain = "\"0123456789abcdef0123456789abcdef_model.layers.0.weight\"";
    const s_node = try parse(zero.allocator(), plain, &fail);
    try std.testing.expectEqualStrings(plain[1 .. plain.len - 1], s_node.string().?);
    try std.testing.expectEqual(@as(usize, 0), zero.alloc_index);

    // Invalid non-canonical byte at every SIMD lane 0..19 reports exact fail.at offset.
    var bad_buf: [32]u8 = undefined;
    for (0..20) |lane| {
        bad_buf[0] = '"';
        @memset(bad_buf[1 .. 1 + lane], 'a');
        bad_buf[1 + lane] = 0x7f;
        bad_buf[2 + lane] = '"';
        var f: Fail = .{};
        try std.testing.expectError(error.HeaderNotCanonical, parse(zero.allocator(), bad_buf[0 .. 3 + lane], &f));
        try std.testing.expectEqual(1 + lane, f.at);
    }

    // >16 members and >16 array items exercise stack->heap spill identically.
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var doc: std.ArrayList(u8) = .empty;
    try doc.append(a, '{');
    for (0..22) |i| {
        if (i > 0) try doc.append(a, ',');
        try doc.print(a, "\"k{d:0>2}\":[", .{i});
        for (0..20) |j| {
            if (j > 0) try doc.append(a, ',');
            try doc.print(a, "{d}", .{j});
        }
        try doc.append(a, ']');
    }
    try doc.append(a, '}');
    const parsed = try parse(a, doc.items, &fail);
    try std.testing.expectEqual(@as(usize, 22), parsed.object().?.len);
    try std.testing.expectEqual(@as(usize, 20), parsed.get("k21").?.v.array.len);
    try std.testing.expectEqual(@as(?u64, 19), parsed.get("k21").?.v.array[19].uint());

    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(failing: std.mem.Allocator, text: []const u8) !void {
            var ar: std.heap.ArenaAllocator = .init(failing);
            defer ar.deinit();
            var f: Fail = .{};
            _ = try parse(ar.allocator(), text, &f);
        }
    }.run, .{doc.items});
}
