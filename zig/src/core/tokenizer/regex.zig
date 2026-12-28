//! Backtracking matcher for Oniguruma (Ruby) patterns in tokenizer.json; unsupported syntax is an error, never a guess.
const std = @import("std");
const unicode = @import("unicode.zig");
const opt = @import("regex_opt.zig");

pub const Error = error{ UnsupportedRegex, RegexBudget, OutOfMemory };

/// A compiled pattern's most instructions, deepest groups and most quantifiers on one element; past them it is refused.
const max_prog = 1 << 16;
/// The most nodes one compile visits: a node that emits nothing adds no instruction, and still costs its visit.
const max_work = 1 << 20;
const max_depth = 64;
const max_stacked = 8;
/// The instructions a search over a text may run: a fixed part and a part for each byte, far past what a split needs.
pub const work_base: u64 = 1 << 20;
pub const work_per_byte: u64 = 1 << 11;

/// What a search over `bytes` of text may run; a pattern that needs more ends the search with RegexBudget.
fn allowance(bytes: usize) u64 {
    return work_base +| work_per_byte *| @as(u64, bytes);
}

const Item = union(enum) {
    range: [2]u21,
    cats: u32,
    not_cats: u32,
    space: bool,
};

const Class = struct {
    items: []const Item,
    negated: bool = false,
    ascii: [2]u64 = .{ 0, 0 },

    pub inline fn hasAscii(c: *const Class, b: u8) bool {
        return (c.ascii[b >> 6] >> @intCast(b & 63)) & 1 != 0;
    }

    inline fn has(c: *const Class, cp: u21) bool {
        if (cp < 128) return c.hasAscii(@intCast(cp));
        return c.slow(cp);
    }

    pub fn slow(c: *const Class, cp: u21) bool {
        const cat = unicode.bit(unicode.category(cp));
        for (c.items) |item| if (switch (item) {
            .range => |r| cp >= r[0] and cp <= r[1],
            .cats => |m| m & cat != 0,
            .not_cats => |m| m & cat == 0,
            .space => |positive| unicode.isSpace(cp) == positive,
        }) return !c.negated;
        return c.negated;
    }
};

const Inst = union(enum) {
    char: u21,
    class: u32,
    class_run: struct { class: u32, min: u32 },
    any,
    split: [2]u32,
    jump: u32,
    look: struct { negate: bool, next: u32, atomic: bool = false }, // atomic: continue from the body's first match
    anchor: Anchor,
    done,
};

/// Zero-width positions in Ruby syntax: `\A` text start, `\z` text end, `$` a line end, `\G` the search's start.
const Anchor = enum { text_start, text_end, line_end, search_start };

const Node = union(enum) {
    empty,
    char: u21,
    class: u32,
    any,
    concat: []const Node,
    alt: []const Node,
    repeat: struct { node: *const Node, min: u32, max: ?u32, greedy: bool },
    look: struct { node: *const Node, negate: bool },
    atomic: *const Node,
    anchor: Anchor,

    fn nullable(n: Node) bool {
        return switch (n) {
            .empty, .look, .anchor => true,
            .char, .class, .any => false,
            .concat => |nodes| for (nodes) |x| {
                if (!x.nullable()) break false;
            } else true,
            .alt => |nodes| for (nodes) |x| {
                if (x.nullable()) break true;
            } else false,
            .repeat => |r| r.min == 0 or r.node.nullable(),
            .atomic => |inner| inner.nullable(),
        };
    }
};

pub const Regex = struct {
    prog: []const Inst,
    classes: []const Class,
    start: []const opt.StartInfo = &.{},

    /// Compiles `pattern`; the program lives in `a` (an arena owned by the tokenizer).
    pub fn compile(a: std.mem.Allocator, pattern: []const u8) Error!Regex {
        var scratch = std.heap.ArenaAllocator.init(a);
        defer scratch.deinit();
        var p = Parser{ .src = pattern, .a = scratch.allocator(), .keep = a };
        const root = try p.alternation(false);
        if (p.i != p.src.len) return error.UnsupportedRegex;
        var c = Compiler{ .a = a };
        try c.emit(root, true);
        _ = try c.add(.done);
        for (p.classes.items) |*class| for (0..128) |cp| {
            if (class.slow(@intCast(cp))) class.ascii[cp >> 6] |= @as(u64, 1) << @intCast(cp & 63);
        };
        const prog = try c.prog.toOwnedSlice(a);
        const classes = try p.classes.toOwnedSlice(a);
        const start = try opt.analyze(a, prog, classes);
        return .{ .prog = prog, .classes = classes, .start = start };
    }

    /// Leftmost match starting at or after `from`, alternatives in priority order (Oniguruma search).
    pub fn find(re: *const Regex, m: *Matcher, s: []const u8, from: usize) Error!?[2]usize {
        m.left = allowance(s.len -| from);
        return re.search(m, s, from);
    }

    fn search(re: *const Regex, m: *Matcher, s: []const u8, from: usize) Error!?[2]usize {
        m.from = from;
        var pos = from;
        const s0 = re.start[0];
        if (!s0.any_start) {
            while (pos < s.len) {
                const b = s[pos];
                if (b < 128) {
                    if (s0.hasAscii(b)) if (try m.run(re, s, 0, pos)) |end| return .{ pos, end };
                    pos += 1;
                } else {
                    if (try m.run(re, s, 0, pos)) |end| return .{ pos, end };
                    pos += unicode.decodeAt(s, pos).len;
                }
            }
            return null;
        }
        while (pos <= s.len) {
            if (try m.run(re, s, 0, pos)) |end| return .{ pos, end };
            if (pos == s.len) break;
            pos += unicode.decodeAt(s, pos).len;
        }
        return null;
    }

    /// All matches as the onig crate's find_iter yields them: an empty match right after the last one is skipped.
    pub fn findAll(re: *const Regex, m: *Matcher, s: []const u8, out: *std.ArrayList([2]usize)) Error!void {
        m.left = allowance(s.len);
        var at: usize = 0;
        var last: ?usize = null;
        while (at <= s.len) {
            const hit = (try re.search(m, s, at)) orelse break;
            if (hit[0] == hit[1] and last == hit[1]) {
                at += if (at < s.len) unicode.decodeAt(s, at).len else 1;
                continue;
            }
            try out.append(m.a, hit);
            at = hit[1];
            last = hit[1];
        }
    }
};

/// Per-call backtracking state; a Regex is shared read-only across threads.
pub const Matcher = struct {
    a: std.mem.Allocator,
    stack: std.ArrayList(Frame) = .empty,
    /// Instructions the search in progress may still run; `find` and `findAll` set it from the text's length.
    left: u64 = 0,
    /// Where the search in progress started, the position `\G` matches: onig's find_iter starts each at the last end.
    from: usize = 0,

    const Frame = struct { pc: u32, pos: usize };

    pub fn deinit(m: *Matcher) void {
        m.stack.deinit(m.a);
    }

    fn run(m: *Matcher, re: *const Regex, s: []const u8, pc: u32, pos: usize) Error!?usize {
        return opt.runVm(m, re, s, pc, pos);
    }
};

const Compiler = struct {
    a: std.mem.Allocator,
    prog: std.ArrayList(Inst) = .empty,
    work: u32 = 0,

    fn add(c: *Compiler, inst: Inst) Error!u32 {
        if (c.prog.items.len >= max_prog) return error.UnsupportedRegex; // counted repeats multiply: `(a{1000}){1000}`
        try c.prog.append(c.a, inst);
        return @intCast(c.prog.items.len - 1);
    }

    fn here(c: *Compiler) u32 {
        return @intCast(c.prog.items.len);
    }

    fn isZeroOrMoreClass(node: Node) bool {
        return switch (node) {
            .repeat => |r| r.min == 0 and r.max == null and r.greedy and r.node.* == .class,
            else => false,
        };
    }

    fn emit(c: *Compiler, node: Node, tail_done: bool) Error!void {
        c.work += 1;
        if (c.work > max_work) return error.UnsupportedRegex;
        switch (node) {
            .empty => {},
            .char => |cp| _ = try c.add(.{ .char = cp }),
            .class => |index| _ = try c.add(.{ .class = index }),
            .any => _ = try c.add(.any),
            .anchor => |at| _ = try c.add(.{ .anchor = at }),
            .concat => |nodes| {
                var suffix_star = tail_done;
                var idx = nodes.len;
                var tail_flags: [64]bool = undefined;
                while (idx > 0) {
                    idx -= 1;
                    if (idx < tail_flags.len) tail_flags[idx] = suffix_star;
                    if (!isZeroOrMoreClass(nodes[idx])) suffix_star = false;
                }
                for (nodes, 0..) |n, k| {
                    const td = if (k < tail_flags.len) tail_flags[k] else (tail_done and k + 1 == nodes.len);
                    try c.emit(n, td);
                }
            },
            .alt => |nodes| {
                var exits: std.ArrayList(u32) = .empty;
                defer exits.deinit(c.a);
                for (nodes[0 .. nodes.len - 1]) |n| {
                    const split = try c.add(.{ .split = .{ 0, 0 } });
                    try c.emit(n, tail_done);
                    try exits.append(c.a, try c.add(.{ .jump = 0 }));
                    c.prog.items[split] = .{ .split = .{ split + 1, c.here() } };
                }
                try c.emit(nodes[nodes.len - 1], tail_done);
                for (exits.items) |at| c.prog.items[at] = .{ .jump = c.here() };
            },
            .repeat => |r| {
                if (tail_done and r.max == null and r.greedy and r.node.* == .class) {
                    _ = try c.add(.{ .class_run = .{ .class = r.node.class, .min = r.min } });
                    return;
                }
                for (0..r.min) |_| {
                    const before = c.here();
                    try c.emit(r.node.*, false);
                    if (c.here() == before) break; // empty repeat body matches the same on every pass
                }
                if (r.max) |max| {
                    var splits: std.ArrayList(u32) = .empty;
                    defer splits.deinit(c.a);
                    for (r.min..max) |_| {
                        try splits.append(c.a, try c.add(.{ .split = .{ 0, 0 } }));
                        try c.emit(r.node.*, false);
                    }
                    const end = c.here();
                    for (splits.items) |at| c.prog.items[at] = .{ .split = if (r.greedy) .{ at + 1, end } else .{ end, at + 1 } };
                } else {
                    const loop = try c.add(.{ .split = .{ 0, 0 } });
                    try c.emit(r.node.*, false);
                    _ = try c.add(.{ .jump = loop });
                    const end = c.here();
                    c.prog.items[loop] = .{ .split = if (r.greedy) .{ loop + 1, end } else .{ end, loop + 1 } };
                }
            },
            .look => |l| {
                const at = try c.add(.{ .look = .{ .negate = l.negate, .next = 0 } });
                try c.emit(l.node.*, true);
                _ = try c.add(.done);
                c.prog.items[at] = .{ .look = .{ .negate = l.negate, .next = c.here() } };
            },
            .atomic => |inner| {
                if (inner.* == .repeat) {
                    const r = inner.repeat;
                    if (r.max == null and r.greedy and r.node.* == .class) {
                        _ = try c.add(.{ .class_run = .{ .class = r.node.class, .min = r.min } });
                        return;
                    }
                }
                const at = try c.add(.{ .look = .{ .negate = false, .next = 0, .atomic = true } });
                try c.emit(inner.*, true);
                _ = try c.add(.done);
                c.prog.items[at] = .{ .look = .{ .negate = false, .next = c.here(), .atomic = true } };
            },
        }
    }
};

const Parser = struct {
    src: []const u8,
    i: usize = 0,
    a: std.mem.Allocator,
    keep: std.mem.Allocator,
    classes: std.ArrayList(Class) = .empty,
    /// Groups open around the element being read: the parser and the compiler recurse once a level.
    depth: u32 = 0,

    fn peek(p: *Parser) ?u8 {
        return if (p.i < p.src.len) p.src[p.i] else null;
    }

    fn eat(p: *Parser, s: []const u8) bool {
        if (!std.mem.startsWith(u8, p.src[p.i..], s)) return false;
        p.i += s.len;
        return true;
    }

    fn codepoint(p: *Parser) Error!u21 {
        const step = unicode.scan(p.src, p.i);
        const cp = step.cp orelse return error.UnsupportedRegex;
        p.i += step.len;
        return cp;
    }

    fn alternation(p: *Parser, icase: bool) Error!Node {
        var options: std.ArrayList(Node) = .empty;
        try options.append(p.a, try p.sequence(icase));
        while (p.eat("|")) try options.append(p.a, try p.sequence(icase));
        return if (options.items.len == 1) options.items[0] else .{ .alt = options.items };
    }

    fn sequence(p: *Parser, icase: bool) Error!Node {
        var nodes: std.ArrayList(Node) = .empty;
        var prev: ?u21 = null;
        while (p.peek()) |c| {
            if (c == '|' or c == ')') break;
            var node = try p.atom(icase);
            if (icase and node == .char) {
                // Oniguruma folds literal runs as strings ("ss" matches U+00DF); only single-character folds supported.
                if (prev != null and prev.? < 128 and node.char < 128 and unicode.isMultiFoldPair(@intCast(prev.?), @intCast(node.char))) return error.UnsupportedRegex;
                prev = node.char;
                node = try p.folded(node.char);
            } else prev = null;
            try nodes.append(p.a, try p.quantified(node));
        }
        return switch (nodes.items.len) {
            0 => .empty,
            1 => nodes.items[0],
            else => .{ .concat = nodes.items },
        };
    }

    fn folded(p: *Parser, cp: u21) Error!Node {
        if (cp >= 128) return error.UnsupportedRegex;
        var buf: [4]u21 = undefined;
        const variants = unicode.asciiCaseVariants(@intCast(cp), &buf);
        if (variants.len == 1) return .{ .char = cp };
        var items: std.ArrayList(Item) = .empty;
        for (variants) |v| try items.append(p.keep, .{ .range = .{ v, v } });
        return p.class(.{ .items = items.items });
    }

    fn class(p: *Parser, c: Class) Error!Node {
        try p.classes.append(p.keep, c);
        return .{ .class = @intCast(p.classes.items.len - 1) };
    }

    fn quantified(p: *Parser, node: Node) Error!Node {
        var result = node;
        var stacked: u32 = 0;
        while (p.peek()) |c| : (stacked += 1) {
            var min: u32 = 0;
            var max: ?u32 = null;
            switch (c) {
                '*' => p.i += 1,
                '+' => {
                    p.i += 1;
                    min = 1;
                },
                '?' => {
                    p.i += 1;
                    max = 1;
                },
                '{' => {
                    const close = std.mem.indexOfScalarPos(u8, p.src, p.i, '}') orelse return result;
                    const body = p.src[p.i + 1 .. close];
                    const comma = std.mem.indexOfScalar(u8, body, ',');
                    const lo = if (comma) |k| body[0..k] else body;
                    min = if (lo.len == 0) 0 else std.fmt.parseInt(u32, lo, 10) catch return error.UnsupportedRegex;
                    max = if (comma) |k| (if (k + 1 == body.len) null else std.fmt.parseInt(u32, body[k + 1 ..], 10) catch return error.UnsupportedRegex) else min;
                    if ((max != null and max.? < min) or (max orelse min) > 1000 or (lo.len == 0 and comma == null)) return error.UnsupportedRegex;
                    p.i = close + 1;
                },
                else => return result,
            }
            var greedy = true;
            var possessive = false; // `?+`, `*+`, `++`: Ruby syntax reads `{n,m}+` as two quantifiers
            if (p.eat("?")) greedy = false else if (c != '{' and p.eat("+")) possessive = true;
            if (max == null and result.nullable()) return error.UnsupportedRegex;
            if (stacked >= max_stacked) return error.UnsupportedRegex;
            const inner = try p.a.create(Node);
            inner.* = result;
            result = .{ .repeat = .{ .node = inner, .min = min, .max = max, .greedy = greedy } };
            if (possessive) {
                const repeat = try p.a.create(Node);
                repeat.* = result;
                result = .{ .atomic = repeat };
            }
        }
        return result;
    }

    fn atom(p: *Parser, icase: bool) Error!Node {
        const c = p.peek().?;
        switch (c) {
            '(' => {
                p.i += 1;
                if (p.depth >= max_depth) return error.UnsupportedRegex;
                p.depth += 1;
                defer p.depth -= 1;
                var inner_icase = icase;
                var look: ?bool = null;
                var atomic = false;
                if (p.eat("?:")) {} else if (p.eat("?i:")) inner_icase = true else if (p.eat("?-i:")) inner_icase = false else if (p.eat("?=")) look = false else if (p.eat("?!")) look = true else if (p.eat("?>")) atomic = true else if (p.peek() == '?') return error.UnsupportedRegex;
                const inner = try p.alternation(inner_icase);
                if (!p.eat(")")) return error.UnsupportedRegex;
                if (look != null or atomic) {
                    const node = try p.a.create(Node);
                    node.* = inner;
                    return if (atomic) .{ .atomic = node } else .{ .look = .{ .node = node, .negate = look.? } };
                }
                return inner;
            },
            '[' => {
                return p.bracket(icase);
            },
            '.' => {
                p.i += 1;
                return .any;
            },
            '\\' => {
                p.i += 1;
                if (p.eat("A")) return .{ .anchor = .text_start };
                if (p.eat("z")) return .{ .anchor = .text_end };
                if (p.eat("G")) return .{ .anchor = .search_start };
                const e = try p.escape();
                if (icase and e != .char) return error.UnsupportedRegex;
                return switch (e) {
                    .char => |cp| .{ .char = cp },
                    .item => |item| p.class(.{ .items = try p.keep.dupe(Item, &.{item}) }),
                };
            },
            '$' => {
                p.i += 1;
                return .{ .anchor = .line_end };
            },
            '^', ')', '|', '*', '+', '?', '{' => return error.UnsupportedRegex,
            else => return .{ .char = try p.codepoint() },
        }
    }

    const Escape = union(enum) { char: u21, item: Item };

    fn hexByte(p: *Parser) Error!u8 {
        const start = p.i;
        while (p.i - start < 2 and p.i < p.src.len and std.ascii.isHex(p.src[p.i])) p.i += 1;
        return std.fmt.parseInt(u8, p.src[start..p.i], 16) catch error.UnsupportedRegex;
    }

    /// Oniguruma reads \xHH as a byte, but \x{...} as a code point.
    fn hexCharacter(p: *Parser) Error!u21 {
        if (p.eat("{")) {
            const end = std.mem.indexOfScalarPos(u8, p.src, p.i, '}') orelse return error.UnsupportedRegex;
            const cp = std.fmt.parseInt(u21, p.src[p.i..end], 16) catch return error.UnsupportedRegex;
            p.i = end + 1;
            return cp;
        }
        var bytes: [4]u8 = undefined;
        bytes[0] = try p.hexByte();
        const len = std.unicode.utf8ByteSequenceLength(bytes[0]) catch return error.UnsupportedRegex;
        for (bytes[1..len]) |*byte| {
            if (!p.eat("\\x")) return error.UnsupportedRegex;
            byte.* = try p.hexByte();
        }
        return unicode.scan(bytes[0..len], 0).cp orelse error.UnsupportedRegex;
    }

    fn escape(p: *Parser) Error!Escape {
        const c = p.peek() orelse return error.UnsupportedRegex;
        p.i += 1;
        return switch (c) {
            't' => .{ .char = '\t' },
            'n' => .{ .char = '\n' },
            'r' => .{ .char = '\r' },
            'f' => .{ .char = 0x0C },
            'v' => .{ .char = 0x0B },
            'a' => .{ .char = 0x07 },
            'e' => .{ .char = 0x1B },
            's' => .{ .item = .{ .space = true } },
            'S' => .{ .item = .{ .space = false } },
            'd' => .{ .item = .{ .cats = unicode.bit(.Nd) } },
            'D' => .{ .item = .{ .not_cats = unicode.bit(.Nd) } },
            'p', 'P' => {
                if (!p.eat("{")) return error.UnsupportedRegex;
                const close = std.mem.indexOfScalarPos(u8, p.src, p.i, '}') orelse return error.UnsupportedRegex;
                var name = p.src[p.i..close];
                p.i = close + 1;
                var negate = c == 'P';
                if (name.len > 0 and name[0] == '^') {
                    negate = !negate;
                    name = name[1..];
                }
                const m = unicode.propertyMask(name) orelse return error.UnsupportedRegex;
                return .{ .item = if (negate) .{ .not_cats = m } else .{ .cats = m } };
            },
            'x' => .{ .char = try p.hexCharacter() },
            'u' => {
                if (p.i + 4 > p.src.len) return error.UnsupportedRegex;
                const cp = std.fmt.parseInt(u21, p.src[p.i .. p.i + 4], 16) catch return error.UnsupportedRegex;
                p.i += 4;
                return .{ .char = cp };
            },
            else => if (c < 128 and !std.ascii.isAlphanumeric(c)) .{ .char = c } else error.UnsupportedRegex,
        };
    }

    fn bracket(p: *Parser, icase: bool) Error!Node {
        p.i += 1;
        var c = Class{ .items = &.{} };
        if (p.eat("^")) c.negated = true;
        if (icase and c.negated) return error.UnsupportedRegex;
        var items: std.ArrayList(Item) = .empty;
        var first = true;
        while (true) : (first = false) {
            const b = p.peek() orelse return error.UnsupportedRegex;
            if (b == ']' and !first) break;
            if (b == '[' or b == ']' or std.mem.startsWith(u8, p.src[p.i..], "&&")) return error.UnsupportedRegex;
            const lo = try p.member();
            const lo_cp = switch (lo) {
                .item => |item| {
                    try items.append(p.keep, item);
                    continue;
                },
                .char => |cp| cp,
            };
            if (p.peek() == '-' and p.i + 1 < p.src.len and p.src[p.i + 1] != ']') {
                p.i += 1;
                const hi = try p.member();
                if (hi != .char or hi.char < lo_cp) return error.UnsupportedRegex;
                try items.append(p.keep, .{ .range = .{ lo_cp, hi.char } });
            } else try items.append(p.keep, .{ .range = .{ lo_cp, lo_cp } });
        }
        p.i += 1;
        c.items = if (icase) try p.foldedItems(items.items) else items.items;
        return p.class(c);
    }

    /// An ASCII class under (?i): each member with its case variants, as `folded` takes a literal.
    fn foldedItems(p: *Parser, items: []const Item) Error![]const Item {
        var out: std.ArrayList(Item) = .empty;
        for (items) |item| {
            if (item != .range or item.range[1] >= 128) return error.UnsupportedRegex;
            var cp = item.range[0];
            while (cp <= item.range[1]) : (cp += 1) {
                var buf: [4]u21 = undefined;
                for (unicode.asciiCaseVariants(@intCast(cp), &buf)) |v| try out.append(p.keep, .{ .range = .{ v, v } });
            }
        }
        return out.items;
    }

    fn member(p: *Parser) Error!Escape {
        if (p.eat("\\")) return p.escape();
        return .{ .char = try p.codepoint() };
    }
};

test {
    _ = @import("regex_test.zig");
}
