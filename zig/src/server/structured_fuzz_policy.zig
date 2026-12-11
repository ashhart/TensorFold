//! A bounded test compiler ABI: branching languages derived from request text, never target output.
const std = @import("std");
const lanes = @import("lanes");
const json = @import("json");
const A = std.mem.Allocator;
const V = json.Value;
pub const strings = []const []const u8;
pub const raw_grammar = "root ::= [a-c]{1,3}";

fn one(a: A, s: []const u8) !strings {
    return a.dupe([]const u8, &.{s});
}

fn product(a: A, left: strings, right: strings) !strings {
    var out: std.ArrayList([]const u8) = .empty;
    for (left) |l| for (right) |r| {
        if (out.items.len == 256) return error.FixtureTooWide;
        try out.append(a, try std.mem.concat(a, u8, &.{ l, r }));
    };
    return out.toOwnedSlice(a);
}

fn schema(a: A, s: V) anyerror!strings {
    if (s.get("const")) |v| return one(a, try json.stringify(a, v, .{ .compact = true }));
    if (s.get("enum")) |v| {
        var out: std.ArrayList([]const u8) = .empty;
        for (v.array) |entry| try out.append(a, try json.stringify(a, entry, .{ .compact = true }));
        return out.toOwnedSlice(a);
    }
    if (s.typeIs("boolean")) return a.dupe([]const u8, &.{ "true", "false" });
    if (!s.typeIs("object")) return error.UnsupportedFixtureSchema;
    var out = try one(a, "{");
    if (s.get("properties")) |props| for (props.object.keys(), props.object.values(), 0..) |key, child, i| {
        const lead = try std.fmt.allocPrint(a, "{s}{s}:", .{ if (i == 0) "" else ",", try json.quote(a, key, .{}) });
        out = try product(a, out, try one(a, lead));
        out = try product(a, out, try schema(a, child));
    };
    return product(a, out, try one(a, "}"));
}

fn tag(a: A, node: V) anyerror!strings {
    const kind = node.strField("type") orelse return error.BadFixtureTag;
    if (std.mem.eql(u8, kind, "structural_tag")) return tag(a, node.get("format").?);
    if (std.mem.eql(u8, kind, "const_string")) return one(a, node.strField("value").?);
    if (std.mem.eql(u8, kind, "regex")) return one(a, "");
    if (std.mem.eql(u8, kind, "json_schema")) {
        if (!std.mem.eql(u8, node.strField("style").?, "json")) return error.UnsupportedFixtureStyle;
        return schema(a, node.get("json_schema").?);
    }
    const sequence = std.mem.eql(u8, kind, "sequence");
    if (!sequence and !std.mem.eql(u8, kind, "or")) return error.UnsupportedFixtureTag;
    var out: strings = if (sequence) try one(a, "") else &.{};
    for (node.get("elements").?.array) |child| {
        const next = try tag(a, child);
        out = if (sequence) try product(a, out, next) else try std.mem.concat(a, []const u8, &.{ out, next });
    }
    return out;
}

pub const Policy = struct {
    a: A,
    language: strings = &.{},
    text: []const u8 = "",
    kind: lanes.grammar.Kind = .grammar,
    compiled: usize = 0,
    freed: usize = 0,
    live: std.atomic.Value(usize) = .init(0),
    matchers: std.atomic.Value(usize) = .init(0),
    matcher_frees: std.atomic.Value(usize) = .init(0),
    accepts: std.atomic.Value(usize) = .init(0),
    rejects: std.atomic.Value(usize) = .init(0),
    last_rejected: std.atomic.Value(u32) = .init(0),

    pub fn compiler(p: *Policy) lanes.grammar.Compiler {
        return .{ .f = library(), .h = p, .words = 4 };
    }
    fn compile(ptr: *anyopaque, kind: c_int, text: [*]const u8, len: usize, err: [*]u8, cap: usize) callconv(.c) ?*anyopaque {
        const p: *Policy = @ptrCast(@alignCast(ptr));
        p.kind = @fromBackingInt(@intCast(kind));
        p.text = p.a.dupe(u8, text[0..len]) catch return null;
        p.language = p.derive() catch {
            const why = "unsupported bounded test grammar";
            @memcpy(err[0..@min(why.len, cap - 1)], why[0..@min(why.len, cap - 1)]);
            err[@min(why.len, cap - 1)] = 0;
            return null;
        };
        p.compiled += 1;
        return p;
    }
    fn derive(p: *Policy) !strings {
        if (p.kind == .grammar) {
            if (!std.mem.eql(u8, p.text, raw_grammar)) return error.UnsupportedFixtureGrammar;
            var out: std.ArrayList([]const u8) = .empty;
            var level = try one(p.a, "");
            for (0..3) |_| {
                level = try product(p.a, level, &.{ "a", "b", "c" });
                try out.appendSlice(p.a, level);
            }
            return out.toOwnedSlice(p.a);
        }
        const v = (try json.parse(p.a, p.text)).ok;
        return switch (p.kind) {
            .json_schema => schema(p.a, v),
            .structural_tag => tag(p.a, v),
            else => error.UnsupportedFixtureKind,
        };
    }
    fn free(ptr: *anyopaque) callconv(.c) void {
        const p: *Policy = @ptrCast(@alignCast(ptr));
        p.freed += 1;
    }
};

pub const State = struct {
    policy: *Policy,
    bytes: [512]u8 = undefined,
    len: usize = 0,
    done: bool = false,

    fn cast(ptr: *anyopaque) *State {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn permits(m: *State, token: u32) bool {
        if (m.done) return false;
        if (token == 96) {
            for (m.policy.language) |word| if (std.mem.eql(u8, word, m.bytes[0..m.len])) return true;
            return false;
        }
        if (token > 95 or m.len == m.bytes.len) return false;
        m.bytes[m.len] = if (token == 95) '\n' else @intCast(token + 32);
        for (m.policy.language) |word| if (std.mem.startsWith(u8, word, m.bytes[0 .. m.len + 1])) return true;
        return false;
    }
    fn matcher(ptr: *anyopaque) callconv(.c) ?*anyopaque {
        const p: *Policy = @ptrCast(@alignCast(ptr));
        const m = std.testing.allocator.create(State) catch return null;
        m.* = .{ .policy = p };
        _ = p.live.fetchAdd(1, .monotonic);
        _ = p.matchers.fetchAdd(1, .monotonic);
        return m;
    }
    fn matcherFree(ptr: *anyopaque) callconv(.c) void {
        const m = cast(ptr);
        _ = m.policy.live.fetchSub(1, .monotonic);
        _ = m.policy.matcher_frees.fetchAdd(1, .monotonic);
        std.testing.allocator.destroy(m);
    }
    fn accept(ptr: *anyopaque, token: i32) callconv(.c) c_int {
        const m = cast(ptr);
        if (token < 0 or !m.permits(@intCast(token))) {
            _ = m.policy.rejects.fetchAdd(1, .monotonic);
            if (token >= 0) m.policy.last_rejected.store(@intCast(token), .monotonic);
            return 0;
        }
        _ = m.policy.accepts.fetchAdd(1, .monotonic);
        if (token == 96) m.done = true else m.len += 1;
        return 1;
    }
    fn rollback(ptr: *anyopaque, count: c_int) callconv(.c) c_int {
        const m = cast(ptr);
        for (0..@intCast(count)) |_| {
            if (m.done) m.done = false else if (m.len > 0) m.len -= 1 else return -1;
        }
        return 0;
    }
    fn terminated(ptr: *anyopaque) callconv(.c) c_int {
        return @intFromBool(cast(ptr).done);
    }
    fn fill(ptr: *anyopaque, words: [*]i32, n: c_int) callconv(.c) c_int {
        const m = cast(ptr);
        const bits: [*]u32 = @ptrCast(words);
        @memset(bits[0..@intCast(n)], 0);
        for (0..lanes.fake.vocab) |token| if (m.permits(@intCast(token))) {
            bits[token / 32] |= @as(u32, 1) << @intCast(token % 32);
        };
        return 0;
    }
    fn drafts(_: *anyopaque, _: [*]i32, _: c_int) callconv(.c) c_int {
        return 0;
    }
};

pub fn library() lanes.grammar.Library {
    var f = lanes.grammar_fake.compiler().f;
    f.compile = Policy.compile;
    f.free = Policy.free;
    f.matcher = State.matcher;
    f.matcher_free = State.matcherFree;
    f.accept = State.accept;
    f.rollback = State.rollback;
    f.terminated = State.terminated;
    f.fill = State.fill;
    f.drafts = State.drafts;
    f.budget = null;
    return f;
}
