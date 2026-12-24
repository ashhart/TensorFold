//! moe.zig's encodeFused launches in source order: the shared w2 beside the routed down, no wave races its join.
const std = @import("std");

const moe = @embedFile("moe.zig");

/// A launch line of encodeFused: what it reads and writes, and the tokens its line must carry.
const Op = struct {
    name: []const u8,
    needle: []const u8,
    reads: []const []const u8 = &.{},
    writes: []const []const u8 = &.{},
    tokens: []const []const u8 = &.{},
};

const ops = [_]Op{
    .{ .name = "barrier", .needle = "e.barrier();" },
    .{ .name = "gatePlan", .needle = "g.gatePlan", .reads = &.{ "hn2", "gate_w", "image" }, .writes = &.{ "logits", "picks", "wts", "plan", "sync" }, .tokens = &.{ "rt", "s.plan", "s.hn2", "w.gate_w", "s.sync" } },
    .{ .name = "mv", .needle = "try g.mv(", .reads = &.{ "hn2", "gate_w" }, .writes = &.{"logits"}, .tokens = &.{ "s.hn2", "w.gate_w", "s.logits" } },
    .{ .name = "sharedUp", .needle = "try sharedUp(", .reads = &.{ "hq2", "w13" }, .writes = &.{ "sg", "su" }, .tokens = &.{"s.hq2"} },
    .{ .name = "quant", .needle = "ex.quant(", .reads = &.{"hn2"}, .writes = &.{ "xq", "xqs" }, .tokens = &.{ "s.hn2", "s.xq", "s.xqs" } },
    .{ .name = "mixFinish", .needle = "f.mixFinish(", .reads = &.{"mix.part"}, .writes = &.{"mix.out"} },
    .{ .name = "route", .needle = "g.route(", .reads = &.{ "logits", "image" }, .writes = &.{ "picks", "wts" }, .tokens = &.{"rt"} },
    .{ .name = "swiglu", .needle = "f.swiglu(", .reads = &.{ "sg", "su" }, .writes = &.{ "sact", "sactq" }, .tokens = &.{ "s.sg", "s.su", "s.sact", "s.sactq" } },
    .{ .name = "use", .needle = "ex.use(" },
    .{ .name = "plan", .needle = "ex.plan(", .reads = &.{"picks"}, .writes = &.{"plan"}, .tokens = &.{"route"} },
    .{ .name = "xdecUp", .needle = "pipelines.xdec.encodeUp(", .reads = &.{ "hq2", "table", "plan", "wts" }, .writes = &.{"act"}, .tokens = &.{ "s.hq2", "table", "route", "s.act" } },
    .{ .name = "upCoded", .needle = "ex.upCoded(", .reads = &.{ "xq", "xqs", "table", "plan", "wts" }, .writes = &.{"act"}, .tokens = &.{ "s.xq", "s.xqs", "table", "route", "s.act" } },
    .{ .name = "sharedDown", .needle = "try sharedDown(", .reads = &.{ "sactq", "w2" }, .writes = &.{"sout"}, .tokens = &.{"s.sactq"} },
    .{ .name = "xdecDown", .needle = "pipelines.xdec.encodeDown(", .reads = &.{ "act", "table", "plan" }, .writes = &.{"eout"}, .tokens = &.{ "s.act", "table", "route", "s.eout" } },
    .{ .name = "down", .needle = "ex.down(", .reads = &.{ "act", "table", "plan" }, .writes = &.{"eout"}, .tokens = &.{ "s.act", "table", "route", "s.eout" } },
    .{ .name = "join", .needle = "joinWith(x, e, sh, j, call, next);", .reads = &.{ "eout", "plan", "ones", "picks", "sout", "mout", "res" }, .writes = &.{ "out", "yr" } },
};

const Seq = struct {
    items: [32]*const Op = undefined,
    len: usize = 0,

    fn add(q: *Seq, op: *const Op) void {
        q.items[q.len] = op;
        q.len += 1;
    }

    fn slice(q: *const Seq) []const *const Op {
        return q.items[0..q.len];
    }

    fn names(q: *const Seq, buf: []u8) []const u8 {
        var n: usize = 0;
        for (q.slice()) |op| {
            @memcpy(buf[n..][0..op.name.len], op.name);
            buf[n + op.name.len] = ' ';
            n += op.name.len + 1;
        }
        return buf[0..n];
    }

    fn without(q: *const Seq, from: usize, count: usize) Seq {
        var out: Seq = .{};
        for (q.slice(), 0..) |op, i| if (i < from or i >= from + count) out.add(op);
        return out;
    }

    fn moved(q: *const Seq, from: usize, to: usize) Seq {
        var rest = q.without(from, 1);
        @memmove(rest.items[to + 1 .. rest.len + 1], rest.items[to..rest.len]);
        rest.items[to] = q.items[from];
        rest.len += 1;
        return rest;
    }

    fn find(q: *const Seq, name: []const u8, nth: usize) usize {
        var seen: usize = 0;
        for (q.slice(), 0..) |op, i| if (std.mem.eql(u8, op.name, name)) {
            if (seen == nth) return i;
            seen += 1;
        };
        unreachable;
    }
};

/// The launch lines of `text` in order; a line that is a launch matches exactly one op and carries its tokens.
fn launches(text: []const u8) !Seq {
    var out: Seq = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " ");
        if (std.mem.startsWith(u8, line, "//")) continue;
        var hit: ?*const Op = null;
        for (&ops) |*op| if (std.mem.indexOf(u8, line, op.needle) != null) {
            if (hit != null) return error.AmbiguousLaunch;
            hit = op;
        };
        const op = hit orelse continue;
        for (op.tokens) |t| if (std.mem.indexOf(u8, line, t) == null) return error.LaunchLineChanged;
        out.add(op);
    }
    return out;
}

fn meets(a: []const []const u8, b: []const []const u8) ?[]const u8 {
    for (a) |x| for (b) |y| if (std.mem.eql(u8, x, y)) return x;
    return null;
}

/// The first race: in one wave, a launch writing what another touches; or a read no earlier wave wrote.
fn race(seq: []const *const Op) ?[]const u8 {
    var wave: [32]usize = undefined;
    var w: usize = 0;
    for (seq, 0..) |op, i| {
        if (std.mem.eql(u8, op.name, "barrier")) w += 1;
        wave[i] = w;
    }
    for (seq, 0..) |a, i| for (seq[i + 1 ..], i + 1..) |b, j| if (wave[i] == wave[j]) {
        if (meets(a.writes, b.reads) orelse meets(a.writes, b.writes) orelse meets(b.writes, a.reads)) |buf| return buf;
    };
    for (seq, 0..) |b, j| for (b.reads) |r| {
        var made = false;
        var before = false;
        for (seq, 0..) |a, i| if (meets(a.writes, &.{r}) != null) {
            made = true;
            if (wave[i] < wave[j]) before = true;
        };
        if (made and !before) return r;
    };
    return null;
}

fn body(name: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, moe, name).?;
    const end = std.mem.indexOfPos(u8, moe, at, "\n}\n").?;
    return moe[at..end];
}

/// encodeFused's planned path (gate, route and plan in one launch) and the separate one after it.
fn paths() ![2]Seq {
    const f = body("pub fn encodeFused(");
    const at = std.mem.indexOf(u8, f, "if (sh.plan) |pp| {").?;
    const end = std.mem.indexOfPos(u8, f, at, "return joinWith(x, e, sh, j, call, next);").?;
    const line_end = std.mem.indexOfScalarPos(u8, f, end, '\n').?;
    return .{ try launches(f[at..line_end]), try launches(f[line_end..]) };
}

test "moe order: both paths launch in this order, the shared w2 after the up's barrier and beside the routed down" {
    const p = try paths();
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings("gatePlan gatePlan sharedUp quant barrier mixFinish swiglu use xdecUp barrier sharedDown xdecDown " ++
        "barrier upCoded barrier sharedDown down barrier join ", p[0].names(&buf));
    try std.testing.expectEqualStrings("mv sharedUp barrier mixFinish route swiglu barrier use plan quant barrier upCoded barrier " ++
        "sharedDown down barrier join ", p[1].names(&buf));
}

test "moe order: no wave of either path races, and sout is written one barrier before the join reads it" {
    const p = try paths();
    const planned = p[0].without(1, 1);
    const xdec = planned.without(planned.find("upCoded", 0), 5);
    const coded = planned.without(planned.find("xdecUp", 0), 5);
    const separate = p[1];
    for ([_]Seq{ xdec, coded, separate }) |q| {
        try std.testing.expectEqual(@as(?[]const u8, null), race(q.slice()));
        const down = q.find("sharedDown", 0);
        try std.testing.expectEqualStrings("barrier", q.items[down - 1].name);
        try std.testing.expectEqualStrings("barrier", q.items[q.find("join", 0) - 1].name);
    }
    // 805796615's separate path ran the w2 beside plan and act_quant: race-free too, with the same launch
    const before = separate.moved(separate.find("sharedDown", 0), separate.find("quant", 0) + 1);
    try std.testing.expectEqual(@as(?[]const u8, null), race(before.slice()));
}

test "moe order: the w2 is one launch of its arguments before the move, and every join reads its sout" {
    try std.testing.expect(std.mem.indexOf(u8, moe, "fn sharedDown(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, in: ctx_.Ref) !void {\n" ++
        "    try x.proj(e, in, w.shared[1], x.s.sout, false);\n}\n") != null);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, moe, "w.shared[1]"));
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, moe, "try sharedDown(x, e, w, s.sactq);"));
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, body("fn joinWith("), "s.sout"));
}

test "moe order: planted races are caught: the w2 in the join's wave or the SwiGLU's, ahead of it, or a lost barrier" {
    const separate = (try paths())[1];
    const w2 = separate.find("sharedDown", 0);
    const join = separate.find("join", 0);
    const in_join = separate.moved(w2, join - 1);
    try std.testing.expectEqualStrings("sout", race(in_join.slice()).?);
    const in_swiglu = separate.moved(w2, separate.find("swiglu", 0) + 1);
    try std.testing.expectEqualStrings("sactq", race(in_swiglu.slice()).?);
    const first = separate.moved(w2, 0);
    try std.testing.expectEqualStrings("sactq", race(first.slice()).?);
    const no_barrier = separate.without(join - 1, 1);
    try std.testing.expect(race(no_barrier.slice()) != null);
    try std.testing.expectError(error.LaunchLineChanged, launches("    f.swiglu(&x.p.fused, e, s.sg, s.su, s.sact, s.other);"));
    try std.testing.expectError(error.AmbiguousLaunch, launches("ex.down(ex.quant("));
}
