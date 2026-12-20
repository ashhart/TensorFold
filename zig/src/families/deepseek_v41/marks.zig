//! TF_DSV41_GRAPH_MARKS: timing events at a row window's block-group boundaries, inside its graphs and read back.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");

/// Events a window's marks hold; a mark is a graph node and an event, so the ring is capped.
pub const max = 16;
/// Groups a plan reports: the spans between its consecutive marks.
pub const max_groups = max - 1;

/// How a window that recorded marks reached the GPU (a capture's own span is not a replay's).
pub const Kind = enum { none, replay, eager, capture };

/// A window's marks: the call index each mark precedes (the closing one: the window's length) and the stride used.
pub const Plan = struct {
    at: [max]u32 = @splat(0),
    n: u32 = 0,
    /// block groups the program holds, and the groups between two marks once the cap widened the stride
    blocks: u32 = 0,
    wide: u32 = 0,

    fn add(p: *Plan, at: u32) void {
        if (p.n >= max or (p.n > 0 and at <= p.at[p.n - 1])) return;
        p.at[p.n] = at;
        p.n += 1;
    }

    /// A mark before the first call, one before every `wide`-th block group's first call, and one at the window's end.
    pub fn plan(p: *Plan, cs: []const calls.Call, stride: u32) void {
        p.* = .{};
        if (stride == 0 or cs.len == 0) return;
        var blocks: u32 = 0;
        for (cs) |c| {
            if (c.begin == .layer) blocks += 1;
        }
        if (blocks == 0) return;
        // the leading and closing marks take two of the ring, so the boundaries are widened rather than dropped
        const room: u32 = max - 2;
        const wide = @max(stride, (blocks + room - 1) / room);
        p.blocks = blocks;
        p.wide = wide;
        p.add(0);
        var seen: u32 = 0;
        for (cs, 0..) |c, i| {
            if (c.begin != .layer) continue;
            if (seen % wide == 0) p.add(@intCast(i));
            seen += 1;
        }
        p.add(@intCast(cs.len));
    }

    /// Whether the plan's next mark is the one due before call `i`, `base` calls into the window.
    pub fn due(p: *const Plan, next: u32, base: u32, i: u32) bool {
        return next < p.n and p.at[next] == base + i;
    }
};

/// The marks' events, the plan of the window being recorded, and the means of the replays read so far.
pub const Marks = struct {
    stride: u32,
    /// the timing events: a window's ring, then the round's own pair (outside the graph, the comparator)
    all: [max + 2]cuda.Event = undefined,
    made: usize = 0,
    /// the window's plan, the mark the next record uses, and whether this window's marks are recorded
    p: Plan = .{},
    next: u32 = 0,
    armed: bool = false,
    /// the plan and kind of the window recorded last, read at the next one
    last: Plan = .{},
    pending: Kind = .none,
    /// the groups per read (a later plan of another shape is skipped, never mixed into the means)
    shape: u32 = 0,
    sums: [max_groups]f64 = @splat(0),
    span: f64 = 0,
    round: f64 = 0,
    reads: u64 = 0,
    replays: u64 = 0,
    eager: u64 = 0,
    captures: u64 = 0,
    skipped: u64 = 0,

    pub fn create(gpa: std.mem.Allocator, d: *const cuda.Driver, stride: u32) !*Marks {
        const m = try gpa.create(Marks);
        m.* = .{ .stride = stride };
        errdefer m.destroy(gpa);
        for (&m.all) |*e| {
            e.* = try cuda.Event.init(d, true);
            m.made += 1;
        }
        return m;
    }

    pub fn destroy(m: *Marks, gpa: std.mem.Allocator) void {
        for (m.all[0..m.made]) |e| {
            var x = e;
            x.deinit();
        }
        m.made = 0;
        gpa.destroy(m);
    }

    /// The plan of the window about to run: the whole program, so a split window's two graphs share it.
    pub fn planWindow(m: *Marks, cs: []const calls.Call) void {
        m.p.plan(cs, m.stride);
        m.next = 0;
    }

    /// A timing event's record on `s`: an external node inside a capture, a plain record when eager.
    pub fn record(ev: cuda.Event, s: cuda.Stream) !void {
        if (try cuda.graph.captureStatus(s) != .none) return ev.recordExternal(s);
        return ev.record(s);
    }

    /// Brackets the window's launches: the round's start mark goes on the stream before any of them.
    pub fn roundStart(m: *Marks, s: cuda.Stream) !void {
        m.armed = true;
        try record(m.all[max], s);
    }

    /// Closes the bracket and remembers what to read: the marks a replay leaves, or a capture's once.
    pub fn roundEnd(m: *Marks, s: cuda.Stream, kind: Kind) !void {
        m.armed = false;
        try record(m.all[max + 1], s);
        m.last = m.p;
        m.pending = kind;
    }

    /// Reads the previous window's marks when the GPU has passed them; never waits, so an unready window is skipped.
    pub fn readPending(m: *Marks) void {
        const kind = m.pending;
        if (kind == .none) return;
        m.pending = .none;
        if (kind == .capture) {
            m.captures += 1;
            return;
        }
        const n: usize = m.last.n;
        if (n < 2 or !(m.all[max + 1].done() catch false)) {
            m.skipped += 1;
            return;
        }
        var vals: [max_groups]f32 = @splat(0);
        var span: f32 = 0;
        for (1..n) |i| {
            const v = m.all[i - 1].elapsedMs(m.all[i]) catch {
                m.skipped += 1;
                return;
            };
            vals[i - 1] = v;
            span += v;
        }
        const rnd = m.all[max].elapsedMs(m.all[max + 1]) catch 0;
        m.absorb(vals[0 .. n - 1], span, rnd, kind);
    }

    /// Adds one read to the means: `vals[i]` is mark `i` to mark `i + 1`, `round` the whole window's stream span.
    pub fn absorb(m: *Marks, vals: []const f32, span: f32, round: f32, kind: Kind) void {
        // a capture's round pair includes the instantiation, so only replays and eager windows join the means
        if (kind != .replay and kind != .eager) return;
        const n: u32 = @intCast(vals.len);
        if (m.shape == 0) m.shape = n;
        if (m.shape != n or n == 0) {
            m.skipped += 1;
            return;
        }
        for (vals, 0..) |v, i| m.sums[i] += v;
        m.span += span;
        m.round += round;
        m.reads += 1;
        if (kind == .replay) m.replays += 1 else m.eager += 1;
    }

    /// The phases report's "graph_marks" object, beside the engram and rowgraphs objects and disturbing neither.
    pub fn writeJson(m: *const Marks, w: *std.Io.Writer) !void {
        const reads = @max(m.reads, 1);
        const per = 1 / @as(f64, @floatFromInt(reads));
        const groups: usize = m.shape;
        var sum: f64 = 0;
        for (m.sums[0..groups]) |v| sum += v;
        try w.print(", \"graph_marks\": {{\"marks\": {d}, \"groups\": [", .{m.shape + 1});
        for (m.sums[0..groups], 0..) |v, i| {
            if (i > 0) try w.writeAll(", ");
            try w.print("{d:.4}", .{v * per});
        }
        // the plan's call indexes and the stride, so a reader can tell which blocks a group covers
        try w.writeAll("], \"at\": [");
        for (m.last.at[0..m.last.n], 0..) |x, i| {
            if (i > 0) try w.writeAll(", ");
            try w.print("{d}", .{x});
        }
        try w.print("], \"blocks\": {d}, \"stride\": {d}, \"sum_ms\": {d:.4}, \"span_ms\": {d:.4}, \"round_ms\": {d:.4}, \"replays\": {d}, \"eager\": {d}, \"captures\": {d}, \"skipped\": {d}}}", .{ m.last.blocks, @max(m.last.wide, m.stride), sum * per, m.span * per, m.round * per, m.replays, m.eager, m.captures, m.skipped });
    }
};

/// A program of `blocks` block groups: two calls each, the first carrying the layer's scope start.
pub fn testProgram(a: std.mem.Allocator, blocks: usize) ![]calls.Call {
    const cs = try a.alloc(calls.Call, 2 + 2 * blocks + 1);
    cs[0] = .{ .triton = false, .name = "glue.positions", .args = &.{}, .begin = .window };
    cs[1] = .{ .triton = false, .name = "glue.embed", .args = &.{} };
    for (0..blocks) |i| {
        cs[2 + 2 * i] = .{ .triton = false, .name = "x.y", .args = &.{}, .begin = if (i == 0) .none else .layer };
        cs[3 + 2 * i] = .{ .triton = false, .name = "x.y", .args = &.{} };
    }
    cs[cs.len - 1] = .{ .triton = false, .name = "x.y", .args = &.{} };
    return cs;
}

test "graph marks: a stride places a mark every n-th block group, between a start and an end mark" {
    const a = std.testing.allocator;
    const cs = try testProgram(a, 40);
    defer a.free(cs);
    var p: Plan = .{};
    p.plan(cs, 4);
    // 39 groups start a layer (layer 0 opens the window), every fourth of them marks: 0, 4, ... 36
    try std.testing.expectEqual(@as(u32, 39), p.blocks);
    try std.testing.expectEqual(@as(u32, 4), p.wide);
    try std.testing.expectEqual(@as(u32, 1 + 10 + 1), p.n);
    try std.testing.expectEqual(@as(u32, 0), p.at[0]);
    // layer 1's first call is the fixture's fifth (two glue steps and layer 0 lead it), then every fourth group
    try std.testing.expectEqual(@as(u32, 4), p.at[1]);
    try std.testing.expectEqual(@as(u32, 12), p.at[2]);
    try std.testing.expectEqual(@as(u32, @intCast(cs.len)), p.at[p.n - 1]);
    for (1..p.n) |i| try std.testing.expect(p.at[i] > p.at[i - 1]);
}

test "graph marks: 0 takes no mark, and a stride past the block count still marks the first group" {
    const a = std.testing.allocator;
    const cs = try testProgram(a, 8);
    defer a.free(cs);
    var p: Plan = .{};
    p.plan(cs, 0);
    try std.testing.expectEqual(@as(u32, 0), p.n);
    p.plan(cs, 100);
    try std.testing.expectEqual(@as(u32, 3), p.n);
    try std.testing.expectEqual(@as(u32, 100), p.wide);
    try std.testing.expectEqual(@as(u32, 4), p.at[1]);
}

test "graph marks: the cap widens the stride so the ring holds every mark" {
    const a = std.testing.allocator;
    const cs = try testProgram(a, 61);
    defer a.free(cs);
    var p: Plan = .{};
    p.plan(cs, 1);
    // 60 groups, 14 marks besides the two ends: one every ceil(60 / 14) = 5 groups, 12 boundaries
    try std.testing.expectEqual(@as(u32, 5), p.wide);
    try std.testing.expectEqual(@as(u32, 14), p.n);
    try std.testing.expect(p.n <= max);
    try std.testing.expectEqual(@as(u32, @intCast(cs.len)), p.at[p.n - 1]);
}

test "graph marks: a split window's second graph records the marks from its own first call on" {
    const a = std.testing.allocator;
    const cs = try testProgram(a, 12);
    defer a.free(cs);
    var p: Plan = .{};
    p.plan(cs, 2);
    // the head graph issues calls 0..split, the tail the rest; each mark is recorded once across the two
    const split: u32 = 5;
    const len: u32 = @intCast(cs.len);
    var next: u32 = 0;
    var i: u32 = 0;
    while (i <= split) : (i += 1) if (Plan.due(&p, next, 0, i)) {
        next += 1;
    };
    const head = next;
    var got: u32 = 0;
    i = 0;
    while (i <= len - split) : (i += 1) if (Plan.due(&p, next, split, i)) {
        // the mark is recorded before the call the plan names, so a shifted offset shows here, not in a count
        try std.testing.expectEqual(p.at[next], split + i);
        next += 1;
        got += 1;
    };
    try std.testing.expect(head > 0 and got > 0);
    try std.testing.expectEqual(p.n - head, got);
    try std.testing.expectEqual(p.n, next);
    try std.testing.expectEqual(len, p.at[p.n - 1]);
}

test "graph marks: the readback's groups sum to the span it reports, and one shape only is mixed" {
    var m: Marks = .{ .stride = 4 };
    m.last = .{ .n = 5, .blocks = 39, .wide = 4 };
    for ([_]u32{ 0, 10, 20, 30, 40 }, 0..) |x, i| m.last.at[i] = x;
    m.absorb(&.{ 1.5, 2.25, 3.75, 4.5 }, 12, 12.4, .replay);
    m.absorb(&.{ 0.5, 0.75, 1.25, 1.5 }, 4, 4.2, .replay);
    try std.testing.expectEqual(@as(u64, 2), m.reads);
    try std.testing.expectEqual(@as(u64, 2), m.replays);
    var sum: f64 = 0;
    for (m.sums[0..m.shape]) |v| sum += v;
    try std.testing.expectApproxEqAbs(m.span, sum, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), m.span / 2, 1e-9);
    // four groups, then three: the second is skipped rather than mixed into the first's means
    m.absorb(&.{ 1, 1, 1 }, 3, 3, .replay);
    try std.testing.expectEqual(@as(u64, 2), m.reads);
    try std.testing.expectEqual(@as(u64, 1), m.skipped);
    m.absorb(&.{ 1, 1, 1, 1 }, 4, 4, .capture);
    try std.testing.expectEqual(@as(u64, 2), m.reads);
    try std.testing.expectEqual(@as(u64, 0), m.captures);
}

test "graph marks: the phases object carries the groups, their sum and the round's own span" {
    var m: Marks = .{ .stride = 4 };
    m.last = .{ .n = 4, .blocks = 39, .wide = 4 };
    for ([_]u32{ 0, 12, 24, 36 }, 0..) |x, i| m.last.at[i] = x;
    m.absorb(&.{ 2.5, 3.5, 4 }, 10, 10.25, .replay);
    var w: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer w.deinit();
    // the object is appended to a report already holding a key, as the phases Extra writer does
    try w.writer.writeAll("{\"rowgraphs\": {}");
    try m.writeJson(&w.writer);
    try w.writer.writeAll("}");
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, w.written(), .{});
    defer parsed.deinit();
    const o = parsed.value.object.get("graph_marks").?.object;
    try std.testing.expectEqual(@as(i64, 4), o.get("marks").?.integer);
    try std.testing.expectEqual(@as(i64, 39), o.get("blocks").?.integer);
    try std.testing.expectEqual(@as(i64, 4), o.get("stride").?.integer);
    try std.testing.expectEqual(@as(i64, 1), o.get("replays").?.integer);
    const at = o.get("at").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), at.len);
    try std.testing.expectEqual(@as(i64, 36), at[3].integer);
    const groups = o.get("groups").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), groups.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), groups[0].float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), o.get("sum_ms").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), o.get("span_ms").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 10.25), o.get("round_ms").?.float, 1e-6);
}
