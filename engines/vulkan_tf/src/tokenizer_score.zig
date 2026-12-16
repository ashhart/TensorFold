//! Score-ranked Metaspace merging in O(N log N) that picks the same pair as the quadratic scan at every step.
const std = @import("std");

pub const Sym = @import("tokenizer_bpe.zig").Sym;

/// Symbol counts up to this keep the in-place scan.
pub const scan_max = 32;

const none = std.math.maxInt(u32);

const Node = struct { id: u32, start: usize, len: usize, prev: u32, next: u32, ver: u32, alive: bool };

const Cand = struct { score: f32, left: u32, right: u32, lver: u32, rver: u32, id: u32 };

fn byPos(_: void, x: Cand, y: Cand) std.math.Order {
    return std.math.order(x.left, y.left);
}

fn byScore(_: void, x: Cand, y: Cand) std.math.Order {
    if (x.score > y.score) return .lt;
    if (x.score < y.score) return .gt;
    return std.math.order(x.left, y.left);
}

const State = struct {
    a: std.mem.Allocator,
    bytes: []const u8,
    nodes: []Node,
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    scores: []const f32,
    by_pos: std.PriorityQueue(Cand, void, byPos) = .empty,
    by_score: std.PriorityQueue(Cand, void, byScore) = .empty,

    fn valid(s: *const State, c: Cand) bool {
        const l = s.nodes[c.left];
        return l.alive and l.next == c.right and l.ver == c.lver and s.nodes[c.right].ver == c.rver;
    }

    fn offer(s: *State, u: u32, v: u32) !void {
        const l = s.nodes[u];
        const mid = s.piece_to_id.get(s.bytes[l.start .. l.start + l.len + s.nodes[v].len]) orelse return;
        if (mid >= s.scores.len) return;
        const c: Cand = .{ .score = s.scores[mid], .left = u, .right = v, .lver = l.ver, .rver = s.nodes[v].ver, .id = mid };
        try s.by_pos.push(s.a, c);
        if (!std.math.isNan(c.score)) try s.by_score.push(s.a, c);
    }

    /// The scan keeps its first mergeable pair unless a later one scores strictly higher: NaN wins only leftmost.
    fn next(s: *State) ?Cand {
        while (s.by_pos.peek()) |c| {
            if (s.valid(c)) break;
            _ = s.by_pos.pop();
        }
        const lead = s.by_pos.peek() orelse return null;
        if (std.math.isNan(lead.score)) return lead;
        while (s.by_score.peek()) |c| {
            if (s.valid(c)) return c;
            _ = s.by_score.pop();
        }
        unreachable;
    }
};

/// Merges `syms` (over `bytes`) by vocabulary score and appends the resulting ids to `out`.
pub fn mergeByScore(
    a: std.mem.Allocator,
    bytes: []const u8,
    syms: []const Sym,
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    scores: []const f32,
    out: *std.ArrayList(u32),
) !void {
    if (syms.len >= none) return error.OutOfMemory;
    if (syms.len == 0) return;
    const nodes = try a.alloc(Node, syms.len);
    defer a.free(nodes);
    for (syms, nodes, 0..) |sym, *n, k| {
        const prev: u32 = if (k == 0) none else @intCast(k - 1);
        const nxt: u32 = if (k + 1 == syms.len) none else @intCast(k + 1);
        n.* = .{ .id = sym.id, .start = sym.start, .len = sym.len, .prev = prev, .next = nxt, .ver = 0, .alive = true };
    }
    var s: State = .{ .a = a, .bytes = bytes, .nodes = nodes, .piece_to_id = piece_to_id, .scores = scores };
    defer s.by_pos.deinit(a);
    defer s.by_score.deinit(a);
    for (1..syms.len) |k| try s.offer(@intCast(k - 1), @intCast(k));

    while (s.next()) |c| {
        const u = c.left;
        const w = nodes[c.right].next;
        nodes[u].id = c.id;
        nodes[u].len += nodes[c.right].len;
        nodes[u].ver += 1;
        nodes[u].next = w;
        nodes[c.right].alive = false;
        if (w != none) nodes[w].prev = u;
        if (nodes[u].prev != none) try s.offer(nodes[u].prev, u);
        if (w != none) try s.offer(u, w);
    }

    try out.ensureUnusedCapacity(a, syms.len);
    var cur: u32 = if (syms.len == 0) none else 0;
    while (cur != none) : (cur = nodes[cur].next) out.appendAssumeCapacity(nodes[cur].id);
}

test {
    _ = @import("tokenizer_score_test.zig");
}

test "tokenizer_score: merge accepts empty and singleton inputs" {
    const a = std.testing.allocator;
    var empty_map: std.StringHashMapUnmanaged(u32) = .empty;
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.append(a, 77);

    var zero_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try mergeByScore(zero_alloc.allocator(), "", &.{}, &empty_map, &.{}, &out);
    try std.testing.expectEqualSlices(u32, &.{77}, out.items);

    const single = [_]Sym{.{ .id = 7, .start = 0, .len = 1 }};
    try mergeByScore(a, "x", &single, &empty_map, &.{}, &out);
    try std.testing.expectEqualSlices(u32, &.{ 77, 7 }, out.items);

    var map: std.StringHashMapUnmanaged(u32) = .empty;
    defer map.deinit(a);
    try map.put(a, "ab", 3);
    const neg_inf = -std.math.inf(f32);
    const scores = [_]f32{ neg_inf, neg_inf, neg_inf, 1.0 };
    const pair = [_]Sym{
        .{ .id = 1, .start = 0, .len = 1 },
        .{ .id = 2, .start = 1, .len = 1 },
    };
    out.clearRetainingCapacity();
    try mergeByScore(a, "ab", &pair, &map, &scores, &out);
    try std.testing.expectEqualSlices(u32, &.{3}, out.items);
}
