// Shared BPE merge engine: zero-alloc small-chunk path and O(N log N) linked-list heap path.
const std = @import("std");

pub const Sym = struct {
    id: u32,
    start: usize,
    len: usize,
};

pub const small_threshold: usize = 32;

const none_idx: u32 = std.math.maxInt(u32);

const Node = struct {
    id: u32,
    start: usize,
    len: usize,
    prev: u32,
    next: u32,
    alive: bool,
};

const MergeCand = struct {
    rank: u32,
    left: u32,
    right: u32,
    left_id: u32,
    right_id: u32,
    left_len: usize,
    right_len: usize,
};

fn candOrder(_: void, lhs: MergeCand, rhs: MergeCand) std.math.Order {
    if (lhs.rank != rhs.rank) return std.math.order(lhs.rank, rhs.rank);
    return std.math.order(lhs.left, rhs.left);
}

// In-place zero-allocation BPE merge for short symbol slices (<= small_threshold).
pub fn mergeSmall(
    a: std.mem.Allocator,
    bytes: []const u8,
    syms: []Sym,
    merges: *const std.AutoHashMapUnmanaged(u64, u32),
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    out: *std.ArrayList(u32),
) !void {
    var len = syms.len;
    while (len >= 2) {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_idx: usize = std.math.maxInt(usize);
        for (0..len - 1) |k| {
            const key = (@as(u64, syms[k].id) << 32) | @as(u64, syms[k + 1].id);
            if (merges.get(key)) |rank| {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_idx = k;
                }
            }
        }
        if (best_idx == std.math.maxInt(usize)) break;
        const merged_start = syms[best_idx].start;
        const merged_len = syms[best_idx].len + syms[best_idx + 1].len;
        const merged_id = piece_to_id.get(bytes[merged_start .. merged_start + merged_len]) orelse break;
        syms[best_idx] = .{ .id = merged_id, .start = merged_start, .len = merged_len };
        std.mem.copyForwards(Sym, syms[best_idx + 1 .. len - 1], syms[best_idx + 2 .. len]);
        len -= 1;
    }
    for (syms[0..len]) |s| try out.append(a, s.id);
}

// O(N log N) doubly-linked list + min-heap BPE merge matching leftmost rank tie-breaking exactly.
pub fn mergeHeap(
    a: std.mem.Allocator,
    bytes: []const u8,
    initial: []const Sym,
    merges: *const std.AutoHashMapUnmanaged(u64, u32),
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    out: *std.ArrayList(u32),
) !void {
    const n = initial.len;
    if (n == 0) return;
    if (n == 1) {
        try out.append(a, initial[0].id);
        return;
    }
    if (n >= none_idx) return error.OutOfMemory;

    const sentinel_rank: u32 = std.math.maxInt(u32);
    var first_k: usize = n;
    var first_rank: u32 = sentinel_rank;
    for (0..n - 1) |k| {
        const key = (@as(u64, initial[k].id) << 32) | @as(u64, initial[k + 1].id);
        if (merges.get(key)) |rank| {
            if (rank < sentinel_rank) {
                first_k = k;
                first_rank = rank;
                break;
            }
        }
    }
    if (first_k == n) {
        for (initial) |s| try out.append(a, s.id);
        return;
    }

    const nodes = try a.alloc(Node, n);
    defer a.free(nodes);
    for (initial, 0..) |s, k| {
        nodes[k] = .{
            .id = s.id,
            .start = s.start,
            .len = s.len,
            .prev = if (k == 0) none_idx else @intCast(k - 1),
            .next = if (k + 1 == n) none_idx else @intCast(k + 1),
            .alive = true,
        };
    }

    var pq: std.PriorityQueue(MergeCand, void, candOrder) = .empty;
    defer pq.deinit(a);
    try pq.ensureTotalCapacity(a, n);

    try pq.push(a, .{
        .rank = first_rank,
        .left = @intCast(first_k),
        .right = @intCast(first_k + 1),
        .left_id = nodes[first_k].id,
        .right_id = nodes[first_k + 1].id,
        .left_len = nodes[first_k].len,
        .right_len = nodes[first_k + 1].len,
    });
    for (first_k + 1..n - 1) |k| {
        const key = (@as(u64, nodes[k].id) << 32) | @as(u64, nodes[k + 1].id);
        if (merges.get(key)) |rank| {
            if (rank < sentinel_rank) {
                try pq.push(a, .{
                    .rank = rank,
                    .left = @intCast(k),
                    .right = @intCast(k + 1),
                    .left_id = nodes[k].id,
                    .right_id = nodes[k + 1].id,
                    .left_len = nodes[k].len,
                    .right_len = nodes[k + 1].len,
                });
            }
        }
    }

    while (pq.pop()) |cand| {
        const u = cand.left;
        const v = cand.right;
        if (!nodes[u].alive or nodes[u].next != v) continue;
        if (nodes[u].id != cand.left_id or nodes[v].id != cand.right_id) continue;
        if (nodes[u].len != cand.left_len or nodes[v].len != cand.right_len) continue;

        const merged_start = nodes[u].start;
        const merged_len = nodes[u].len + nodes[v].len;
        const merged_id = piece_to_id.get(bytes[merged_start .. merged_start + merged_len]) orelse break;

        nodes[u].id = merged_id;
        nodes[u].len = merged_len;
        const w = nodes[v].next;
        nodes[u].next = w;
        if (w != none_idx) nodes[w].prev = u;
        nodes[v].alive = false;

        const p = nodes[u].prev;
        if (p != none_idx) {
            const pkey = (@as(u64, nodes[p].id) << 32) | @as(u64, nodes[u].id);
            if (merges.get(pkey)) |prank| {
                if (prank < sentinel_rank) {
                    try pq.push(a, .{
                        .rank = prank,
                        .left = p,
                        .right = u,
                        .left_id = nodes[p].id,
                        .right_id = nodes[u].id,
                        .left_len = nodes[p].len,
                        .right_len = nodes[u].len,
                    });
                }
            }
        }
        if (w != none_idx) {
            const nkey = (@as(u64, nodes[u].id) << 32) | @as(u64, nodes[w].id);
            if (merges.get(nkey)) |nrank| {
                if (nrank < sentinel_rank) {
                    try pq.push(a, .{
                        .rank = nrank,
                        .left = u,
                        .right = w,
                        .left_id = nodes[u].id,
                        .right_id = nodes[w].id,
                        .left_len = nodes[u].len,
                        .right_len = nodes[w].len,
                    });
                }
            }
        }
    }

    var cur: u32 = 0;
    while (cur != none_idx) : (cur = nodes[cur].next) {
        try out.append(a, nodes[cur].id);
    }
}
