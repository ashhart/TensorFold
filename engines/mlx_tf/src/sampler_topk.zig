//! Exact top-k ordering with a bounded worst-first heap for small retained prefixes.
const std = @import("std");

pub const Cand = struct { id: u32, prob: f32 };

pub fn lessThan(_: void, lhs: Cand, rhs: Cand) bool {
    if (lhs.prob != rhs.prob) return lhs.prob > rhs.prob;
    return lhs.id < rhs.id;
}

pub fn sort(items: []Cand, top_k: u32) usize {
    return sortContext(items, top_k, {}, lessThan);
}

pub fn sortContext(items: []Cand, top_k: u32, ctx: anytype, comptime less: fn (@TypeOf(ctx), Cand, Cand) bool) usize {
    const keep = if (top_k == 0) items.len else @min(items.len, top_k);
    if (keep == 0) return 0;
    // Full sorting avoids heap overhead for large k and preserves the reference's non-finite ordering.
    var use_heap = keep <= items.len / 4;
    if (use_heap) for (items) |c| {
        if (!std.math.isFinite(c.prob)) {
            use_heap = false;
            break;
        }
    };
    if (!use_heap) {
        std.mem.sort(Cand, items, ctx, less);
        return keep;
    }
    const heap = items[0..keep];
    var parent = keep / 2;
    while (parent > 0) {
        parent -= 1;
        siftDown(heap, parent, ctx, less);
    }
    for (items[keep..]) |c| {
        if (less(ctx, c, heap[0])) {
            heap[0] = c;
            siftDown(heap, 0, ctx, less);
        }
    }
    std.mem.sort(Cand, heap, ctx, less);
    return keep;
}

fn siftDown(heap: []Cand, start: usize, ctx: anytype, comptime less: fn (@TypeOf(ctx), Cand, Cand) bool) void {
    var parent = start;
    while (parent < heap.len / 2) {
        var child = parent * 2 + 1;
        if (child + 1 < heap.len and less(ctx, heap[child], heap[child + 1])) child += 1;
        if (!less(ctx, heap[parent], heap[child])) break;
        std.mem.swap(Cand, &heap[parent], &heap[child]);
        parent = child;
    }
}
