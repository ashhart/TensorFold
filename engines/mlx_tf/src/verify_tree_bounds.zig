//! Pure admission and metadata for tree verification before any staging buffer is borrowed.
const std = @import("std");
const tree = @import("tree_steps.zig");

pub const Error = tree.Error || error{ EmptyPrompt, BatchTooLarge, PositionOverflow, ContextLengthExceeded };
pub const Mask = [4]u32;

pub const Limits = struct {
    token_count: usize,
    verify_rows: usize,
    pos: u32,
    max_context: u32,
    is_tree: bool,
};

pub const Metadata = struct {
    rows: u32,
    slots_needed: u32,
    depths: [tree.max_rows]u32,
    positions: [tree.max_rows]u32,
    slots: [tree.max_rows]u32,
    seq_lens: [tree.max_rows]u32,
    masks: [tree.max_rows]Mask,
    windows: [tree.max_rows][4]u32,
    steps: [tree.max_rows]u32,
};

/// Only entries below rows are initialized; all refusals precede depth and mask construction.
pub fn build(parents: []const i32, limits: Limits) Error!Metadata {
    const n = limits.token_count;
    if (n == 0) return error.EmptyPrompt;
    if (n > limits.verify_rows or parents.len != n) return error.BatchTooLarge;
    if (n > tree.max_rows or n > @bitSizeOf(Mask)) return error.TreeTooLarge;
    const rows: u32 = @intCast(n);
    if (rows > std.math.maxInt(u32) - limits.pos) return error.PositionOverflow;
    if (limits.pos + rows > limits.max_context) return error.ContextLengthExceeded;

    var meta: Metadata = undefined;
    meta.rows = rows;
    meta.slots_needed = if (limits.is_tree)
        try tree.compileTreeSteps(parents, meta.steps[0..n])
    else blk: {
        try tree.checkParents(parents);
        for (parents, 0..) |p, r| {
            if (p != @as(i32, @intCast(r)) - 1) return error.BadParent;
        }
        for (0..n) |r| meta.steps[r] = @intCast(r);
        break :blk 0;
    };

    for (parents, 0..) |p, r| {
        meta.depths[r] = if (p < 0) 0 else meta.depths[@intCast(p)] + 1;
        meta.positions[r] = limits.pos + meta.depths[r];
        meta.slots[r] = limits.pos + @as(u32, @intCast(r));
        meta.seq_lens[r] = meta.slots[r] + 1;

        var mask: Mask = @splat(0);
        var cur: i32 = @intCast(r);
        while (cur >= 0) {
            const uc: u32 = @intCast(cur);
            mask[uc >> 5] |= @as(u32, 1) << @intCast(uc & 31);
            cur = parents[uc];
        }
        meta.masks[r] = mask;

        var w: [4]u32 = undefined;
        var node: i32 = @intCast(r);
        var back_from_root: u32 = 0;
        var tap_i: usize = w.len;
        while (tap_i > 0) {
            tap_i -= 1;
            if (node >= 0) {
                w[tap_i] = 3 + @as(u32, @intCast(node));
                node = parents[@intCast(node)];
            } else {
                w[tap_i] = if (back_from_root < 3) 2 - back_from_root else 0;
                back_from_root += 1;
            }
        }
        meta.windows[r] = w;
    }
    return meta;
}
