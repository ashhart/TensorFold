//! compileTreeSteps refusals and exact schedules against the unchecked base algorithm, without Metal.
const std = @import("std");
const tree = @import("tree_steps.zig");

// The base revision's body with its comments dropped: the oracle for every input it handled.
fn legacy(parents: []const i32, steps_out: []u32) u32 {
    const n = parents.len;
    var first_child: [128]i32 = @splat(-1);
    var next_sibling: [128]i32 = @splat(-1);
    var child_count: [128]u32 = @splat(0);

    var i: usize = n;
    while (i > 1) {
        i -= 1;
        const p: usize = @intCast(parents[i]);
        next_sibling[i] = first_child[p];
        first_child[p] = @intCast(i);
        child_count[p] += 1;
    }

    const Frame = struct { node: u32, restore_slot: u32, free_after_restore: bool };
    var stack: [128]Frame = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node = 0, .restore_slot = 0, .free_after_restore = false };
    sp += 1;

    var slot_used: [8]bool = @splat(false);
    var max_slots: u32 = 0;
    var out_i: usize = 0;

    while (sp > 0) {
        sp -= 1;
        const f = stack[sp];
        if (f.free_after_restore and f.restore_slot > 0) {
            slot_used[f.restore_slot - 1] = false;
        }

        var save_slot: u32 = 0;
        if (child_count[f.node] > 1) {
            for (0..8) |s| {
                if (!slot_used[s]) {
                    slot_used[s] = true;
                    save_slot = @intCast(s + 1);
                    if (save_slot > max_slots) max_slots = save_slot;
                    break;
                }
            }
        }

        steps_out[out_i] = f.node | (f.restore_slot << 16) | (save_slot << 24);
        out_i += 1;

        var kids: [128]u32 = undefined;
        var k_cnt: usize = 0;
        var ch = first_child[f.node];
        while (ch >= 0) {
            kids[k_cnt] = @intCast(ch);
            k_cnt += 1;
            ch = next_sibling[@intCast(ch)];
        }
        var ki: usize = k_cnt;
        while (ki > 0) {
            ki -= 1;
            const is_first = (ki == 0);
            const is_last = (ki + 1 == k_cnt);
            stack[sp] = .{
                .node = kids[ki],
                .restore_slot = if (is_first) 0 else save_slot,
                .free_after_restore = (!is_first and is_last),
            };
            sp += 1;
        }
    }

    return max_slots;
}

fn childCounts(parents: []const i32) [tree.max_rows]u32 {
    var counts: [tree.max_rows]u32 = @splat(0);
    for (parents[1..]) |p| counts[@intCast(p)] += 1;
    return counts;
}

fn legacyLostASlot(parents: []const i32, steps: []const u32) bool {
    const counts = childCounts(parents);
    for (steps[0..parents.len]) |s| {
        if (counts[s & 0xFFFF] > 1 and s >> 24 == 0) return true;
    }
    return false;
}

fn expectSameAsLegacy(parents: []const i32) !u32 {
    var want: [tree.max_rows]u32 = @splat(0xDEAD);
    var got: [tree.max_rows]u32 = @splat(0xDEAD);
    const want_slots = legacy(parents, &want);
    const got_slots = try tree.compileTreeSteps(parents, &got);
    try std.testing.expectEqual(want_slots, got_slots);
    try std.testing.expectEqualSlices(u32, &want, &got);
    return got_slots;
}

// Nested branches: each spine node's first child continues the spine and its second is a leaf; a chain pads to n rows.
fn caterpillar(buf: *[tree.max_rows + 1]i32, branches: usize, n: usize) []const i32 {
    buf[0] = -1;
    var spine: i32 = 0;
    var at: usize = 1;
    for (0..branches) |_| {
        buf[at] = spine;
        buf[at + 1] = spine;
        spine = @intCast(at);
        at += 2;
    }
    while (at < n) : (at += 1) {
        buf[at] = spine;
        spine = @intCast(at);
    }
    return buf[0..n];
}

test "tree steps: hand-checked schedules" {
    var steps: [12]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try tree.compileTreeSteps(&.{ -1, 0, 0 }, steps[0..3]));
    try std.testing.expectEqualSlices(u32, &.{ 0 | 1 << 24, 1, 2 | 1 << 16 }, steps[0..3]);
    try std.testing.expectEqual(@as(u32, 0), try tree.compileTreeSteps(&.{-1}, steps[0..1]));
    try std.testing.expectEqualSlices(u32, &.{0}, steps[0..1]);
    const check_tree = [12]i32{ -1, 0, 0, 0, 2, 2, 2, 5, 5, 5, 9, 9 };
    try std.testing.expectEqual(@as(u32, 3), try expectSameAsLegacy(&check_tree));
}

test "tree steps: exactly 128 rows compile like the base for a chain, a star and eight nested branches" {
    var buf: [tree.max_rows + 1]i32 = undefined;
    try std.testing.expectEqual(@as(u32, 0), try expectSameAsLegacy(caterpillar(&buf, 0, 128)));
    var star: [tree.max_rows]i32 = @splat(0);
    star[0] = -1;
    try std.testing.expectEqual(@as(u32, 1), try expectSameAsLegacy(&star));
    try std.testing.expectEqual(@as(u32, 8), try expectSameAsLegacy(caterpillar(&buf, 8, 128)));
    var steps: [tree.max_rows]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 8), try tree.compileTreeSteps(caterpillar(&buf, 8, 17), steps[0..17]));
}

test "tree steps: more than 128 rows is refused before any array is indexed" {
    var big: [1000]i32 = undefined;
    for (&big, 0..) |*p, i| p.* = @as(i32, @intCast(i)) - 1;
    var steps: [1000]u32 = @splat(0xDEAD);
    try std.testing.expectError(error.TreeTooLarge, tree.compileTreeSteps(big[0..129], &steps));
    try std.testing.expectError(error.TreeTooLarge, tree.compileTreeSteps(&big, &steps));
    try std.testing.expectError(error.TreeTooLarge, tree.checkParents(big[0..129]));
    for (steps) |s| try std.testing.expectEqual(@as(u32, 0xDEAD), s);
    try tree.checkParents(big[0..128]);
}

test "tree steps: empty trees, short outputs and parents outside the contract are refused" {
    var steps: [tree.max_rows]u32 = undefined;
    try std.testing.expectError(error.EmptyTree, tree.compileTreeSteps(&.{}, &steps));
    try std.testing.expectError(error.StepsTooSmall, tree.compileTreeSteps(&.{ -1, 0, 0 }, steps[0..2]));
    try std.testing.expectError(error.StepsTooSmall, tree.compileTreeSteps(&.{-1}, steps[0..0]));
    const bad = [_][]const i32{
        &.{0},             &.{ 0, 0 },                        &.{ -1, 1 },                    &.{ -1, 2, 0 },
        &.{ -1, -1 },      &.{ -1, 0, -5 },                   &.{ -1, 0, 200 },               &.{ -1, 0, 2 },
        &.{ -1, 0, 0, 3 }, &.{ -1, 0, std.math.maxInt(i32) }, &.{ -1, std.math.minInt(i32) },
    };
    for (bad) |parents| {
        try std.testing.expectError(error.BadParent, tree.compileTreeSteps(parents, &steps));
        try std.testing.expectError(error.BadParent, tree.checkParents(parents));
    }
}

test "tree steps: a ninth concurrent branch slot is refused where the base silently skipped the save" {
    var buf: [tree.max_rows + 1]i32 = undefined;
    var steps: [tree.max_rows]u32 = undefined;
    for ([_]usize{ 19, 20, 128 }) |n| {
        const parents = caterpillar(&buf, 9, n);
        try std.testing.expectError(error.TooManyBranchSlots, tree.compileTreeSteps(parents, &steps));
        var old: [tree.max_rows]u32 = undefined;
        try std.testing.expectEqual(@as(u32, 8), legacy(parents, &old));
        try std.testing.expect(legacyLostASlot(parents, &old));
    }
}

test "tree steps: every seeded random tree up to 128 rows matches the base or is one it mis-scheduled" {
    var prng: std.Random.DefaultPrng = .init(0x7EE5_7E95);
    const r = prng.random();
    var parents: [tree.max_rows]i32 = undefined;
    var matched: usize = 0;
    var refused: usize = 0;
    for (0..4000) |trial| {
        const n = 1 + trial % tree.max_rows;
        const reach = 1 + r.uintLessThan(usize, 8);
        parents[0] = -1;
        for (1..n) |i| {
            const lo = i -| reach;
            parents[i] = @intCast(if (r.boolean()) r.uintLessThan(usize, i) else lo + r.uintLessThan(usize, i - lo));
        }
        var old: [tree.max_rows]u32 = undefined;
        _ = legacy(parents[0..n], &old);
        if (legacyLostASlot(parents[0..n], &old)) {
            var steps: [tree.max_rows]u32 = undefined;
            try std.testing.expectError(error.TooManyBranchSlots, tree.compileTreeSteps(parents[0..n], &steps));
            refused += 1;
        } else {
            _ = try expectSameAsLegacy(parents[0..n]);
            matched += 1;
        }
    }
    try std.testing.expect(matched > 3000 and refused > 0);
}

test "tree steps: pushChildFrames enforces stack capacity without overflow or partial writes" {
    const sentinel = tree.Frame{ .node = 0xDEAD, .restore_slot = 7, .free_after_restore = false };
    var stack: [4]tree.Frame = @splat(sentinel);
    var sp: usize = 2;
    try tree.pushChildFrames(&stack, &sp, &.{ 10, 20 }, 3);
    try std.testing.expectEqual(@as(usize, 4), sp);
    try std.testing.expectEqual(tree.Frame{ .node = 20, .restore_slot = 3, .free_after_restore = true }, stack[2]);
    try std.testing.expectEqual(tree.Frame{ .node = 10, .restore_slot = 0, .free_after_restore = false }, stack[3]);

    var short_stack: [4]tree.Frame = @splat(sentinel);
    var sp_over: usize = 3;
    try std.testing.expectError(error.TreeTooLarge, tree.pushChildFrames(&short_stack, &sp_over, &.{ 10, 20 }, 3));
    try std.testing.expectEqual(@as(usize, 3), sp_over);
    try std.testing.expectEqual(sentinel, short_stack[3]);

    var sp_oob: usize = 5;
    try std.testing.expectError(error.TreeTooLarge, tree.pushChildFrames(&short_stack, &sp_oob, &.{1}, 1));
    try std.testing.expectEqual(@as(usize, 5), sp_oob);

    var sp_max: usize = std.math.maxInt(usize);
    try std.testing.expectError(error.TreeTooLarge, tree.pushChildFrames(&short_stack, &sp_max, &.{ 1, 2 }, 1));
    try std.testing.expectEqual(std.math.maxInt(usize), sp_max);
}
