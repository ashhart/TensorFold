const std = @import("std");
const exec = @import("verify_tree_exec.zig");
const tree = @import("tree_steps.zig");
const bounds = @import("verify_tree_bounds.zig");
const t = std.testing;
const guard: u32 = 0xDEAD_BEEF;

fn Buffer(comptime T: type) type {
    return struct {
        const sentinel: T = if (T == u32) guard else @splat(guard);
        data: [tree.max_rows]T = @splat(sentinel),
        slice_calls: usize = 0,

        pub fn slice(self: *@This(), comptime U: type, n: u32) []U {
            comptime std.debug.assert(U == T);
            self.slice_calls += 1;
            return self.data[0..n];
        }

        fn expectUntouched(self: *const @This()) !void {
            try t.expectEqual(@as(usize, 0), self.slice_calls);
            for (self.data) |value| try t.expectEqual(sentinel, value);
        }
    };
}

const FakeModel = struct {
    verify_rows: u32 = tree.max_rows,
    pos: u32 = 4,
    max_context: u32 = std.math.maxInt(u32),
    tokens_buf: Buffer(u32) = .{},
    positions_buf: Buffer(u32) = .{},
    kv_slots_buf: Buffer(u32) = .{},
    seq_lens_buf: Buffer(u32) = .{},
    tree_masks_buf: Buffer([4]u32) = .{},
    conv_windows_buf: Buffer([4]u32) = .{},
    scan_steps_buf: Buffer(u32) = .{},
    out_tok_buf: Buffer(u32) = .{},
    forward_calls: usize = 0,
    last_rows: u32 = 0,
    last_slots: u32 = 0,
    last_is_tree: bool = false,

    pub fn executeForward(
        self: *@This(),
        rows: u32,
        _: bool,
        _: bool,
        _: bool,
        _: bool,
        is_tree: bool,
        slots: u32,
        _: f64,
    ) !void {
        self.forward_calls += 1;
        self.last_rows = rows;
        self.last_slots = slots;
        self.last_is_tree = is_tree;
    }

    fn expectUntouched(self: *const @This()) !void {
        inline for (.{
            "tokens_buf",     "positions_buf",    "kv_slots_buf",   "seq_lens_buf",
            "tree_masks_buf", "conv_windows_buf", "scan_steps_buf", "out_tok_buf",
        }) |name| try @field(self, name).expectUntouched();
        try t.expectEqual(@as(usize, 0), self.forward_calls);
    }
};

test "verify tree bounds: root below minus one refuses before staging" {
    for ([_]bool{ true, false }) |is_tree| {
        var m: FakeModel = .{};
        try t.expectError(error.BadParent, exec.verifyTree(&m, &.{7}, &.{-2}, is_tree, 0.0));
        try m.expectUntouched();
    }
}

test "verify tree bounds: position overflow has an explicit error before staging" {
    for ([_]bool{ true, false }) |is_tree| {
        var m: FakeModel = .{ .pos = std.math.maxInt(u32) };
        try t.expectError(error.PositionOverflow, exec.verifyTree(&m, &.{7}, &.{-1}, is_tree, 0.0));
        try m.expectUntouched();
    }
}

// The former metadata loop is the oracle, used only with bounded, topologically ordered inputs.
fn legacy(parents: []const i32, pos: u32, is_tree: bool) !bounds.Metadata {
    var old: bounds.Metadata = undefined;
    old.rows = @intCast(parents.len);
    old.slots_needed = if (is_tree) try tree.compileTreeSteps(parents, old.steps[0..parents.len]) else 0;
    for (0..parents.len) |r| {
        const p = parents[r];
        old.depths[r] = if (p < 0) 0 else old.depths[@intCast(p)] + 1;
        old.positions[r] = pos + old.depths[r];
        old.slots[r] = pos + @as(u32, @intCast(r));
        old.seq_lens[r] = pos + @as(u32, @intCast(r)) + 1;
        if (!is_tree) old.steps[r] = @intCast(r);
        var mask: [4]u32 = .{ 0, 0, 0, 0 };
        var cur: i32 = @intCast(r);
        while (cur >= 0) {
            const uc: u32 = @intCast(cur);
            mask[uc >> 5] |= @as(u32, 1) << @intCast(uc & 31);
            cur = parents[uc];
        }
        old.masks[r] = mask;
        var w: [4]u32 = undefined;
        var node: i32 = @intCast(r);
        var back_from_root: u32 = 0;
        var tap_i: usize = 4;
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
        old.windows[r] = w;
    }
    return old;
}

fn limitsFor(m: *const FakeModel, count: usize, is_tree: bool) bounds.Limits {
    return .{
        .token_count = count,
        .verify_rows = m.verify_rows,
        .pos = m.pos,
        .max_context = m.max_context,
        .is_tree = is_tree,
    };
}

fn expectLegacy(parents: []const i32, pos: u32, is_tree: bool) !void {
    var m: FakeModel = .{ .pos = pos };
    const old = try legacy(parents, pos, is_tree);
    const meta = try bounds.build(parents, limitsFor(&m, parents.len, is_tree));
    try t.expectEqual(old.rows, meta.rows);
    try t.expectEqual(old.slots_needed, meta.slots_needed);
    inline for (.{ "depths", "positions", "slots", "seq_lens", "steps" }) |name| {
        try t.expectEqualSlices(u32, @field(old, name)[0..parents.len], @field(meta, name)[0..parents.len]);
    }
    try t.expectEqualSlices([4]u32, old.masks[0..parents.len], meta.masks[0..parents.len]);
    try t.expectEqualSlices([4]u32, old.windows[0..parents.len], meta.windows[0..parents.len]);

    var tokens: [tree.max_rows]u32 = undefined;
    for (&tokens, 0..) |*tok, r| tok.* = @intCast(100 + r);
    const out = try exec.verifyTree(&m, tokens[0..parents.len], parents, is_tree, 0.0);
    try t.expectEqual(parents.len, out.len);
    try t.expectEqual(@as(usize, 1), m.forward_calls);
    try t.expectEqual(meta.rows, m.last_rows);
    try t.expectEqual(meta.slots_needed, m.last_slots);
    try t.expectEqual(is_tree, m.last_is_tree);
    try t.expectEqual(pos, m.pos);
    try t.expectEqualSlices(u32, tokens[0..parents.len], m.tokens_buf.data[0..parents.len]);
    inline for (.{ "positions", "slots", "seq_lens", "masks", "windows", "steps" }, .{
        "positions_buf", "kv_slots_buf", "seq_lens_buf", "tree_masks_buf", "conv_windows_buf", "scan_steps_buf",
    }) |name, buffer| {
        const data = @field(m, buffer).data[0..parents.len];
        try t.expectEqualSlices(@TypeOf(data[0]), @field(old, name)[0..parents.len], data);
    }
    inline for (.{
        "tokens_buf",     "positions_buf",    "kv_slots_buf",   "seq_lens_buf",
        "tree_masks_buf", "conv_windows_buf", "scan_steps_buf", "out_tok_buf",
    }) |name| {
        const buf = &@field(m, name);
        try t.expectEqual(@as(usize, 1), buf.slice_calls);
        for (buf.data[parents.len..]) |value| try t.expectEqual(@TypeOf(buf.*).sentinel, value);
    }
}

fn expectRefusal(err: anyerror, parents: []const i32, count: usize, initial: FakeModel, is_tree: bool) !void {
    try t.expectError(err, bounds.build(parents, limitsFor(&initial, count, is_tree)));
    var m = initial;
    const tokens: [1024]u32 = @splat(7);
    try t.expectError(err, exec.verifyTree(&m, tokens[0..count], parents, is_tree, 0.0));
    try m.expectUntouched();
    try t.expectEqual(initial.pos, m.pos);
}

test "verify tree bounds: linear metadata matches the former algorithm across all mask words" {
    var parents: [tree.max_rows]i32 = undefined;
    for (&parents, 0..) |*p, r| p.* = @as(i32, @intCast(r)) - 1;
    for ([_]usize{ 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128 }) |n| {
        for ([_]bool{ true, false }) |is_tree| {
            try expectLegacy(parents[0..n], 0, is_tree);
            try expectLegacy(parents[0..n], std.math.maxInt(u32) - @as(u32, @intCast(n)), is_tree);
        }
    }
    const meta = try bounds.build(&parents, limitsFor(&.{}, parents.len, true));
    try t.expectEqual([4]u32{ 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF }, meta.masks[127]);
    try t.expectEqual(@as(u32, 127), meta.depths[127]);
}

test "verify tree bounds: branching and max-row star retain exact metadata" {
    try expectLegacy(&.{ -1, 0, 0, 1, 1, 2, 5, 3, 4 }, 17, true);
    var star: [tree.max_rows]i32 = @splat(0);
    star[0] = -1;
    try expectLegacy(&star, 0, true);
    try expectLegacy(&star, std.math.maxInt(u32) - tree.max_rows, true);
    const meta = try bounds.build(&star, limitsFor(&.{}, star.len, true));
    try t.expectEqual([4]u32{ 1, 0, 0, 0x8000_0000 }, meta.masks[127]);
    try t.expectEqual(@as(u32, 1), meta.depths[127]);
}

test "verify tree bounds: seeded topological trees preserve metadata or refuse exhausted slots" {
    var prng: std.Random.DefaultPrng = .init(0xB0A7_D512);
    const random = prng.random();
    var parents: [tree.max_rows]i32 = undefined;
    parents[0] = -1;
    var matched: usize = 0;
    var refused: usize = 0;
    for (0..1024) |trial| {
        const n = 1 + trial % tree.max_rows;
        for (1..n) |r| parents[r] = @intCast(random.uintLessThan(usize, r));
        var steps: [tree.max_rows]u32 = undefined;
        _ = tree.compileTreeSteps(parents[0..n], &steps) catch |err| {
            try t.expectEqual(error.TooManyBranchSlots, err);
            try expectRefusal(err, parents[0..n], n, .{}, true);
            refused += 1;
            continue;
        };
        try expectLegacy(parents[0..n], @intCast(trial), true);
        matched += 1;
    }
    try t.expectEqual(@as(usize, 1024), matched + refused);
    try t.expect(matched > 0 and refused > 0);
}

test "verify tree bounds: empty, oversized, and mismatched batches never borrow staging" {
    var big: [1000]i32 = undefined;
    for (&big, 0..) |*p, r| p.* = @as(i32, @intCast(r)) - 1;
    for ([_]bool{ true, false }) |is_tree| {
        try expectRefusal(error.EmptyPrompt, &.{}, 0, .{}, is_tree);
        try expectRefusal(error.EmptyPrompt, &.{-1}, 0, .{}, is_tree);
        try expectRefusal(error.BatchTooLarge, &.{}, 1, .{}, is_tree);
        try expectRefusal(error.BatchTooLarge, &.{ -1, 0 }, 1, .{}, is_tree);
        try expectRefusal(error.BatchTooLarge, &.{-1}, 2, .{}, is_tree);
        try expectRefusal(error.BatchTooLarge, &.{ -1, 0 }, 2, .{ .verify_rows = 1 }, is_tree);
        try expectRefusal(error.BatchTooLarge, big[0..129], 129, .{}, is_tree);
        for ([_]usize{ tree.max_rows + 1, 1000 }) |n| {
            try expectRefusal(error.TreeTooLarge, big[0..n], n, .{ .verify_rows = 1000 }, is_tree);
        }
    }
}

test "verify tree bounds: invalid roots, forward parents, self loops, and cycles refuse" {
    const bad = [_][]const i32{
        &.{0},                          &.{1},           &.{-2},            &.{std.math.minInt(i32)},
        &.{ -1, -1 },                   &.{ -1, -2 },    &.{ -1, 1 },       &.{ -1, 2, 0 },
        &.{ -1, 2, 1 },                 &.{ -1, 0, 2 },  &.{ -1, 3, 1, 2 }, &.{ -1, std.math.maxInt(i32) },
        &.{ -1, std.math.minInt(i32) }, &.{ -1, 0, -2 }, &.{ -2, 0, 1 },
    };
    for (bad) |parents| {
        try t.expectError(error.BadParent, tree.checkParents(parents));
        for ([_]bool{ true, false }) |is_tree| {
            try expectRefusal(error.BadParent, parents, parents.len, .{}, is_tree);
        }
    }
    try expectRefusal(error.BadParent, &.{ -1, 0, 0 }, 3, .{}, false);
}

test "verify tree bounds: sequence, slot, and depth overflow and context limits refuse" {
    const max = std.math.maxInt(u32);
    for ([_]bool{ true, false }) |is_tree| {
        try expectRefusal(error.PositionOverflow, &.{-1}, 1, .{ .pos = max }, is_tree);
        try expectRefusal(error.PositionOverflow, &.{ -1, 0 }, 2, .{ .pos = max - 1 }, is_tree);
        try expectRefusal(error.PositionOverflow, &.{ -1, 0, 1 }, 3, .{ .pos = max - 2 }, is_tree);
        try expectRefusal(error.PositionOverflow, &.{ -1, 0, 1, 2 }, 4, .{ .pos = max - 2 }, is_tree);
        try expectRefusal(error.ContextLengthExceeded, &.{-1}, 1, .{ .pos = 4, .max_context = 4 }, is_tree);
        try expectRefusal(error.ContextLengthExceeded, &.{-1}, 1, .{ .pos = 5, .max_context = 4 }, is_tree);
        try expectRefusal(error.ContextLengthExceeded, &.{-1}, 1, .{ .pos = 0, .max_context = 0 }, is_tree);
    }
    try expectRefusal(error.PositionOverflow, &.{ -1, 0, 0 }, 3, .{ .pos = max - 2 }, true);
    var m: FakeModel = .{ .pos = 3, .max_context = 4 };
    _ = try exec.verifyTree(&m, &.{7}, &.{-1}, true, 0.0);
    try t.expectEqual(@as(u32, 4), m.seq_lens_buf.data[0]);
    try t.expectEqual(@as(usize, 1), m.forward_calls);
}

test "verify tree bounds: slot exhaustion refuses before metadata reaches staging" {
    var parents: [tree.max_rows]i32 = @splat(0);
    parents[0] = -1;
    for (0..9) |level| {
        const p: i32 = @intCast(if (level == 0) 0 else 2 * level - 1);
        parents[2 * level + 1] = p;
        parents[2 * level + 2] = p;
    }
    try expectRefusal(error.TooManyBranchSlots, parents[0..19], 19, .{}, true);
    try expectRefusal(error.TooManyBranchSlots, &parents, parents.len, .{}, true);
}
