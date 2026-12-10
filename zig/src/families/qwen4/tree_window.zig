//! Tree verify admission, per-row QSA plan, and the per-segment tree a Metal forward reads; chains never set it.
const std = @import("std");
const tree_meta = @import("tree_meta.zig");

/// One tree row's QSA metadata: the plain decode plan of position start + depth when `fits` holds.
pub const Row = struct { position: usize, complete: usize, keys: usize, sparse: bool };

/// Every row stays in start's index block, so no block completes before keep and each row's plan is plain decode's.
pub fn fits(ratio: usize, start: usize, max_depth: usize) bool {
    return ratio > 0 and max_depth < ratio and start % ratio + max_depth + 1 < ratio;
}

/// The tree row plan the encoder submits; its key count is also what the tree selection kernel writes.
pub fn row(ratio: usize, top: usize, start: usize, depth: usize) Row {
    const complete = start / ratio;
    const sparse = complete > top;
    return .{ .position = start + depth, .complete = complete, .sparse = sparse, .keys = if (sparse) top * ratio + start % ratio + depth + 1 else start + depth + 1 };
}

pub fn maxDepth(info: *const tree_meta.TreeInfo) usize {
    var most: usize = 0;
    for (info.depths[0..info.rows]) |d| most = @max(most, @as(usize, @intCast(d)));
    return most;
}

/// The window's parents when it branches; null keeps the plain chain path byte for byte.
pub fn branching(seg: anytype) ?[]const i32 {
    if (comptime !@hasField(@TypeOf(seg), "parents")) return null;
    const ps = seg.parents orelse return null;
    return if (tree_meta.TreeInfo.isChain(ps)) null else ps;
}

/// A kept path: a prefix for a chain window (main's rule), else root first and each row the child of the one before.
pub fn checkPath(parents: ?[]const i32, rows: usize, path: []const u32) !void {
    if (path.len > rows) return error.Qwen4KeepPath;
    const ps = parents orelse &.{};
    const tree = parents != null and !tree_meta.TreeInfo.isChain(ps);
    if (tree and ps.len != rows) return error.Qwen4KeepPath;
    for (path, 0..) |r, i| {
        if (r >= rows) return error.Qwen4KeepPath;
        if (!tree) {
            if (r != i) return error.Qwen4KeepPath;
        } else if (ps[r] != if (i == 0) @as(i32, -1) else @as(i32, @intCast(path[i - 1]))) return error.Qwen4KeepPath;
    }
}

/// Batch-time check of a window's parents: chains pass; a branch needs a valid shape, no vision, no last-only run.
pub fn checkSegment(state: anytype, rows: usize, parents: []const i32, last_only: bool) !void {
    if (parents.len != rows) return error.Qwen4TreeShape;
    if (tree_meta.TreeInfo.isChain(parents)) return;
    if (last_only) return error.Qwen4TreeUnsupported;
    _ = try tree_meta.TreeInfo.fromParents(parents);
    if (comptime @hasField(@TypeOf(state.*), "vision")) if (state.vision != null) return error.Qwen4TreeVision;
}

/// An engine whose GPU loaded every tree pipeline (TF_QWEN4_TREE=1) and runs plain decode on the same bodies.
pub fn ready(e: anytype) bool {
    if (comptime !treeGpu(@TypeOf(e.*))) return false;
    return @import("metal_gpu_tree.zig").treeReady(&e.gpu);
}
fn treeGpu(comptime E: type) bool {
    return @hasField(E, "gpu") and @hasField(@FieldType(E, "gpu"), "tree_window");
}

/// One rule for the drafter and the verifier: a ready Metal tree engine, no vision, every row in start's index block.
pub fn admit(e: anytype, state: anytype, max_depth: usize) !void {
    if (comptime !treeGpu(@TypeOf(e.*))) return error.Qwen4TreeUnsupported;
    if (!ready(e)) return error.Qwen4TreeUnsupported;
    if (comptime @hasField(@TypeOf(state.*), "vision")) if (state.vision != null) return error.Qwen4TreeVision;
    if (!fits(e.c.index_ratio, state.pos, max_depth)) return error.Qwen4TreeUnsupported;
}

/// Sets the GPU's tree for one segment's mixer call; a GPU without tree support refuses a branching window.
pub fn enter(gpu: anytype, seg: anytype) !void {
    const ps = branching(seg);
    if (comptime !@hasField(@TypeOf(gpu.*), "tree_window")) {
        if (ps != null) return error.Qwen4TreeUnsupported;
        return;
    }
    gpu.tree_window = if (ps) |p| try tree_meta.TreeInfo.fromParents(p) else null;
}

pub fn leave(gpu: anytype) void {
    if (comptime @hasField(@TypeOf(gpu.*), "tree_window")) gpu.tree_window = null;
}

test "tree_window: an admitted row's plan equals plain decode, and its keys fit the production IDS width" {
    const t = std.testing;
    const qsa = @import("cuda_attention.zig");
    const Plan = @import("attention_plan.zig").Plan;
    for ([_]usize{ 1, 2, 4, 8 }) |ratio| for ([_]usize{ 1, 2, 3 }) |top| {
        const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = ratio, .top = top };
        const ids = try g.ids();
        for (0..48) |start| for (0..16) |depth| {
            if (!fits(ratio, start, depth)) continue;
            for (0..depth + 1) |d| {
                const plain = try Plan.init(g, .{ .rows = 1, .start = start + d, .capacity = 64, .eps = 1e-6 });
                const r = row(ratio, top, start, d);
                try t.expectEqual(@as(i32, @intCast(r.position)), plain.positions[0]);
                try t.expectEqual(@as(i32, @intCast(r.complete)), plain.complete[0]);
                try t.expectEqual(@as(i32, @intFromBool(r.sparse)), plain.sparse[0]);
                try t.expectEqual(@as(i32, @intCast(r.keys)), plain.keys[0]);
                if (r.sparse) try t.expect(r.keys < ids);
            }
        };
    };
}

test "tree_window: a row past the block boundary differs from plain decode, so the guard is needed" {
    const t = std.testing;
    const qsa = @import("cuda_attention.zig");
    const Plan = @import("attention_plan.zig").Plan;
    const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 2 };
    // start 13 is sparse (3 complete blocks > top 2); depth 2 reaches position 15, which completes block 3.
    try t.expect(fits(4, 12, 2));
    try t.expect(!fits(4, 13, 2));
    try t.expect(!fits(4, 0, 4));
    const plain = try Plan.init(g, .{ .rows = 1, .start = 15, .capacity = 64, .eps = 1e-6 });
    const r = row(4, 2, 13, 2);
    try t.expect(@as(i32, @intCast(r.complete)) != plain.complete[0]);
    // Unguarded, a deep row's selection writes more keys than the reserved IDS row holds.
    try t.expect(row(4, 2, 15, 15).keys > try g.ids());
}

test "tree_window: segment checks refuse vision, last-only and bad shapes; chains pass untouched" {
    const t = std.testing;
    const S = struct { vision: ?u8 = null };
    var plain: S = .{};
    var vis: S = .{ .vision = 1 };
    try checkSegment(&plain, 3, &.{ -1, 0, 1 }, true);
    try checkSegment(&vis, 3, &.{ -1, 0, 1 }, false);
    try checkSegment(&plain, 3, &.{ -1, 0, 0 }, false);
    try t.expectError(error.Qwen4TreeVision, checkSegment(&vis, 3, &.{ -1, 0, 0 }, false));
    try t.expectError(error.Qwen4TreeUnsupported, checkSegment(&plain, 3, &.{ -1, 0, 0 }, true));
    try t.expectError(error.Qwen4TreeShape, checkSegment(&plain, 2, &.{ -1, 0, 0 }, false));
    try t.expectError(error.Qwen4TreeShape, checkSegment(&plain, 3, &.{ -1, 2, 0 }, false));
}

test "tree_window: enter sets a branching tree, clears for a chain, and a GPU without trees refuses" {
    const t = std.testing;
    const Seg = struct { parents: ?[]const i32 };
    const Tree = struct { tree_window: ?tree_meta.TreeInfo = null };
    const NoTree = struct { x: u8 = 0 };
    var g: Tree = .{};
    var n: NoTree = .{};
    try enter(&g, Seg{ .parents = &.{ -1, 0, 0 } });
    try t.expectEqual(@as(usize, 1), maxDepth(&g.tree_window.?));
    try enter(&g, Seg{ .parents = &.{ -1, 0, 1 } });
    try t.expect(g.tree_window == null);
    try enter(&g, Seg{ .parents = &.{ -1, 0, 0 } });
    leave(&g);
    try t.expect(g.tree_window == null);
    try enter(&n, Seg{ .parents = null });
    try enter(&n, Seg{ .parents = &.{ -1, 0, 1 } });
    try t.expectError(error.Qwen4TreeUnsupported, enter(&n, Seg{ .parents = &.{ -1, 0, 0 } }));
}

test "tree_window: kept paths follow main's prefix rule on chains and the parent links on trees" {
    const t = std.testing;
    try checkPath(null, 3, &.{ 0, 1 });
    try checkPath(&.{ -1, 0, 1 }, 3, &.{ 0, 1, 2 });
    try t.expectError(error.Qwen4KeepPath, checkPath(null, 3, &.{ 0, 2 }));
    try t.expectError(error.Qwen4KeepPath, checkPath(&.{ -1, 0, 1 }, 3, &.{ 0, 2 }));
    const tree = [_]i32{ -1, 0, 0, 1, 2 };
    try checkPath(&tree, 5, &.{ 0, 2, 4 });
    try checkPath(&tree, 5, &.{ 0, 1, 3 });
    try checkPath(&tree, 5, &.{});
    try t.expectError(error.Qwen4KeepPath, checkPath(&tree, 5, &.{ 0, 1, 4 }));
    try t.expectError(error.Qwen4KeepPath, checkPath(&tree, 5, &.{ 0, 3 }));
    try t.expectError(error.Qwen4KeepPath, checkPath(&tree, 5, &.{ 2, 4 }));
    try t.expectError(error.Qwen4KeepPath, checkPath(&tree, 5, &.{ 0, 2, 5 }));
}
