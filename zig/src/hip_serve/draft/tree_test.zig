//! Host tests for HIP DFlash2 tree growth, landing calibration, and Drafter tree/chances callbacks.
const std = @import("std");
const lanes = @import("lanes");
const draft = @import("draft.zig");
const context = @import("context.zig");
const select = @import("select.zig");

test "treeFn and chancesFn return grown tree tokens, parents, and calibrated path probabilities" {
    const gpa = std.testing.allocator;
    var s: lanes.Stream = undefined;
    s.sampling = null;

    var owned = try gpa.create(draft.Owned);
    defer gpa.destroy(owned);
    owned.ctx = .{ .ring = 0x1000 };
    owned.ctx.held[0..3].* = .{ 11, 22, 33 };
    owned.ctx.parents[0..3].* = .{ -1, -1, 0 };
    owned.ctx.own[0..3].* = .{ -0.2, -0.7, -0.3 };
    owned.ctx.grown = 3;
    owned.ctx.held_n = 3;

    var d: draft.Draft = undefined;
    d.streams = .empty;
    defer d.streams.deinit(gpa);
    d.landing = .{};
    d.tree_nodes = 7;
    d.c.block = 8;
    d.step_ms = 0.5;
    d.t.prior = &draft.default_prior;
    d.t.act = .bf16;
    d.frame_streams = 1;
    d.n_costs = 0;
    try d.streams.put(gpa, &s, owned);

    const dr = d.drafter();
    const held = (try dr.tree(&s, gpa)).?;
    defer {
        if (held.tokens) |t| gpa.free(t);
        if (held.parents) |p| gpa.free(p);
    }
    try std.testing.expectEqual(@as(u32, 3), held.count);
    try std.testing.expectEqualSlices(u32, &.{ 11, 22, 33 }, held.tokens.?);
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, 0 }, held.parents.?);

    var probs: [3]f64 = undefined;
    try std.testing.expect(try dr.chances(&s, &probs));
    try std.testing.expectApproxEqAbs(@exp(-0.2), probs[0], 1e-12);
    try std.testing.expectApproxEqAbs(@exp(-0.7), probs[1], 1e-12);
    try std.testing.expectApproxEqAbs(@exp(-0.2) * @exp(-0.3), probs[2], 1e-12);

    // Observing a non-prefix landing updates the empirical landing bins.
    d.landing.observeTree(false, owned.ctx.parents[0..3], owned.ctx.own[0..3], 3, &.{ 0, 2 });
    var after: [3]f64 = undefined;
    try std.testing.expect(try dr.chances(&s, &after));
    try std.testing.expect(after[0] < probs[0]);
    try std.testing.expect(after[1] > probs[1]);

    // When grown == 0, tree returns null and chances returns false.
    owned.ctx.grown = 0;
    try std.testing.expect((try dr.tree(&s, gpa)) == null);
    try std.testing.expect(!try dr.chances(&s, &after));
}

test "fixedStepMs divides block time across tree nodes with min_step_ms floor" {
    try std.testing.expectApproxEqAbs(@as(f64, 4.2 / 7.0), draft.fixedStepMs(4.2, 7), 1e-12);
    try std.testing.expectEqual(draft.min_step_ms, draft.fixedStepMs(0.0, 7));
    try std.testing.expectEqual(draft.min_step_ms, draft.fixedStepMs(std.math.nan(f64), 7));
    try std.testing.expectEqual(@as(usize, 0), try select.nodes(8, true));
}

test "context.stage honors max_depth above block - 1 for wider tree budgets" {
    var ctx: context.Ctx = .{ .ring = 0x2000, .begin = 0, .end = 10 };
    var ids: [8]u32 = undefined;
    var pos: [8]i32 = undefined;
    var segs: [1]context.Segment = undefined;
    const items = [_]lanes.drafter.Hold{.{ .stream = undefined, .pending = 5, .position = 11, .depth = 12 }};
    try std.testing.expectError(error.BadDraftFrame, context.stage(.{ .block = 8, .vocab = 100, .mask = 99 }, &items, &.{&ctx}, &ids, &pos, &segs));
    try context.stage(.{ .block = 8, .vocab = 100, .mask = 99, .max_depth = 15 }, &items, &.{&ctx}, &ids, &pos, &segs);
    try std.testing.expectEqual(@as(u32, 5), ids[0]);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "Draft.treeNodesFor propagates InvalidEnvironment for malformed TF_NO_TREES and honors 0/1" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    defer _ = unsetenv("TF_NO_TREES");
    defer _ = unsetenv("TF_DRAFT_NODES");
    _ = unsetenv("TF_NO_TREES");
    _ = unsetenv("TF_DRAFT_NODES");

    try std.testing.expectEqual(@as(usize, 0), try draft.Draft.treeNodesFor(0));
    try std.testing.expectEqual(@as(usize, 7), try draft.Draft.treeNodesFor(7));

    _ = setenv("TF_NO_TREES", "1", 1);
    try std.testing.expectEqual(@as(usize, 0), try draft.Draft.treeNodesFor(7));

    _ = setenv("TF_NO_TREES", "0", 1);
    try std.testing.expectEqual(@as(usize, 7), try draft.Draft.treeNodesFor(7));

    _ = setenv("TF_NO_TREES", "true", 1);
    try std.testing.expectError(error.InvalidEnvironment, draft.Draft.treeNodesFor(7));

    _ = unsetenv("TF_NO_TREES");
    _ = setenv("TF_DRAFT_NODES", "bad-nodes", 1);
    try std.testing.expectError(error.InvalidEnvironment, draft.Draft.treeNodesFor(7));
}
