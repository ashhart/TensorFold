//! Host unit tests for HIP DFlash2 draft absorb validation, step timing, logit widening, and shortlist narrowing.
const std = @import("std");
const lanes = @import("lanes");
const draft = @import("draft.zig");

const dr = lanes.drafter;

test "an absorb starts at its own start, and refuses features whose first row is another position" {
    const f: lanes.backend.Features = .{ .buffer = 0x1000, .offset = 40, .rows = 3, .row_bytes = 64, .space = .device, .dtype = .bf16 };
    var it: dr.Absorb = .{ .stream = undefined, .features = f, .start = 40, .follow = &.{} };
    try std.testing.expectEqual(@as(u64, 40), try draft.absorbStart(it, 64, .bf16));
    it.start = 41;
    try std.testing.expectError(error.FeaturesNotAtStart, draft.absorbStart(it, 64, .bf16));
    it.start = 40;
    try std.testing.expectError(error.UnsupportedFeatures, draft.absorbStart(it, 64, .f16));
    try std.testing.expectError(error.UnsupportedFeatures, draft.absorbStart(it, 128, .bf16));
}

test "an absorb's kept rows pick from its features' rows; a row past them is refused" {
    const f: lanes.backend.Features = .{ .buffer = 0x1000, .offset = 40, .rows = 16, .row_bytes = 64, .space = .device, .dtype = .bf16 };
    var it: dr.Absorb = .{ .stream = undefined, .features = f, .start = 40, .follow = &.{}, .rows = &.{ 0, 5, 10, 15 } };
    try std.testing.expectEqual(@as(u64, 40), try draft.absorbStart(it, 64, .bf16));
    it.rows = &.{ 0, 16 };
    try std.testing.expectError(error.BadDraftRows, draft.absorbStart(it, 64, .bf16));
    it.features.rows = 17;
    try std.testing.expectEqual(@as(u64, 40), try draft.absorbStart(it, 64, .bf16));
}

test "a draft step costs the block's hold past a one-draft hold; a margin at or under nothing falls back" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), draft.stepMs(10.0, 13.0, 8), 1e-12);
    // noise can time the block's hold under the one-draft hold: a draft is then the block's hold a draft
    try std.testing.expectApproxEqAbs(@as(f64, 9.0 / 7.0), draft.stepMs(10.0, 9.0, 8), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0 / 7.0), draft.stepMs(10.0, 10.0, 8), 1e-12);
    try std.testing.expectEqual(draft.min_step_ms, draft.stepMs(std.math.inf(f64), std.math.inf(f64), 8));
    try std.testing.expectEqual(draft.min_step_ms, draft.stepMs(0.0, std.math.nan(f64), 8));
    try std.testing.expectEqual(draft.min_step_ms, draft.stepMs(0.0, 0.0, 2));
}

test "16-bit logits widen by their kind" {
    var out: [2]f32 = undefined;
    draft.widen(.bf16, &.{ 0x3f80, 0xc000 }, &out);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0 }, &out);
    draft.widen(.f16, &.{ 0x3c00, 0xc000 }, &out);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0 }, &out);
}

test "isNarrow widens a batch whenever any active context has widened" {
    var d: draft.Draft = undefined;
    d.shortlist_on = true;
    var a: draft.context.Ctx = .{ .ring = 1 };
    var b: draft.context.Ctx = .{ .ring = 2 };
    try std.testing.expect(d.isNarrow(&.{ &a, &b }));
    b.widen.widened = true;
    try std.testing.expect(!d.isNarrow(&.{ &a, &b }));
    d.shortlist_on = false;
    b.widen.widened = false;
    try std.testing.expect(!d.isNarrow(&.{ &a, &b }));
}

test "setGraphs overrides and restores the drafter's stored graph flag" {
    var d: draft.Draft = undefined;
    d.t.graphs = true;
    const prev = d.setGraphs(false);
    try std.testing.expect(prev);
    try std.testing.expect(!d.t.graphs);
    try std.testing.expect(!d.setGraphs(prev));
    try std.testing.expect(d.t.graphs);
}

test "out-of-shortlist verified winners widen Qwen4 and Muse-Glimmer draft streams to full head" {
    var d: draft.Draft = undefined;
    d.shortlist_on = true;
    for ([_]struct { vocab: usize, outside: [4]u32 }{
        .{ .vocab = draft.shortlist.vocab_qwen4, .outside = .{ 98304, 150000, 200000, 247999 } },
        .{ .vocab = draft.shortlist.vocab_muse_glimmer, .outside = .{ 81920, 120000, 180000, 199999 } },
    }) |case| {
        const spec = draft.shortlist.specFor(case.vocab).?;
        var ctx: draft.context.Ctx = .{ .ring = 1 };
        try std.testing.expect(d.isNarrow(&.{&ctx}));
        ctx.widen.observeSliceFor(spec, &.{ 10, case.outside[0], case.outside[1], 20, case.outside[2], case.outside[3] });
        try std.testing.expect(ctx.widen.widened);
        try std.testing.expect(!d.isNarrow(&.{&ctx}));
    }
}
