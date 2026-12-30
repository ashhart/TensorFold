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
    for ([_]struct { vocab: usize, edge_in: [3]u32, outside: [4]u32 }{
        .{
            .vocab = draft.shortlist.vocab_qwen4,
            .edge_in = .{ 98303, 248000, 248319 },
            .outside = .{ 98304, 150000, 200000, 247999 },
        },
        .{
            .vocab = draft.shortlist.vocab_muse_glimmer,
            .edge_in = .{ 81919, 200000, 200255 },
            .outside = .{ 81920, 120000, 180000, 199999 },
        },
    }) |case| {
        const spec = draft.shortlist.specFor(case.vocab).?;
        var ctx: draft.context.Ctx = .{ .ring = 1 };
        try std.testing.expect(d.isNarrow(&.{&ctx}));
        // Edge-of-slice head and special-tail winners stay narrow.
        ctx.widen.observeSliceFor(spec, &case.edge_in);
        try std.testing.expect(!ctx.widen.widened);
        try std.testing.expect(d.isNarrow(&.{&ctx}));
        // Out-of-slice winners past threshold trigger permanent widening until context reuse clear().
        ctx.widen.observeSliceFor(spec, &case.outside);
        try std.testing.expect(ctx.widen.widened);
        try std.testing.expect(!d.isNarrow(&.{&ctx}));
        ctx.widen.observeSliceFor(spec, &case.edge_in);
        try std.testing.expect(ctx.widen.widened);
        ctx.clear();
        try std.testing.expect(!ctx.widen.widened);
        try std.testing.expect(d.isNarrow(&.{&ctx}));
    }
}

test "mixed narrow and wide streams widen the shared frame without tainting the narrow stream" {
    var d: draft.Draft = undefined;
    d.shortlist_on = true;
    const spec = draft.shortlist.specFor(draft.shortlist.vocab_qwen4).?;
    var narrow_ctx: draft.context.Ctx = .{ .ring = 1 };
    var wide_ctx: draft.context.Ctx = .{ .ring = 2 };

    // Both streams begin narrow; a shared batch uses narrow graph key.
    try std.testing.expect(d.isNarrow(&.{ &narrow_ctx, &wide_ctx }));
    const k_narrow: draft.frame.Key = .{ .streams = 2, .block = 8, .narrow = true, .chain_gpu = true };
    const k_wide: draft.frame.Key = .{ .streams = 2, .block = 8, .narrow = false, .chain_gpu = true };
    try std.testing.expect(!std.meta.eql(k_narrow, k_wide));

    // Narrow stream sees in-slice + special tail tokens; peer sees out-of-slice winners and widens.
    narrow_ctx.widen.observeSliceFor(spec, &.{ 12, 98303, 248000, 248046, 42, 77 });
    wide_ctx.widen.observeSliceFor(spec, &.{ 10, 98304, 150000, 20, 200000, 247999 });
    try std.testing.expect(!narrow_ctx.widen.widened);
    try std.testing.expect(wide_ctx.widen.widened);

    // Any mixed batch order runs wide, while the narrow stream remains narrow on its own.
    try std.testing.expect(!d.isNarrow(&.{ &narrow_ctx, &wide_ctx }));
    try std.testing.expect(!d.isNarrow(&.{ &wide_ctx, &narrow_ctx }));
    try std.testing.expect(d.isNarrow(&.{&narrow_ctx}));
    try std.testing.expect(!d.isNarrow(&.{&wide_ctx}));

    // Once the widened stream releases and its context clears, the batch returns to narrow.
    wide_ctx.clear();
    try std.testing.expect(d.isNarrow(&.{ &narrow_ctx, &wide_ctx }));
}

test "shortlist widening preserves exact verified tokens and recovers acceptance on out-of-slice winners" {
    const spec = draft.shortlist.qwen4;
    var d: draft.Draft = undefined;
    d.shortlist_on = true;
    // Target stream emits out-of-slice winners (98304..247999) plus in-slice edge/tail tokens.
    const truth = [_]u32{ 98304, 120000, 150000, 247999, 130000, 248000, 140000, 98303, 160000, 170000 };
    const narrow_fallback: u32 = 42;
    var ctx: draft.context.Ctx = .{ .ring = 1 };
    var emitted: [truth.len]u32 = undefined;
    var narrow_frames: usize = 0;
    var wide_frames: usize = 0;
    var accepted_narrow: usize = 0;
    var accepted_wide: usize = 0;
    var at: usize = 0;
    while (at < truth.len) {
        const is_narrow = d.isNarrow(&.{&ctx});
        if (is_narrow) narrow_frames += 1 else wide_frames += 1;
        const depth = @min(@as(usize, 2), truth.len - at - 1);
        var drafts: [2]u32 = undefined;
        for (0..depth) |j| {
            const want = truth[at + j];
            drafts[j] = if (!is_narrow or spec.contains(want)) want else narrow_fallback;
        }
        var acc: usize = 0;
        while (acc < depth and drafts[acc] == truth[at + acc]) : (acc += 1) {}
        if (is_narrow) accepted_narrow += acc else accepted_wide += acc;
        const keep = acc + 1;
        @memcpy(emitted[at .. at + keep], truth[at .. at + keep]);
        ctx.widen.observeSliceFor(spec, emitted[at .. at + keep]);
        at += keep;
    }
    try std.testing.expectEqualSlices(u32, &truth, &emitted);
    try std.testing.expect(narrow_frames >= 4);
    try std.testing.expect(wide_frames > 0);
    try std.testing.expect(ctx.widen.widened);
    try std.testing.expectEqual(@as(usize, 0), accepted_narrow);
    try std.testing.expect(accepted_wide > 0);
}
