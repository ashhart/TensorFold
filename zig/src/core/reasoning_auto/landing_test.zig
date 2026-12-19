const std = @import("std");
const ra = @import("root.zig");

const cue_seq = [_]i32{ 501, 502, 503 };
const close_seq = [_]i32{ 901, 902 };
const break_seq = [_]i32{ 13, 46 };

test "two-stage landing emits full warning cue, grace window, and deterministic hard close" {
    var m = try ra.LandingMachine.init(.{
        .hard_budget = 20,
        .landing_margin = 8,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true);

    // Hard close starts at 20 - 2 = 18; soft watermark is 18 - 8 = 10.
    for (0..10) |i| {
        try std.testing.expectEqual(ra.StepAction.allow_sample, m.nextAction());
        const out = try m.commitToken(@intCast(10 + i));
        if (i < 9) {
            try std.testing.expectEqual(ra.Phase.thinking, out.phase);
        } else {
            try std.testing.expectEqual(ra.Phase.warning_cue, out.phase);
        }
    }
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_cue_handles);

    // Stage 1: emit all 3 cue tokens deterministically.
    for (cue_seq, 0..) |tok, idx| {
        try std.testing.expectEqual(ra.StepAction{ .force_cue_token = tok }, m.nextAction());
        const out = try m.commitToken(tok);
        if (idx < cue_seq.len - 1) {
            try std.testing.expectEqual(ra.Phase.warning_cue, out.phase);
        } else {
            try std.testing.expectEqual(ra.Phase.wrap_up_grace, out.phase);
        }
    }
    try std.testing.expectEqual(@as(u32, 0), m.handles.active_cue_handles);
    try std.testing.expectEqual(@as(u32, 13), m.thinking_tokens);

    // Grace window runs 5 tokens (13 -> 18) before Stage 2 hard close arms.
    for (0..5) |i| {
        try std.testing.expectEqual(ra.StepAction.allow_sample, m.nextAction());
        const out = try m.commitToken(@intCast(40 + i));
        if (i < 4) {
            try std.testing.expectEqual(ra.Phase.wrap_up_grace, out.phase);
        } else {
            try std.testing.expectEqual(ra.Phase.hard_close, out.phase);
        }
    }
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_close_handles);

    // Stage 2: emit full hard_close_tokens sequence right at budget ceiling (20).
    for (close_seq, 0..) |tok, idx| {
        try std.testing.expectEqual(ra.StepAction{ .force_close_token = tok }, m.nextAction());
        const out = try m.commitToken(tok);
        if (idx == 0) {
            try std.testing.expectEqual(ra.Phase.hard_close, out.phase);
            try std.testing.expect(!out.closed_this_step);
        } else {
            try std.testing.expectEqual(ra.Phase.closed_hard, out.phase);
            try std.testing.expect(out.closed_this_step);
            try std.testing.expectEqual(ra.CloseReason.hard_budget_exhausted, out.close_reason);
        }
    }
    try std.testing.expectEqual(@as(u32, 20), m.thinking_tokens);
    try std.testing.expectEqual(ra.StepAction.answer_ready, m.nextAction());
    try std.testing.expect(m.handles.isClean());
    try std.testing.expectEqual(@as(u32, 2), m.handles.acquired_total);
    try std.testing.expectEqual(@as(u32, 2), m.handles.released_total);

    // Post-close answer tokens advance answer_tokens cleanly without touching thinking_tokens.
    _ = try m.commitToken(77);
    _ = try m.commitToken(78);
    try std.testing.expectEqual(@as(u32, 20), m.thinking_tokens);
    try std.testing.expectEqual(@as(u32, 2), m.answer_tokens);
}

test "natural close during wrap-up grace avoids forced hard close" {
    var m = try ra.LandingMachine.init(.{
        .hard_budget = 20,
        .landing_margin = 8,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true);

    for (0..10) |_| _ = try m.commitToken(11);
    for (cue_seq) |tok| _ = try m.commitToken(tok);
    try std.testing.expectEqual(ra.Phase.wrap_up_grace, m.phase);
    _ = try m.commitToken(22);
    const closed = try m.commitToken(902);
    try std.testing.expect(closed.closed_this_step);
    try std.testing.expectEqual(ra.Phase.closed_natural, closed.phase);
    try std.testing.expectEqual(ra.CloseReason.natural_during_grace, closed.close_reason);
    try std.testing.expectEqual(@as(u32, 0), m.close_tokens_emitted);
    try std.testing.expect(m.handles.isClean());
}

test "sentence-boundary defer aligns cue and never starves hard close" {
    var m = try ra.LandingMachine.init(.{
        .hard_budget = 20,
        .landing_margin = 8,
        .max_defer_tokens = 3,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
        .sentence_break_tokens = &break_seq,
    }, true);

    for (0..10) |_| _ = try m.commitToken(11);
    try std.testing.expectEqual(ra.Phase.soft_defer, m.phase);
    _ = try m.commitToken(12);
    try std.testing.expectEqual(ra.Phase.soft_defer, m.phase);
    const hit_break = try m.commitToken(46);
    try std.testing.expectEqual(ra.Phase.warning_cue, hit_break.phase);
    for (cue_seq) |tok| _ = try m.commitToken(tok);
    try std.testing.expectEqual(ra.Phase.wrap_up_grace, m.phase);

    // Reset and verify max_defer_tokens cap fires when no sentence break arrives.
    try m.reset(null, true);
    try std.testing.expect(m.handles.isClean());
    for (0..10) |_| _ = try m.commitToken(11);
    try std.testing.expectEqual(ra.Phase.soft_defer, m.phase);
    _ = try m.commitToken(12);
    _ = try m.commitToken(14);
    try std.testing.expectEqual(ra.Phase.soft_defer, m.phase);
    const capped = try m.commitToken(15);
    try std.testing.expectEqual(ra.Phase.warning_cue, capped.phase);
    try std.testing.expectEqual(@as(u32, 3), m.defer_tokens_used);
}

test "mid-batch think_open arming and tightest budget reserve capacity cleanly" {
    const cfg = ra.LandingConfig{
        .hard_budget = 2,
        .landing_margin = 4,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_open_token = 900,
        .think_end_token = 902,
    };
    const plan = try ra.planCapacity(cfg);
    try std.testing.expect(plan.pre_arm_required);
    try std.testing.expectEqual(@as(usize, 3), plan.force_slots);
    try std.testing.expectEqual(@as(usize, 6), plan.long_loop_reserve);

    var m = try ra.LandingMachine.init(cfg, false);
    try std.testing.expectEqual(ra.Phase.idle, m.phase);
    _ = try m.commitToken(55);
    try std.testing.expectEqual(ra.Phase.idle, m.phase);

    // Token-1 mid-batch open marker arms straight into hard_close at budget == close_len.
    const armed = try m.commitToken(900);
    try std.testing.expect(m.armed_by_open_token);
    try std.testing.expectEqual(ra.Phase.hard_close, armed.phase);
    try std.testing.expectEqual(ra.StepAction{ .force_close_token = 901 }, m.nextAction());
    _ = try m.commitToken(901);
    const done = try m.commitToken(902);
    try std.testing.expect(done.closed_this_step);
    try std.testing.expectEqual(ra.Phase.closed_hard, done.phase);
    try std.testing.expectEqual(@as(u32, 2), m.thinking_tokens);
    try std.testing.expect(m.handles.isClean());
}

test "speculative rollback, mismatch refusal, abort, and reset never leak ring handles" {
    var m = try ra.LandingMachine.init(.{
        .hard_budget = 12,
        .landing_margin = 5,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true);

    for (0..4) |_| _ = try m.commitToken(10);
    const cp_before_cue = m.checkpoint();
    _ = try m.commitToken(10);
    try std.testing.expectEqual(ra.Phase.warning_cue, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_cue_handles);
    try std.testing.expectError(error.ForcedTokenMismatch, m.commitToken(999));

    _ = try m.commitToken(501);
    m.rollback(cp_before_cue);
    try std.testing.expectEqual(ra.Phase.thinking, m.phase);
    try std.testing.expectEqual(@as(u32, 0), m.handles.active_cue_handles);
    try std.testing.expect(m.handles.isClean());

    // Enter warning_cue again, then abort mid-cue and verify handles release cleanly.
    _ = try m.commitToken(10);
    try std.testing.expectEqual(ra.Phase.warning_cue, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.activeCount());
    m.abort();
    try std.testing.expectEqual(ra.Phase.aborted, m.phase);
    try std.testing.expect(m.handles.isClean());
    try std.testing.expectError(error.TurnAborted, m.commitToken(501));

    // Resetting onto a small budget where cue does not fit skips cue without overshoot.
    try m.reset(4, true);
    try std.testing.expectEqual(ra.Phase.wrap_up_grace, m.phase);
    _ = try m.commitToken(10);
    _ = try m.commitToken(10);
    try std.testing.expectEqual(ra.Phase.hard_close, m.phase);
    _ = try m.commitToken(901);
    _ = try m.commitToken(902);
    try std.testing.expectEqual(ra.Phase.closed_hard, m.phase);
    try std.testing.expectEqual(@as(u32, 4), m.thinking_tokens);
    try std.testing.expectEqual(@as(u32, 0), m.cue_tokens_emitted);
    try std.testing.expect(m.handles.isClean());
}

test "early landing never extends budget and respects strict config validation" {
    try std.testing.expectError(error.InvalidLandingConfig, ra.LandingMachine.init(.{
        .hard_budget = 0,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true));
    try std.testing.expectError(error.InvalidLandingConfig, ra.LandingMachine.init(.{
        .hard_budget = 1,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true));
    try std.testing.expectError(error.InvalidLandingConfig, ra.LandingMachine.init(.{
        .hard_budget = 10,
        .hard_close_tokens = &.{},
        .think_end_token = 902,
    }, true));

    var m = try ra.LandingMachine.init(.{
        .hard_budget = 10,
        .landing_margin = 4,
        .early_grace_tokens = 20,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true);
    try std.testing.expect(!m.triggerEarlyLanding());
    try std.testing.expectEqual(@as(u32, 10), m.effective_hard_budget);
}

test "failed reset keeps active handles and phase intact" {
    var m = try ra.LandingMachine.init(.{
        .hard_budget = 12,
        .landing_margin = 5,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    }, true);

    for (0..5) |_| _ = try m.commitToken(10);
    try std.testing.expectEqual(ra.Phase.warning_cue, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_cue_handles);
    try std.testing.expectEqual(@as(u32, 0), m.handles.released_total);

    try std.testing.expectError(error.InvalidLandingConfig, m.reset(0, true));
    try std.testing.expectEqual(ra.Phase.warning_cue, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_cue_handles);
    try std.testing.expectEqual(@as(u32, 0), m.handles.released_total);
    try std.testing.expectEqual(@as(u32, 12), m.effective_hard_budget);

    try std.testing.expectError(error.InvalidLandingConfig, m.reset(1, true));
    try std.testing.expectEqual(ra.Phase.warning_cue, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_cue_handles);

    // Advance into hard_close and verify invalid reset preserves active close handle.
    for (cue_seq) |tok| _ = try m.commitToken(tok);
    for (0..2) |_| _ = try m.commitToken(10);
    try std.testing.expectEqual(ra.Phase.hard_close, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_close_handles);
    try std.testing.expectError(error.InvalidLandingConfig, m.reset(0, true));
    try std.testing.expectEqual(ra.Phase.hard_close, m.phase);
    try std.testing.expectEqual(@as(u32, 1), m.handles.active_close_handles);

    // Valid reset releases the handle and starts fresh cleanly.
    try m.reset(12, true);
    try std.testing.expectEqual(ra.Phase.thinking, m.phase);
    try std.testing.expect(m.handles.isClean());
}

test "u32 max budget boundary avoids overflow in defer, cue, and hard close transitions" {
    const max_u32 = std.math.maxInt(u32);
    var m = try ra.LandingMachine.init(.{
        .hard_budget = max_u32,
        .landing_margin = 8,
        .max_defer_tokens = 3,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
        .sentence_break_tokens = &break_seq,
    }, true);

    // Position thinking_tokens 1 below softWatermark (hcs - 8 = max_u32 - 10).
    m.thinking_tokens = max_u32 - 11;
    const to_defer = try m.commitToken(10);
    try std.testing.expectEqual(ra.Phase.soft_defer, to_defer.phase);
    try std.testing.expectEqual(@as(u32, 8), to_defer.remaining_before_hard_close);

    // Non-break token stays in soft_defer without overflowing thinking_tokens + cueLen.
    const deferred = try m.commitToken(11);
    try std.testing.expectEqual(ra.Phase.soft_defer, deferred.phase);
    try std.testing.expectEqual(@as(u32, 7), deferred.remaining_before_hard_close);

    // Sentence break enters warning_cue cleanly near max_u32.
    const to_cue = try m.commitToken(46);
    try std.testing.expectEqual(ra.Phase.warning_cue, to_cue.phase);
    try std.testing.expectEqual(@as(u32, 6), to_cue.remaining_before_hard_close);

    for (cue_seq) |tok| _ = try m.commitToken(tok);
    try std.testing.expectEqual(ra.Phase.wrap_up_grace, m.phase);
    for (0..3) |_| _ = try m.commitToken(12);
    try std.testing.expectEqual(ra.Phase.hard_close, m.phase);
    _ = try m.commitToken(901);
    const done = try m.commitToken(902);
    try std.testing.expect(done.closed_this_step);
    try std.testing.expectEqual(ra.Phase.closed_hard, done.phase);
    try std.testing.expectEqual(max_u32, done.thinking_tokens);
    try std.testing.expect(m.handles.isClean());
}
