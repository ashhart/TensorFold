//! Prompt execution and checkpoint ownership for a Qwen4 lane.
const std = @import("std");
const cfg = @import("config.zig");
pub fn run(comptime E: type, comptime L: type, l: anytype, s: *L.Stream) !bool {
    const lane = if (l.find(s)) |existing| blk: {
        if (s.isCancelled()) {
            try interrupted(l, existing, s);
            return error.Cancelled;
        }
        if (s.yields()) {
            try interrupted(l, existing, s);
            return error.Yielded;
        }
        break :blk existing;
    } else |_| blk: {
        if (s.isCancelled()) return error.Cancelled;
        if (s.yields()) return error.Yielded;
        break :blk try l.acquire(s);
    };
    if (lane.filled == s.prompt_len) return true;
    const step_win = if (s.images.len > 0) @min(@as(usize, 256), @import("prompt_rows.zig").rows(l.e)) else @import("prompt_rows.zig").rows(l.e);
    var end = @min(s.prompt_len, lane.filled + step_win);
    for (s.chunks) |cut| if (cut > lane.filled) {
        end = @min(end, cut);
        break;
    };
    if (s.readout == null) for (s.reuse.marks) |cut| if (cut > lane.filled) {
        end = @min(end, cut);
        break;
    };
    if (s.readout) |spec| {
        const j = l.joint orelse return error.ReadoutsUnsupported;
        if (lane.decision == null) lane.decision = try j.open(j.ptr, spec, s.prompt(), lane.slot.?.state.vision, &lane.borrowed_rows);
        // Preserve the upstream full-record path, whose recurrence tiling is separate from cache cuts.
        const clef = @import("metal_clef.zig");
        if (comptime clef.tiled and @hasDecl(E.Gpu, "has_clef") and E.Gpu.has_clef) {
            if (l.e.o.prefill_window == clef.tile_rows and lane.borrowed_rows == null) {
                try @import("metal_clef_record.zig").forward(l.e, &lane.slot.?.state, s, j, lane.decision.?);
                lane.filled = s.prompt_len;
                s.fill_at.store(@intCast(lane.filled), .release);
                return true;
            }
        }
    }
    const count = end - lane.filled;
    var decision_rows: ?E.Tensor = null;
    if (lane.borrowed_rows) |rows| {
        if (rows.rows != s.prompt_len) return error.InvalidDecisionRows;
        decision_rows = try rows.subRows(lane.filled, count);
    } else {
        var problem: cfg.Problem = .{};
        // Preserve main's MTP warm-pass rule while retaining paged checkpoint logits.
        const warm_mtp = l.mtp != null and s.max_new == 0;
        const skip_taps = warm_mtp or (l.e.features and l.e.tap_count > 0 and l.tap_reach > 0 and s.images.len == 0 and end <= (s.prompt_len - 1) -| l.tap_reach);
        const checkpoint_logits = if (l.prefix) |prefix| prefix.wantsCheckpointLogits(s, end) else false;
        const head_rows: @import("arena.zig").HeadRows = if (s.readout != null) .none else if ((E.Gpu.kind == .cuda or E.Gpu.kind == .metal) and l.e.trace == null) (if (end == s.prompt_len or checkpoint_logits) .last else .none) else .all;
        const apply_bridges = if (@hasDecl(E, "loopPromptSplit")) !l.e.loopPromptSplit() else true;
        const capture = E.NoDraw{ .decision_rows = if (lane.decision != null) &decision_rows else null };
        if (@hasDecl(E, "forwardRowsPrefill")) {
            try l.e.forwardRowsPrefill(&.{.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end] }}, head_rows, apply_bridges, skip_taps, capture, &problem);
        } else try l.e.forwardRowsMode(&.{.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end] }}, head_rows, apply_bridges, capture, &problem);
    }
    if (lane.decision) |st| {
        const j = l.joint.?;
        try j.consume(j.ptr, st, decision_rows orelse return error.MissingReadout, lane.filled, count);
    }
    if (lane.borrowed_rows == null) try l.e.keep(lane.slot.?, count);
    l.e.backend.drain() catch |err| {
        l.e.fail();
        return err;
    };
    if (comptime E.Gpu.kind == .metal) L.prefill_widths.completed(l.a, s, count);
    lane.filled = end;
    s.fill_at.store(@intCast(end), .release);
    var checkpointed = false;
    if (s.readout == null) for (s.reuse.marks) |cut| if (cut == end) {
        if (l.prefix) |prefix| {
            const result = try prefix.keep(s, lane.slot.?, end);
            if (result.status == .retained) lane.last_checkpoint = end;
        } else if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        checkpointed = true;
        break;
    };
    if (s.readout == null and !checkpointed and end == s.prompt_len) if (l.prefix) |prefix| {
        const result = try prefix.keep(s, lane.slot.?, end);
        if (result.status == .retained) lane.last_checkpoint = end;
    };
    return end == s.prompt_len;
}

pub fn interrupted(l: anytype, lane: anytype, s: anytype) !void {
    if (s.readout != null) return;
    if (l.prefix) |prefix| {
        const slot = lane.slot.?;
        const at = lane.filled;
        const page_tokens: usize = l.e.pages.?.layout.page_tokens;
        if (at > lane.last_checkpoint and at < s.prompt_len and at % page_tokens == 0 and slot.state.pos == at and slot.has_logits) {
            const result = try prefix.keep(s, slot, at);
            if (result.status == .retained) lane.last_checkpoint = at;
        }
    } else {
        s.keepInterruptedPrefill(@intCast(lane.filled));
    }
}
