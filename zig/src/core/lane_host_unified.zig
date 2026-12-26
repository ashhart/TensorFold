//! TENSORFOLD_PREFILL_POLICY=unified: a round's decode rows and the prompt rows before it share one row budget.
const std = @import("std");
const fill = @import("lane_host_fill.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

/// Rows the next decode round runs: each runnable stream's pending token and held drafts, one forward's at most.
pub fn decodeRows(h: *const LaneHost) u32 {
    var rows: u64 = 0;
    for (h.core.live.items) |s| {
        if (s.finished or s.paused) continue;
        rows += 1 + @as(u64, if (s.next) |held| held.count else 0);
    }
    return @intCast(@min(rows, @max(1, h.core.cfg.batch_rows)));
}

/// Prompt steps before the next round, in the host's usual order, while TENSORFOLD_PREFILL_TOKENS has rows left.
pub fn visit(h: *LaneHost) void {
    const share = &h.share;
    defer share.call_rows = 0;
    if (fill.runnable(h) == 0) { // nobody waits for a round: one step at the engine's own cut
        if (fill.pick(h, .all)) |at| _ = step(h, at);
        return;
    }
    const grain = fill.Share.min_tokens; // caps are multiples of it: a family may cut at multiples of its cap
    const least = @max(grain, share.tokens / 4); // waiting prompts always get these; fewer are not worth a forward
    var decode = decodeRows(h);
    share.book.open(share.tokens, decode +| computed(h), least);
    while (share.book.left >= least) {
        const at = fill.pick(h, .all) orelse return;
        share.call_rows = share.book.left / grain * grain;
        share.book.charge(step(h, at));
        fill.between(h);
        const now = decodeRows(h);
        share.book.left -|= computed(h) +| (now -| decode); // a prompt that ended decodes in this very round
        decode = now;
    }
}

/// Prompt rows computed since the last look; between steps, those packed at admission, which are never owed.
fn computed(h: *LaneHost) u32 {
    const all = h.load.prefill_compute;
    defer h.share.counted = all;
    return @intCast(@min(all -| h.share.counted, std.math.maxInt(u32)));
}

/// A step's rows; one that cannot tell them, or whose prompt left unfinished, spends what the round had left.
fn step(h: *LaneHost, at: usize) u64 {
    const rows = fill.step(h, at); // a prompt cancelled, failed or requeued shows all the rows it had left
    const table = h.core.backend.vtable;
    const known = rows != std.math.maxInt(u64) and (table.reports_fill or table.prefill_step == null);
    return if (computed(h) > 0 and known) rows else h.share.book.left;
}
