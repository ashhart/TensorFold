//! Whether draft blocks pay for the time they add (Config.shared_most): streams and filling prompts wait for it.
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const win = @import("windows.zig");
const ctx = @import("ctx_bucket.zig");
const holdMs = @import("hold_price.zig").holdMs;

/// A round's verified rows, the drafts and blocks on top, and the context rows that each of them reads.
const Round = struct {
    rows: u32 = 0,
    drafts: u32 = 0,
    blocks: usize = 0,
    behind_rows: f64 = 0,
    behind_drafts: f64 = 0,
    behind_blocks: f64 = 0,

    /// What the blocks and their drafts add, over the round without them; null where the rows are not priced.
    fn added(r: Round, e: *const Engine) ?f64 {
        const k = &e.rule.k;
        const plain = (e.cfg.shared_costs.get(r.rows) orelse return null) + k.verify_row_ms * r.behind_rows;
        const drafted = (e.cfg.shared_costs.get(r.rows + r.drafts) orelse return null) + k.verify_row_ms * (r.behind_rows + r.behind_drafts);
        return (drafted + holdMs(k.hold_costs, r.blocks, e.cfg.most_drafts) + k.hold_row_ms * r.behind_blocks) / plain - 1;
    }
};

/// The drafts that pay for `added`: a token from each waiting, half their number over: the slowest gains the least.
fn bar(added: f64, tokens: f64, waiting: f64) f64 {
    return added * tokens * waiting / 2;
}

/// Whether a shared stream asks for a block: with `room` for less than a whole one, only once a head draft landed.
pub fn worthwhile(e: *const Engine, s: *const Stream, room: i64) bool {
    // whole is most_drafts, also where the round grants fewer; `room` ends at a thinking budget's cut too (draftRoom)
    if (e.cfg.shared_most == 0 or room > e.cfg.most_drafts) return true;
    return if (s.depth) |state| state.reprobe.landed else false;
}

/// Whether the serial blocks of `counts` pay in a shared round.
pub fn pay(e: *const Engine, plans: []const win.Plan, fixed: []const u32, probs: []const []const f64, neural: []const bool, counts: []const u32) bool {
    if (e.rule.k.hold_costs.len == 0) return true;
    var r: Round = .{};
    var tokens: f64 = 0;
    var live: f64 = 0;
    var gain: f64 = 0;
    for (plans, fixed, probs, neural, counts) |p, fx, chances, head, n| {
        const context: f64 = @floatFromInt(ctx.planPos(p));
        const drafts: f64 = @floatFromInt(n);
        live += @floatFromInt(@intFromBool(fx > 0));
        tokens += @floatFromInt(fx);
        r.rows += fx;
        r.behind_rows += context * @as(f64, @floatFromInt(fx));
        var landed: f64 = 0;
        for (chances[0..@min(n, chances.len)]) |chance| landed += chance;
        if (head) {
            gain += landed;
            r.drafts += n;
            r.behind_drafts += context * drafts;
            if (n == 0) continue;
            r.blocks += 1;
            r.behind_blocks += context;
        } else { // a copy's rows stay whatever the blocks do
            tokens += landed;
            r.rows += n;
            r.behind_rows += context * drafts;
        }
    }
    if (r.blocks == 0) return true;
    const filling: f64 = @floatFromInt(e.arriving.*);
    return gain > bar(r.added(e) orelse return true, tokens + filling, live + filling);
}

/// Whether one stream's block of `drafts` pays while `waiting` streams, it among them, wait for its round.
pub fn payAlone(e: *Engine, s: *Stream, room: i64, drafts: i64, waiting: usize) !bool {
    if (e.cfg.shared_most == 0 or e.rule.k.hold_costs.len == 0 or waiting < 2 or drafts <= 0) return true;
    if (!worthwhile(e, s, room)) return false;
    const context: f64 = @floatFromInt(s.cache_len);
    const n: f64 = @floatFromInt(drafts);
    const r: Round = .{ .rows = 1, .drafts = @intCast(drafts), .blocks = 1, .behind_rows = context, .behind_drafts = context * n, .behind_blocks = context };
    const rates = try e.rule.rates(win.who(s));
    var gain: f64 = 0;
    var chain: f64 = 1;
    for (0..@intCast(drafts)) |j| {
        chain *= rates[@min(j, rates.len - 1)];
        gain += chain;
    }
    const streams: f64 = @floatFromInt(waiting);
    return gain > bar(r.added(e) orelse return true, streams, streams);
}
