//! GLM-5.3-Flash's prefill_many: fresh streams' whole prompts in one prompt pass, each left as its own pass leaves it.

const std = @import("std");
const fw = @import("cuda_forward.zig");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;

/// Whether `parts` go in one pass: 1 to max_together fresh prompts, prompt_rows in all, each under the capacity.
pub fn fits(parts: []const engine.Prompt, capacity: usize) bool {
    if (parts.len == 0 or parts.len > engine.max_together) return false;
    var rows: usize = 0;
    for (parts, 0..) |p, i| {
        if (p.ids.len == 0 or p.ids.len > fw.prefill_rows or p.ids.len + fw.window_rows >= capacity) return false;
        for (parts[0..i]) |q| if (q.slot == p.slot) return false;
        rows += p.ids.len;
    }
    return rows <= fw.prefill_rows;
}

/// The prompts' pass on their slots (each begun, at position 0); `firsts[k]`: prompt k's first token.
pub fn prefillMany(e: *Engine, parts: []const engine.Prompt, firsts: []u32) !void {
    try @import("cuda_kv_ranks.zig").refuseShared(&e.c);
    if (e.local.len > 0) return error.SharesOneRankEach; // full GLM-5.3 at TP=1: one rank's pass (cuda_engine_shares)
    if (!fits(parts, e.capacity) or firsts.len < parts.len) return error.BadPrompts;
    for (parts) |p| {
        if (p.slot >= e.seqs.items.len or e.seqs.items[p.slot] == null) return error.BadPrompts;
        const q = e.seqs.items[p.slot].?;
        if (q.st.pos != 0 or q.st.mtp_len != 0) return error.BadPrompts;
    }
    for (parts) |p| @import("cuda_snapshots.zig").copyOut(e, p.slot, null);
    return pass(e, parts, firsts, fw.Forward, fw.Rank);
}

pub fn pass(e: anytype, parts: []const engine.Prompt, firsts: []u32, comptime Forward: type, comptime Rank: type) !void {
    if (!fits(parts, e.capacity) or firsts.len < parts.len) return error.BadPrompts;
    const Segment = @typeInfo(@FieldType(Rank, "segs")).pointer.child;
    var segs: [engine.max_together]Segment = undefined;
    var ids: [fw.prefill_rows]u32 = undefined;
    var rows: usize = 0;
    for (parts, 0..) |p, k| {
        try e.bind(p.slot);
        if (e.cur.st.pos != 0 or e.cur.st.mtp_len != 0) return error.BadPrompts;
        segs[k] = .{ .st = &e.cur.st, .row0 = rows, .rows = p.ids.len, .image_slot = p.slot };
        @memcpy(ids[rows..][0..p.ids.len], p.ids);
        rows += p.ids.len;
    }
    const trace = @import("cuda_prefill_trace.zig");
    const ledger: trace.Chunk = if (comptime @hasField(@TypeOf(e.*), "prefill_trace")) trace.enter(e.prefill_trace, e.stream, parts[0].slot, 0, segs[0].rows, parts[0].ids.len, false) else .{};
    defer ledger.end();
    errdefer ledger.fail();
    try e.gate(null);
    var one: [1]Rank = .{.{ .w = &e.w, .st = segs[0].st, .b = &e.bp, .segs = segs[0..parts.len] }};
    var f: Forward = .{ .d = e.d, .m = &e.m, .stream = e.stream, .ranks = &one, .exchange = e.exchange(), .pieces = &e.pieces, .split = e.settings.split, .ring = e.settings.ring, .bi = e.settings.bi, .kda_wide = e.settings.kda_wide, .taps = if (e.drafter) |dr| dr.taps(true) else null };
    try f.run(@ptrCast(ids[0..rows]));
    if (e.drafter) |dr| for (parts, segs[0..parts.len]) |p, g|
        try dr.promptSegment(e, p.slot, 0, g.rows, p.ids.len, g.row0);
    const D = e.c.hidden;
    for (parts, segs[0..parts.len], 0..) |p, g, k| {
        try e.bind(p.slot);
        try e.draw(e.bp.logits + k * e.share.vocab.len() * 2, 1, p.ids.len, 0, firsts[k..][0..1]);
        try e.holdPrompt(e.bp.fnormed + (g.row0 + g.rows - 1) * D * 2);
    }
    f.pieces = null;
    f.taps = null;
    for (parts, segs[0..parts.len]) |p, g| {
        one[0] = .{ .w = &e.w, .st = g.st, .b = &e.bp };
        // decode._absorb_rows; the head's pass writes final-norm row 0, which the hold rows above already copied
        const head = if (@hasField(@TypeOf(e.*), "has_drafter")) e.mtpHead() else e.mtp;
        if (head and e.drafter == null and g.rows > 1) {
            try f.mtpMode(@ptrCast(p.ids[1..]), &.{e.bp.fnormed + g.row0 * D * 2}, false);
            try g.st.setMtpLen(e.stream, g.st.mtp_len + g.rows - 1);
        }
        try f.commit(g.rows);
    }
}
