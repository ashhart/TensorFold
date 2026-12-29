//! Decode launch shared by ordinary slot windows and tree shadow chains.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const forward = @import("forward.zig");
const scratch = @import("scratch.zig");
const round_prof = @import("round_prof.zig");
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const Target = @import("target.zig").Target;
const pick_mask = @import("pick_mask.zig");
const picks = @import("picks.zig");
pub const pick_rows = picks.rows;
const iface = host.iface;
const lanes = host.lanes;
const R = pipelines.max_rows;

/// One chain of a launch: the state it runs on, its ids from position `start`, the Engram ids before them.
pub const Run = struct { kv: *const kv.Slot, ids: []const u32, start: u32, lookback: []const u32 };

/// One launch of the decode forward over the runs' rows, in order (at most R rows).
pub fn run(t: *Target, runs: []const Run, group: []const iface.Segment, rec: ?*round_prof.Round) !void {
    const e = t.env;
    const c = e.c;
    var pieces: [R]forward.Piece = undefined;
    var spans: [R]scratch.Span = undefined;
    var segs: [R]ctx_.Seg = undefined;
    var r0: u32 = 0;
    for (runs, 0..) |g, i| {
        const n: u32 = @intCast(g.ids.len);
        pieces[i] = .{ .ids = g.ids, .lookback = g.lookback };
        spans[i] = .{ .p0 = g.start, .n = n };
        segs[i] = .{ .slot = g.kv, .p0 = g.start, .r0 = r0, .n = n };
        r0 += n;
    }
    // the Engram rows' reads start now; each layer's rows land as its command buffer comes up (Hook.rows)
    const look_up = try forward.prepareIds(&t.b, c, pieces[0..runs.len], e.lookup);
    if (look_up) |l| forward.prefetchRows(pieces[0..runs.len], l);
    try e.s.writeSpans(c, spans[0..runs.len]);
    if (rec) |r| r.lap(.prepare);
    const x: ctx_.Ctx = .{ .c = c, .p = e.p, .s = e.s, .slot = segs[0].slot, .tables = e.tables, .p0 = segs[0].p0, .rows = r0, .segs = segs[0..runs.len] };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var hook: Hook = .{ .t = t, .group = group, .pieces = pieces[0..runs.len], .look_up = look_up };
    try forward.runTimed(&x, e.queue, e.model, &t.b, .{ .ctx = &hook, .rows = if (look_up != null) Hook.rows else null, .then = if (t.behind != null and group.len > 0) Hook.then else null }, rec);
}

/// A launch's hooks: each Engram layer's rows before the command buffer that reads them, the drafter's chain after.
const Hook = struct {
    t: *Target,
    group: []const iface.Segment,
    pieces: []const forward.Piece,
    look_up: ?forward.Lookup,

    fn rows(ctx: *anyopaque, li: usize) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        try forward.fillRows(&h.t.b, h.t.env.c, h.pieces, h.look_up.?, li);
    }

    fn then(ctx: *anyopaque) void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        const b = h.t.behind.?;
        var taps: [R]mtl.Buffer = undefined;
        if (h.group.len > R) return;
        for (h.group, 0..) |g, i| taps[i] = h.t.slots[g.slot].kv.taps orelse return;
        b.queue(b.ctx, h.group, h.t.b.logits.buf, h.t.b.logits.off, taps[0..h.group.len]);
    }
};

/// Whether the next segment would repeat a slot already in this launch.
pub fn duplicateSlot(done: []const iface.Segment, slot: u32) bool {
    for (done) |o| if (o.slot == slot) return true;
    return false;
}

/// Starts reading the Engram rows of the slot's next pending row (a guess: a cut commit only wastes the reads).
pub fn prefetchNext(t: *const Target, l: forward.Lookup, g: iface.Segment, out: []const u32) void {
    if (t.env.c.engram_layers.len == 0) return;
    var acc: usize = 0;
    while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == out[acc]) acc += 1;
    const hist = t.slots[g.slot].hist.items;
    const at: usize = @intCast(g.start + acc + 1);
    const look = t.env.c.engram_max_ngram - 1;
    forward.prefetchRows(&.{.{ .ids = out[acc..][0..1], .lookback = hist[at -| look..at] }}, l);
}

/// The serial reference without lanes: the prompt, then one row a step, each drawn at its own position.
pub fn serial(t: *Target, slot: u32, ids: []const u32, n: usize, smp: ?lanes.Sampling) ![]u32 {
    const tg = t.target();
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(t.a);
    var tok = try tg.prefill(slot, ids, smp, ids.len);
    while (out.items.len < n) {
        try out.append(t.a, tok);
        const at: u64 = ids.len + out.items.len - 1;
        var ch: [1]u32 = undefined;
        var cs = [_][]u32{&ch};
        try tg.window(&.{.{ .slot = slot, .start = at, .tokens = &.{tok}, .parents = null, .draws = &.{at + 1}, .sampling = smp }}, &cs);
        tok = ch[0];
    }
    tg.release(slot);
    return out.toOwnedSlice(t.a);
}

/// Picks masked rows on the host; ordinary greedy rows can use the fused GPU argmax.
pub fn chooseSegment(t: *const Target, lg: []const f32, r0: usize, n: usize, V: usize, g: iface.Segment, out: []u32) !void {
    if (g.masks.len > 0) {
        const words = try pick_mask.maskWords(V, n, g.masks);
        for (out, 0..) |*id, r| {
            id.* = try pick_mask.choose(t, lg[(r0 + r) * V ..][0..V], g.masks[r * words ..][0..words], g.draws[r], g.sampling);
        }
        return;
    }
    if (t.env.p.decode_fused != null and (g.sampling == null or g.sampling.?.temperature <= 0)) {
        const ids = t.b.argmaxOf(r0 + n)[r0..][0..n];
        var ok = true;
        for (ids) |id| if (id >= V) {
            ok = false;
            break;
        };
        if (ok) {
            @memcpy(out, ids);
            return;
        }
    }
    try picks.chooseWindow(t, lg[r0 * V ..][0 .. n * V], g.draws, g.sampling, out);
}

test "Metal grammar picks: a later segment uses its own masks and the launch's logits" {
    var t: Target = undefined;
    var p: pipelines.Pipelines = undefined;
    p.decode_fused = null;
    t.env.p = &p;
    var vals: [4]f64 = undefined;
    var ids = [_]u64{ 0, 1, 2, 3 };
    t.a = std.testing.allocator;
    t.pick_vals = &vals;
    t.pick_ids = &ids;
    const logits = [_]f32{ 3, 2, 1, 0, 40, 11, 2, 1, 50, 1, 7, 8 };
    var g: iface.Segment = .{ .slot = 1, .start = 8, .tokens = &.{ 0, 1 }, .parents = null, .draws = &.{ 9, 10 }, .sampling = null, .masks = &.{ 0b0110, 0b1100 } };
    var out: [2]u32 = undefined;
    try chooseSegment(&t, &logits, 1, 2, 4, g, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3 }, &out);
    g.masks = g.masks[0..1];
    try std.testing.expectError(error.InvalidGrammarMasks, chooseSegment(&t, &logits, 1, 2, 4, g, &out));
}
