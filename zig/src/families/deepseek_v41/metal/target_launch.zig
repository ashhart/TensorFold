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
const iface = host.iface;
const lanes = host.lanes;
const R = pipelines.max_rows;

/// One chain of a launch: the state it runs on, its ids from position `start`, the Engram ids before them.
pub const Run = struct { kv: *const kv.Slot, ids: []const u32, start: u32, lookback: []const u32, parents: ?[]const i32 = null };

/// One launch of the decode forward over the runs' rows, in order (at most R rows).
pub fn run(t: *Target, runs: []const Run, group: []const iface.Segment, rec: ?*round_prof.Round) !void {
    const e = t.env;
    const c = e.c;
    var pieces: [R]forward.Piece = undefined;
    var n_pieces: usize = 0;
    var tree_lb: [R][8]u32 = undefined;
    var spans: [R]scratch.Span = undefined;
    var segs: [R]ctx_.Seg = undefined;
    var r0: u32 = 0;
    const look: usize = @min(c.engram_max_ngram - 1, 8);
    for (runs, 0..) |g, i| {
        const n: u32 = @intCast(g.ids.len);
        if (g.parents) |ps| {
            // Tree: each node gets its exact ancestor lookback chain for bit-exact Engram hashes!
            for (0..n) |r| {
                var anc: [8]u32 = undefined;
                var na: usize = 0;
                var cur = ps[r];
                while (cur >= 0 and na < look) : (cur = ps[@intCast(cur)]) {
                    anc[na] = g.ids[@intCast(cur)];
                    na += 1;
                }
                const from_hist = @min(g.lookback.len, look - na);
                var len: usize = 0;
                if (from_hist > 0) {
                    const src = g.lookback[g.lookback.len - from_hist ..];
                    @memcpy(tree_lb[n_pieces][0..from_hist], src);
                    len = from_hist;
                }
                var k = na;
                while (k > 0) {
                    k -= 1;
                    tree_lb[n_pieces][len] = anc[k];
                    len += 1;
                }
                pieces[n_pieces] = .{ .ids = g.ids[r .. r + 1], .lookback = tree_lb[n_pieces][0..len] };
                n_pieces += 1;
            }
        } else {
            pieces[n_pieces] = .{ .ids = g.ids, .lookback = g.lookback };
            n_pieces += 1;
        }
        spans[i] = .{ .p0 = g.start, .n = n, .parents = g.parents };
        segs[i] = .{ .slot = g.kv, .p0 = g.start, .r0 = r0, .n = n, .is_tree = g.parents != null };
        r0 += n;
    }
    // cb0 (layer 0, no Engram) commits first; one hash into a stack buffer, then Engram reads behind cb0
    const look_up = try forward.prepareIds(&t.b, c, pieces[0..n_pieces], e.lookup);
    try e.s.writeSpans(c, spans[0..runs.len]);
    if (rec) |r| r.lap(.prepare);
    const x: ctx_.Ctx = .{ .c = c, .p = e.p, .s = e.s, .slot = segs[0].slot, .tables = e.tables, .p0 = segs[0].p0, .rows = r0, .segs = segs[0..runs.len], .is_tree = segs[0].is_tree };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var hook: Hook = .{ .t = t, .group = group, .pieces = pieces[0..n_pieces], .look_up = look_up };
    try forward.runTimed(&x, e.queue, e.model, &t.b, .{
        .ctx = &hook,
        .after_cb0 = if (look_up != null) Hook.afterCb0 else null,
        .rows = if (look_up != null) Hook.rows else null,
        .then = if (t.behind != null and group.len > 0) Hook.then else null,
    }, rec);
}

/// A launch's hooks: 1x stack hash & prefetch right after cb0 commits, then zero-rehash fillRows, then drafter chain.
const Hook = struct {
    t: *Target,
    group: []const iface.Segment,
    pieces: []const forward.Piece,
    look_up: ?forward.Lookup,
    idx_buf: [4][R * 24]i64 = undefined,
    idx_len: usize = 0,
    cached_idx: bool = false,

    fn afterCb0(ctx: *anyopaque) void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        const l = h.look_up orelse return;
        const c = h.t.env.c;
        const L = l.host.layer_ids.len;
        const cols = l.host.cols();
        if (L == 0 or L > 4 or cols != 24) {
            forward.prefetchRows(h.pieces, l);
            return;
        }
        var hashes: [R * 4 * 24]i64 = undefined;
        var off: usize = 0;
        for (h.pieces) |pc| {
            const n = pc.ids.len;
            if (off + n * cols > R * 24) {
                forward.prefetchRows(h.pieces, l);
                return;
            }
            var outs: [4][]i64 = undefined;
            for (0..L) |li| outs[li] = h.idx_buf[li][off .. off + n * cols];
            l.host.shardIndexAll(pc.ids, pc.lookback, 0, 1, hashes[0 .. n * L * cols], outs[0..L]) catch {
                forward.prefetchRows(h.pieces, l);
                return;
            };
            off += n * cols;
        }
        h.idx_len = off;
        h.cached_idx = true;
        _ = c;
        if (l.source) |src| {
            for (0..L) |li| {
                src.vtable.issue(src.ptr, li, h.idx_buf[li][0..off]) catch {};
            }
        }
    }

    fn rows(ctx: *anyopaque, li: usize) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        const l = h.look_up.?;
        if (h.cached_idx and li < 4) {
            const c = h.t.env.c;
            const K = c.hashCols() * c.engram_head_dim;
            var n: usize = 0;
            for (h.pieces) |pc| n += pc.ids.len;
            const out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, h.t.b.bytes(h.t.b.rows[li], 2 * n * K)));
            if (l.source) |src| {
                return src.vtable.rows(src.ptr, li, h.idx_buf[li][0..h.idx_len], c.engram_head_dim, out);
            } else {
                host.engram_host.indexRows(h.idx_buf[li][0..h.idx_len], c.engram_head_dim, out);
                return;
            }
        }
        try forward.fillRows(&h.t.b, h.t.env.c, h.pieces, l, li);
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
pub fn prefetchNextTree(t: *const Target, l: forward.Lookup, g: iface.Segment, out: []const u32) void {
    if (t.env.c.engram_layers.len == 0) return;
    const ps = g.parents orelse return prefetchNext(t, l, g, out);
    var cur: usize = 0;
    while (true) {
        const want = out[cur];
        var next: ?usize = null;
        for (cur + 1..g.tokens.len) |r| {
            if (ps[r] == @as(i32, @intCast(cur)) and g.tokens[r] == want) {
                next = r;
                break;
            }
        }
        if (next) |nx| cur = nx else break;
    }
    const look: usize = @min(t.env.c.engram_max_ngram - 1, 8);
    var lb: [8]u32 = undefined;
    var anc: [8]u32 = undefined;
    var na: usize = 0;
    var at_node: i32 = @intCast(cur);
    while (at_node >= 0 and na < look) : (at_node = ps[@intCast(at_node)]) {
        anc[na] = g.tokens[@intCast(at_node)];
        na += 1;
    }
    const hist = t.slots[g.slot].hist.items;
    const h0: usize = @intCast(g.start);
    const from_hist = @min(h0, look - na);
    var len: usize = 0;
    if (from_hist > 0) {
        @memcpy(lb[0..from_hist], hist[h0 - from_hist .. h0]);
        len = from_hist;
    }
    var k = na;
    while (k > 0) {
        k -= 1;
        lb[len] = anc[k];
        len += 1;
    }
    forward.prefetchRows(&.{.{ .ids = out[cur .. cur + 1], .lookback = lb[0..len] }}, l);
}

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
