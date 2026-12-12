//! The existing pieced prompt exchanges, isolated so their diagnostic spans stay beside each stream operation.
const std = @import("std");
const cuda = @import("cuda");
const relay = @import("cuda_relay.zig");
const taps = @import("cuda_taps.zig");
const fw = @import("cuda_forward.zig");
const prof = @import("cuda_prof.zig");
const Forward = fw.Forward;
const Site = fw.Forward.Site;
const share = fw.Forward.share;

/// overlap.ROW_STEP and PIECES_MAX: piece boundaries on the BF16 prompt matmul's 128-row blocks, at most 16 pieces.
pub const row_step = 128;
pub const max_pieces = 16;

/// TF_GLM_LINK_GRAPHS's links carry a piece of this many rows or more; a shorter one takes gather's all-gather.
pub const link_rows = 512; // on the links 384-row pieces lost to gather, 512-row ones broke even, 640-row ones won

/// overlap.ranges: [lo, hi) row pieces of a chunk of `rows`, about equal on row_step boundaries (fewer when short).
pub fn ranges(rows: usize, pieces: usize, out: *[max_pieces][2]usize) usize {
    const per = (rows + pieces - 1) / pieces;
    const size = (per + row_step - 1) / row_step * row_step;
    var n: usize = 0;
    var lo: usize = 0;
    while (lo < rows) : (lo += size) {
        out[n] = .{ lo, @min(rows, lo + size) };
        n += 1;
    }
    return n;
}

/// The final DFlash2 tap exchange's ordering: its input on main, then its completion on side.
pub const TapOverlap = struct { ready: cuda.Event, shared: cuda.Event };

/// A prompt chunk's pieced exchanges (overlap.Overlap): second stream and events; `count`: TF_GLM_OVERLAP_PIECES (3).
pub const Pieces = struct {
    count: usize = 4,
    tap_overlap: ?TapOverlap = null, // TF_GLM_PREFILL_OVERLAP=1 with DFlash2 at TP=2; allocated only then
    side: cuda.Stream,
    filled: [max_pieces]cuda.Event,
    gathered: [max_pieces]cuda.Event,
    glues: [max_pieces]cuda.Event, // split: a piece's own rows glued
    shared: [max_pieces]cuda.Event, // split: every rank's glued rows of a piece in
    owns_side: bool = true, // a paired step's second chunk (initTwin) runs on the first's side stream

    /// With `pair` (TF_GLM_PROMPT_PAIR) the side stream runs at the highest priority, ahead of the main stream's grids.
    pub fn init(d: *const cuda.Driver, count: usize, pair: bool, tap_overlap: bool) !Pieces {
        if (count == 0 or count > max_pieces) return error.BadPieces;
        return make(d, count, if (pair) try cuda.Stream.initPriority(d, .highest) else try cuda.Stream.init(d, false), true, tap_overlap);
    }

    /// A paired step's second chunk on `of`'s side stream: every rank posts both chunks' exchanges in one order.
    pub fn initTwin(d: *const cuda.Driver, of: *const Pieces) !Pieces {
        return make(d, of.count, of.side, false, false);
    }

    fn make(d: *const cuda.Driver, count: usize, side: cuda.Stream, owns_side: bool, tap_overlap: bool) !Pieces {
        var p: Pieces = .{ .count = count, .side = side, .filled = undefined, .gathered = undefined, .glues = undefined, .shared = undefined, .owns_side = owns_side };
        var initialized: usize = 0;
        errdefer {
            for (p.filled[0..initialized], p.gathered[0..initialized], p.glues[0..initialized], p.shared[0..initialized]) |*a, *b, *g, *s| {
                a.deinit();
                b.deinit();
                g.deinit();
                s.deinit();
            }
            if (owns_side) p.side.deinit();
        }
        for (&p.filled, &p.gathered, &p.glues, &p.shared) |*a, *b, *g, *s| {
            a.* = try cuda.Event.init(d, false);
            errdefer a.deinit();
            b.* = try cuda.Event.init(d, false);
            errdefer b.deinit();
            g.* = try cuda.Event.init(d, false);
            errdefer g.deinit();
            s.* = try cuda.Event.init(d, false);
            initialized += 1;
        }
        if (tap_overlap) {
            var ready = try cuda.Event.init(d, false);
            errdefer ready.deinit();
            const shared = try cuda.Event.init(d, false);
            p.tap_overlap = .{ .ready = ready, .shared = shared };
        }
        return p;
    }

    pub fn deinit(p: *Pieces) void {
        for (&p.filled, &p.gathered, &p.glues, &p.shared) |*a, *b, *g, *s| {
            a.deinit();
            b.deinit();
            g.deinit();
            s.deinit();
        }
        if (p.tap_overlap) |*o| {
            o.ready.deinit();
            o.shared.deinit();
        }
        if (p.owns_side) p.side.deinit();
        p.* = undefined;
    }
};

/// overlap.Overlap.partials: each piece filled on the main stream, exchanged on the second (gathered or split).
pub fn exchangePieces(f: *const Forward, p: *const Pieces, j: usize, site: Site, cut: []const [2]usize) !void {
    defer prof.context(f.prof, j, null, if (site == .mixer) .mixer else .ffn);
    const D = f.ranks[0].w.config.hidden;
    for (cut, 0..) |piece, q| {
        prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
        const lo = piece[0];
        const n = piece[1] - lo;
        const split = f.splits(n);
        for (f.ranks) |r| try f.fillRows(r, r.w.layers[j], site, lo, piece[1], if (split) r.b.part + lo * D * 4 else room(r, lo) + r.w.share.rank * n * D * 4);
        try p.filled[q].record(f.stream);
        var stamp = prof.span(f.prof, p.side, .wait_filled);
        try p.side.wait(p.filled[q]);
        stamp.end();
        stamp = prof.span(f.prof, p.side, .partials);
        try partials(f, p, lo, n, split);
        stamp.end();
        try p.gathered[q].record(p.side);
    }
}

/// overlap.Overlap.glue: each piece's glue once its exchange is in, its rows then shared on the second stream.
pub fn gluePieces(f: *const Forward, p: *const Pieces, j: usize, site: Site, cut: []const [2]usize) !void {
    defer prof.context(f.prof, j, null, if (site == .mixer) .mixer else .ffn);
    const world = f.ranks[0].w.share.world;
    const D = f.ranks[0].w.config.hidden;
    const last = site == .ffn and j + 1 == f.ranks[0].w.layers.len;
    var sent: usize = 0;
    for (cut, 0..) |piece, q| {
        prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
        const lo = piece[0];
        const n = piece[1] - lo;
        var stamp = prof.span(f.prof, f.stream, .wait_gathered);
        try f.stream.wait(p.gathered[q]);
        stamp.end();
        if (!f.splits(n)) {
            for (f.ranks) |r| try f.glueRows(r, j, site, lo, piece[1], room(r, lo), 0);
            continue;
        }
        for (f.ranks) |r| {
            const mine = share(n, world, r.w.share.rank);
            try f.glueRows(r, j, site, lo + mine[0], lo + mine[1], room(r, lo), r.b.part + (lo + mine[0]) * D * 4);
        }
        try p.glues[q].record(f.stream);
        stamp = prof.span(f.prof, p.side, .wait_glues);
        try p.side.wait(p.glues[q]);
        stamp.end();
        stamp = prof.span(f.prof, p.side, .glued);
        try shareGlued(f, p, lo, n, last);
        stamp.end();
        try p.shared[q].record(p.side);
        sent |= @as(usize, 1) << @intCast(q);
    }
    for (0..cut.len) |q| if (sent >> @intCast(q) & 1 == 1) {
        prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
        const stamp = prof.span(f.prof, f.stream, .wait_shared);
        try f.stream.wait(p.shared[q]);
        stamp.end();
    };
}

/// DFlash2's taps after layer j: split glue posts a rank's own rows of x only, so it taps those (shareTaps sends them).
pub fn tapPieces(f: *const Forward, t: taps.Taps, j: usize, cut: []const [2]usize) !void {
    if (taps.slot(j) == null) return;
    const r = f.ranks[0];
    const world = r.w.share.world;
    const row = r.w.config.hc * r.w.config.hidden * 2;
    for (cut) |piece| {
        const lo = piece[0];
        const n = piece[1] - lo;
        if (f.splits(n) and f.exchange == .nccl) {
            const mine = share(n, world, r.w.share.rank);
            try t.at(f.stream, j, r.b.x, lo + mine[0], mine[1] - mine[0]);
            continue;
        }
        if (f.splits(n)) for (f.ranks) |from| if (from.w.share.rank != r.w.share.rank) {
            const mine = share(n, world, from.w.share.rank);
            try f.copy(f.stream, r.b.x + (lo + mine[0]) * row, from.b.x + (lo + mine[0]) * row, (mine[1] - mine[0]) * row);
        };
        try t.at(f.stream, j, r.b.x, lo, n);
    }
}

/// After a pieced pass, `stream` sends every rank's split tap rows to every rank.
pub fn shareTaps(f: *const Forward, stream: cuda.Stream, t: taps.Taps, cut: []const [2]usize) !void {
    const x = switch (f.exchange) {
        .local => return, // tapPieces copied the owners' residual rows in
        .nccl => |x| x,
    };
    const r = f.ranks[0];
    const dims = taps.layers.len * taps.hidden;
    for (cut) |piece| {
        const n = piece[1] - piece[0];
        if (!f.splits(n)) continue;
        const plan: relay.Relay = .{ .world = r.w.share.world, .rank = r.w.share.rank, .n = n };
        if (f.ring) try relay.glued(x.lib, x.comm, x.links, stream, plan, t.out, piece[0], dims) else try relay.splitGlued(x.lib, x.comm, stream, plan, t.out, piece[0], dims);
    }
}

/// The final taps on side, once their main-stream writes finish; main is then free for the final norm and head.
pub fn shareTapsAsync(f: *const Forward, p: *const Pieces, t: taps.Taps, cut: []const [2]usize) !void {
    const o = p.tap_overlap.?;
    try o.ready.record(f.stream);
    try p.side.wait(o.ready);
    try shareTaps(f, p.side, t, cut);
    try o.shared.record(p.side);
}

/// The first tap consumer's boundary: main waits only after its independent final norm and head are queued.
pub fn waitTapsAsync(f: *const Forward, p: *const Pieces) !void {
    try f.stream.wait(p.tap_overlap.?.shared);
}

/// The production final norm and head, injectable as `Final` by the recording host fixture.
pub const Finish = struct {
    pub fn call(f: *const Forward, R: usize, head: bool) !void {
        return f.finish(R, head);
    }
};

/// Any launch, final or consumer-wait error drains side before the caller can reuse or free taps.
pub fn finishTapsAsync(
    f: *const Forward,
    p: *const Pieces,
    t: taps.Taps,
    cut: []const [2]usize,
    R: usize,
    head: bool,
    Final: type,
) !void {
    errdefer p.side.synchronize() catch {};
    try shareTapsAsync(f, p, t, cut);
    try Final.call(f, R, head);
    try waitTapsAsync(f, p);
}

/// A piece's partials on the side stream: gathered whole, or split to their owner, relayed one way or both (bi).
pub fn partials(f: *const Forward, p: *const Pieces, lo: usize, n: usize, split: bool) !void {
    const D = f.ranks[0].w.config.hidden;
    const world = f.ranks[0].w.share.world;
    const bytes = n * D * 4;
    if (!split) switch (f.exchange) {
        .local => for (f.ranks) |to| for (f.ranks) |from| {
            if (to.w.share.rank == from.w.share.rank) continue;
            const off = from.w.share.rank * bytes;
            try f.copy(p.side, room(to, lo) + off, room(from, lo) + off, bytes);
        },
        .nccl => |x| {
            const r = f.ranks[0];
            try x.lib.check(x.lib.api.ncclAllGather(room(r, lo) + r.w.share.rank * bytes, room(r, lo), n * D, .f32, x.comm, p.side.handle), "ncclAllGather");
        },
    } else switch (f.exchange) {
        .local => for (f.ranks) |to| {
            const mine = share(n, world, to.w.share.rank);
            const own = mine[1] - mine[0];
            for (f.ranks) |from| if (from.w.share.rank != to.w.share.rank) try f.copy(p.side, room(to, lo) + from.w.share.rank * own * D * 4, from.b.part + (lo + mine[0]) * D * 4, own * D * 4);
        },
        .nccl => |x| {
            const r = f.ranks[0];
            const me = r.w.share.rank;
            const plan: relay.Relay = .{ .world = world, .rank = me, .n = n };
            if (f.bi) try relay.biPartials(x.lib, x.comm, x.links, p.side, plan, room(r, lo), r.b.part, lo, D) else if (f.ring) try relay.partials(x.lib, x.comm, x.links, p.side, plan, room(r, lo), r.b.part, lo, D) else try relay.splitPartials(x.lib, x.comm, p.side, plan, room(r, lo), r.b.part, lo, D);
        },
    }
}

/// A split piece's glued rows (normed, or hidden after the last layer) to every rank on the side stream.
pub fn shareGlued(f: *const Forward, p: *const Pieces, lo: usize, n: usize, last: bool) !void {
    const D: usize = f.ranks[0].w.config.hidden;
    const world = f.ranks[0].w.share.world;
    switch (f.exchange) {
        .local => for (f.ranks) |from| {
            const mine = share(n, world, from.w.share.rank);
            const bytes = (mine[1] - mine[0]) * D * 2;
            for (f.ranks) |to| if (to.w.share.rank != from.w.share.rank) {
                const at = (lo + mine[0]) * D * 2;
                try f.copy(p.side, (if (last) to.b.hidden else to.b.normed) + at, (if (last) from.b.hidden else from.b.normed) + at, bytes);
            };
        },
        .nccl => |x| {
            const r = f.ranks[0];
            const me = r.w.share.rank;
            const rows_of = if (last) r.b.hidden else r.b.normed;
            const plan: relay.Relay = .{ .world = world, .rank = me, .n = n };
            if (f.ring) try relay.glued(x.lib, x.comm, x.links, p.side, plan, rows_of, lo, D) else try relay.splitGlued(x.lib, x.comm, p.side, plan, rows_of, lo, D);
        },
    }
}

pub fn splits(f: anytype, n: usize) bool {
    const linked = switch (f.exchange) {
        .local => false,
        .nccl => |x| x.links != null,
    };
    return f.split and n >= f.ranks[0].w.share.world and (n >= link_rows or !linked);
}

pub fn room(r: anytype, lo: usize) u64 {
    return r.b.gathered + r.w.share.world * lo * r.w.config.hidden * 4;
}

pub fn copy(f: anytype, stream: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
    try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.handle), "cuMemcpyDtoDAsync");
}

test "on the links a piece under link_rows takes the all-gather, a full chunk's pieces the links; else main's rule" {
    const R = struct { w: struct { share: struct { world: usize } } };
    const F = struct { split: bool, ranks: []const R, exchange: union(enum) { local, nccl: struct { links: ?u8 } } };
    const four = [_]R{.{ .w = .{ .share = .{ .world = 4 } } }};
    const links: F = .{ .split = true, .ranks = &four, .exchange = .{ .nccl = .{ .links = 1 } } };
    const bare: F = .{ .split = true, .ranks = &four, .exchange = .{ .nccl = .{ .links = null } } };
    const local: F = .{ .split = true, .ranks = &four, .exchange = .local };
    const gather: F = .{ .split = false, .ranks = &four, .exchange = .{ .nccl = .{ .links = 1 } } };
    for ([_]usize{ 3, 4, 256, 384, 511, 512, 768, 2048 }) |n| {
        try std.testing.expectEqual(n >= 4, splits(bare, n));
        try std.testing.expectEqual(n >= 4, splits(local, n));
        try std.testing.expectEqual(n >= link_rows, splits(links, n));
        try std.testing.expect(!splits(gather, n));
    }
    var cut: [max_pieces][2]usize = undefined; // TF_GLM_OVERLAP_PIECES's 3
    for (cut[0..ranges(fw.prefill_rows, 3, &cut)]) |p| try std.testing.expect(splits(links, p[1] - p[0]));
    for (cut[0..ranges(1024, 3, &cut)]) |p| try std.testing.expect(!splits(links, p[1] - p[0]));
}
