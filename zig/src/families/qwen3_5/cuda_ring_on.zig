//! The Qwen CUDA lanes as a served stage ring (RFC #2005 v3 step 1): rank 0 forwards through `Lead`, k = 1.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const stage = @import("stage");
const be = @import("lanes").backend;
const E = @import("cuda_engine.zig");
const S = @import("cuda_stage.zig");
const draws = @import("draw.zig");
const pick = @import("cuda_pick.zig").pick;
const reservation = @import("cuda_reserve.zig");

pub const Ask = stage.served.Ask;
pub const Served = stage.served.Served(S);
pub const explain = stage.served.explain;
pub const Fit = @import("cuda_host_embed.zig").Fit;

/// TF_STAGE_RANK set: this process is one rank of a stage ring.
pub fn wanted() bool {
    return @import("sys").environment.rawText("TF_STAGE_RANK") != null;
}

/// Whether TF_QWEN_KV_PAGES, _PAGES_ALL, _SHARE or _HOST asks for KV pages (a bad value counts as asked).
pub fn kvPages() bool {
    const paging = @import("cuda_pages.zig").paging() catch return true;
    const sharing = @import("cuda_prefix.zig").sharing() catch return true;
    return paging > 0 or sharing > 0 or @import("cuda_pages.zig").pagedOnly() or @import("cuda_kv_host.zig").onHost();
}

/// Rank 0's ring: the link, `Lead` over its slots, and the lanes' lock and keep-alive around it.
pub const Ring = struct {
    link: stage.Ring,
    lead: S.Lead,
    served: Served,

    pub fn deinit(r: *Ring, gpa: std.mem.Allocator) void {
        r.served.stop();
        r.lead.deinit(gpa); // the slots' caches, while the engine lives
        r.link.stop(); // the followers end at once
        r.link.close();
        gpa.destroy(r);
    }
};

/// A rank's start (`stage.served.start` calls `load`, then `join`): its layers' engine, then the ring.
pub const Start = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    dir: []const u8,
    kv8: bool,
    fit: Fit,
    lanes: u32,
    context: u32,
    loops: ?u32 = null,
    variant: ?[]const u8 = null,
    bound: ?*const core.checkpoint_identity.Bound = null,
    set: stage.config.Settings = undefined,
    e: ?*E.Engine = null,
    /// Rank 0's ring once joined; a follower serves in `join` and leaves this null.
    ring: ?*Ring = null,

    /// Rank 0: the refusals, its layers and the ring; on an error nothing is left open.
    pub fn lead(s: *Start, ask: Ask) !void {
        errdefer if (s.e) |e| e.deinit();
        try stage.served.start(ask, s);
        if (s.ring == null) return error.StageFollowerHasNoLanes;
    }

    /// A follower: the refusals, its layers, then rank 0's rounds until rank 0 stops the ring.
    pub fn follow(s: *Start, ask: Ask) !void {
        defer if (s.e) |e| e.deinit();
        try stage.served.start(ask, s);
    }

    pub fn load(s: *Start) !void {
        try stage.config.parse(stage.config.Env{}, &s.set);
        const mine = s.set.layout()[s.set.rank];
        const span: E.stage_fwd.Span = .{ .first = mine.first, .end = mine.end, .heads = s.set.rank == 0 };
        const e = try E.Engine.initFull(s.gpa, s.io, s.ctx, s.dir, s.kv8, s.fit, @min(s.context, E.grid_rows), span, s.loops, s.variant, s.bound, null, null);
        e.rollback_capable = false; // as one served engine without --slide
        s.e = e;
    }

    pub fn join(s: *Start) !void {
        const path = try std.fs.path.join(s.gpa, &.{ s.dir, "config.json" });
        defer s.gpa.free(path);
        const config = try std.Io.Dir.cwd().readFileAlloc(s.io, path, s.gpa, .limited(64 << 20));
        defer s.gpa.free(config);
        const steps: Joining = .{ .s = s, .e = s.e.?, .config = config };
        s.ring = try stage.served.join(Ring, s.gpa, steps); // a follower has served by now: null
    }
};

/// `served.join`'s steps on the Qwen binding: the link, the boot, a follower's rounds, rank 0's `Lead`.
const Joining = struct {
    s: *Start,
    e: *E.Engine,
    config: []const u8,

    pub fn open(j: Joining) !stage.Ring {
        return stage.Ring.open(j.s.set.options(S.fingerprint(j.config, j.s.set.layout())));
    }

    pub fn boot(j: Joining, link: *stage.Ring) !u64 {
        const s = j.s;
        const layout = s.set.layout();
        const own = try S.describe(j.e, s.set.rank, s.set.world, layout[s.set.rank], s.lanes, s.context);
        const model: stage.boot.Model = .{ .version = S.version, .kv_dtype = own.kv_dtype, .layers = @intCast(j.e.g.model().layers), .boundary = own.boundary, .shapes = own.shapes, .taps = &.{} };
        const next = try S.bootRing(s.gpa, link, &own, &model, layout);
        const mine = layout[s.set.rank];
        std.log.info("stage ring: rank {d} of {d}, layers [{d},{d}), {d} streams of {d} tokens, one round at a time", .{ s.set.rank, s.set.world, mine.first, mine.end, s.lanes, s.context });
        return next;
    }

    pub fn leads(j: Joining) bool {
        return j.s.set.rank == 0;
    }

    pub fn serve(j: Joining, link: *stage.Ring, next: u64) !void {
        return S.serve(j.s.gpa, j.e, link, j.s.lanes, j.s.context, next);
    }

    pub fn lead(j: Joining, r: *Ring, next: u64) !void {
        r.lead = try S.Lead.init(j.s.gpa, j.e, &r.link, j.s.lanes, j.s.context, next);
        errdefer r.lead.deinit(j.s.gpa);
        r.served = .{ .lead = &r.lead, .io = j.s.io };
        try r.served.start();
    }
};

/// One stream's forward (a prompt chunk or a one-row step): through the ring when there is one, else as before.
pub fn forward(self: anytype, cache: anytype, rows: usize, images: anytype, undo: bool, ids: []const u32, keep: E.Keep) !void {
    if (comptime @hasField(@TypeOf(self.*), "ring")) if (self.ring) |r| {
        if (images != null) return error.StageWindowShape; // --vision is refused on a ring
        return run(r, self.e, &.{.{ .cache = cache, .rows = rows, .undo = false }}, ids, keep);
    };
    return self.e.forward(&.{.{ .cache = cache, .rows = rows, .images = images, .undo = undo }}, ids, keep);
}

fn run(r: *Ring, e: *E.Engine, parts: []const E.Part, ids: []const u32, keep: E.Keep) !void {
    var caches: [S.most_streams]*E.Cache = undefined;
    var rows: [S.most_streams]u32 = undefined;
    if (parts.len > caches.len) return error.TooManyStreams;
    for (parts, caches[0..parts.len], rows[0..parts.len]) |p, *c, *n| {
        if (p.parents != null or p.images != null) return error.StageWindowShape; // trees and images are refused
        c.* = p.cache;
        n.* = @intCast(p.rows);
        if (p.cache.last) |w| { // a window the lanes kept whole by not keeping it, as one engine's forward settles it
            try p.cache.settle(e);
            try r.served.kept(p.cache, @intCast(w.rows));
        }
    }
    e.stage_keep = if (keep == .none) .last else keep; // `none` stops rank 0's last layer short of its rows out
    defer e.stage_keep = null;
    return r.served.round(caches[0..parts.len], rows[0..parts.len], ids, if (keep.verifies()) .window else .prompt);
}

/// The lanes' `verify` on a ring, its windows already checked: forwards in ascending stream order, rows read back.
pub fn verify(l: anytype, r: *Ring, windows: []const be.Window, out: []be.Verified) !void {
    if (l.e.round != null) return error.StageWindowShape; // a GPU tree round needs a drafter
    var order: [S.most_streams]usize = undefined;
    var ids: [S.most_streams]u32 = undefined;
    var caches: [S.most_streams]*E.Cache = undefined;
    if (windows.len > order.len) return error.TooManyStreams;
    for (windows, caches[0..windows.len], order[0..windows.len], 0..) |w, *c, *o, i| {
        c.* = try l.cacheOf(w.stream);
        o.* = i;
    }
    try r.served.ids(caches[0..windows.len], ids[0..windows.len]);
    std.mem.sort(usize, order[0..windows.len], ids[0..windows.len], struct {
        fn less(by: []const u32, a: usize, b: usize) bool {
            return by[a] < by[b];
        }
    }.less);
    var at: usize = 0;
    while (at < windows.len) {
        var parts: [S.most_streams]E.Part = undefined;
        var tokens: [E.grid_rows]u32 = undefined;
        var picks: [E.grid_rows]E.Draw = undefined;
        var n: usize = 0;
        var total: usize = 0;
        var masked = false;
        while (at + n < windows.len and total + windows[order[at + n]].rows() <= l.e.verify_rows) : (n += 1) {
            const w = windows[order[at + n]];
            if (w.parents != null) return error.StageWindowShape;
            parts[n] = .{ .cache = caches[order[at + n]], .rows = w.rows(), .undo = false };
            tokens[total] = w.pending;
            @memcpy(tokens[total + 1 ..][0..w.tokens.len], w.tokens);
            for (w.positions, 0..) |p, k| picks[total + k] = pick(w.stream.sampling, p);
            if (w.stream.penalties.active()) try l.e.penalties.stageWindow(l.gpa, w, parts[n].cache.len, total);
            masked = masked or w.masks.len != 0;
            total += w.rows();
        }
        try run(r, l.e, parts[0..n], tokens[0..total], if (masked) .logits else .{ .draws = picks[0..total] });
        var row: usize = 0;
        for (order[at..][0..n]) |i| {
            const w = windows[i];
            for (out[i].sampled, w.positions, 0..) |*t, p, k| {
                const mask = if (w.masks.len > 0) w.masks[k * draws.mask_words ..][0..draws.mask_words] else &.{};
                t.* = if (masked) try draws.draw(l.gpa, l.e.rowLogits(row + k), w.stream.sampling, p, mask) else l.e.tokens[row + k];
            }
            @memcpy(out[i].drafts, w.tokens);
            row += w.rows();
        }
        at += n;
    }
}

/// The lanes' keeps told to the ring: each window's accepted prefix (a tree's branch is refused before any keep).
pub fn kept(l: anytype, windows: []const be.Window, paths: []const []const u32, after: bool) !void {
    if (comptime !@hasField(@TypeOf(l.*), "ring")) return;
    const r = l.ring orelse return;
    for (windows, paths) |w, path| {
        if (!after) {
            for (path, 0..) |row, i| if (row != i) return error.StageWindowShape;
            continue;
        }
        try r.served.kept(try l.cacheOf(w.stream), @intCast(path.len));
    }
}

/// The lanes' `reserve` on rank 0: the launch shapes warmed on the ring's own slots, each reset after.
pub fn reserve(l: anytype, r: *Ring, streams: u32) !void {
    defer l.pool.clearRetainingCapacity(); // the slots stay the ring's
    for (r.lead.slots.all[0..@min(streams, r.lead.slots.all.len)]) |*x| try l.pool.append(l.gpa, &x.cache);
    try reservation.target(E.Cache, E.Part, l, @intCast(l.pool.items.len));
    for (r.lead.slots.all) |*x| try x.cache.reset(l.e);
}

/// A new stream's cache: its slot on the ring.
pub fn open(r: *Ring) !*E.Cache {
    return r.served.open();
}

/// A stream's cache back: its slot ended with the next plan.
pub fn close(r: *Ring, c: *E.Cache) void {
    r.served.close(c);
}

/// A window of `c` the lanes kept to `rows` rows themselves (a one-row step), for the next plan.
pub fn keptRows(r: *Ring, c: *E.Cache, rows: u32) !void {
    try r.served.kept(c, rows);
}

/// The ring's slots, allocated at start (the lanes' free streams).
pub fn slots(r: *const Ring) u32 {
    return @intCast(r.lead.slots.all.len);
}

/// The lanes' health for HTTP threads: false once the ring is lost (503 engine_unavailable from then on).
pub fn healthy(l: anytype) bool {
    const r = l.ring orelse return true;
    return r.served.healthy();
}
