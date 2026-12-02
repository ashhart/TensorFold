//! One constrained job on the ordinary shared lane host, joined before its borrowed backend or request can leave.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("tensorfold").lanes;

pub const Hooks = struct {
    sink: api.Sink,
    cancelled: *const fn (*anyopaque) bool,
};

pub const Finished = struct {
    reason: api.Reason = .failed,
    stats: api.Stats = .{},
    message: [1024]u8 = undefined,
    len: usize = 0,
    pub fn text(f: *const Finished) []const u8 {
        return f.message[0..f.len];
    }
};

/// Strict replies' own states: the ordinary path's arithmetic differs, so neither reads the other's; one shared budget.
pub const Cache = struct {
    gpa: std.mem.Allocator,
    store: api.prompt_cache.Store,
    total: u64,
    on: ?*anyopaque = null, // the backend a constrained reply runs on, for the snapshot callbacks; null between replies

    pub fn of(ptr: *anyopaque) *Cache {
        return @ptrCast(@alignCast(ptr));
    }

    /// The cache in `slot`, made on first use with `snapshots` over it; null when the host keeps no prompt states.
    pub fn open(gpa: std.mem.Allocator, slot: *?*Cache, ordinary: ?*api.prompt_cache.Store, snapshots: *const api.prompt_cache.Snapshots.VTable) !?*Cache {
        const kept = ordinary orelse return null;
        if (slot.*) |c| return c;
        const c = try gpa.create(Cache);
        c.* = .{ .gpa = gpa, .total = kept.budget, .store = undefined };
        c.store = .init(gpa, .{ .ptr = c, .vtable = snapshots }, .{ .lookahead = 1, .planned = true, .warm = .on }, kept.budget);
        slot.* = c;
        return c;
    }

    /// The store for one constrained reply on `on`: the budget the ordinary store's states leave.
    pub fn begin(c: *Cache, ordinary: *const api.prompt_cache.Store, on: *anyopaque) *api.prompt_cache.Store {
        c.on = on;
        c.store.budget = c.total -| ordinary.held;
        return &c.store;
    }

    /// After the reply: the ordinary store keeps room for the states this one holds.
    pub fn end(c: *Cache, ordinary: *api.prompt_cache.Store) void {
        c.on = null;
        ordinary.budget = c.total -| c.store.held;
    }

    pub fn deinit(c: *Cache) void {
        c.store.deinit();
        c.gpa.destroy(c);
    }
};

/// A strict reply's store: the ordinary one for a text prompt; an image prompt's own, keyed without the image frame.
pub const Pick = struct { store: ?*api.prompt_cache.Store = null, own: ?*Cache = null, shared: bool = false };

/// The store for `request` on `on` (the reply's backend); none when the ordinary path keeps no states.
pub fn pick(gpa: std.mem.Allocator, slot: *?*Cache, ordinary: ?*api.prompt_cache.Store, request: *const api.Request, snapshots: *const api.prompt_cache.Snapshots.VTable, on: *anyopaque) !Pick {
    const kept = ordinary orelse return .{};
    if (request.images.len == 0) return .{ .store = kept, .shared = true };
    const c = (try Cache.open(gpa, slot, kept, snapshots)).?;
    return .{ .store = c.begin(kept, on), .own = c };
}

/// After the reply: an own store leaves the ordinary one the room its states do not hold.
pub fn done(p: Pick, ordinary: ?*api.prompt_cache.Store) void {
    if (p.own) |c| c.end(ordinary.?);
}

/// Where an uncached pass over `len` rows starts its calls (`rows`: the backend's), up to one that naming would move.
pub fn cuts(gpa: std.mem.Allocator, len: u32, ctx: anytype, comptime rows: fn (@TypeOf(ctx), u32, u32) u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, 0);
    var at: u32 = 0;
    while (at < len) {
        const n = rows(ctx, at, len);
        if (n == 0 or n > len - at) break;
        at += n;
        if (at < len) try out.append(gpa, at);
    }
    for (out.items[0 .. out.items.len - 1], out.items[1..], 1..) |from, to, k| if (rows(ctx, from, to) != to - from) {
        out.shrinkRetainingCapacity(k);
        break;
    };
    return out.toOwnedSlice(gpa);
}

/// `request` with `store` and no chunk starts named (Flash Next plans none): the backend's `cuts`, adding no call.
pub fn planned(gpa: std.mem.Allocator, request: *const api.Request, store: ?*api.prompt_cache.Store, ctx: anytype, comptime rows: fn (@TypeOf(ctx), u32, u32) u32) !api.Request {
    var out = request.*;
    if (store == null or request.chunks.len > 0) return out;
    const starts = try cuts(gpa, @intCast(request.prompt.len), ctx, rows);
    if (starts.len > 1) out.chunks = starts else gpa.free(starts);
    return out;
}

/// Frees the starts `planned` gave `strict` over `sent`.
pub fn unplanned(gpa: std.mem.Allocator, strict: *const api.Request, sent: *const api.Request) void {
    if (strict.chunks.ptr != sent.chunks.ptr) gpa.free(strict.chunks);
}

pub fn run(gpa: std.mem.Allocator, io: std.Io, target: lanes.backend.Backend, facts: lanes.Model, info: api.Info, cache: ?*api.prompt_cache.Store, id: api.Id, request: *const api.Request, hooks: Hooks) !Finished {
    if (request.structure == null) return error.UnconstrainedRequest;
    if (hooks.cancelled(hooks.sink.ctx)) return .{ .reason = .cancelled };
    var cfg = try lanes.Config.init(gpa, facts, 16, 15);
    defer cfg.deinit(gpa);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(gpa, &cfg, target, clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(gpa, io, &core, info);
    host.cache = cache;
    try host.start();
    defer host.stop();
    const Completion = struct {
        hooks: Hooks,
        done: std.atomic.Value(bool) = .init(false),
        finished: Finished = .{},
        fn event(ptr: *anyopaque, job: api.Id, e: *const api.Event) void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            if (e.* == .finished) {
                const f = e.finished;
                c.finished.reason = f.reason;
                c.finished.stats = f.stats;
                c.finished.len = @min(c.finished.message.len, f.message.len);
                @memcpy(c.finished.message[0..c.finished.len], f.message[0..c.finished.len]);
                c.done.store(true, .release);
            } else c.hooks.sink.event(c.hooks.sink.ctx, job, e);
        }
    };
    var completion: Completion = .{ .hooks = hooks };
    try host.engine().submit(id, request, .{ .ctx = &completion, .event = Completion.event });
    var cancelled = false;
    while (!completion.done.load(.acquire)) {
        if (!cancelled and hooks.cancelled(hooks.sink.ctx)) {
            host.engine().cancel(id);
            cancelled = true;
        }
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    }
    return completion.finished;
}
