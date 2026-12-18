//! Pipelined shared rounds (RFC #2005 v3): shared_round.zig's halves with up to k rounds in flight at once.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const shared_round = @import("shared_round.zig");
const mark = @import("outgrown.zig").mark;

/// One round in flight, in its own arena: it outlives the step that issued it, as no step's arena does.
const Flight = struct {
    arena: std.heap.ArenaAllocator,
    round: shared_round.Open = undefined,
};

/// The rounds in flight, oldest at `first`; none without the verify pair.
pub const State = struct {
    flights: []Flight = &.{},
    first: usize = 0,
    count: usize = 0,
    /// A settle outside a step failed (its rounds abandoned): the next step returns this.
    failed: ?anyerror = null,

    pub fn deinit(st: *State, gpa: std.mem.Allocator) void {
        for (st.flights) |*fl| fl.arena.deinit();
        gpa.free(st.flights);
        st.* = .{};
    }

    /// The kept settle failure, returned once.
    pub fn take(st: *State) !void {
        const err = st.failed orelse return;
        st.failed = null;
        return err;
    }

    /// Whether a round in flight carries `s`.
    pub fn flying(st: *const State, s: *const Stream) bool {
        for (0..st.count) |i| {
            for (st.flights[(st.first + i) % st.flights.len].round.windows) |w| if (w.stream == s) return true;
        }
        return false;
    }

    fn ready(st: *State, gpa: std.mem.Allocator, k: u32) !void {
        if (st.flights.len == k) return;
        if (st.count > 0) return error.StageVerifyDepth; // k changed under rounds in flight
        const flights = try gpa.alloc(Flight, k);
        for (flights) |*fl| fl.* = .{ .arena = .init(gpa) };
        for (st.flights) |*fl| fl.arena.deinit();
        gpa.free(st.flights);
        st.flights = flights;
        st.first = 0;
    }
};

/// Engine.step's shared branch, pipelined: a group's round issued, the oldest concluded once k fly or none is idle.
pub fn shared(e: *Engine, live: []*Stream, k: u32, comptime ask: anytype) !void {
    const st = &e.stage;
    errdefer abandon(e);
    try st.ready(e.gpa, k);
    var idle: std.ArrayList(*Stream) = .empty;
    for (live) |s| if (!st.flying(s)) try idle.append(e.arena.allocator(), s);
    var left = idle.items.len;
    if (left > 0 and st.count < k) {
        const chosen = try e.turns(idle.items, @min(e.cfg.streamsAtOnce(e.admitted), (live.len + k - 1) / k));
        left -= chosen.len;
        try issue(e, chosen, ask);
    }
    if (st.count > 0 and (st.count == k or left == 0)) try complete(e, ask);
}

/// Every round in flight concluded, oldest first; a failure abandons the rest.
pub fn drain(e: *Engine, comptime ask: anytype) !void {
    errdefer abandon(e);
    while (e.stage.count > 0) try complete(e, ask);
}

/// A round planned in its flight's arena and issued; none when `open` runs no window.
fn issue(e: *Engine, chosen: []*Stream, comptime ask: anytype) !void {
    const st = &e.stage;
    const fl = &st.flights[(st.first + st.count) % st.flights.len];
    _ = fl.arena.reset(.retain_capacity);
    std.mem.swap(std.heap.ArenaAllocator, &e.arena, &fl.arena);
    defer std.mem.swap(std.heap.ArenaAllocator, &e.arena, &fl.arena);
    const kept = try e.arena.allocator().dupe(*Stream, chosen); // `chosen` is the step's, the round outlives it
    const r = (try if (e.cfg.plain_guard) shared_round.open(e, kept, true, ask) else shared_round.open(e, kept, false, ask)) orelse return;
    errdefer shared_round.abort(e);
    fl.round = r;
    try keepMasks(e.arena.allocator(), &fl.round);
    mark(e, r.windows);
    try e.backend.vtable.verify_issue.?(e.backend.ptr, r.windows);
    st.count += 1;
}

/// Nonempty masks copied into the flight's arena: a parallel walk's are in job arenas the next group's walk resets.
fn keepMasks(a: std.mem.Allocator, r: *shared_round.Open) !void {
    for (r.plans, r.windows) |*p, *w| if (w.masks.len > 0) {
        w.masks = try a.dupe(u32, w.masks);
        p.masks = w.masks;
    };
}

/// The oldest round's verify finished and the round concluded in its flight's arena (priced only at k = 1).
fn complete(e: *Engine, comptime ask: anytype) !void {
    const st = &e.stage;
    const fl = &st.flights[st.first];
    st.first = (st.first + 1) % st.flights.len;
    st.count -= 1;
    std.mem.swap(std.heap.ArenaAllocator, &e.arena, &fl.arena);
    defer std.mem.swap(std.heap.ArenaAllocator, &e.arena, &fl.arena);
    errdefer shared_round.abort(e);
    const r = &fl.round;
    try e.backend.vtable.verify_complete.?(e.backend.ptr, r.windows, r.out);
    const timed = st.flights.len == 1; // overlapped rounds' times are no one round's price
    try if (e.cfg.plain_guard) shared_round.close(e, r, true, ask, timed) else shared_round.close(e, r, false, ask, timed);
}

/// After a failure: each round still in flight completed for the backend's order, its result dropped unconcluded.
fn abandon(e: *Engine) void {
    const st = &e.stage;
    while (st.count > 0) {
        const fl = &st.flights[st.first];
        st.first = (st.first + 1) % st.flights.len;
        st.count -= 1;
        e.backend.vtable.verify_complete.?(e.backend.ptr, fl.round.windows, fl.round.out) catch {};
    }
}
