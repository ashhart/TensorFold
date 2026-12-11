//! The fake target as two stages for stage_rounds.zig's tests: an issued verify runs at its completion, oldest first.
const std = @import("std");
const be = @import("backend.zig");
const fake = @import("fake.zig");
const Stream = @import("stream.zig").Stream;

/// What the target was asked, a stream set a call (bit i: stream i of `base`), in order.
pub const Kind = enum(u8) { prefill, chunk, begin, piece, finish, first, queue, verify, issue, keep, draft, release };
pub const Event = struct { kind: Kind, set: u32 };

/// `fake.Fake` watched: beside a round in flight only other streams' rounds, keeps and drafts; else a misorder.
pub const TwoStage = struct {
    gpa: std.mem.Allocator,
    target: fake.Fake,
    pair: bool = true,
    k: u32 = 2,
    base: ?[*]const Stream = null,
    inner: *const be.Backend.VTable = undefined,
    vt: be.Backend.VTable = undefined,
    flying: std.ArrayList([]const be.Window) = .empty,
    log: std.ArrayList(Event) = .empty,
    misorders: usize = 0,
    overlapped: usize = 0, // completions with another round still in flight
    most: usize = 0, // the most rounds in flight at once
    seals: std.ArrayList(u64) = .empty, // each round in flight's window bytes at its issue
    changed: usize = 0, // rounds whose window bytes changed between issue and completion
    masked: usize = 0, // issued windows with grammar masks
    trees: usize = 0, // issued windows with tree parents

    pub fn init(gpa: std.mem.Allocator) TwoStage {
        return .{ .gpa = gpa, .target = .{ .gpa = gpa } };
    }

    pub fn deinit(t: *TwoStage) void {
        t.flying.deinit(t.gpa);
        t.seals.deinit(t.gpa);
        t.log.deinit(t.gpa);
        t.target.deinit();
    }

    /// `base` (one of the fake's backends) with every round and prompt call watched, and the pair when `pair`.
    pub fn backend(t: *TwoStage, base: be.Backend) be.Backend {
        t.inner = base.vtable;
        t.vt = base.vtable.*;
        t.vt.prefill = prefill;
        t.vt.first = first;
        t.vt.queue = queue;
        t.vt.read = read;
        t.vt.verify = verify;
        t.vt.keep = keep;
        t.vt.draft = draft;
        t.vt.release = release;
        if (base.vtable.prefill_step != null) t.vt.prefill_step = chunk;
        if (base.vtable.begin != null) t.vt.begin = begin;
        if (base.vtable.piece != null) t.vt.piece = piece;
        if (base.vtable.finish != null) t.vt.finish = finish;
        if (t.pair) {
            t.vt.verify_issue = issue;
            t.vt.verify_complete = complete;
        }
        var b = base;
        b.vtable = &t.vt;
        b.rounds_in_flight = t.k;
        return b;
    }

    /// The log without issues: a pipelined run's calls as one round at a time would make them.
    pub fn rounds(t: *const TwoStage, gpa: std.mem.Allocator) ![]Event {
        var out: std.ArrayList(Event) = .empty;
        for (t.log.items) |ev| if (ev.kind != .issue) try out.append(gpa, ev);
        return out.toOwnedSlice(gpa);
    }

    pub fn count(t: *const TwoStage, kind: Kind) usize {
        var n: usize = 0;
        for (t.log.items) |ev| n += @intFromBool(ev.kind == kind);
        return n;
    }

    fn of(ptr: *anyopaque) *TwoStage {
        const x: *fake.Fake = @ptrCast(@alignCast(ptr));
        return @fieldParentPtr("target", x);
    }

    fn bit(t: *const TwoStage, s: *const Stream) u32 {
        const base = t.base orelse return 0;
        const i = (@intFromPtr(s) - @intFromPtr(base)) / @sizeOf(Stream);
        return if (i < 32) @as(u32, 1) << @intCast(i) else 0;
    }

    fn note(t: *TwoStage, kind: Kind, set: u32) void {
        t.log.append(t.gpa, .{ .kind = kind, .set = set }) catch @panic("stage fake: out of memory");
    }

    fn inFlight(t: *const TwoStage, s: *const Stream) bool {
        for (t.flying.items) |ws| for (ws) |w| if (w.stream == s) return true;
        return false;
    }

    /// A prompt or lone call: none may come while a round is in flight.
    fn outside(t: *TwoStage, kind: Kind, s: *const Stream) void {
        if (t.flying.items.len > 0) t.misorders += 1;
        t.note(kind, t.bit(s));
    }

    fn windows(t: *TwoStage, kind: Kind, ws: []const be.Window) void {
        var set: u32 = 0;
        for (ws) |w| {
            if (kind != .verify and t.inFlight(w.stream)) t.misorders += 1;
            set |= t.bit(w.stream);
        }
        t.note(kind, set);
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        of(ptr).outside(.prefill, s);
        return of(ptr).inner.prefill(ptr, s);
    }
    fn chunk(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        of(ptr).outside(.chunk, s);
        return of(ptr).inner.prefill_step.?(ptr, s, max_rows);
    }
    fn begin(ptr: *anyopaque, s: *Stream) anyerror!be.Backend.Begun {
        of(ptr).outside(.begin, s);
        return of(ptr).inner.begin.?(ptr, s);
    }
    fn piece(ptr: *anyopaque, s: *Stream, start: u64, end: u64, save: bool) anyerror!void {
        of(ptr).outside(.piece, s);
        return of(ptr).inner.piece.?(ptr, s, start, end, save);
    }
    fn finish(ptr: *anyopaque, s: *Stream) anyerror!void {
        of(ptr).outside(.finish, s);
        return of(ptr).inner.finish.?(ptr, s);
    }
    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        of(ptr).outside(.first, s);
        return of(ptr).inner.first(ptr, s, position);
    }
    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        of(ptr).outside(.queue, s);
        return of(ptr).inner.queue(ptr, s, feed, position);
    }
    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        if (of(ptr).flying.items.len > 0) of(ptr).misorders += 1;
        return of(ptr).inner.read(ptr, handle);
    }
    fn release(ptr: *anyopaque, s: *Stream) void {
        of(ptr).outside(.release, s);
        of(ptr).inner.release(ptr, s);
    }

    /// One round at a time: none may be in flight beside it.
    fn verify(ptr: *anyopaque, ws: []const be.Window, out: []be.Verified) anyerror!void {
        const t = of(ptr);
        if (t.flying.items.len > 0) t.misorders += 1;
        t.windows(.verify, ws);
        return t.inner.verify(ptr, ws, out);
    }

    fn keep(ptr: *anyopaque, ws: []const be.Window, paths: []const []const u32) anyerror!void {
        of(ptr).windows(.keep, ws);
        return of(ptr).inner.keep(ptr, ws, paths);
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const t = of(ptr);
        var set: u32 = 0;
        for (requests) |r| {
            if (t.inFlight(r.stream)) t.misorders += 1;
            set |= t.bit(r.stream);
        }
        t.note(.draft, set);
        return t.inner.draft(ptr, requests);
    }

    /// A hash of the windows' rows, parents, positions and masks.
    fn seal(ws: []const be.Window) u64 {
        var h = std.hash.Wyhash.init(0);
        for (ws) |w| {
            h.update(std.mem.asBytes(&w.pending));
            h.update(std.mem.asBytes(&w.held));
            for ([_][]const u8{ std.mem.sliceAsBytes(w.tokens), std.mem.sliceAsBytes(w.parents orelse &.{}), std.mem.sliceAsBytes(w.positions), std.mem.sliceAsBytes(w.masks) }) |b| {
                h.update(std.mem.asBytes(&b.len));
                h.update(b);
            }
        }
        return h.final();
    }

    /// The first stage took the round; the rest runs at its completion.
    fn issue(ptr: *anyopaque, ws: []const be.Window) anyerror!void {
        const t = of(ptr);
        if (t.flying.items.len == t.k) t.misorders += 1;
        t.windows(.issue, ws);
        try t.flying.append(t.gpa, ws);
        try t.seals.append(t.gpa, seal(ws));
        for (ws) |w| {
            t.masked += @intFromBool(w.masks.len > 0);
            t.trees += @intFromBool(w.parents != null);
        }
        t.most = @max(t.most, t.flying.items.len);
    }

    /// The oldest round's rows back from the last stage: the fake's verify of its windows, as one round at a time.
    fn complete(ptr: *anyopaque, ws: []const be.Window, out: []be.Verified) anyerror!void {
        const t = of(ptr);
        if (t.flying.items.len == 0) {
            t.misorders += 1;
            return error.NothingInFlight;
        }
        const oldest = t.flying.orderedRemove(0);
        t.changed += @intFromBool(t.seals.orderedRemove(0) != seal(ws));
        if (oldest.ptr != ws.ptr or oldest.len != ws.len) t.misorders += 1;
        t.overlapped += @intFromBool(t.flying.items.len > 0);
        t.windows(.verify, ws);
        return t.inner.verify(ptr, ws, out);
    }
};
