//! Rank 1 of two: rank 0's ops (tp.zig) replayed on this rank's half of the model, until rank 0 stops or goes.
const std = @import("std");
const model = @import("model.zig");
const halves = @import("halves.zig");
const draft_halves = @import("draft_halves.zig");
const snap = @import("snap.zig");
const tp = @import("tp.zig");

/// A request's refusal: rank 0's model refuses the same rows the same way, before either rank's sums meet.
fn refused(e: anyerror) bool {
    return switch (e) {
        error.NoRows, error.StoreFull, error.WindowRows, error.TokenOutOfVocab, error.RewindPast => true,
        else => false,
    };
}

/// `chain`: rank's half of a DSpark block's head and picks (TF_ERNIE55_DRAFT_HALVES), agreed on rank 0.
pub fn loop(gpa: std.mem.Allocator, m: *model.Model, link: *tp.Session, chain: ?*const draft_halves.Chain) !void {
    var halved: ?bool = null;
    var streams: Streams = .empty;
    var kept: std.AutoHashMapUnmanaged(u64, *snap.Saved) = .empty;
    defer {
        var it = streams.valueIterator();
        while (it.next()) |st| m.close(st);
        streams.deinit(gpa);
        var kt = kept.valueIterator();
        while (kt.next()) |k| snap.drop(gpa, k.*);
        kept.deinit(gpa);
    }
    var words: std.ArrayList(i64) = .empty;
    defer words.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    while (true) {
        const msg = link.recvGrow(&words) catch |e| switch (e) {
            error.PeerClosed => return,
            else => return e,
        };
        if (msg.len == 0) continue;
        switch (try tp.decode(gpa, msg, &ids)) {
            .stop => return,
            .batch_format => |format| {
                const local = @import("batch.zig").Format.of(m.w);
                if (!try link.agree(m.s, local == format)) return error.RankIdentityMismatch;
                m.batch_ffn = true;
            },
            .taps => |layers| {
                const ok = if (m.tap(layers)) |_| true else |_| false;
                if (!try link.agree(m.s, ok)) return error.TapsNotPrepared;
            },
            .batch => |*b| {
                var group: [@import("batch.zig").max_windows]*model.Stream = undefined;
                const live = group[0..b.len];
                const valid = for (b.parts(), live) |p, *st| {
                    st.* = streams.getPtr(p.id) orelse break false;
                } else m.accepts(b, live);
                if (!try link.agree(m.s, valid)) continue;
                try m.batchBody(b, live);
                for (b.parts(), live) |p, st| try m.head(st, p.offset, p.n, p.half);
            },
            .open => |o| try open(gpa, m, link, &streams, o),
            .close => |o| if (streams.fetchRemove(o.id)) |e| {
                var st = e.value;
                m.close(&st);
            },
            .feed => |r| m.feed(try at(&streams, r.id), r.ids) catch |e| if (!refused(e)) return e,
            .window => |r| m.feedWindow(try at(&streams, r.id), r.ids) catch |e| if (!refused(e)) return e,
            .greedy => |r| halves.feed(m, try at(&streams, r.id), r.ids) catch |e| if (!refused(e)) return e,
            .rewind => |o| m.rewind(try at(&streams, o.id), o.len) catch |e| if (!refused(e)) return e,
            .save => |o| {
                const k = snap.save(gpa, m, try at(&streams, o.id), o.at) catch null;
                if (try link.agree(m.s, k != null)) {
                    try kept.put(gpa, o.sid, k.?);
                } else if (k) |x| snap.drop(gpa, x);
            },
            .restore => |o| {
                const st = try at(&streams, o.id);
                var ok = false;
                if (kept.get(o.sid)) |k| ok = if (snap.restore(gpa, m, st, k)) |_| true else |_| false;
                // either rank's failed restore: both prefill the prompt from 0
                if (!try link.agree(m.s, ok)) st.len = 0;
            },
            .drop => |o| if (kept.fetchRemove(o.sid)) |e| snap.drop(gpa, e.value),
            .draft => |o| {
                // both ranks halve the blocks only when this one holds its half: rank 0 asks on its first
                if (halved == null) halved = try link.agree(m.s, chain != null);
                if (halved.?) {
                    try chain.?.lift(m);
                    try chain.?.run(m, std.math.cast(u32, o.pending) orelse return error.BadPlan);
                }
            },
        }
    }
}

const Streams = std.AutoHashMapUnmanaged(u64, model.Stream);

/// Rank 0's open on this rank, with the purpose it carries. A refusal on either rank (its pool's pages) is both ranks'.
fn open(gpa: std.mem.Allocator, m: anytype, link: anytype, streams: *Streams, o: tp.Open) !void {
    if (streams.contains(o.id)) return error.BadPlan;
    var st = o.start(m);
    const ok = if (st) |_| true else |_| false;
    if (!try link.agree(m.s, ok)) {
        if (st) |*v| m.close(v) else |_| {}
    } else try streams.put(gpa, o.id, st catch unreachable);
}

fn at(streams: *Streams, id: u64) !*model.Stream {
    return streams.getPtr(id) orelse error.BadPlan;
}

test "an open keeps rank 0's purpose, and a refusal on either rank keeps no stream" {
    const t = std.testing;
    const Fake = struct {
        s: void = {},
        closed: usize = 0,
        pub fn openFor(_: *@This(), cap: usize) !model.Stream {
            if (cap == 0) return error.NoRoom;
            return .{ .layers = &.{}, .cap = cap };
        }
        pub fn close(m: *@This(), _: *model.Stream) void {
            m.closed += 1;
        }
    };
    const Link = struct {
        peer: bool,
        said: ?bool = null, // what this rank told the other
        fn agree(l: *@This(), _: void, ok: bool) !bool {
            l.said = ok;
            return ok and l.peer;
        }
    };
    var streams: Streams = .empty;
    defer streams.deinit(t.allocator);
    var wire: std.ArrayList(i64) = .empty;
    defer wire.deinit(t.allocator);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(t.allocator);
    var m: Fake = .{};
    for ([_]tp.Purpose{ .price, .serve }, 0..) |purpose, id| {
        try tp.encode(t.allocator, .{ .open = .{ .id = id, .cap = 8, .purpose = purpose } }, &wire);
        const o = (try tp.decode(t.allocator, wire.items, &ids)).open;
        var link: Link = .{ .peer = true };
        try open(t.allocator, &m, &link, &streams, o);
        try t.expectEqual(purpose, (try at(&streams, id)).purpose);
        try t.expectError(error.BadPlan, open(t.allocator, &m, &link, &streams, o));
    }
    const Refusal = struct { peer: bool, cap: usize };
    for ([_]Refusal{ .{ .peer = false, .cap = 8 }, .{ .peer = true, .cap = 0 } }, 2..) |r, id| {
        var link: Link = .{ .peer = r.peer };
        try open(t.allocator, &m, &link, &streams, .{ .id = id, .cap = r.cap, .purpose = .serve });
        try t.expectEqual(r.cap > 0, link.said orelse return error.PeerLeftWaiting);
        try t.expect(!streams.contains(id));
    }
    try t.expectEqual(1, m.closed); // the stream only the other rank refused
    try t.expectEqual(2, streams.count());
}

test "follower declarations compile on the host" {
    std.testing.refAllDecls(@This());
}
