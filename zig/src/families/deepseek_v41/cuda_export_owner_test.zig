//! Request-bound stream ownership tests: reused handoff ids never complete into or fail another request's export.
const std = @import("std");
const api = @import("engine_api");
const fabric = @import("fabric");
const lane = @import("cuda_export_lane.zig");
const serve = @import("cuda_export_serve.zig");
const cx = @import("cuda_export.zig");
const s = @import("handoff/synth.zig");
const g = @import("handoff/geometry.zig");
const sg = @import("sessions_gpu.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;
const geo = g.release;

const OwnerSnap = struct { pieces: []cx.Piece, pages: []cx.Pages };

fn worldSnap(arena: std.mem.Allocator, seed: u64, upto: u64) !OwnerSnap {
    const w = try s.make(arena, .{ .upto = upto, .ds_rows = @intCast(@min(upto, geo.window)), .seed = seed });
    var list: std.ArrayList(cx.Piece) = .empty;
    for (w.cuda.swa, 0..) |ring, l| {
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.swa.v", .{l}), .bytes = try arena.dupe(u8, ring.?.values) });
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.swa.s", .{l}), .bytes = try arena.dupe(u8, ring.?.scales) });
        if (geo.sourceIndex(@intCast(l))) |si| if (geo.sources[si].ratio == 2)
            try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.carry", .{l}), .bytes = try arena.dupe(u8, w.cuda.carries[si]) });
    }
    for (w.cuda.drafter, 0..) |ring, i| {
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.ring.v", .{geo.layers + i}), .bytes = try arena.dupe(u8, ring.values) });
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.ring.s", .{geo.layers + i}), .bytes = try arena.dupe(u8, ring.scales) });
    }
    const pages = try arena.alloc(cx.Pages, geo.sources.len);
    for (geo.sources, w.cuda.sources, pages) |src, st, *pg| pg.* = .{ .layer = src.layer, .comp = st.comp.ranks[0], .index = st.index.ranks[0] };
    return .{ .pieces = list.items, .pages = pages };
}

const DualSource = struct {
    arena: std.heap.ArenaAllocator,
    snaps: [2]OwnerSnap,
    which: usize = 0,
    pos: u64,
    taken: u32 = 0,
    released: u32 = 0,
    opened: u32 = 0,
    drained: u32 = 0,
    stopped: u32 = 0,

    fn init(upto: u64) !DualSource {
        var ds: DualSource = .{ .arena = .init(gpa), .snaps = undefined, .pos = upto };
        errdefer ds.arena.deinit();
        const a = ds.arena.allocator();
        ds.snaps[0] = try worldSnap(a, 101, upto);
        ds.snaps[1] = try worldSnap(a, 777, upto);
        return ds;
    }

    fn deinit(ds: *DualSource) void {
        ds.arena.deinit();
    }

    fn source(ds: *DualSource) cx.Source {
        return .{ .ptr = ds, .take = take, .release = release };
    }

    fn take(ptr: *anyopaque, _: std.mem.Allocator, at: u64) anyerror!cx.Captured {
        const ds: *DualSource = @ptrCast(@alignCast(ptr));
        ds.taken += 1;
        const snap = ds.snaps[ds.which];
        const a = ds.arena.allocator();
        const pieces = try a.alloc(cx.Piece, snap.pieces.len);
        for (snap.pieces, pieces) |p, *o| o.* = .{ .role = p.role, .bytes = try a.dupe(u8, p.bytes) };
        return .{ .ctx = ds, .state = .{ .pos = at, .ds_rows = @min(at, 128), .pieces = pieces, .pages = snap.pages } };
    }

    fn release(ctx: *anyopaque) void {
        const ds: *DualSource = @ptrCast(@alignCast(ctx));
        ds.released += 1;
    }

    fn dsRows(_: *sg.Sessions, pos: u64) u32 {
        return @intCast(@min(pos, 128));
    }

    fn openFeeder(_: std.mem.Allocator, _: std.Io, ss: *sg.Sessions, _: *cx.Built) anyerror!serve.Feeder {
        const ds: *DualSource = @ptrCast(@alignCast(ss));
        ds.opened += 1;
        return .{ .ptr = ss, .progress = feedProgress, .drain = feedDrain, .stop = feedStop };
    }

    fn feedProgress(_: *anyopaque, _: u64) void {}

    fn feedDrain(ptr: *anyopaque) bool {
        const ds: *DualSource = @ptrCast(@alignCast(ptr));
        ds.drained += 1;
        return false;
    }

    fn feedStop(ptr: *anyopaque) void {
        const ds: *DualSource = @ptrCast(@alignCast(ptr));
        ds.stopped += 1;
    }
};

test "overlapping completion by a request reusing A's id neither fills A's skeleton nor loses A's bytes" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const upto: u64 = 140;
    var ds = try DualSource.init(upto);
    defer ds.deinit();

    var p: serve.Produce = .{ .gpa = gpa, .io = io, .source = ds.source(), .opts = .{ .link = "tf-test", .model = "dsv41-test" }, .table = .{ .gpa = gpa, .ttl_ns = std.time.ns_per_hour, .clock = fabric.words.nowNs } };
    defer {
        var it = p.held.valueIterator();
        while (it.next()) |h| {
            if (h.*.feeder) |f| f.stop(f.ptr);
            h.*.built.deinit(gpa);
            gpa.destroy(h.*);
        }
        p.held.deinit(gpa);
        p.table.deinit();
    }
    var x: lane.Export = .{ .gpa = gpa, .source = .{ .ss = @ptrCast(@alignCast(&ds)) }, .produce = &p, .f = undefined, .split = false, .starter = .{ .ds_rows = DualSource.dsRows, .open_feeder = DualSource.openFeeder } };
    defer x.owned.deinit(gpa);
    const e = x.exporter();

    const tokens = try a.alloc(u32, upto);
    for (tokens, 0..) |*t, i| t.* = @intCast(i + 5);
    const id: [16]u8 = @splat(0xa1);
    const h_a: api.LaneHost.Export.Handoff = .{ .id = id, .owner = 1 };
    const h_b: api.LaneHost.Export.Handoff = .{ .id = id, .owner = 2 };

    // A begins and owns `id`; B arrives with the same `id` and is refused `HandoffHeld` (no ownership record).
    e.begin.?(e.ptr, h_a, tokens);
    e.begin.?(e.ptr, h_b, tokens);
    try std.testing.expectEqual(@as(usize, 1), x.owned.count());

    // B finishes first with state B: must NOT drain A's feeder or complete A's skeleton.
    ds.which = 1;
    e.prepare.?(e.ptr, h_b);
    try std.testing.expectEqual(@as(u32, 0), ds.drained);
    const saved_b = try e.snapshots.vtable.save(e.snapshots.ptr, null, @intCast(upto));
    e.exported(e.ptr, h_b, tokens, saved_b);
    try std.testing.expectEqual(ds.taken, ds.released);
    const exp_a = p.table.get(id).?.ready;
    try std.testing.expect(!exp_a.progress.?.whole.load(.acquire));

    // A now finishes with state A: must drain once and hold A's exact bytes (not B's).
    ds.which = 0;
    e.prepare.?(e.ptr, h_a);
    try std.testing.expectEqual(@as(u32, 1), ds.drained);
    const saved_a = try e.snapshots.vtable.save(e.snapshots.ptr, null, @intCast(upto));
    e.exported(e.ptr, h_a, tokens, saved_a);
    try std.testing.expect(exp_a.progress.?.whole.load(.acquire));
    try std.testing.expectEqual(ds.taken, ds.released);

    const ref_a = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = @min(upto, 128), .pieces = ds.snaps[0].pieces, .pages = ds.snaps[0].pages });
    defer ref_a.deinit(gpa);
    const ref_b = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = @min(upto, 128), .pieces = ds.snaps[1].pieces, .pages = ds.snaps[1].pages });
    defer ref_b.deinit(gpa);
    for (ref_a.exp.sources, ref_b.exp.sources, exp_a.sources) |sa, sb, sg_src| {
        for (sa.parts, sb.parts, sg_src.parts) |pa, pb, pg| {
            try std.testing.expectEqualSlices(u8, pa, pg);
            try std.testing.expect(!std.mem.eql(u8, pb, pg));
        }
    }
}

test "cancelling a duplicate request reusing A's id leaves A's live and completed stream intact; cancelling A fails it" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const upto: u64 = 140;
    var ds = try DualSource.init(upto);
    defer ds.deinit();

    var p: serve.Produce = .{ .gpa = gpa, .io = io, .source = ds.source(), .opts = .{ .link = "tf-test", .model = "dsv41-test" }, .table = .{ .gpa = gpa, .ttl_ns = std.time.ns_per_hour, .clock = fabric.words.nowNs } };
    defer {
        var it = p.held.valueIterator();
        while (it.next()) |h| {
            if (h.*.feeder) |f| f.stop(f.ptr);
            h.*.built.deinit(gpa);
            gpa.destroy(h.*);
        }
        p.held.deinit(gpa);
        p.table.deinit();
    }
    var x: lane.Export = .{ .gpa = gpa, .source = .{ .ss = @ptrCast(@alignCast(&ds)) }, .produce = &p, .f = undefined, .split = false, .starter = .{ .ds_rows = DualSource.dsRows, .open_feeder = DualSource.openFeeder } };
    defer x.owned.deinit(gpa);
    const e = x.exporter();

    const tokens = try a.alloc(u32, upto);
    for (tokens, 0..) |*t, i| t.* = @intCast(i + 9);
    const id_a: [16]u8 = @splat(0xb2);
    const h_a: api.LaneHost.Export.Handoff = .{ .id = id_a, .owner = 10 };
    const h_b: api.LaneHost.Export.Handoff = .{ .id = id_a, .owner = 11 };

    // B begins with A's still-held id (rejecting B's feeder), then fails: A's live feeder must stay running.
    e.begin.?(e.ptr, h_a, tokens);
    e.begin.?(e.ptr, h_b, tokens);
    e.failed(e.ptr, h_b, "cancelled");
    try std.testing.expect(p.table.get(id_a).? == .ready);
    try std.testing.expect(p.held.get(id_a).?.feeder != null);
    try std.testing.expectEqual(@as(u32, 2), ds.opened);
    try std.testing.expectEqual(@as(u32, 1), ds.stopped);

    // After A completes, a sequential C reusing `id_a` and cancelling must still leave A `.ready` and live.
    e.prepare.?(e.ptr, h_a);
    const saved_a = try e.snapshots.vtable.save(e.snapshots.ptr, null, @intCast(upto));
    e.exported(e.ptr, h_a, tokens, saved_a);
    try std.testing.expect(p.table.get(id_a).?.ready.progress.?.whole.load(.acquire));
    const h_c: api.LaneHost.Export.Handoff = .{ .id = id_a, .owner = 12 };
    e.begin.?(e.ptr, h_c, tokens);
    e.failed(e.ptr, h_c, "cancelled");
    try std.testing.expect(p.table.get(id_a).? == .ready);
    try std.testing.expect(p.held.get(id_a).?.feeder != null);
    try std.testing.expectEqual(@as(u32, 3), ds.opened);
    try std.testing.expectEqual(@as(u32, 2), ds.stopped);

    // Positive control: a fresh request failing before completion stops its own live feeder and marks table `.failed`.
    const id_self: [16]u8 = @splat(0xb3);
    const h_self: api.LaneHost.Export.Handoff = .{ .id = id_self, .owner = 13 };
    e.begin.?(e.ptr, h_self, tokens);
    e.failed(e.ptr, h_self, "cancelled");
    try std.testing.expect(p.table.get(id_self).? == .failed);
    try std.testing.expectEqual(@as(u32, 4), ds.opened);
    try std.testing.expectEqual(@as(u32, 3), ds.stopped);
}
