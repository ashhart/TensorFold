//! The cut's wait on a failing stream: it never waits on a segment no worker takes, nor converts beside one.
const std = @import("std");
const fabric = @import("fabric");
const stream = @import("cuda_export_stream.zig");
const kvs = @import("cuda_kv.zig");

/// A worker holding a part beside the cut, and the cut's drain: the overlap a queue failure must not open.
const Overlap = struct {
    s: *stream.Stream,
    converting: std.atomic.Value(bool) = .init(false), // the worker holds a part's bytes
    release: std.atomic.Value(bool) = .init(false), // the test lets the worker finish
    entered: std.atomic.Value(bool) = .init(false), // the cut thread is at its drain
    done: std.atomic.Value(bool) = .init(false), // the cut's drain returned
    beside: std.atomic.Value(bool) = .init(false), // it returned while the worker still held the parts
    whole: std.atomic.Value(bool) = .init(false), // what the drain answered

    fn convert(o: *Overlap) void {
        o.converting.store(true, .release);
        while (!o.release.load(.acquire)) std.atomic.spinLoopHint();
        o.converting.store(false, .release); // clear the marker before publishing the last segment as done
        o.s.queued.store(0, .release);
    }

    fn cut(o: *Overlap) void {
        o.entered.store(true, .release);
        o.whole.store(o.s.drain(), .release);
        o.beside.store(o.converting.load(.acquire), .release);
        o.done.store(true, .release);
    }
};

/// A worker that fails and ends between the engine's failure check and its append: the race a queue must refuse.
const Ended = struct {
    s: *stream.Stream,
    checked: std.atomic.Value(bool) = .init(false), // the engine passed `progress`'s failure check
    gone: std.atomic.Value(bool) = .init(false), // the worker failed and its cleanup finished

    fn fail(e: *Ended) void {
        while (!e.checked.load(.acquire)) std.atomic.spinLoopHint();
        e.s.broken.store(true, .release); // its conversion failed
        e.s.retire(); // and it ended as `run` ends
        e.gone.store(true, .release);
    }
};

test "a segment queued after its worker failed and ended is refused, so the cut never waits for it" {
    const gpa = std.testing.allocator;
    var st: stream.Stream = .{ .gpa = gpa, .io = std.testing.io, .built = undefined, .kx = undefined, .converted = &.{} };
    defer {
        for (st.jobs.items) |j| gpa.free(j.pages);
        st.jobs.deinit(gpa);
    }
    var e: Ended = .{ .s = &st };
    const worker = try std.Thread.spawn(.{}, Ended.fail, .{&e});
    const passed = !st.broken.load(.acquire); // `progress`'s check, while the worker still runs
    e.checked.store(true, .release);
    while (!e.gone.load(.acquire)) std.atomic.spinLoopHint(); // the worker fails and ends before the append
    worker.join();
    try std.testing.expect(passed);
    const pages = try gpa.dupe(u32, &.{ 0, 1 });
    const queued = st.enqueue(.{ .fence = 0, .pos = 0, .pages = pages });
    if (queued) |_| {} else |_| gpa.free(pages);
    try std.testing.expectError(error.StreamStopped, queued);
    try std.testing.expectEqual(0, st.queued.load(.acquire)); // no job is counted for a worker that has gone
    try std.testing.expect(!st.drain()); // so the cut answers instead of waiting forever
}

test "the cut waits for the segment its worker is converting when a later queue fails" {
    var st: stream.Stream = .{ .gpa = std.testing.allocator, .io = std.testing.io, .built = undefined, .kx = undefined, .converted = &.{} };
    st.queued.store(1, .release); // an earlier segment is in the worker's hands
    st.broken.store(true, .release); // and queueing the next one failed
    var o: Overlap = .{ .s = &st };
    const worker = try std.Thread.spawn(.{}, Overlap.convert, .{&o});
    const cut = try std.Thread.spawn(.{}, Overlap.cut, .{&o});
    while (!o.converting.load(.acquire) or !o.entered.load(.acquire)) std.atomic.spinLoopHint();
    const began = fabric.words.nowNs();
    while (!o.done.load(.acquire) and fabric.words.nowNs() - began < 250 * std.time.ns_per_ms) std.atomic.spinLoopHint();
    const early = o.done.load(.acquire);
    o.release.store(true, .release);
    worker.join();
    cut.join();
    try std.testing.expect(!early); // the cut was still waiting while the worker held the parts
    try std.testing.expect(o.done.load(.acquire));
    try std.testing.expect(!o.beside.load(.acquire)); // and it never returned beside the worker
    try std.testing.expect(!o.whole.load(.acquire)); // a failure: the cut reads the pages the worker left
}

/// A worker taking segments as `work` does, and whether it has ended; the test holds the export the whole time.
const Worker = struct {
    s: *stream.Stream,
    ended: std.atomic.Value(bool) = .init(false),

    fn run(w: *Worker) void {
        while (w.s.next()) |job| {
            w.s.gpa.free(job.pages);
            _ = w.s.queued.fetchSub(1, .acq_rel);
        }
        w.ended.store(true, .release);
    }
};

/// Drains `st` after one accepted segment and expects its worker gone while the export is still held.
fn endsAtCut(st: *stream.Stream) !void {
    var w: Worker = .{ .s = st };
    const worker = try std.Thread.spawn(.{}, Worker.run, .{&w});
    try st.enqueue(.{ .fence = 0, .pos = 0, .pages = try st.gpa.dupe(u32, &.{ 0, 1 }) });
    try std.testing.expect(!st.drain());
    const began = fabric.words.nowNs();
    while (!w.ended.load(.acquire) and fabric.words.nowNs() - began < 2 * std.time.ns_per_s) std.atomic.spinLoopHint();
    const ended = w.ended.load(.acquire);
    st.closing.store(true, .release); // the export's release: what ended the worker before
    worker.join();
    try std.testing.expect(ended); // the worker, its stream and its buffer were gone before the export was released
}

test "the worker ends at a cut after a queue failure, before its export is released" {
    var st: stream.Stream = .{ .gpa = std.testing.allocator, .io = std.testing.io, .built = undefined, .kx = undefined, .converted = &.{} };
    defer st.jobs.deinit(st.gpa);
    st.broken.store(true, .release); // a later segment was not queued
    try endsAtCut(&st);
}

test "the worker ends at a cut on another slot, before its export is released" {
    var kv: kvs.Kv = undefined;
    kv.slot = @ptrFromInt(4096); // the slot at the cut
    var st: stream.Stream = .{ .gpa = std.testing.allocator, .io = std.testing.io, .built = undefined, .kx = &kv, .converted = &.{} };
    defer st.jobs.deinit(st.gpa);
    st.slot = 8192; // the slot the stream was fed from
    try endsAtCut(&st);
}

const cx = @import("cuda_export.zig");
const serve = @import("cuda_export_serve.zig");
const ex = @import("handoff/export.zig");
const s_synth = @import("handoff/synth.zig");
const cxt = @import("cuda_export_test.zig");
const p2_proto = @import("handoff/p2.zig");
const metal_hp = @import("handoff/metal.zig");
const im = @import("handoff/import.zig");

const FailingWorker = struct {
    arena: std.mem.Allocator,
    snap: cxt.Snap,
    step_num: std.atomic.Value(u32) = .init(0),
    converted_early: std.atomic.Value(u32) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn step(ptr: *anyopaque, st: *stream.Stream, _: stream.Job) anyerror!void {
        const fw: *FailingWorker = @ptrCast(@alignCast(ptr));
        const n = fw.step_num.fetchAdd(1, .acq_rel);
        const pg = st.built.exp.progress.?;
        if (n == 0) {
            // Segment 0: convert the first paged part via real ex.convert, then await next segment.
            for (st.built.parts, 0..) |*p, i| if (p.spec.kind == .comp) {
                const si = st.built.shape.geo.sourceIndex(p.spec.layer).?;
                const whole = fw.snap.pages[si].comp;
                const total = st.built.shape.pages(si);
                const pb = whole.len / total;
                const end = @min(total, @as(u64, p.spec.first_page) + st.built.shape.span(si, p.spec.kind));
                const view: ex.Paged = .{ .split = false, .ranks = &.{whole[p.spec.first_page * pb .. end * pb]}, .first = p.spec.first_page };
                const src: ex.SourceState = .{ .layer = p.spec.layer, .comp = view, .index = view };
                try ex.convert(p, st.built.shape, .{ .index_format = .fp8, .sources = &.{src}, .swa = &.{}, .carries = &.{} });
                st.converted[i] = true;
                pg.mark(i);
                _ = fw.converted_early.fetchAdd(1, .acq_rel);
                break;
            };
            return;
        }
        fw.failed.store(true, .release);
        return error.DeviceReadbackFailed;
    }
};

fn takeSnap(ptr: *anyopaque, _: std.mem.Allocator, at: u64) anyerror!cx.Captured {
    const fw: *FailingWorker = @ptrCast(@alignCast(ptr));
    const pieces = try fw.arena.alloc(cx.Piece, fw.snap.pieces.len);
    for (fw.snap.pieces, pieces) |p, *o| o.* = .{ .role = p.role, .bytes = try fw.arena.dupe(u8, p.bytes) };
    return .{ .ctx = fw, .state = .{ .pos = at, .ds_rows = @min(at, 128), .pieces = pieces, .pages = fw.snap.pages } };
}

fn releaseSnap(_: *anyopaque) void {}

test "real Stream worker conversion/readback failure during prefill recovers whole cut byte-identical to cx.build" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const upto: u64 = 300;
    const w = try s_synth.make(a, .{ .upto = upto, .ds_rows = 128, .seed = upto + 9 });
    const snap = try cxt.snapshotOf(a, w);
    const tokens = try a.alloc(u32, upto);
    for (tokens, 0..) |*tk, i| tk.* = @intCast(i * 11 + 2);
    const id: [16]u8 = @splat(0x8c);

    var fw: FailingWorker = .{ .arena = a, .snap = snap };
    var p: serve.Produce = .{
        .gpa = gpa,
        .io = io,
        .source = .{ .ptr = &fw, .take = takeSnap, .release = releaseSnap },
        .opts = .{ .link = "tf-test", .model = "dsv41-test" },
        .table = .{ .gpa = gpa, .ttl_ns = std.time.ns_per_hour, .clock = fabric.words.nowNs },
    };
    defer {
        var it = p.held.valueIterator();
        while (it.next()) |h| {
            h.*.built.deinit(gpa);
            gpa.destroy(h.*);
        }
        p.held.deinit(gpa);
        p.table.deinit();
    }
    const built = try cx.skeleton(gpa, id, tokens, cx.shapeOf(upto, 128));
    var kv: kvs.Kv = undefined;
    var st = try gpa.create(stream.Stream);
    st.* = .{
        .gpa = gpa,
        .io = io,
        .built = built,
        .kx = &kv,
        .converted = try gpa.alloc(bool, built.parts.len),
        .readback = .{ .ptr = &fw, .step = FailingWorker.step },
    };
    @memset(st.converted, false);
    try st.spawn();
    const feeder: serve.Feeder = .{
        .ptr = st,
        .progress = struct {
            fn f(_: *anyopaque, _: u64) void {}
        }.f,
        .drain = struct {
            fn d(ptr: *anyopaque) bool {
                return @as(*stream.Stream, @ptrCast(@alignCast(ptr))).drain();
            }
        }.d,
        .stop = struct {
            fn s(ptr: *anyopaque) void {
                @as(*stream.Stream, @ptrCast(@alignCast(ptr))).stop();
            }
        }.s,
    };
    try p.beginStream(id, built, feeder);
    try st.enqueue(.{ .fence = 0, .pos = 100, .pages = try gpa.dupe(u32, &.{ 0, 1 }) });
    while (fw.converted_early.load(.acquire) == 0) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    // Queue step 2 which injects a real readback failure mid-prefill.
    try st.enqueue(.{ .fence = 0, .pos = 200, .pages = try gpa.dupe(u32, &.{ 2, 3 }) });
    while (!fw.failed.load(.acquire) or !st.broken.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    try std.testing.expect(!p.drainStream(id).?);
    try std.testing.expect(!built.exp.progress.?.whole.load(.acquire));

    // Cut via Produce recovers remaining parts and matches cx.build + serial tokens byte-for-byte.
    p.exportedBg(id, tokens, try p.save(upto));
    const got_exp = p.table.get(id).?.ready;
    try std.testing.expect(got_exp.progress.?.whole.load(.acquire));

    const saved = try p.save(upto);
    const want = try cx.build(gpa, id, tokens, saved.cap.state);
    defer want.deinit(gpa);
    p.drop(saved);
    for (want.exp.sources, got_exp.sources) |x, y| for (x.parts, y.parts) |u, v| try std.testing.expectEqualSlices(u8, u, v);
    try std.testing.expectEqualSlices(u32, tokens, got_exp.tokens);

    // Pull both exports through protocol 2 into Metal landing and verify live/storage + token SHA match identically.
    const dst = try pullIntoPacked(gpa, a, id, tokens, upto, got_exp);
    const want_dst = try pullIntoPacked(gpa, a, id, tokens, upto, &want.exp);
    try std.testing.expectEqualSlices(u8, want_dst.live, dst.live);
    try std.testing.expectEqualSlices(u8, want_dst.storage, dst.storage);
    try std.testing.expect(p.discard(id));
}

fn pullIntoPacked(gpa: std.mem.Allocator, a: std.mem.Allocator, id: [16]u8, tokens: []const u32, upto: u64, exp: *const fabric.producer.Export) !metal_hp.Packed {
    const probe: metal_hp.Packed = .{ .live = &.{}, .storage = &.{}, .layers = 43, .capacity = 1024 };
    const dst: metal_hp.Packed = .{ .live = try a.alloc(u8, probe.liveBytes()), .storage = try a.alloc(u8, probe.storageBytesOf()), .layers = 43, .capacity = 1024 };
    @memset(dst.live, 0);
    @memset(dst.storage, 0);
    var imp = try im.Import.init(a, cx.shapeOf(upto, 128), .{ .@"packed" = dst }, .{});
    var exp_pub = exp.*;
    exp_pub.frames = &.{};
    var tbl: fabric.producer.Table = .{ .gpa = gpa, .ttl_ns = 60 * std.time.ns_per_s, .clock = fabric.words.nowNs };
    defer tbl.deinit();
    defer gpa.free(exp_pub.frames);
    try tbl.add(id, "test", .{ .ready = &exp_pub });
    var link = try fabric.link_fake.Link.init(a, 4 << 20, 4 << 20, true, .immediate);
    defer link.deinit();
    link.up();
    var srv: fabric.producer.Serving = undefined;
    srv.init(gpa, &link.box(1), fabric.words.native, &tbl, "dsv41-test");
    defer srv.deinit();
    var stop_flag: std.atomic.Value(bool) = .init(false);
    const th_d = try std.Thread.spawn(.{}, fabric.link_fake.Link.run, .{ &link, &stop_flag });
    const th_s = try std.Thread.spawn(.{}, fabric.producer.Serving.run, .{&srv});
    defer {
        stop_flag.store(true, .release);
        srv.stop.store(true, .release);
        th_d.join();
        th_s.join();
    }
    var client = try fabric.mailbox.Client.init(&link.box(0), fabric.words.native, 30 * std.time.ns_per_s);
    var sink: p2_proto.ShardSink = .{ .imp = &imp, .shard = 0 };
    var reason: fabric.decoder.Reason = .{};
    const pulled = try fabric.decoder.pull(a, &client, id, .{ .model = "dsv41-test", .tokens = tokens, .protocol = 2 }, sink.sink(), &reason);
    try std.testing.expectEqualSlices(u8, &fabric.wire.tokenSha256(tokens), &pulled.manifest.token_sha256);
    _ = try imp.complete();
    return dst;
}
