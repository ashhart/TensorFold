//! cuda.keyed_graph's cache on a driver that counts calls: replays, updates in place, new executables on new launches.
const std = @import("std");
const t = std.testing;
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const copy_source = @import("copy_source.zig");
const kg = @import("keyed_graph.zig");

const Fake = struct {
    const Event = enum { sync, ctx_sync, destroy };
    var capturing = false;
    var records: usize = 0;
    var instantiates: usize = 0;
    var updates: usize = 0;
    var launches: usize = 0;
    var eager: usize = 0;
    var syncs: usize = 0;
    var ctx_syncs: usize = 0;
    var destroyed: usize = 0;
    var verdict: abi.ExecUpdateResult = .success;
    /// cuGraphLaunch returns 600 (NotReady) without an error log; cleanup must not depend on which error failed.
    var launch_fails = false;
    /// cuGraphUpload returns 600 (NotReady) without an error log to verify fresh executable cleanup on upload failure.
    var upload_fails = false;
    /// cuStreamSynchronize returns 600 (NotReady) without an error log to test context fallback and fail-closed sync.
    var sync_fails = false;
    /// cuCtxSynchronize returns 600 (NotReady) without an error log to test failed context fallback.
    var ctx_sync_fails = false;
    /// Executables the device has room for: one more is refused as out of memory (2).
    var room: usize = std.math.maxInt(usize);
    /// cuGraphInstantiateWithFlags returns 800 (not permitted), which fails a capture without an error log.
    var refused = false;
    var refusals: usize = 0;
    var last_sync_stream: abi.Stream = null;
    var last_destroyed: abi.GraphExec = null;
    var events: [16]Event = undefined;
    var event_len: usize = 0;

    fn recordEvent(ev: Event) void {
        if (event_len < events.len) {
            events[event_len] = ev;
            event_len += 1;
        }
    }
    fn resetEvents() void {
        syncs = 0;
        ctx_syncs = 0;
        last_sync_stream = null;
        event_len = 0;
    }
    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        capturing = true;
        return 0;
    }
    fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
        capturing = false;
        records += 1;
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
        s.* = if (capturing) .active else .none;
        return 0;
    }
    fn errorText(_: abi.Result, _: *?[*:0]const u8) callconv(.c) abi.Result {
        return 1; // no text: the driver falls back to its own names
    }
    fn instantiate(e: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
        if (refused) {
            refusals += 1;
            return 800;
        }
        if (instantiates - destroyed >= room) return 2;
        instantiates += 1;
        e.* = @ptrFromInt(instantiates);
        return 0;
    }
    fn update(_: abi.GraphExec, _: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
        updates += 1;
        info.result = verdict;
        return if (verdict == .success) 0 else 910; // CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE
    }
    fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
        return 0;
    }
    fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        if (upload_fails) return abi.error_not_ready;
        return 0;
    }
    fn launch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        if (launch_fails) return 600;
        launches += 1;
        return 0;
    }
    fn streamSync(s: abi.Stream) callconv(.c) abi.Result {
        syncs += 1;
        last_sync_stream = s;
        recordEvent(.sync);
        return if (sync_fails) abi.error_not_ready else 0;
    }
    fn ctxSync() callconv(.c) abi.Result {
        ctx_syncs += 1;
        recordEvent(.ctx_sync);
        return if (ctx_sync_fails) abi.error_not_ready else 0;
    }
    fn execDestroy(exec: abi.GraphExec) callconv(.c) abi.Result {
        destroyed += 1;
        last_destroyed = exec;
        recordEvent(.destroy);
        return 0;
    }
};

/// A pass whose kernels the fake counts: run outside a capture, it ran eagerly.
const Pass = struct {
    pub fn run(_: Pass) !void {
        if (!Fake.capturing) Fake.eager += 1;
    }
};

const Key = struct { rows: u32, shape: u64, moving: u64 };
const Cache = kg.Cache(Key, 8);

/// A pass of `rows` rows whose kernels launch as `shape` says, at the host values `moving` hashes.
fn key(moving: u64, rows: u32, shape: u64) Key {
    return .{ .rows = rows, .shape = shape, .moving = moving };
}

/// After one more run: these counts of recordings, instantiations, updates, eager runs and graph launches.
fn expectAfter(c: *Cache, stream: Stream, k: Key, counts: [5]usize) !void {
    try c.run(t.allocator, stream, k, Pass{});
    try t.expectEqual(counts, [5]usize{ Fake.records, Fake.instantiates, Fake.updates, Fake.eager, Fake.launches });
}

/// A driver of fake graph calls; the counts start from zero.
fn fakeDriver() Driver {
    Fake.capturing = false;
    Fake.records = 0;
    Fake.instantiates = 0;
    Fake.updates = 0;
    Fake.launches = 0;
    Fake.eager = 0;
    Fake.destroyed = 0;
    Fake.verdict = .success;
    Fake.launch_fails = false;
    Fake.upload_fails = false;
    Fake.sync_fails = false;
    Fake.ctx_sync_fails = false;
    Fake.last_destroyed = null;
    Fake.room = std.math.maxInt(usize);
    Fake.refused = false;
    Fake.refusals = 0;
    Fake.resetEvents();
    var d: Driver = undefined;
    d.api.cuStreamBeginCapture_v2 = Fake.begin;
    d.api.cuStreamEndCapture = Fake.end;
    d.api.cuStreamIsCapturing = Fake.status;
    d.api.cuStreamSynchronize = Fake.streamSync;
    d.api.cuCtxSynchronize = Fake.ctxSync;
    d.api.cuGraphInstantiateWithFlags = Fake.instantiate;
    d.api.cuGraphExecUpdate_v2 = Fake.update;
    d.api.cuGraphDestroy = Fake.graphDestroy;
    d.api.cuGraphUpload = Fake.upload;
    d.api.cuGraphLaunch = Fake.launch;
    d.api.cuGraphExecDestroy = Fake.execDestroy;
    d.api.cuGetErrorName = Fake.errorText;
    d.api.cuGetErrorString = Fake.errorText;
    return d;
}

test "keyed graphs: a held graph takes new values in place; new launches get a new executable" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: Cache = .{};

    try expectAfter(&c, stream, key(1, 3, 7), .{ 0, 0, 0, 1, 0 }); // a new slot runs eagerly once
    try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 1 }); // then is captured
    try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 2 }); // and replayed
    try expectAfter(&c, stream, key(2, 3, 7), .{ 2, 1, 1, 1, 3 }); // new values (a length, other buffers): updated
    try expectAfter(&c, stream, key(3, 3, 7), .{ 3, 1, 2, 1, 4 });
    try expectAfter(&c, stream, key(3, 3, 7), .{ 3, 1, 2, 1, 5 });
    Fake.verdict = .topology_changed;
    try expectAfter(&c, stream, key(4, 3, 7), .{ 4, 2, 3, 1, 6 }); // other launches: a new executable, the old freed
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    Fake.verdict = .success;
    try expectAfter(&c, stream, key(4, 3, 7), .{ 4, 2, 3, 1, 7 });
    try expectAfter(&c, stream, key(4, 4, 7), .{ 4, 2, 3, 2, 7 }); // another row count is another slot
    try expectAfter(&c, stream, key(4, 3, 8), .{ 4, 2, 3, 3, 7 }); // and another shape
    try t.expectEqual([3]u64{ 1, 3, 3 }, [3]u64{ c.captures, c.updates, c.replays });
    c.clear(t.allocator);
    try t.expectEqual(@as(usize, 2), Fake.destroyed);
}

test "keyed graphs: a failed first launch leaves no destroyed executable in the cache" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: Cache = .{};
    defer c.clear(t.allocator);

    try expectAfter(&c, stream, key(1, 3, 7), .{ 0, 0, 0, 1, 0 }); // eager once
    Fake.launch_fails = true;
    Fake.resetEvents();
    try t.expectError(error.NotReady, c.run(t.allocator, stream, key(1, 3, 7), Pass{}));
    Fake.launch_fails = false;
    try t.expectEqual(@as(usize, 1), Fake.destroyed); // the captured executable, freed once
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.events[0..Fake.event_len]);
    try t.expectEqual(@as(u32, 0), c.map.count()); // and no longer held
    try expectAfter(&c, stream, key(1, 3, 7), .{ 2, 2, 0, 1, 1 }); // captured again, launched
    try expectAfter(&c, stream, key(1, 3, 7), .{ 2, 2, 0, 1, 2 }); // replayed
    c.clear(t.allocator);
    try t.expectEqual(@as(usize, 2), Fake.destroyed); // the first handle is not destroyed twice
}

test "keyed graphs: refresh and cache eviction synchronize the stream before destroying executables" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x42) };
    const SmallCache = kg.Cache(Key, 2);
    var c: SmallCache = .{};
    defer c.clear(t.allocator);

    // Capture slot 1 and update it in place: neither path destroys an executable or synchronizes.
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(2, 1, 7), Pass{});
    try t.expectEqual(@as(usize, 0), Fake.syncs);
    try t.expectEqual(@as(usize, 0), Fake.ctx_syncs);
    try t.expectEqual(@as(usize, 0), Fake.destroyed);

    // Topology-change refresh must synchronize stream before destroying the replaced executable.
    Fake.verdict = .topology_changed;
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(3, 1, 7), Pass{});
    Fake.verdict = .success;
    try t.expectEqual(stream.handle, Fake.last_sync_stream);
    try t.expectEqual(@as(usize, 0), Fake.ctx_syncs);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.events[0..Fake.event_len]);

    // Fill cache to max_graphs = 2, then trigger eviction clear via a third distinct slot.
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try t.expectEqual(@as(u32, 2), c.map.count());
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(1, 3, 7), Pass{});
    try t.expectEqual(@as(u32, 0), c.map.count());
    try t.expectEqual(stream.handle, Fake.last_sync_stream);
    try t.expectEqual(@as(usize, 0), Fake.ctx_syncs);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy, .destroy }, Fake.events[0..Fake.event_len]);

    // When only `seen` fills with no held executables, eviction skips synchronizing.
    Fake.resetEvents();
    for (0..9) |i| try c.run(t.allocator, stream, key(1, @intCast(10 + i), 7), Pass{});
    try t.expectEqual(@as(usize, 0), Fake.syncs);
    try t.expectEqual(@as(usize, 0), Fake.ctx_syncs);
    try t.expectEqual(@as(usize, 0), Fake.event_len);
}

test "keyed graphs: failed stream sync uses context fallback to destroy safely and fails closed" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x43) };
    const SmallCache = kg.Cache(Key, 2);
    var c: SmallCache = .{};
    defer c.clear(t.allocator);

    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});

    // Refresh: failed stream sync falls back to context sync, destroys the drained executable, and fails closed.
    Fake.verdict = .topology_changed;
    Fake.sync_fails = true;
    Fake.resetEvents();
    try t.expectError(error.NotReady, c.run(t.allocator, stream, key(2, 1, 7), Pass{}));
    Fake.verdict = .success;
    Fake.sync_fails = false;
    try t.expectEqual(@as(u32, 0), c.map.count());
    try t.expectEqual(@as(usize, 1), Fake.instantiates);
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    try t.expectEqual(@as(usize, 1), Fake.eager);
    try t.expectEqual(@as(usize, 1), Fake.launches);
    try t.expectEqual(@as(u64, 0), c.updates);
    try t.expect(!c.off);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync, .destroy }, Fake.events[0..Fake.event_len]);

    // Eviction: failed stream sync falls back to context sync, clears held executables, and fails closed.
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try t.expectEqual(@as(u32, 2), c.map.count());
    const eager_before = Fake.eager;
    const launches_before = Fake.launches;
    Fake.sync_fails = true;
    Fake.resetEvents();
    try t.expectError(error.NotReady, c.run(t.allocator, stream, key(1, 3, 7), Pass{}));
    Fake.sync_fails = false;
    try t.expectEqual(@as(u32, 0), c.map.count());
    try t.expectEqual(@as(u32, 0), c.seen.count());
    try t.expectEqual(eager_before, Fake.eager);
    try t.expectEqual(launches_before, Fake.launches);
    try t.expect(!c.off);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync, .destroy, .destroy }, Fake.events[0..Fake.event_len]);
    try t.expectEqual(Fake.instantiates, Fake.destroyed);
}

test "keyed graphs: failed stream and context sync fail closed without destroying in-flight executables" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x44) };
    const SmallCache = kg.Cache(Key, 2);
    var c: SmallCache = .{};
    defer c.clear(t.allocator);

    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});

    // Refresh: when both stream and context sync fail, keep the in-flight executable alive and fail closed.
    Fake.verdict = .topology_changed;
    Fake.sync_fails = true;
    Fake.ctx_sync_fails = true;
    Fake.resetEvents();
    try t.expectError(error.NotReady, c.run(t.allocator, stream, key(2, 1, 7), Pass{}));
    Fake.verdict = .success;
    Fake.sync_fails = false;
    Fake.ctx_sync_fails = false;
    try t.expectEqual(@as(u32, 1), c.map.count());
    try t.expectEqual(@as(usize, 1), Fake.instantiates);
    try t.expectEqual(@as(usize, 0), Fake.destroyed);
    try t.expectEqual(@as(usize, 1), Fake.eager);
    try t.expectEqual(@as(usize, 1), Fake.launches);
    try t.expectEqual(@as(u64, 0), c.updates);
    try t.expect(!c.off);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.event_len]);

    // Eviction: when both stream and context sync fail, skip clear and fail closed without eager continuation.
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try t.expectEqual(@as(u32, 2), c.map.count());
    const eager_before = Fake.eager;
    const launches_before = Fake.launches;
    Fake.sync_fails = true;
    Fake.ctx_sync_fails = true;
    Fake.resetEvents();
    try t.expectError(error.NotReady, c.run(t.allocator, stream, key(1, 3, 7), Pass{}));
    Fake.sync_fails = false;
    Fake.ctx_sync_fails = false;
    try t.expectEqual(@as(u32, 2), c.map.count());
    try t.expectEqual(@as(usize, 0), Fake.destroyed);
    try t.expectEqual(eager_before, Fake.eager);
    try t.expectEqual(launches_before, Fake.launches);
    try t.expect(!c.off);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.event_len]);

    // Failed first launch: if neither stream nor context drains, keep the handle owned and disable graphs.
    var c2: SmallCache = .{};
    defer c2.clear(t.allocator);
    try c2.run(t.allocator, stream, key(1, 1, 7), Pass{});
    Fake.launch_fails = true;
    Fake.sync_fails = true;
    Fake.ctx_sync_fails = true;
    Fake.resetEvents();
    try t.expectError(error.NotReady, c2.run(t.allocator, stream, key(1, 1, 7), Pass{}));
    Fake.launch_fails = false;
    Fake.sync_fails = false;
    Fake.ctx_sync_fails = false;
    try t.expectEqual(@as(u32, 1), c2.map.count());
    try t.expectEqual(@as(usize, 0), Fake.destroyed);
    try t.expect(c2.off);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.event_len]);
}

test "keyed graphs: a failed upload during refresh destroys the fresh executable without leaking" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x45) };
    const SmallCache = kg.Cache(Key, 2);
    var c: SmallCache = .{};

    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try t.expectEqual(@as(usize, 1), Fake.instantiates);
    try t.expectEqual(@as(usize, 0), Fake.destroyed);

    // Refresh upload failure must destroy the fresh executable (#2), keep old (#1) held, and fall back eagerly.
    Fake.verdict = .topology_changed;
    Fake.upload_fails = true;
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(2, 1, 7), Pass{});
    Fake.verdict = .success;
    Fake.upload_fails = false;
    try t.expect(c.off);
    try t.expectEqual(@as(u32, 1), c.map.count());
    try t.expectEqual(@as(usize, 2), Fake.instantiates);
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    try t.expectEqual(@as(abi.GraphExec, @ptrFromInt(2)), Fake.last_destroyed);
    try t.expectEqual(@as(usize, 2), Fake.eager);
    try t.expectEqual(@as(usize, 1), Fake.launches);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.events[0..Fake.event_len]);

    c.clear(t.allocator);
    try t.expectEqual(@as(usize, 2), Fake.destroyed);
    try t.expectEqual(@as(abi.GraphExec, @ptrFromInt(1)), Fake.last_destroyed);
}

test "keyed graphs: clearOn requires stream or context completion before destroying executables" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x46) };
    const SmallCache = kg.Cache(Key, 2);
    var c: SmallCache = .{};
    defer c.clear(t.allocator);

    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 1, 7), Pass{});

    // Both stream and context sync fail: clearOn leaves the held executable intact and surfaces the error.
    Fake.sync_fails = true;
    Fake.ctx_sync_fails = true;
    Fake.resetEvents();
    const both_failed = c.clearOn(t.allocator, stream);
    try t.expect(!both_failed.drained);
    try t.expectEqual(@as(?anyerror, error.NotReady), both_failed.err);
    try t.expectEqual(@as(u32, 1), c.map.count());
    try t.expectEqual(@as(usize, 0), Fake.destroyed);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.event_len]);

    // Context fallback succeeds: clearOn destroys the drained executable and still reports the stream sync error.
    Fake.ctx_sync_fails = false;
    Fake.resetEvents();
    const ctx_ok = c.clearOn(t.allocator, stream);
    try t.expect(ctx_ok.drained);
    try t.expectEqual(@as(?anyerror, error.NotReady), ctx_ok.err);
    try t.expectEqual(@as(u32, 0), c.map.count());
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync, .destroy }, Fake.events[0..Fake.event_len]);
}

/// Runs `k` twice: eagerly, then captured, or eagerly again when it cannot be.
fn twice(c: *Cache, stream: Stream, k: Key) !void {
    for (0..2) |_| try c.run(t.allocator, stream, k, Pass{});
}

test "keyed graphs: out of memory drops the graphs unused for longest, retries once and stays under the lower cap" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x46) };
    var c: Cache = .{};
    defer c.clear(t.allocator);

    Fake.room = 4;
    for (0..4) |i| try twice(&c, stream, key(1, 3, i));
    try c.run(t.allocator, stream, key(1, 3, 0), Pass{}); // shape 0 again: shape 1 is the oldest now
    Fake.resetEvents();
    const eager = Fake.eager;
    const records = Fake.records;
    try twice(&c, stream, key(1, 3, 9));
    try t.expect(!c.off);
    // Recorded once: the second try takes the same recording.
    try t.expectEqual([2]usize{ eager + 1, records + 1 }, [2]usize{ Fake.eager, Fake.records });
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.events[0..Fake.event_len]);
    try t.expect(c.map.contains(kg.slotOf(key(1, 3, 0))) and !c.map.contains(kg.slotOf(key(1, 3, 1))));
    const replays = c.replays;
    for ([_]u64{ 0, 9 }) |shape| try c.run(t.allocator, stream, key(1, 3, shape), Pass{});
    try t.expectEqual(replays + 2, c.replays);
    const launches = Fake.launches;
    for (20..35) |i| try twice(&c, stream, key(1, 3, i));
    try t.expectEqual(launches + 15, Fake.launches); // every later slot still gets its graph
    try t.expect(!c.off and c.failures == 0 and c.cap == 3 and c.map.count() <= 4);
    try t.expectEqual(c.map.count(), Fake.instantiates - Fake.destroyed);
}

test "keyed graphs: a failed capture pauses new slots and keeps the held graphs; give_up in a row end them" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x47) };
    var c: Cache = .{};
    defer c.clear(t.allocator);

    try twice(&c, stream, key(1, 3, 1));
    Fake.refused = true;
    try twice(&c, stream, key(1, 3, 2));
    try t.expect(!c.off);
    try t.expectEqual([2]usize{ 1, 3 }, [2]usize{ Fake.launches, Fake.eager }); // the refused pass ran once, eagerly
    try c.run(t.allocator, stream, key(1, 3, 1), Pass{});
    try t.expectEqual(@as(u64, 1), c.replays); // the held graph goes on
    Fake.refused = false;
    try c.run(t.allocator, stream, key(1, 3, 2), Pass{});
    try t.expectEqual(@as(usize, 1), Fake.instantiates); // still pausing
    for (0..kg.retry_runs) |_| try c.run(t.allocator, stream, key(1, 3, 2), Pass{});
    try t.expect(c.failures == 0 and c.map.count() == 2);
    // Each failure in a row doubles the pause: 64 ... 4096 runs from one try to the next, then off.
    Fake.refused = true;
    Fake.refusals = 0;
    try twice(&c, stream, key(1, 3, 3));
    for (1..kg.give_up) |n| {
        try t.expect(!c.off);
        try t.expectEqual([2]usize{ n, n }, [2]usize{ Fake.refusals, c.failures });
        const pause = @as(usize, 64) << @intCast(n - 1);
        for (1..pause) |_| try c.run(t.allocator, stream, key(1, 3, 3), Pass{});
        try t.expectEqual(n, Fake.refusals); // the last run of the pause is still eager
        try c.run(t.allocator, stream, key(1, 3, 3), Pass{});
    }
    try t.expect(c.off);
    try t.expectEqual(@as(usize, kg.give_up), Fake.refusals);
}

test "keyed graphs: out of memory with nothing held, or again after the drop, runs eagerly without leaking" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x48) };
    var c: Cache = .{};
    defer c.clear(t.allocator);

    Fake.room = 0;
    try twice(&c, stream, key(1, 3, 1));
    try t.expect(!c.off);
    try t.expectEqual([3]usize{ 0, 2, 0 }, [3]usize{ Fake.launches, Fake.eager, Fake.syncs });
    Fake.room = 4;
    for (0..kg.retry_runs) |_| try c.run(t.allocator, stream, key(1, 3, 1), Pass{});
    for (2..5) |i| try twice(&c, stream, key(1, 3, i));
    try t.expectEqual(@as(u32, 4), c.map.count());
    Fake.room = 0;
    try twice(&c, stream, key(1, 3, 9));
    try t.expect(!c.off and c.failures == 1 and c.map.count() == 3);
    try t.expectEqual(@as(usize, 3), Fake.instantiates - Fake.destroyed);
}

test "keyed graphs: out of memory with one to eight graphs held sheds a quarter, at least one, and never caps at zero" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x49) };
    for ([_][3]usize{ .{ 1, 0, 1 }, .{ 2, 1, 1 }, .{ 3, 2, 2 }, .{ 4, 3, 3 }, .{ 7, 6, 6 }, .{ 8, 6, 6 } }) |row| {
        const held, const left, const cap = row;
        var c: kg.Cache(Key, 16) = .{};
        for (0..held) |i| for (0..2) |_| try c.run(t.allocator, stream, key(1, 3, i), Pass{});
        try t.expectEqual(held, c.map.count());
        Fake.room = held;
        const destroyed = Fake.destroyed;
        for (0..2) |_| try c.run(t.allocator, stream, key(1, 3, 99), Pass{});
        try t.expectEqual(held - left, Fake.destroyed - destroyed);
        try t.expectEqual([2]usize{ left + 1, cap }, [2]usize{ c.map.count(), c.cap });
        try t.expect(!c.off and c.failures == 0 and c.map.contains(kg.slotOf(key(1, 3, 99))));
        // A cleared cache may grow to its full size again.
        try t.expect(c.clearOn(t.allocator, stream).drained);
        try t.expectEqual(@as(usize, 16), c.cap);
        try t.expectEqual(Fake.instantiates, Fake.destroyed);
        Fake.room = std.math.maxInt(usize);
    }
}

test "keyed graphs: a failed drain while making room destroys nothing; graphs end only when the context fails too" {
    var d = fakeDriver();
    const previous = copy_source.current();
    copy_source.setCurrent(@ptrFromInt(0x3254));
    defer copy_source.setCurrent(previous);
    const stream: Stream = .{ .d = &d, .handle = @ptrFromInt(0x4a) };
    for ([_]bool{ false, true }) |ctx_fails| {
        var c: Cache = .{};
        for (0..4) |i| try twice(&c, stream, key(1, 3, i));
        try c.run(t.allocator, stream, key(1, 3, 9), Pass{});
        Fake.room = 4;
        Fake.sync_fails = true;
        Fake.ctx_sync_fails = ctx_fails;
        Fake.resetEvents();
        const before = [2]usize{ Fake.destroyed, Fake.eager };
        try t.expectError(error.NotReady, c.run(t.allocator, stream, key(1, 3, 9), Pass{}));
        try t.expectEqual(before, [2]usize{ Fake.destroyed, Fake.eager });
        try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.event_len]);
        try t.expectEqual([2]usize{ 4, 8 }, [2]usize{ c.map.count(), c.cap });
        try t.expectEqual(ctx_fails, c.off);
        Fake.sync_fails = false;
        Fake.ctx_sync_fails = false;
        Fake.room = std.math.maxInt(usize);
        c.clear(t.allocator);
    }
}
