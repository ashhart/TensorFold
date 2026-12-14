//! cuda.keyed_graph's cache on a driver that counts calls: replays, updates in place, new executables on new launches.
const std = @import("std");
const t = std.testing;
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const copy_source = @import("copy_source.zig");
const kg = @import("keyed_graph.zig");

const Fake = struct {
    const Event = enum { sync, destroy };
    var capturing = false;
    var records: usize = 0;
    var instantiates: usize = 0;
    var updates: usize = 0;
    var launches: usize = 0;
    var eager: usize = 0;
    var syncs: usize = 0;
    var destroyed: usize = 0;
    var verdict: abi.ExecUpdateResult = .success;
    /// cuGraphLaunch returns 600 (NotReady) without an error log; cleanup must not depend on which error failed.
    var launch_fails = false;
    /// cuStreamSynchronize returns 600 (NotReady) without an error log to exercise best-effort cleanup on sync failure.
    var sync_fails = false;
    var last_sync_stream: abi.Stream = null;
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
    fn instantiate(e: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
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
    fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
        destroyed += 1;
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
    Fake.sync_fails = false;
    Fake.resetEvents();
    var d: Driver = undefined;
    d.api.cuStreamBeginCapture_v2 = Fake.begin;
    d.api.cuStreamEndCapture = Fake.end;
    d.api.cuStreamIsCapturing = Fake.status;
    d.api.cuStreamSynchronize = Fake.streamSync;
    d.api.cuGraphInstantiateWithFlags = Fake.instantiate;
    d.api.cuGraphExecUpdate_v2 = Fake.update;
    d.api.cuGraphDestroy = Fake.graphDestroy;
    d.api.cuGraphUpload = Fake.upload;
    d.api.cuGraphLaunch = Fake.launch;
    d.api.cuGraphExecDestroy = Fake.execDestroy;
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
    try t.expectEqual(@as(usize, 0), Fake.destroyed);

    // Topology-change refresh must synchronize stream before destroying the replaced executable.
    Fake.verdict = .topology_changed;
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(3, 1, 7), Pass{});
    Fake.verdict = .success;
    try t.expectEqual(stream.handle, Fake.last_sync_stream);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.events[0..Fake.event_len]);

    // Fill cache to max_graphs = 2, then trigger eviction clear via a third distinct slot.
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try t.expectEqual(@as(u32, 2), c.map.count());
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(1, 3, 7), Pass{});
    try t.expectEqual(@as(u32, 0), c.map.count());
    try t.expectEqual(stream.handle, Fake.last_sync_stream);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy, .destroy }, Fake.events[0..Fake.event_len]);

    // When only `seen` fills with no held executables, eviction skips synchronizing.
    Fake.resetEvents();
    for (0..9) |i| try c.run(t.allocator, stream, key(1, @intCast(10 + i), 7), Pass{});
    try t.expectEqual(@as(usize, 0), Fake.syncs);
    try t.expectEqual(@as(usize, 0), Fake.event_len);
}

test "keyed graphs: a failed stream synchronize still destroys stale executables without leaking" {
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

    // Failed sync during refresh still replaces and destroys the old executable.
    Fake.verdict = .topology_changed;
    Fake.sync_fails = true;
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(2, 1, 7), Pass{});
    Fake.verdict = .success;
    try t.expectEqual(@as(u32, 1), c.map.count());
    try t.expectEqual(@as(usize, 2), Fake.instantiates);
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.events[0..Fake.event_len]);

    // Failed sync during eviction clear still destroys all held executables and empties the cache.
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try c.run(t.allocator, stream, key(1, 2, 7), Pass{});
    try t.expectEqual(@as(u32, 2), c.map.count());
    Fake.resetEvents();
    try c.run(t.allocator, stream, key(1, 3, 7), Pass{});
    try t.expectEqual(@as(u32, 0), c.map.count());
    try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy, .destroy }, Fake.events[0..Fake.event_len]);
    try t.expectEqual(Fake.instantiates, Fake.destroyed);
}
