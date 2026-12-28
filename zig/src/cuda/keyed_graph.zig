//! A family's passes as CUDA graphs keyed on their host values: the same key replays, new values update in place.
const std = @import("std");
const abi = @import("abi.zig");
const graph = @import("graph.zig");
const Stream = @import("stream.zig").Stream;

/// A key's two hashes: `shape` decides which kernels launch (the graph's slot), `moving` holds every other host value.
pub const Hash = struct {
    shape: std.hash.Wyhash = .init(0),
    moving: std.hash.Wyhash = .init(0),

    pub fn fixed(h: *Hash, v: u64) void {
        h.shape.update(std.mem.asBytes(&v));
    }

    /// Values a held graph takes in place (buffers, lengths); whether each is 0 stays a shape.
    pub fn values(h: *Hash, vs: []const u64) void {
        for (vs) |v| {
            h.moving.update(std.mem.asBytes(&v));
            h.fixed(@intFromBool(v != 0));
        }
    }
};

/// A key without what moves between runs of one held graph (`moving`): the graph's slot.
pub fn slotOf(key: anytype) @TypeOf(key) {
    var slot = key;
    slot.moving = 0;
    return slot;
}

/// Captures failed in a row that end graphs; until then new slots pause for `retry_runs` << (failures - 1) runs.
pub const give_up = 8;
pub const retry_runs: u64 = 64;

/// Held graphs, each under its slot; `K` has a `moving: u64` field and compares with std.meta.eql.
pub fn Cache(comptime K: type, comptime max_graphs: usize) type {
    return struct {
        const Self = @This();
        /// A held graph, the whole key it was last recorded for, and the run that used it last.
        const Held = struct { key: K, exec: graph.Exec, used: u64 };
        map: std.AutoHashMapUnmanaged(K, Held) = .empty,
        /// Slots run once eagerly and are captured the second time (a one-off pass would never pay its capture back).
        seen: std.AutoHashMapUnmanaged(K, void) = .empty,
        captures: u64 = 0,
        replays: u64 = 0,
        /// Held graphs recorded again with new values and updated in place.
        updates: u64 = 0,
        /// Runs while graphs are on: the age of a held graph and the length of a pause.
        runs: u64 = 0,
        /// A capture sheds first at this many held: `max_graphs`, or what was left when the device ran out of memory.
        cap: usize = max_graphs,
        /// Captures failed in a row; new slots run eagerly until `retry_at`, held graphs replay meanwhile.
        failures: u32 = 0,
        retry_at: u64 = 0,
        /// A refresh, a drain or `give_up` captures in a row failed: every later pass runs eagerly.
        off: bool = false,

        /// Destroys held executables; callers must synchronize the stream first if launches are in flight.
        pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
            var it = c.map.valueIterator();
            while (it.next()) |h| h.exec.deinit();
            c.map.clearAndFree(gpa);
            c.seen.clearAndFree(gpa);
            c.cap = max_graphs;
        }

        /// Synchronizes `stream` (or its context) before clearing; leaves executables intact if neither drains.
        pub fn clearOn(c: *Self, gpa: std.mem.Allocator, stream: Stream) Drain {
            if (c.map.count() == 0) {
                c.clear(gpa);
                return .{ .drained = true };
            }
            const d = drain(stream);
            if (d.drained) c.clear(gpa);
            return d;
        }

        /// `pass.run()` (launches only: its uploads already queued) as `key`'s graph, captured first when new.
        pub fn run(c: *Self, gpa: std.mem.Allocator, stream: Stream, key: K, pass: anytype) !void {
            if (c.off) return pass.run();
            c.runs += 1;
            const slot = slotOf(key);
            if (c.map.getPtr(slot)) |h| {
                h.used = c.runs;
                if (std.meta.eql(h.key, key)) {
                    c.replays += 1;
                    return h.exec.launchOn(stream);
                }
                switch (refresh(stream, pass, &h.exec)) {
                    .ok => {
                        h.key = key;
                        c.updates += 1;
                        return h.exec.launchOn(stream);
                    },
                    .capture_err => |err| return c.turnOff(err, pass),
                    .sync_err => |s| {
                        if (s.drained) {
                            if (c.map.fetchRemove(slot)) |kv| {
                                var gone = kv.value.exec;
                                gone.deinit();
                            }
                        }
                        return s.err;
                    },
                }
            }
            if (c.map.count() >= max_graphs or c.seen.count() >= 4 * max_graphs) {
                if (c.clearOn(gpa, stream).err) |err| return err;
            }
            if (!c.seen.contains(slot)) {
                try c.seen.put(gpa, slot, {});
                return pass.run();
            }
            if (c.runs < c.retry_at) return pass.run();
            if (c.map.count() >= c.cap) try c.shed(stream);
            try c.map.ensureUnusedCapacity(gpa, 1);
            const exec = switch (try c.captureInRoom(stream, pass)) {
                .exec => |x| x,
                .failed => |err| return c.captureFailed(err, pass),
            };
            c.failures = 0;
            c.map.putAssumeCapacityNoClobber(slot, .{ .key = key, .exec = exec, .used = c.runs });
            // The map owns exec: a failed first launch removes its entry only after completion is proved.
            c.captures += 1;
            if (c.captures % 64 == 1) std.log.info("{s} graphs: {d} captured, {d} updated, {d} replayed, {d} held", .{ @typeName(K), c.captures, c.updates, c.replays, c.map.count() });
            exec.launchOn(stream) catch |err| {
                if (drain(stream).drained) {
                    if (c.map.fetchRemove(slot)) |kv| {
                        var gone = kv.value.exec;
                        gone.deinit();
                    }
                } else {
                    c.off = true;
                }
                return err;
            };
        }

        /// Destroys the quarter of the held graphs unused for longest, once the launches in flight are done.
        fn shed(c: *Self, stream: Stream) !void {
            const d = drain(stream);
            if (d.err) |err| {
                c.off = !d.drained;
                return err;
            }
            for (0..@max(1, c.map.count() / 4)) |_| {
                var oldest: ?K = null;
                var used: u64 = std.math.maxInt(u64);
                var it = c.map.iterator();
                while (it.next()) |e| if (e.value_ptr.used < used) {
                    used = e.value_ptr.used;
                    oldest = e.key_ptr.*;
                };
                var gone = c.map.fetchRemove(oldest orelse return).?.value.exec;
                gone.deinit();
            }
        }

        const Captured = union(enum) { exec: graph.Exec, failed: anyerror };
        /// The pass captured; a device out of memory gets one more try with the same recording after `shed`.
        fn captureInRoom(c: *Self, stream: Stream, pass: anytype) !Captured {
            var g = record(stream, pass) catch |err| return .{ .failed = err };
            defer g.deinit();
            const exec = ready(stream, g) catch |err| {
                const held = c.map.count();
                if (err != error.OutOfDeviceMemory or held == 0) return .{ .failed = err };
                try c.shed(stream);
                c.cap = @max(1, c.map.count());
                const second = ready(stream, g) catch |again| return .{ .failed = again };
                std.log.info("{s} graphs: out of memory at {d} held, new captures shed from {d}", .{ @typeName(K), held, c.cap });
                return .{ .exec = second };
            };
            return .{ .exec = exec };
        }

        /// The stream is out of capture again: this pass eagerly; held graphs stay and new slots pause.
        fn captureFailed(c: *Self, err: anyerror, pass: anytype) !void {
            c.failures += 1;
            if (c.failures >= give_up) return c.turnOff(err, pass);
            const pause = retry_runs << @intCast(c.failures - 1);
            c.retry_at = c.runs + pause;
            std.log.warn("{s} graphs: capture failed ({s}, {d} in a row), {d} kept, new ones eager for {d} runs", .{ @typeName(K), @errorName(err), c.failures, c.map.count(), pause });
            return pass.run();
        }

        /// The stream is out of capture again: this pass eagerly, and the ones after it.
        fn turnOff(c: *Self, err: anyerror, pass: anytype) !void {
            std.log.warn("{s} graphs off: capture failed ({s}), eager from here", .{ @typeName(K), @errorName(err) });
            c.off = true;
            return pass.run();
        }
    };
}

/// The pass's launches recorded into a graph, nothing launched; the stream left uncaptured.
fn record(stream: Stream, pass: anytype) !graph.Graph {
    try graph.beginCapture(stream, .thread_local);
    pass.run() catch |err| {
        if (graph.endCapture(stream)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return graph.endCapture(stream);
}

/// `g.instantiate`, with a full device returned without an error line: `captureInRoom` may still make room.
fn instantiate(g: graph.Graph) !graph.Exec {
    var e: abi.GraphExec = null;
    const res = g.d.api.cuGraphInstantiateWithFlags(&e, g.handle, 0);
    if (res == 800) return error.GraphNotPermitted;
    if (res == 2) return error.OutOfDeviceMemory;
    try g.d.check(res, "cuGraphInstantiateWithFlags");
    return .{ .d = g.d, .handle = e };
}

/// A recording instantiated and uploaded to the device, nothing launched.
fn ready(stream: Stream, g: graph.Graph) !graph.Exec {
    var exec = try instantiate(g);
    errdefer exec.deinit();
    try exec.upload(stream);
    return exec;
}

pub const Drain = struct {
    drained: bool,
    err: ?anyerror = null,
};

/// Synchronizes `stream`, falling back to context synchronization so executables are destroyed only after completion.
pub fn drain(stream: Stream) Drain {
    stream.synchronize() catch |err| {
        stream.d.synchronize() catch |ctx_err| return .{
            .drained = false,
            .err = if (err == error.CudaContextLost) err else ctx_err,
        };
        return .{ .drained = true, .err = err };
    };
    return .{ .drained = true };
}

const Refresh = union(enum) {
    ok,
    capture_err: anyerror,
    sync_err: struct { err: anyerror, drained: bool },
};

/// `exec` with the pass's values recorded now; a pass of other launches (another topology) gets a new executable.
fn refresh(stream: Stream, pass: anytype, exec: *graph.Exec) Refresh {
    var g = record(stream, pass) catch |err| return .{ .capture_err = err };
    defer g.deinit();
    const verdict = exec.update(g) catch |err| return .{ .capture_err = err };
    if (verdict == .success) return .ok;
    const d = drain(stream);
    if (d.err) |err| return .{ .sync_err = .{ .err = err, .drained = d.drained } };
    var fresh = g.instantiate() catch |err| return .{ .capture_err = err };
    fresh.upload(stream) catch |err| {
        fresh.deinit();
        return .{ .capture_err = err };
    };
    exec.deinit();
    exec.* = fresh;
    return .ok;
}
