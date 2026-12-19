const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The window graphs' cache frees a held executable only once its stream drains (a fake driver's log).
        const std = @import("std");
        const t = std.testing;
        const cuda = @import("cuda");
        const abi = cuda.abi;
        const wg = @import("cuda_window_graph.zig").NS(S);

        const Fake = struct {
            const Event = enum { sync, ctx_sync, destroy };
            var capturing = false;
            var instantiates: usize = 0;
            var launches: usize = 0;
            var destroyed: usize = 0;
            var verdict: abi.ExecUpdateResult = .success;
            /// cuGraphLaunch, and both synchronizations, answer 600 (not ready): an error the driver does not log.
            var launch_fails = false;
            var sync_fails = false;
            var ctx_succeeds = false;
            var upload_fails = false;
            var upload_failed = false;
            var undrained_upload = false;
            var sync_after_upload_only = false;
            var eager_runs: usize = 0;
            var recorded_runs: usize = 0;
            var destroyed_handles: [512]bool = @splat(false);
            var events: [512]Event = undefined;
            var event_len: usize = 0;

            fn reset(d: *cuda.Driver) void {
                capturing = false;
                instantiates = 0;
                launches = 0;
                destroyed = 0;
                verdict = .success;
                launch_fails = false;
                sync_fails = false;
                ctx_succeeds = false;
                upload_fails = false;
                upload_failed = false;
                undrained_upload = false;
                sync_after_upload_only = false;
                eager_runs = 0;
                recorded_runs = 0;
                destroyed_handles = @splat(false);
                event_len = 0;
                d.api.cuStreamBeginCapture_v2 = begin;
                d.api.cuStreamEndCapture = end;
                d.api.cuStreamIsCapturing = status;
                d.api.cuStreamSynchronize = streamSync;
                d.api.cuCtxSynchronize = ctxSync;
                d.api.cuGraphInstantiateWithFlags = instantiate;
                d.api.cuGraphExecUpdate_v2 = update;
                d.api.cuGraphDestroy = graphDestroy;
                d.api.cuGraphUpload = upload;
                d.api.cuGraphLaunch = launch;
                d.api.cuGraphExecDestroy = execDestroy;
            }

            fn log(ev: Event) void {
                std.debug.assert(event_len < events.len);
                events[event_len] = ev;
                event_len += 1;
            }

            /// The calls since `from`: the drains and frees in their order.
            fn since(from: usize) []const Event {
                return events[from..event_len];
            }

            fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
                capturing = true;
                return 0;
            }
            fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
                capturing = false;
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
                info.result = verdict;
                return if (verdict == .success) 0 else 910; // the driver's failed graph update
            }
            fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
                return 0;
            }
            fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
                upload_failed = upload_fails;
                if (upload_fails) undrained_upload = true;
                return if (upload_fails) abi.error_not_ready else 0;
            }
            fn launch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
                if (launch_fails) return abi.error_not_ready;
                launches += 1;
                return 0;
            }
            fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
                log(.sync);
                if (sync_fails and (!sync_after_upload_only or upload_failed)) return abi.error_not_ready;
                undrained_upload = false;
                return 0;
            }
            fn ctxSync() callconv(.c) abi.Result {
                log(.ctx_sync);
                if (sync_fails and !ctx_succeeds) return abi.error_not_ready;
                undrained_upload = false;
                return 0;
            }
            fn execDestroy(handle: abi.GraphExec) callconv(.c) abi.Result {
                const id = @intFromPtr(handle);
                std.debug.assert(!destroyed_handles[id] and !undrained_upload);
                destroyed_handles[id] = true;
                destroyed += 1;
                log(.destroy);
                return 0;
            }
        };

        const Pass = struct {
            pub fn run(_: Pass) !void {
                if (Fake.capturing) Fake.recorded_runs += 1 else Fake.eager_runs += 1;
            }
        };

        fn key(moving: u64, shape: u64) wg.Key {
            return .{ .rows = 3, .shape = shape, .moving = moving };
        }

        /// A slot of `shape` held: run eagerly once, then captured and launched.
        fn hold(c: *wg.Cache(wg.Key), stream: cuda.Stream, shape: u64) !void {
            try c.run(t.allocator, stream, key(1, shape), Pass{});
            try c.run(t.allocator, stream, key(1, shape), Pass{});
        }

        const Rig = struct {
            d: cuda.Driver = undefined,
            previous: abi.Context = null,

            fn open(r: *Rig) cuda.Stream {
                Fake.reset(&r.d);
                r.previous = cuda.copy_source.current();
                cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
                return .{ .d = &r.d, .handle = @ptrFromInt(1) };
            }

            fn close(r: *Rig) void {
                cuda.copy_source.setCurrent(r.previous);
            }
        };

        test "window graphs: another topology's executable frees the held one only after the stream drains" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            defer c.clear(t.allocator);
            try hold(&c, stream, 7);
            try c.run(t.allocator, stream, key(1, 7), Pass{}); // replayed
            try c.run(t.allocator, stream, key(2, 7), Pass{}); // updated in place
            try t.expectEqual(@as(usize, 0), Fake.event_len); // neither drains the stream
            Fake.verdict = .topology_changed;
            try c.run(t.allocator, stream, key(3, 7), Pass{});
            try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.since(0));
            try t.expectEqual([3]usize{ 2, 4, 1 }, [3]usize{ Fake.instantiates, Fake.launches, Fake.destroyed });
        }

        test "window graphs: a failed drain keeps the held executable and refuses the pass" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            defer c.clear(t.allocator);
            try hold(&c, stream, 7);
            Fake.verdict = .topology_changed;
            Fake.sync_fails = true;
            try t.expectError(error.NotReady, c.run(t.allocator, stream, key(2, 7), Pass{}));
            try t.expectEqualSlices(Fake.Event, &.{ .sync, .ctx_sync }, Fake.since(0));
            try t.expectEqual([3]usize{ 1, 1, 0 }, [3]usize{ Fake.instantiates, Fake.launches, Fake.destroyed });
            try t.expect(!c.off);
        }

        test "window graphs: a full cache drains the stream before it frees its held executables" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            defer c.clear(t.allocator);
            for (0..wg.max_graphs) |i| try hold(&c, stream, 100 + i);
            try t.expectEqual(@as(usize, 0), Fake.event_len);
            try c.run(t.allocator, stream, key(1, 999), Pass{}); // a new slot past the held graphs
            const ev = Fake.since(0);
            try t.expectEqual(@as(usize, wg.max_graphs + 1), ev.len);
            try t.expectEqual(Fake.Event.sync, ev[0]);
            for (ev[1..]) |e| try t.expectEqual(Fake.Event.destroy, e);
            try t.expectEqual(@as(usize, 0), c.map.count());
        }

        test "window graphs: slots seen but never held clear without a drain" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            defer c.clear(t.allocator);
            for (0..4 * wg.max_graphs + 1) |i| try c.run(t.allocator, stream, key(1, 100 + i), Pass{});
            try t.expectEqual(@as(usize, 0), Fake.event_len);
            try t.expectEqual(@as(usize, 1), c.seen.count());
        }

        test "window graphs: a failed first launch frees its executable once, after a drain" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            try c.run(t.allocator, stream, key(1, 7), Pass{});
            Fake.launch_fails = true;
            try t.expectError(error.NotReady, c.run(t.allocator, stream, key(1, 7), Pass{}));
            try t.expectEqualSlices(Fake.Event, &.{ .sync, .destroy }, Fake.since(0));
            try t.expectEqual(@as(usize, 0), c.map.count());
            c.clear(t.allocator);
            try t.expectEqual(@as(usize, 1), Fake.destroyed); // never a second time
        }

        test "window graphs: OOM before capture never instantiates or destroys an uploaded executable" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            defer c.clear(t.allocator);
            try c.run(t.allocator, stream, key(1, 7), Pass{});
            var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
            try t.expectError(error.OutOfMemory, c.run(failing.allocator(), stream, key(1, 7), Pass{}));
            try t.expectEqual([4]usize{ 0, 0, 0, 0 }, [4]usize{ Fake.instantiates, Fake.launches, Fake.destroyed, Fake.event_len });
            try t.expectEqual(@as(usize, 0), c.map.count());
            try t.expect(!c.off);
        }

        test "window graphs: first and replacement upload failures retain ownership and propagate drain errors" {
            for ([_]bool{ false, true }) |replacement| {
                for (0..3) |mode| {
                    var rig: Rig = .{};
                    const stream = rig.open();
                    defer rig.close();
                    var c: wg.Cache(wg.Key) = .{};
                    try c.run(t.allocator, stream, key(1, 7), Pass{});
                    if (replacement) try c.run(t.allocator, stream, key(1, 7), Pass{});
                    const old = if (replacement) c.map.get(wg.slotOf(key(1, 7))).?.exec.handle else null;
                    Fake.verdict = .topology_changed;
                    Fake.upload_fails = true;
                    Fake.sync_fails = mode != 0;
                    Fake.ctx_succeeds = mode == 1;
                    Fake.sync_after_upload_only = true;
                    const eager_before = Fake.eager_runs;
                    const recorded_before = Fake.recorded_runs;
                    const next = key(if (replacement) 2 else 1, 7);
                    const failed = c.run(t.allocator, stream, next, Pass{});
                    var expected: [4]Fake.Event = undefined;
                    var n: usize = 0;
                    if (replacement) {
                        expected[n] = .sync;
                        n += 1;
                    }
                    expected[n] = .sync;
                    n += 1;
                    if (mode != 0) {
                        expected[n] = .ctx_sync;
                        n += 1;
                    }
                    if (mode != 2) {
                        expected[n] = .destroy;
                        n += 1;
                    }
                    try t.expectEqualSlices(Fake.Event, expected[0..n], Fake.since(0));
                    if (mode == 0) {
                        try failed;
                        try t.expect(c.off and !c.needs_drain and c.pending == null);
                        try t.expectEqual(eager_before + 1, Fake.eager_runs);
                    } else {
                        try t.expectError(error.NotReady, failed);
                        try t.expect(!c.off and c.needs_drain);
                        try t.expectEqual(eager_before, Fake.eager_runs);
                        try t.expectEqual(mode == 2, c.pending != null);
                        const recorded = Fake.recorded_runs;
                        const instantiated = Fake.instantiates;
                        try t.expectError(error.NotReady, c.run(t.allocator, stream, next, Pass{}));
                        try t.expectEqual(recorded, Fake.recorded_runs);
                        try t.expectEqual(instantiated, Fake.instantiates);
                        try t.expectEqual(eager_before, Fake.eager_runs);
                        if (mode == 2) {
                            try t.expectError(error.NotReady, c.clearOn(t.allocator, stream));
                            try t.expect(c.pending != null);
                        }
                    }
                    try t.expectEqual(recorded_before + 1, Fake.recorded_runs);
                    if (replacement) {
                        try t.expectEqual(old, c.map.get(wg.slotOf(next)).?.exec.handle);
                        try t.expect(!Fake.destroyed_handles[@intFromPtr(old)]);
                    }
                    try t.expectEqual(Fake.instantiates, Fake.destroyed + c.map.count() + @intFromBool(c.pending != null));
                    const failed_id = Fake.instantiates;
                    try t.expectEqual(mode != 2, Fake.destroyed_handles[failed_id]);
                    Fake.sync_fails = false;
                    Fake.upload_fails = false;
                    try c.run(t.allocator, stream, next, Pass{});
                    try t.expect(c.pending == null and !c.needs_drain);
                    try t.expect(Fake.destroyed_handles[failed_id]);
                    try c.clearOn(t.allocator, stream);
                    try t.expectEqual(Fake.instantiates, Fake.destroyed);
                }
            }
        }

        test "window graphs: refresh drain failure gates later replays and eager work until recovery" {
            var rig: Rig = .{};
            const stream = rig.open();
            defer rig.close();
            var c: wg.Cache(wg.Key) = .{};
            try hold(&c, stream, 7);
            Fake.verdict = .topology_changed;
            Fake.sync_fails = true;
            try t.expectError(error.NotReady, c.run(t.allocator, stream, key(2, 7), Pass{}));
            const recorded = Fake.recorded_runs;
            try t.expectError(error.NotReady, c.run(t.allocator, stream, key(1, 7), Pass{}));
            try t.expectEqual(recorded, Fake.recorded_runs);
            try t.expectEqual(@as(usize, 1), Fake.launches);
            try t.expectEqual(@as(usize, 1), Fake.eager_runs);
            Fake.sync_fails = false;
            try c.run(t.allocator, stream, key(1, 7), Pass{});
            try t.expectEqual(@as(usize, 2), Fake.launches);
            try c.clearOn(t.allocator, stream);
            try t.expectEqual(Fake.instantiates, Fake.destroyed);
        }
    };
}
