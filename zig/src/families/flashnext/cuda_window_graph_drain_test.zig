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
                return 0;
            }
            fn launch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
                if (launch_fails) return abi.error_not_ready;
                launches += 1;
                return 0;
            }
            fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
                log(.sync);
                return if (sync_fails) abi.error_not_ready else 0;
            }
            fn ctxSync() callconv(.c) abi.Result {
                log(.ctx_sync);
                return if (sync_fails) abi.error_not_ready else 0;
            }
            fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
                destroyed += 1;
                log(.destroy);
                return 0;
            }
        };

        const Pass = struct {
            pub fn run(_: Pass) !void {}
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
            for (0..128) |i| try hold(&c, stream, 100 + i);
            try t.expectEqual(@as(usize, 0), Fake.event_len);
            try c.run(t.allocator, stream, key(1, 999), Pass{}); // a new slot past the held graphs
            const ev = Fake.since(0);
            try t.expectEqual(@as(usize, 129), ev.len);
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
            for (0..513) |i| try c.run(t.allocator, stream, key(1, 100 + i), Pass{});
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
    };
}
