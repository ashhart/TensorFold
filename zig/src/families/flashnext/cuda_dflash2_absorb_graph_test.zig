//! Host fault tests for Flash Next DFlash2 AbsorbGraphs pending ownership and drain gating.
const std = @import("std");
const cuda = @import("cuda");
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const state_mod = @import("cuda_dflash2_state.zig").NS(S);

        const AbsorbFake = struct {
            const abi = cuda.abi;
            const Event = enum { sync, ctx_sync, destroy };
            var capturing = false;
            var instantiates: usize = 0;
            var launches: usize = 0;
            var destroyed: usize = 0;
            var eager_runs: usize = 0;
            var recorded_runs: usize = 0;
            var verdict: abi.ExecUpdateResult = .success;
            var launch_fails = false;
            var upload_fails = false;
            var upload_failed = false;
            var undrained_upload = false;
            var sync_fails = false;
            var ctx_succeeds = false;
            var sync_after_upload_only = false;
            var destroyed_handles: [256]bool = @splat(false);
            var events: [256]Event = undefined;
            var event_len: usize = 0;

            fn log(ev: Event) void {
                std.debug.assert(event_len < events.len);
                events[event_len] = ev;
                event_len += 1;
            }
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
                return if (verdict == .success) 0 else 910;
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
                std.debug.assert(id < destroyed_handles.len and !destroyed_handles[id] and !undrained_upload);
                destroyed_handles[id] = true;
                destroyed += 1;
                log(.destroy);
                return 0;
            }

            const Pass = struct {
                pub fn run(_: @This()) !void {
                    if (capturing) recorded_runs += 1 else eager_runs += 1;
                }
            };

            const Rig = struct {
                d: cuda.Driver = undefined,
                previous: abi.Context = null,

                fn open(r: *Rig) cuda.Stream {
                    capturing = false;
                    instantiates = 0;
                    launches = 0;
                    destroyed = 0;
                    eager_runs = 0;
                    recorded_runs = 0;
                    verdict = .success;
                    launch_fails = false;
                    upload_fails = false;
                    upload_failed = false;
                    undrained_upload = false;
                    sync_fails = false;
                    ctx_succeeds = false;
                    sync_after_upload_only = false;
                    destroyed_handles = @splat(false);
                    event_len = 0;
                    r.d.api.cuStreamBeginCapture_v2 = begin;
                    r.d.api.cuStreamEndCapture = end;
                    r.d.api.cuStreamIsCapturing = status;
                    r.d.api.cuStreamSynchronize = streamSync;
                    r.d.api.cuCtxSynchronize = ctxSync;
                    r.d.api.cuGraphInstantiateWithFlags = instantiate;
                    r.d.api.cuGraphExecUpdate_v2 = update;
                    r.d.api.cuGraphDestroy = graphDestroy;
                    r.d.api.cuGraphUpload = upload;
                    r.d.api.cuGraphLaunch = launch;
                    r.d.api.cuGraphExecDestroy = execDestroy;
                    r.previous = cuda.copy_source.current();
                    cuda.copy_source.setCurrent(@ptrFromInt(0x5777));
                    return .{ .d = &r.d, .handle = @ptrFromInt(1) };
                }

                fn close(r: *Rig) void {
                    cuda.copy_source.setCurrent(r.previous);
                }
            };

            fn hold(c: *state_mod.AbsorbGraphs, stream: cuda.Stream, k: state_mod.AbsorbKey) !void {
                try c.run(std.testing.allocator, stream, k, Pass{});
                try c.run(std.testing.allocator, stream, k, Pass{});
            }
        };

        test "Flash Next DFlash2 AbsorbGraphs upload failure on capture and refresh retains owner until drain" {
            const t = std.testing;
            const F = AbsorbFake;
            const Case = struct { batch: bool, replacement: bool };
            const cases = [_]Case{
                .{ .batch = false, .replacement = false },
                .{ .batch = true, .replacement = false },
                .{ .batch = false, .replacement = true },
            };
            for (cases) |case| {
                for (0..3) |mode| {
                    var rig: F.Rig = .{};
                    const stream = rig.open();
                    defer rig.close();
                    var c: state_mod.AbsorbGraphs = .{};
                    const first: state_mod.AbsorbKey = .{ .rows = 8, .batch = case.batch, .moving = if (case.batch) 0 else 1 };
                    try c.run(t.allocator, stream, first, F.Pass{});
                    if (case.replacement) try c.run(t.allocator, stream, first, F.Pass{});
                    const old = if (case.replacement) c.map.get(window_graph.slotOf(first)).?.exec.handle else null;

                    F.verdict = .topology_changed;
                    F.upload_fails = true;
                    F.sync_fails = mode != 0;
                    F.ctx_succeeds = mode == 1;
                    F.sync_after_upload_only = true;
                    const eager_before = F.eager_runs;
                    const recorded_before = F.recorded_runs;
                    const next: state_mod.AbsorbKey = .{ .rows = 8, .batch = case.batch, .moving = if (case.replacement) 2 else first.moving };
                    const failed = c.run(t.allocator, stream, next, F.Pass{});

                    var expected: [4]F.Event = undefined;
                    var n: usize = 0;
                    if (case.replacement) {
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
                    try t.expectEqualSlices(F.Event, expected[0..n], F.since(0));

                    if (mode == 0) {
                        try failed;
                        try t.expect(c.off and !c.needs_drain and c.pending == null);
                        try t.expectEqual(eager_before + 1, F.eager_runs);
                    } else {
                        try t.expectError(error.NotReady, failed);
                        try t.expect(!c.off and c.needs_drain);
                        try t.expectEqual(eager_before, F.eager_runs);
                        try t.expectEqual(mode == 2, c.pending != null);
                        const recorded = F.recorded_runs;
                        const instantiated = F.instantiates;
                        try t.expectError(error.NotReady, c.run(t.allocator, stream, next, F.Pass{}));
                        try t.expectEqual(recorded, F.recorded_runs);
                        try t.expectEqual(instantiated, F.instantiates);
                        try t.expectEqual(eager_before, F.eager_runs);
                        if (mode == 2) {
                            try t.expectError(error.NotReady, c.clearOn(t.allocator, stream));
                            try t.expect(c.pending != null);
                        }
                    }

                    try t.expectEqual(recorded_before + 1, F.recorded_runs);
                    if (case.replacement) {
                        try t.expectEqual(old, c.map.get(window_graph.slotOf(next)).?.exec.handle);
                        try t.expect(!F.destroyed_handles[@intFromPtr(old)]);
                    }
                    const failed_id = F.instantiates;
                    try t.expectEqual(F.instantiates, F.destroyed + c.map.count() + @intFromBool(c.pending != null));
                    try t.expectEqual(mode != 2, F.destroyed_handles[failed_id]);

                    F.sync_fails = false;
                    F.upload_fails = false;
                    try c.run(t.allocator, stream, next, F.Pass{});
                    try t.expect(c.pending == null and !c.needs_drain);
                    try t.expect(F.destroyed_handles[failed_id]);
                    if (case.replacement and mode != 0) try t.expectEqual(@as(u64, 1), c.updates);
                    try c.clearOn(t.allocator, stream);
                    try t.expectEqual(F.instantiates, F.destroyed);
                }
            }
        }

        test "Flash Next DFlash2 AbsorbGraphs refresh drain failure, launch drain failure, clearOn recovery, and cap" {
            const t = std.testing;
            const F = AbsorbFake;

            for ([_]bool{ false, true }) |ctx_ok| {
                var rig: F.Rig = .{};
                const stream = rig.open();
                defer rig.close();
                var c: state_mod.AbsorbGraphs = .{};
                try F.hold(&c, stream, .{ .rows = 4, .moving = 1 });
                try c.run(t.allocator, stream, .{ .rows = 4, .moving = 2 }, F.Pass{});
                try t.expectEqual(@as(usize, 0), F.event_len);

                F.verdict = .topology_changed;
                try c.run(t.allocator, stream, .{ .rows = 4, .moving = 3 }, F.Pass{});
                try t.expectEqualSlices(F.Event, &.{ .sync, .destroy }, F.since(0));

                const mark = F.event_len;
                F.sync_fails = true;
                F.ctx_succeeds = ctx_ok;
                try t.expectError(error.NotReady, c.run(t.allocator, stream, .{ .rows = 4, .moving = 4 }, F.Pass{}));
                try t.expectEqualSlices(F.Event, &.{ .sync, .ctx_sync }, F.since(mark));
                try t.expect(!c.off and c.needs_drain and c.pending == null);
                try t.expectEqual([2]usize{ 2, 1 }, [2]usize{ F.instantiates, F.destroyed });

                const recorded = F.recorded_runs;
                const launches = F.launches;
                const eager = F.eager_runs;
                try t.expectError(error.NotReady, c.run(t.allocator, stream, .{ .rows = 4, .moving = 3 }, F.Pass{}));
                try t.expectEqual([3]usize{ recorded, launches, eager }, [3]usize{ F.recorded_runs, F.launches, F.eager_runs });

                F.sync_fails = false;
                try c.run(t.allocator, stream, .{ .rows = 4, .moving = 3 }, F.Pass{});
                try t.expect(!c.needs_drain);
                try t.expectEqual(launches + 1, F.launches);
                try c.clearOn(t.allocator, stream);
                try t.expectEqual(F.instantiates, F.destroyed);
            }

            {
                var rig: F.Rig = .{};
                const stream = rig.open();
                defer rig.close();
                var c: state_mod.AbsorbGraphs = .{};
                const k: state_mod.AbsorbKey = .{ .rows = 6, .moving = 1 };
                try c.run(t.allocator, stream, k, F.Pass{});
                F.upload_fails = true;
                F.sync_fails = true;
                try t.expectError(error.NotReady, c.run(t.allocator, stream, k, F.Pass{}));
                try t.expect(c.pending != null and c.needs_drain and F.destroyed == 0);
                const mark = F.event_len;
                F.sync_fails = false;
                try c.clearOn(t.allocator, stream);
                try t.expectEqualSlices(F.Event, &.{ .sync, .destroy }, F.since(mark));
                try t.expect(c.pending == null and !c.needs_drain and F.destroyed == 1);
            }

            {
                var rig: F.Rig = .{};
                const stream = rig.open();
                defer rig.close();
                var c: state_mod.AbsorbGraphs = .{};
                const k: state_mod.AbsorbKey = .{ .rows = 5, .batch = true };
                try c.run(t.allocator, stream, k, F.Pass{});
                F.launch_fails = true;
                F.sync_fails = true;
                try t.expectError(error.NotReady, c.run(t.allocator, stream, k, F.Pass{}));
                try t.expect(!c.off and c.needs_drain and c.map.count() == 1 and F.destroyed == 0);
                try t.expectError(error.NotReady, c.run(t.allocator, stream, k, F.Pass{}));
                try t.expectEqual(@as(usize, 0), F.launches);
                F.sync_fails = false;
                try c.clearOn(t.allocator, stream);
                try t.expectEqual(F.instantiates, F.destroyed);
            }

            {
                var rig: F.Rig = .{};
                const stream = rig.open();
                defer rig.close();
                var c: state_mod.AbsorbGraphs = .{};
                defer c.clear(t.allocator);
                for (1..state_mod.absorb_max_graphs + 1) |i| {
                    try F.hold(&c, stream, .{ .rows = @intCast(i), .moving = 1 });
                }
                try t.expectEqual(@as(usize, 0), F.event_len);
                try c.run(t.allocator, stream, .{ .rows = 1, .batch = true }, F.Pass{});
                const ev = F.since(0);
                try t.expectEqual(@as(usize, state_mod.absorb_max_graphs + 1), ev.len);
                try t.expectEqual(F.Event.sync, ev[0]);
                for (ev[1..]) |e| try t.expectEqual(F.Event.destroy, e);
                try t.expectEqual(@as(u32, 0), c.map.count());
            }

            {
                var rig: F.Rig = .{};
                const stream = rig.open();
                defer rig.close();
                var c: state_mod.AbsorbGraphs = .{};
                defer c.clear(t.allocator);
                const k: state_mod.AbsorbKey = .{ .rows = 3, .moving = 1 };
                try c.run(t.allocator, stream, k, F.Pass{});
                var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
                try t.expectError(error.OutOfMemory, c.run(failing.allocator(), stream, k, F.Pass{}));
                try t.expectEqual([4]usize{ 0, 0, 0, 0 }, [4]usize{ F.instantiates, F.launches, F.destroyed, F.event_len });
                try t.expect(!c.off and !c.needs_drain and c.pending == null);
            }
        }
    };
}
