//! Host faults exercise persistent warm-up custody and the completion guard before pinned loader destruction.
const std = @import("std");
const cuda = @import("cuda");
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const df = @import("cuda_dflash2.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const a = std.testing.allocator;

        const Fault = struct {
            var stream_fails = true;
            var context_fails = true;
            var completed = false;
            var waits: usize = 0;
            var frees: usize = 0;
            var destroyed: [2]bool = .{ false, false };
            var recover_after: usize = std.math.maxInt(usize);
            var fd: c_int = -1;

            fn event(byte: u8) void {
                if (fd >= 0) _ = std.c.write(fd, &.{byte}, 1);
            }
            fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                event('s');
                waits += 1;
                if (stream_fails and waits < recover_after) return cuda.abi.error_not_ready;
                completed = true;
                return 0;
            }
            fn contextSync() callconv(.c) cuda.abi.Result {
                event('c');
                waits += 1;
                if (context_fails) return cuda.abi.error_not_ready;
                completed = true;
                return 0;
            }
            fn instantiate(out: *cuda.abi.GraphExec, _: cuda.abi.Graph, _: u64) callconv(.c) cuda.abi.Result {
                out.* = @ptrFromInt(9);
                return 0;
            }
            fn upload(_: cuda.abi.GraphExec, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                completed = false;
                return cuda.abi.error_not_ready;
            }
            fn destroy(exec: cuda.abi.GraphExec) callconv(.c) cuda.abi.Result {
                event('d');
                const i = @intFromPtr(exec.?) - 9;
                std.debug.assert(completed and !destroyed[i]);
                destroyed[i] = true;
                return 0;
            }
            fn free(_: u64) callconv(.c) cuda.abi.Result {
                event('f');
                std.debug.assert(completed);
                frees += 1;
                return 0;
            }
            fn driver() cuda.Driver {
                stream_fails = true;
                context_fails = true;
                completed = false;
                waits = 0;
                frees = 0;
                destroyed = .{ false, false };
                recover_after = std.math.maxInt(usize);
                fd = -1;
                var d = @import("cuda_lanes_restore_test.zig").NS(S).fakeDriver();
                d.api.cuStreamSynchronize = sync;
                d.api.cuCtxSynchronize = contextSync;
                d.api.cuGraphInstantiateWithFlags = instantiate;
                d.api.cuGraphUpload = upload;
                d.api.cuGraphExecDestroy = destroy;
                d.api.cuMemFree_v2 = free;
                return d;
            }
        };

        fn setup(e: *prompt.Engine, stream: *cuda.Stream, d: *cuda.Driver) !df.Drafter {
            e.* = undefined;
            e.gpa = a;
            e.driver = d;
            e.stream = stream;
            e.eos = 7;
            e.chunk = 16;
            e.heads = .full;
            e.loop = null;
            e.batch_k.qsa_int8 = null;
            e.carve = null;
            e.graphs = .{};
            e.round_graph = .{};
            var drafter: df.Drafter = undefined;
            drafter.gpa = a;
            drafter.absorb_graphs = .{};
            drafter.warm_state = .{
                .engine = e,
                .stream = stream.*,
                .seq = try e.newSeq(256),
                .draft = try mtp.Draft.initVerifyOnly(a, d, stream.*, 256, .full),
                .lane = try df.Lane.init(d, 16),
            };
            return drafter;
        }

        fn failedUpload(drafter: *df.Drafter, stream: cuda.Stream) !void {
            const graph: cuda.graph.Graph = .{ .d = stream.d, .handle = @ptrFromInt(2) };
            return df.Drafter.uploadGraph(stream, &drafter.warm_state.?.lane, graph, 5);
        }

        test "Flash Next DFlash2 warm resources survive failed upload and repeated double-wait failure" {
            const previous = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5444));
            defer cuda.copy_source.setCurrent(previous);
            var driver = Fault.driver();
            var stream: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(1) };
            var e: prompt.Engine = undefined;
            var drafter = try setup(&e, &stream, &driver);
            try std.testing.expectError(error.NotReady, failedUpload(&drafter, stream));
            drafter.absorb_graphs.pending = .{ .d = &driver, .handle = @ptrFromInt(10) };
            for (0..2) |_| {
                const drained = drafter.drainWarm();
                try std.testing.expect(!drained.drained);
                try std.testing.expectEqual(@as(?anyerror, error.NotReady), drained.err);
                try std.testing.expectEqual(@as(usize, 0), Fault.frees);
                try std.testing.expect(!Fault.destroyed[0] and !Fault.destroyed[1]);
                try std.testing.expect(drafter.warm_state.?.lane.graph_exec != null);
                try std.testing.expect(drafter.absorb_graphs.pending != null);
                try std.testing.expectEqual(@as(u32, 0), drafter.warm_state.?.lane.graph_chunks);
            }
            try std.testing.expectEqual(@as(usize, 6), Fault.waits);
            Fault.stream_fails = false;
            try std.testing.expectError(error.WarmFailure, drafter.finishWarm(error.WarmFailure));
            try std.testing.expect(drafter.warm_state == null);
            try std.testing.expect(drafter.absorb_graphs.pending == null);
            try std.testing.expect(Fault.destroyed[0] and Fault.destroyed[1] and Fault.frees > 0);
        }

        test "Flash Next DFlash2 final warm cleanup retries completion before returning a drain error" {
            const previous = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5666));
            defer cuda.copy_source.setCurrent(previous);
            var driver = Fault.driver();
            var stream: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(1) };
            var e: prompt.Engine = undefined;
            var drafter = try setup(&e, &stream, &driver);
            try std.testing.expectError(error.NotReady, failedUpload(&drafter, stream));
            Fault.recover_after = 5;
            try std.testing.expectError(error.NotReady, drafter.finishWarm({}));
            try std.testing.expect(drafter.warm_state == null);
            try std.testing.expect(Fault.destroyed[0] and Fault.frees > 0);
        }

        fn unwind(drafter: *df.Drafter, e: *prompt.Engine, result: anyerror!void) !void {
            errdefer {
                Fault.event('u');
                drafter.absorb_graphs.clear(a);
                e.graphs.clear(a);
            }
            try drafter.finishWarm(result);
        }

        test "Flash Next DFlash2 loader unwind cannot destroy retained graphs when completion stays unverified" {
            if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
            const previous = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5555));
            defer cuda.copy_source.setCurrent(previous);
            const Kind = enum { block, window, absorb };
            for (std.enums.values(Kind)) |kind| {
                var driver = Fault.driver();
                var stream: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(1) };
                var e: prompt.Engine = undefined;
                var drafter = try setup(&e, &stream, &driver);
                defer {
                    Fault.stream_fails = false;
                    _ = drafter.drainWarm();
                }
                var fds: [2]c_int = undefined;
                if (std.c.pipe(&fds) != 0) return error.PipeFailed;
                defer _ = std.c.close(fds[0]);
                const pid = std.c.fork();
                if (pid < 0) return error.ForkFailed;
                if (pid == 0) {
                    _ = std.c.close(fds[0]);
                    Fault.fd = fds[1];
                    const result = switch (kind) {
                        .block => failedUpload(&drafter, stream),
                        .window => blk: {
                            e.graphs.window.pending = .{ .d = &driver, .handle = @ptrFromInt(10) };
                            break :blk e.graphs.window.pending.?.upload(stream);
                        },
                        .absorb => blk: {
                            drafter.absorb_graphs.pending = .{ .d = &driver, .handle = @ptrFromInt(10) };
                            break :blk drafter.absorb_graphs.pending.?.upload(stream);
                        },
                    };
                    unwind(&drafter, &e, result) catch std.c._exit(72);
                    std.c._exit(9);
                }
                _ = std.c.close(fds[1]);
                var status: c_int = 0;
                try std.testing.expectEqual(pid, std.c.waitpid(pid, &status, 0));
                try std.testing.expectEqual(@as(c_int, 0), status & 0x7f);
                try std.testing.expectEqual(@as(c_int, 1), (status >> 8) & 0xff);
                var bytes: [32]u8 = undefined;
                const n = std.c.read(fds[0], &bytes, bytes.len);
                try std.testing.expect(n > 0);
                try std.testing.expectEqualStrings(if (kind == .block) "scscsc" else "scsc", bytes[0..@intCast(n)]);
            }
        }
    };
}
