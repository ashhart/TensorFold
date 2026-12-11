const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The round profiler's accounting and its boundaries, on a driver whose events are counters.
        const std = @import("std");
        const cuda = @import("cuda");
        const prof = @import("cuda_round_prof.zig").NS(S);

        /// Counter events one millisecond apart, each pending until a wait reaches it; elapsed refuses a pending one.
        const Fake = struct {
            var next: usize = 1;
            var fail_all = false;
            var fail_start: ?usize = null;
            var fail_sync = false;
            /// Stream order of each event's last record, and how far the stream is known complete.
            var order: [4096]usize = @splat(0);
            var recorded: usize = 0;
            var completed: usize = 0;
            /// The driver calls in order: 'r' record, 's' synchronize, 'e' elapsed (by its end event).
            var log: [256]struct { op: u8, event: usize } = undefined;
            var logged: usize = 0;

            fn note(op: u8, event: usize) void {
                if (logged < log.len) log[logged] = .{ .op = op, .event = event };
                logged += 1;
            }

            fn create(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
                out.* = @ptrFromInt(next);
                next += 1;
                return 0;
            }

            fn record(e: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                recorded += 1;
                order[@intFromPtr(e.?)] = recorded;
                note('r', @intFromPtr(e.?));
                return 0;
            }

            fn sync(e: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                note('s', @intFromPtr(e.?));
                if (fail_sync) return cuda.abi.error_not_ready; // any other code is logged, and a logged error fails the test
                completed = @max(completed, order[@intFromPtr(e.?)]);
                return 0;
            }

            fn pending(e: cuda.abi.Event) bool {
                return order[@intFromPtr(e.?)] > completed;
            }

            fn destroy(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                return 0;
            }

            fn elapsed(out: *f32, start: cuda.abi.Event, end: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                note('e', @intFromPtr(end.?));
                if (fail_all or fail_start == @intFromPtr(start.?) or pending(start) or pending(end)) return cuda.abi.error_not_ready;
                out.* = @floatFromInt(@intFromPtr(end.?) - @intFromPtr(start.?));
                return 0;
            }
        };

        fn driver() cuda.Driver {
            var d: cuda.Driver = undefined;
            d.api.cuEventCreate = Fake.create;
            d.api.cuEventRecord = Fake.record;
            d.api.cuEventDestroy_v2 = Fake.destroy;
            d.api.cuEventElapsedTime = Fake.elapsed;
            d.api.cuEventSynchronize = Fake.sync;
            return d;
        }

        fn streamOf(d: *const cuda.Driver) cuda.Stream {
            return .{ .d = d, .handle = null };
        }

        test "round profiler: the parts add up to the time measured, and each part's share of it" {
            var t: prof.Times = .{};
            try std.testing.expectEqual(@as(u64, 0), t.total());
            try std.testing.expectEqual(@as(f64, 0), t.share(.attn));
            t.add(.attn, 500);
            t.add(.moe, 300);
            t.add(.attn, 200);
            try std.testing.expectEqual(@as(u64, 1000), t.total());
            try std.testing.expectEqual(@as(usize, 3), t.marks);
            try std.testing.expectEqual(@as(u64, 700), t.us[@backingInt(prof.Part.attn)]);
            try std.testing.expectEqual(@as(f64, 0.7), t.share(.attn));
            var shares: f64 = 0;
            for (std.enums.values(prof.Part)) |p| shares += t.share(p);
            try std.testing.expectApproxEqAbs(@as(f64, 1), shares, 1e-9);
        }

        test "round profiler: a round's five parts are one millisecond each, and the totals carry every round" {
            var d = driver();
            var p = try prof.Prof.init(&d, streamOf(&d));
            for (0..2) |round| {
                p.begin();
                p.mark(.input);
                p.mark(.attn);
                p.mark(.readout);
                p.mark(.moe);
                p.finish(.head, 5, 6.5);
                try std.testing.expectEqual(round + 1, p.rounds);
                try std.testing.expectEqual(@as(usize, 5), p.round.marks);
                try std.testing.expectEqual(@as(u64, 5000), p.round.total());
                for (p.round.us) |us| try std.testing.expectEqual(@as(u64, 1000), us);
            }
            try std.testing.expectEqual(@as(u64, 10000), p.total.total());
            try std.testing.expect(p.report());
        }

        test "round profiler: a round with no marks prints nothing, and a finish without a begin records nothing" {
            var d = driver();
            var p: prof.Prof = .{ .d = &d, .stream = streamOf(&d) };
            p.finish(.head, 1, 1.0);
            try std.testing.expectEqual(@as(usize, 0), p.rounds);
            try std.testing.expect(!p.report());
        }

        test "round profiler: a round of dropped elapsed events remains reportable" {
            var d = driver();
            var p = try prof.Prof.init(&d, streamOf(&d));
            defer p.deinit();
            Fake.fail_all = true;
            defer Fake.fail_all = false;
            p.begin();
            p.mark(.input);
            p.finish(.head, 5, 6.5);
            try std.testing.expectEqual(@as(usize, 1), p.rounds);
            try std.testing.expectEqual(@as(usize, 0), p.round.marks);
            try std.testing.expectEqual(@as(u64, 0), p.round.total());
            try std.testing.expect(p.report());
        }

        test "round profiler: a dropped segment is counted without losing successful times or later rounds" {
            var d = driver();
            var p = try prof.Prof.init(&d, streamOf(&d));
            defer p.deinit();
            p.begin();
            p.mark(.input);
            p.mark(.attn);
            Fake.fail_start = @intFromPtr(p.ev[1].handle.?);
            defer Fake.fail_start = null;
            p.finish(.head, 5, 6.5);
            try std.testing.expectEqual(@as(usize, 2), p.round.marks);
            try std.testing.expectEqual(@as(usize, 1), p.round.dropped);
            try std.testing.expectEqual(@as(u64, 2000), p.round.total());
            Fake.fail_start = null;
            p.begin();
            p.finish(.head, 1, 1.5);
            try std.testing.expectEqual(@as(usize, 0), p.round.dropped);
            try std.testing.expectEqual(@as(usize, 3), p.total.marks);
            try std.testing.expectEqual(@as(usize, 1), p.total.dropped);
            try std.testing.expectEqual(@as(u64, 3000), p.total.total());
            try std.testing.expectEqual(@as(usize, 2), p.rounds);
        }

        test "round profiler: finish waits on its closing event before the first elapsed query" {
            var d = driver();
            var p = try prof.Prof.init(&d, streamOf(&d));
            defer p.deinit();
            p.begin();
            p.mark(.input);
            p.mark(.attn);
            Fake.logged = 0;
            p.finish(.head, 5, 6.5);
            try std.testing.expectEqual(@as(usize, 0), p.round.dropped);
            try std.testing.expectEqual(@as(u64, 3000), p.round.total());
            const closing = @intFromPtr(p.ev[3].handle.?);
            try std.testing.expect(Fake.logged >= 3 and Fake.logged <= Fake.log.len);
            try std.testing.expect(Fake.log[0].op == 'r' and Fake.log[0].event == closing);
            try std.testing.expect(Fake.log[1].op == 's' and Fake.log[1].event == closing);
            for (Fake.log[2..Fake.logged]) |c| try std.testing.expectEqual(@as(u8, 'e'), c.op);
        }

        test "round profiler: a failed wait drops the closing segment and keeps the times the drained stream completed" {
            var d = driver();
            var p = try prof.Prof.init(&d, streamOf(&d));
            defer p.deinit();
            p.begin();
            p.mark(.input);
            p.mark(.attn);
            try p.ev[2].synchronize(); // the caller drains the stream before finish
            Fake.fail_sync = true;
            defer Fake.fail_sync = false;
            Fake.logged = 0;
            p.finish(.head, 5, 6.5);
            try std.testing.expectEqual(@as(usize, 2), p.round.marks);
            try std.testing.expectEqual(@as(usize, 1), p.round.dropped);
            try std.testing.expectEqual(@as(u64, 2000), p.round.total());
            const closing = @intFromPtr(p.ev[3].handle.?);
            for (Fake.log[0..Fake.logged]) |c| try std.testing.expect(!(c.op == 'e' and c.event == closing));
        }

        const Ownership = struct {
            var calls: usize = 0;
            var fail: ?usize = null;
            var releases: [prof.max_marks]usize = @splat(0);
            var invalid: usize = 0;

            fn reset(at: ?usize) void {
                calls = 0;
                fail = at;
                releases = @splat(0);
                invalid = 0;
            }

            fn create(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
                calls += 1;
                if (fail == calls) return cuda.abi.error_not_ready;
                out.* = @ptrFromInt(calls);
                return 0;
            }

            fn destroy(handle: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                const id = @intFromPtr(handle);
                if (id == 0 or id > releases.len or id > calls or fail == id) {
                    invalid += 1;
                } else releases[id - 1] += 1;
                return 0;
            }

            fn driverOf() cuda.Driver {
                var d = driver();
                d.api.cuEventCreate = create;
                d.api.cuEventDestroy_v2 = destroy;
                return d;
            }
        };

        fn failedCreation(at: usize) !void {
            Ownership.reset(at);
            var d = Ownership.driverOf();
            try std.testing.expectError(error.NotReady, prof.Prof.init(&d, streamOf(&d)));
            try std.testing.expectEqual(at, Ownership.calls);
            for (Ownership.releases, 1..) |count, id| try std.testing.expectEqual(@as(usize, @intFromBool(id < at)), count);
            try std.testing.expectEqual(@as(usize, 0), Ownership.invalid);
        }

        test "round profiler: first creation failure owns no events" {
            try failedCreation(1);
        }

        test "round profiler: third creation failure releases the two owned events once" {
            try failedCreation(3);
        }

        test "round profiler: last creation failure releases the entire owned prefix once" {
            try failedCreation(prof.max_marks);
        }

        test "round profiler: successful creation retains all events until normal deinit" {
            Ownership.reset(null);
            var d = Ownership.driverOf();
            var p = try prof.Prof.init(&d, streamOf(&d));
            try std.testing.expectEqual(@as(usize, prof.max_marks), Ownership.calls);
            for (Ownership.releases) |count| try std.testing.expectEqual(@as(usize, 0), count);
            p.deinit();
            for (Ownership.releases) |count| try std.testing.expectEqual(@as(usize, 1), count);
            try std.testing.expectEqual(@as(usize, 0), Ownership.invalid);
        }
    };
}
