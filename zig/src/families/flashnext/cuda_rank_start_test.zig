const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The first collective waits for the peer's load past the collective's own bound; a closed peer ends the wait.
        const std = @import("std");
        const cuda = @import("cuda");
        const ranks = @import("cuda_rank_engine.zig").NS(S);
        const wire = @import("cuda_rank_wire.zig");
        const nccl = cuda.nccl;

        // The first collective's first call records when it came and is refused, so the test stops there.
        const Fake = struct {
            var entered: ?u64 = null;
            /// When set, the communicator answers its shape: two ranks, this one reported as `other_rank`.
            var other_rank: ?c_int = null;
            fn count(_: nccl.Comm, n: *c_int) callconv(.c) c_int {
                entered = wire.now();
                if (other_rank == null) return 1;
                n.* = 2;
                return 0;
            }
            fn userRank(_: nccl.Comm, r: *c_int) callconv(.c) c_int {
                r.* = other_rank.?;
                return 0;
            }
            fn abort(_: nccl.Comm) callconv(.c) c_int {
                return 0;
            }
        };

        /// The peer still loading: after `delay_ms` it sends its load-ready frame.
        const Peer = struct {
            fd: c_int,
            delay_ms: u64,
            leaves: bool,
            sent: u64 = 0,
            fn run(p: *Peer) void {
                const pause: std.c.timespec = .{ .sec = @intCast(p.delay_ms / 1000), .nsec = @intCast(p.delay_ms % 1000 * std.time.ns_per_ms) };
                _ = std.c.nanosleep(&pause, null);
                p.sent = wire.now();
                if (p.leaves) {
                    _ = std.c.shutdown(p.fd, std.posix.SHUT.RDWR);
                } else {
                    const link: wire.Link = .{ .fd = p.fd };
                    link.sendHeader(.{ .kind = .ready, .arg = 7 }, wire.deadline(1000)) catch {};
                }
            }
        };

        fn session(rank: usize, pair: *[2]c_int) !ranks.Session {
            if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, pair) != 0) return error.SocketPair;
            const nonblock: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
            for (pair) |fd| {
                const flags = std.c.fcntl(fd, std.c.F.GETFL);
                if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) return error.Nonblocking;
            }
            Fake.entered = null;
            var s: ranks.Session = .{ .gpa = std.testing.allocator, .rank = rank, .link = .{ .fd = pair[0] }, .collective = undefined };
            s.collective.failed = false;
            s.collective.round_graph = null;
            s.collective.roce = null;
            s.collective.world = 2;
            s.collective.extra_count = 0;
            s.collective.p2p = null;
            s.collective.comm = @ptrFromInt(0x1000);
            s.collective.link = .{ .fd = pair[0] };
            s.collective.timeout_ms = 50;
            s.collective.lib.api.ncclCommCount = Fake.count;
            s.collective.lib.api.ncclCommUserRank = Fake.userRank;
            s.collective.api.ncclCommAbort = Fake.abort;
            return s;
        }

        fn afterPeer(rank: usize, delay_ms: u64, leaves: bool) !struct { s: ranks.Session, peer: Peer, result: anyerror!void, waited: u64 } {
            var pair: [2]c_int = undefined;
            var s = try session(rank, &pair);
            defer for (pair) |fd| {
                _ = std.c.close(fd);
            };
            var peer: Peer = .{ .fd = pair[1], .delay_ms = delay_ms, .leaves = leaves };
            const thread = try std.Thread.spawn(.{}, Peer.run, .{&peer});
            var ctx: cuda.Context = undefined;
            var d: cuda.Driver = undefined;
            const started = wire.now();
            const result = s.afterLoad(std.testing.io, &ctx, .{ .d = &d, .handle = null });
            const waited = wire.now() - started;
            thread.join();
            return .{ .s = s, .peer = peer, .result = result, .waited = waited };
        }

        test "rank start: a peer loading past the collective's bound is awaited before the first collective" {
            for (0..2) |rank| {
                const run = try afterPeer(rank, 400, false);
                try std.testing.expectError(error.NcclFailed, run.result);
                try std.testing.expect(run.waited > 4 * run.s.collective.timeout_ms * std.time.ns_per_ms);
                try std.testing.expect(Fake.entered.? >= run.peer.sent);
            }
        }

        test "rank start: a peer that closes its link during the wait ends it at once, before any collective" {
            for (0..2) |rank| {
                const run = try afterPeer(rank, 100, true);
                try std.testing.expectError(error.RankDisconnected, run.result);
                try std.testing.expect(run.waited < 1100 * std.time.ns_per_ms);
                try std.testing.expect(Fake.entered == null);
                try std.testing.expect(run.s.stopped and run.s.collective.failed and run.s.collective.comm == null);
            }
        }

        test "rank start: a communicator reporting another rank is refused after the wait, before any fabric transfer" {
            defer Fake.other_rank = null;
            for (0..2) |rank| {
                Fake.other_rank = @intCast(1 - rank);
                const run = try afterPeer(rank, 100, false);
                try std.testing.expectError(error.BadRank, run.result);
                try std.testing.expect(Fake.entered.? >= run.peer.sent);
            }
            const engine = @embedFile("cuda_rank_engine.zig");
            const at = std.mem.indexOf(u8, engine, "pub fn afterLoad(") orelse return error.TestUnexpectedResult;
            var last = at;
            for ([_][]const u8{ "try s.room(", "try s.collective.benchmarkShape();", "if (comm.rank != s.rank) return error.BadRank;", "peer_fabric_nccl.verify(ctx.d, &s.collective.lib, s.collective.comm, comm.rank, comm.world);", "s.benchmark_group = try" }) |step| {
                last = std.mem.indexOfPos(u8, engine, last, step) orelse return error.TestUnexpectedResult;
            }
        }

        test "rank start: the loader's first collective waits for the peer's load, and a failed wait frees the engine" {
            const load = @embedFile("cuda_lanes_load.zig");
            try std.testing.expect(std.mem.indexOf(u8, load, "benchmark_group.") == null);
            const wait = std.mem.indexOf(u8, load, "try r.afterLoad(io, ctx, own.stream);") orelse return error.TestUnexpectedResult;
            const free = std.mem.indexOf(u8, load, "errdefer own.engine.deinit();") orelse return error.TestUnexpectedResult;
            try std.testing.expect(free < wait);
        }
    };
}
