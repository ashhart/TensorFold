const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Multi-rank (TP=2 or TP=4) NCCL owner; nonblocking init and collectives observe peers and deadlines.
        const std = @import("std");
        const cuda = @import("cuda");
        const wire = @import("cuda_rank_wire.zig");
        const nccl = cuda.nccl;

        const Advanced = struct {
            ncclCommInitRankConfig: *const fn (*nccl.Comm, c_int, nccl.UniqueId, c_int, *nccl.Config) callconv(.c) nccl.Result,
            ncclCommAbort: *const fn (nccl.Comm) callconv(.c) nccl.Result,
            ncclCommGetAsyncError: *const fn (nccl.Comm, *nccl.Result) callconv(.c) nccl.Result,
            ncclReduceScatter: @FieldType(nccl.Api, "ncclAllReduce"),
        };

        pub const Collective = struct {
            lib: nccl.Library,
            api: Advanced,
            comm: nccl.Comm = null,
            link: wire.Link,
            extra_links: [wire.max_peers - 1]wire.Link = @splat(wire.Link.invalid),
            extra_count: usize = 0,
            timeout_ms: u64,
            rank: usize = 0,
            world: usize = 2,
            failed: bool = false,
            round_graph: ?*@import("cuda_round_graph.zig").NS(S).Cache = null,
            roce: ?*cuda.roce.Gather = null,
            p2p: ?*cuda.p2p_collective.Group = null,

            /// `link` has completed the two-rank handshake; it stays owned by the caller.
            pub fn init(link: wire.Link, rank: usize, timeout_ms: u64) !Collective {
                return initWorld(wire.Peers.single(link), 2, rank, timeout_ms);
            }

            /// Multi-rank (TP=2 or TP=4) NCCL initialization over authenticated peer links owned by the caller.
            pub fn initWorld(peers: wire.Peers, world: usize, rank: usize, timeout_ms: u64) !Collective {
                if ((world != 2 and world != 4) or rank >= world or timeout_ms == 0) return error.BadRank;
                const want_links: usize = if (rank == 0) world - 1 else 1;
                if (peers.len != want_links) return error.BadRank;
                var c: Collective = .{
                    .lib = try nccl.Library.open(),
                    .api = undefined,
                    .link = peers.fds[0],
                    .extra_count = want_links - 1,
                    .timeout_ms = timeout_ms,
                    .rank = rank,
                    .world = world,
                };
                for (0..c.extra_count) |i| c.extra_links[i] = peers.fds[i + 1];
                errdefer c.lib.close();
                try c.lib.requireSupportedVersion();
                const info = @typeInfo(Advanced).@"struct";
                inline for (info.field_names, info.field_types) |name, T| @field(c.api, name) = c.lib.lib.lookup(T, name) orelse return error.MissingSymbol;
                var diag = cuda.p2p_report.begin(rank, world);
                defer diag.end();
                var id: nccl.UniqueId = undefined;
                const until = wire.deadline(timeout_ms);
                if (rank == 0) {
                    try c.lib.check(c.lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
                    for (peers.slice()) |l| try l.send(std.mem.asBytes(&id), until);
                } else try peers.leader().receive(std.mem.asBytes(&id), until);
                var config: nccl.Config = .{};
                errdefer c.abort();
                try c.submitted(c.api.ncclCommInitRankConfig(&c.comm, @intCast(world), id, @intCast(rank), &config));
                try c.wait(null, until);
                cuda.p2p_report.afterInit(&diag, .{ .lib = &c.lib, .comm = c.comm }); // no driver here: no probe
                return c;
            }

            fn checkPeers(c: *const Collective) !void {
                try c.link.checkPeer();
                for (c.extra_links[0..c.extra_count]) |l| try l.checkPeer();
            }

            pub fn abort(c: *Collective) void {
                c.failed = true;
                if (c.round_graph) |graph| {
                    c.round_graph = null;
                    graph.clear();
                }
                if (c.p2p) |p| p.abort();
                if (c.comm) |comm| {
                    _ = c.api.ncclCommAbort(comm);
                    c.comm = null;
                }
            }

            pub fn deinit(c: *Collective) void {
                // Abort is local and also releases an idle communicator if its peer exited first.
                c.abort();
                if (c.roce) |g| {
                    c.roce = null;
                    g.deinit();
                }
                if (c.p2p) |p| {
                    c.p2p = null;
                    p.deinit();
                }
                c.lib.close();
            }

            fn submitted(c: *Collective, result: nccl.Result) !void {
                if (result == 0 or result == 7) return;
                return c.lib.check(result, "NCCL nonblocking operation");
            }

            fn wait(c: *Collective, stream: ?cuda.Stream, until: u64) !void {
                errdefer c.abort();
                while (true) {
                    try c.checkPeers();
                    if (wire.now() >= until) return error.RankTimeout;
                    var state: nccl.Result = 0;
                    try c.lib.check(c.api.ncclCommGetAsyncError(c.comm, &state), "ncclCommGetAsyncError");
                    if (state != 0 and state != 7) return c.lib.check(state, "NCCL asynchronous operation");
                    if (state == 0) {
                        if (stream) |s| {
                            if (try s.done()) return;
                        } else return;
                    }
                    wire.pause();
                }
            }

            /// Wait at a host-visible boundary while retaining peer, asynchronous-error and timeout checks.
            pub fn finish(c: *Collective, stream: cuda.Stream) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                try c.wait(stream, wire.deadline(c.timeout_ms));
                if (c.roce) |g| g.check() catch |e| {
                    c.abort();
                    return e;
                };
                if (c.p2p) |p| p.check() catch |e| {
                    c.abort();
                    return e;
                };
            }

            /// Small gathers and FP32 sums up to `max_bytes` use direct RoCE writes when every rank reaches its peer.
            pub fn openRoce(c: *Collective, gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, max_bytes: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (c.roce != null or try cuda.peer_fabric_policy.forceHost()) return;
                c.roce = try cuda.roce.Gather.initOver(gpa, io, d, c, stream, cuda.roce.wanted(c.world), max_bytes);
                if (c.roce) |r| try cuda.peer_fabric_roce.verify(d, &c.lib, c.comm, c.rank, c.world, r);
            }

            /// Whether Volta direct CUDA IPC P2P is eligible to open on this collective.
            pub fn p2pAllowed(sm: u32, has_roce: bool, has_p2p: bool, force_host: bool) bool {
                return sm == 70 and !has_roce and !has_p2p and !force_host;
            }

            /// Small gathers and FP32 sums use Volta (sm_70) CUDA IPC P2P when RoCE is off and peers open cleanly.
            pub fn openP2p(c: *Collective, gpa: std.mem.Allocator, d: *const cuda.Driver, sm: u32, stream: cuda.Stream, max_bytes: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (!p2pAllowed(sm, c.roce != null, c.p2p != null, try cuda.peer_fabric_policy.forceHost())) return;
                c.p2p = try cuda.p2p_collective.Group.initOver(gpa, d, sm, c, stream, max_bytes, c.timeout_ms);
            }

            /// Direct NCCL FP32 all-gather used by startup qualification probes to compare against P2P.
            pub fn ncclGatherF32(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(local, out, count, .f32, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
                try c.finish(stream);
            }

            /// Direct NCCL FP32 all-reduce sum used by startup qualification probes to compare against P2P.
            pub fn ncclSumF32(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllReduce(values, values, count, .f32, .sum, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
                try c.finish(stream);
            }

            /// Host-value all-gather over the nonblocking NCCL communicator (used by RoCE QP metadata exchange).
            pub fn gatherHost(c: *Collective, comptime T: type, d: *const cuda.Driver, stream: cuda.Stream, mine: T, out: []T) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (out.len != c.world) return error.BadRank;
                const size = @sizeOf(T);
                var dev = try cuda.DeviceBuffer.alloc(d, size * out.len);
                defer dev.free();
                errdefer c.abort();
                try dev.uploadAsync(c.rank * size, std.mem.asBytes(&mine), stream.handle);
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(dev.ptr + c.rank * size, dev.ptr, size, .u8, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
                try c.finish(stream);
                try dev.download(0, std.mem.sliceAsBytes(out));
            }

            pub fn benchmarkShape(c: *Collective) !nccl.Shape {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                const actual = try c.lib.shape(c.comm);
                if (actual.world != c.world) return error.BadRank;
                return actual;
            }

            pub fn benchmarkGather(c: *Collective, comptime T: type, d: *const cuda.Driver, stream: cuda.Stream, mine: T, out: []T) !void {
                const shape = try c.benchmarkShape();
                if (out.len != shape.world or mine.rank != shape.rank) return error.BadRank;
                const size = @sizeOf(T);
                var dev = try cuda.DeviceBuffer.alloc(d, size * out.len);
                defer dev.free();
                errdefer c.abort();
                try dev.uploadAsync(shape.rank * size, std.mem.asBytes(&mine), stream.handle);
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(dev.ptr + shape.rank * size, dev.ptr, size, .u8, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
                try c.finish(stream);
                try dev.download(0, std.mem.sliceAsBytes(out));
            }

            /// BF16 rank blocks are concatenated without an arithmetic reduction.
            pub fn gather(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
                return c.gatherType(stream, local, out, count, .bf16);
            }

            /// FP32 rank blocks are concatenated without rounding or reduction.
            pub fn gatherF32(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
                return c.gatherType(stream, local, out, count, .f32);
            }

            fn gatherType(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize, dtype: nccl.DataType) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                if (c.roce) |g| {
                    const elem: usize = if (dtype == .bf16) 2 else 4;
                    const bytes = count * elem;
                    if (g.fits(bytes) and local % 16 == 0 and out % 16 == 0) {
                        errdefer c.abort();
                        try g.gather(stream.handle, local, out, bytes);
                        return;
                    }
                }
                if (c.p2p) |p| {
                    const elem: usize = if (dtype == .bf16) 2 else 4;
                    const bytes = count * elem;
                    if (p.fits(bytes) and local % 16 == 0 and out % 16 == 0) {
                        errdefer c.abort();
                        try p.gather(stream, local, out, bytes);
                        return;
                    }
                }
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllGather(local, out, count, dtype, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }

            pub fn broadcast(c: *Collective, stream: cuda.Stream, values: u64, bytes: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclBroadcast(values, values, bytes, .u8, 0, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }

            /// FP32 sum is enqueued on the compute stream; later kernels on that stream observe its result.
            pub fn sum(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                if (c.roce) |g| {
                    errdefer c.abort();
                    if (try g.sumF32(stream.handle, values, count * 4)) return;
                }
                if (c.p2p) |p| {
                    const bytes = count * 4;
                    if (p.fits(bytes) and values % 16 == 0) {
                        errdefer c.abort();
                        try p.sumF32(stream, values, bytes);
                        return;
                    }
                }
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.lib.api.ncclAllReduce(values, values, count, .f32, .sum, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }

            /// sum's FP32 sum of block `rank` of `values`, left in place: a reduce-scatter.
            pub fn sumBlock(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
                if (c.failed or c.comm == null) return error.RankDisconnected;
                if (count == 0) return;
                errdefer c.abort();
                try c.checkPeers();
                try c.submitted(c.api.ncclReduceScatter(values, values + c.rank * count * 4, count, .f32, .sum, c.comm, stream.handle));
                try c.wait(null, wire.deadline(c.timeout_ms));
            }
        };

        /// TF_ROCE_MAX_KB in KiB (default 4096): largest per-rank gather or FP32 sum carried by RoCE.
        pub fn roceBytes(text: ?[]const u8) !usize {
            const v = text orelse return 4096 << 10;
            const n = std.fmt.parseInt(usize, v, 10) catch return error.BadRoceCap;
            if (n == 0 or n > std.math.maxInt(u32) / 1024) return error.BadRoceCap;
            return std.math.mul(usize, n, 1024) catch return error.BadRoceCap;
        }

        test "flashnext TF_ROCE_MAX_KB parses default and valid KiB caps" {
            try std.testing.expectEqual(@as(usize, 4096 << 10), try roceBytes(null));
            try std.testing.expectEqual(@as(usize, 8192 << 10), try roceBytes("8192"));
            try std.testing.expectError(error.BadRoceCap, roceBytes("0"));
            try std.testing.expectError(error.BadRoceCap, roceBytes("bad"));
        }

        test "flashnext openP2p honors TF_CUDA_PEER_FORCE_HOST=1 and refuses invalid values" {
            const t = std.testing;
            const env = @import("sys").env;
            defer _ = env.unsetenv("TF_CUDA_PEER_FORCE_HOST");
            try t.expect(Collective.p2pAllowed(70, false, false, false));
            try t.expect(!Collective.p2pAllowed(70, false, false, true));
            try t.expect(!Collective.p2pAllowed(70, true, false, false));
            try t.expect(!Collective.p2pAllowed(70, false, true, false));
            for ([_]u32{ 80, 86, 89, 90, 120, 121 }) |sm| try t.expect(!Collective.p2pAllowed(sm, false, false, false));
            var c: Collective = .{
                .lib = undefined,
                .api = undefined,
                .comm = @ptrFromInt(0x1000),
                .link = wire.Link.invalid,
                .timeout_ms = 1000,
                .rank = 0,
                .world = 4,
            };
            const fake_driver: *const cuda.Driver = @ptrFromInt(@alignOf(cuda.Driver));
            const fake_stream: cuda.Stream = .{ .d = fake_driver, .handle = null };
            _ = env.setenv("TF_CUDA_PEER_FORCE_HOST", "1", 1);
            try c.openP2p(t.allocator, fake_driver, 70, fake_stream, cuda.p2p_collective.default_max_bytes);
            try t.expect(c.p2p == null);
            _ = env.setenv("TF_CUDA_PEER_FORCE_HOST", "bogus", 1);
            try t.expectError(error.InvalidEnvironment, c.openP2p(t.allocator, fake_driver, 70, fake_stream, cuda.p2p_collective.default_max_bytes));
        }
    };
}
