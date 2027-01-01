const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The shared verify frame without ranks: round trips, every refusal, and two-phase window creation.
        const std = @import("std");
        const v = @import("cuda_rank_verify.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const t = std.testing;

        test "shared verify frame: one and 32 windows round trip in window order" {
            var raw: [v.max_bytes]u8 = undefined;
            const one = try v.encode(&.{7}, &.{&.{ 1, 2, 3 }}, 64, &raw);
            const f1 = try v.decode(one, 1, 64);
            var row: [mtp.max_rows]u32 = undefined;
            try t.expectEqual(@as(u64, 7), f1.ids[0]);
            try t.expectEqualSlices(u32, &.{ 1, 2, 3 }, f1.window(0, &row));
            var ids: [v.max_windows]u64 = undefined;
            var rows: [v.max_windows][2]u32 = undefined;
            var idss: [v.max_windows][]const u32 = undefined;
            for (0..v.max_windows) |w| {
                ids[w] = 100 + w;
                rows[w] = .{ @intCast(w), @intCast(wt.vocab - 1 - w) };
                idss[w] = &rows[w];
            }
            const all = try v.encode(&ids, &idss, 64, &raw);
            try t.expectEqual(@as(usize, 12 * 32 + 4 * 64), all.len);
            const f = try v.decode(all, v.max_windows, 64);
            for (0..v.max_windows) |w| {
                try t.expectEqual(ids[w], f.ids[w]);
                try t.expectEqualSlices(u32, &rows[w], f.window(w, &row));
            }
        }

        test "shared verify frame: refused before any state moves" {
            var raw: [v.max_bytes]u8 = undefined;
            const good = try v.encode(&.{ 1, 2 }, &.{ &.{5}, &.{ 6, 7 } }, 64, &raw);
            try t.expectError(error.BadRankFrame, v.decode(good, 0, 64));
            try t.expectError(error.BadRankFrame, v.decode(good, v.max_windows + 1, 64));
            try t.expectError(error.BadRankFrame, v.decode(good[0 .. good.len - 4], 2, 64));
            var long: [v.max_bytes]u8 = undefined;
            @memcpy(long[0..good.len], good);
            try t.expectError(error.BadRankFrame, v.decode(long[0 .. good.len + 4], 2, 64));
            // the total row bound: three windows of max_rows past a 64-row pass
            var wide: [mtp.max_rows]u32 = @splat(1);
            try t.expectError(error.BadRankFrame, v.encode(&.{ 1, 2, 3 }, &.{ &wide, &wide, &wide }, 64, &raw));
            try t.expectError(error.BadRankFrame, v.encode(&.{1}, &.{&.{}}, 64, &raw));
            var too_wide: [mtp.max_rows + 1]u32 = @splat(1);
            try t.expectError(error.BadRankFrame, v.encode(&.{1}, &.{&too_wide}, 1024, &raw));
            try t.expectError(error.DuplicateRankSequence, v.encode(&.{ 4, 4 }, &.{ &.{1}, &.{1} }, 64, &raw));
            try t.expectError(error.InvalidToken, v.encode(&.{1}, &.{&.{wt.vocab}}, 64, &raw));
            try t.expectError(error.BadRankFrame, v.encode(&.{0}, &.{&.{1}}, 64, &raw));
        }

        test "shared verify frame: ensure makes every missing window before any pointer is taken" {
            var map: std.AutoHashMapUnmanaged(u64, [64]u8) = .empty;
            defer map.deinit(t.allocator);
            var keys: [40]u64 = undefined;
            for (&keys, 0..) |*k, i| k.* = 1000 + i;
            const Make = struct {
                fn make(fail_at: usize, i: usize) ![64]u8 {
                    if (i == fail_at) return error.OutOfDeviceMemory;
                    return @splat(@intCast(i));
                }
            };
            try v.ensure(&map, t.allocator, &keys, @as(usize, std.math.maxInt(usize)), Make.make);
            var seen: [40]*[64]u8 = undefined;
            for (keys, 0..) |k, i| {
                seen[i] = map.getPtr(k).?;
                try t.expectEqual(@as(u8, @intCast(i)), seen[i][0]);
                for (seen[0..i]) |p| try t.expect(p != seen[i]);
            }
            // a failed make leaves its key absent and the four made before it in place
            var fresh: std.AutoHashMapUnmanaged(u64, [64]u8) = .empty;
            defer fresh.deinit(t.allocator);
            try t.expectError(error.OutOfDeviceMemory, v.ensure(&fresh, t.allocator, keys[0..8], @as(usize, 4), Make.make));
            try t.expectEqual(@as(u32, 4), fresh.count());
            try t.expect(fresh.get(keys[4]) == null);
            for (keys[0..4], 0..) |k, i| try t.expectEqual(@as(u8, @intCast(i)), fresh.get(k).?[0]);
        }

        test "shared verify frame: keep-batch framing uses verify_many shape, round trips, and refuses bad frames" {
            const ranks = @import("cuda_rank_engine.zig").NS(S);
            try ranks.shape(.{ .kind = .verify_many, .arg = 1, .bytes = 16 });
            try ranks.shape(.{ .kind = .verify_many, .arg = 4, .bytes = 64 });
            try ranks.shape(.{ .kind = .verify_many, .arg = v.max_windows, .bytes = v.max_keep_bytes });
            try t.expect(v.max_keep_bytes <= v.max_bytes);
            var raw: [v.max_bytes]u8 = undefined;
            for ([_]usize{ 1, 2, 3, 4, v.max_windows }) |count| {
                var ids: [v.max_windows]u64 = undefined;
                var keeps: [v.max_windows]usize = undefined;
                for (0..count) |w| {
                    ids[w] = 50 + w;
                    keeps[w] = 1 + (w % mtp.max_rows);
                }
                const bytes = try v.encodeKeep(ids[0..count], keeps[0..count], &raw);
                try t.expectEqual(16 * count, bytes.len);
                try t.expect(v.isKeepPayload(bytes, count));
                try t.expectError(error.BadRankFrame, v.decode(bytes, count, 64));
                const f = try v.decodeKeep(bytes, count);
                try t.expectEqual(count, f.count);
                for (0..count) |w| {
                    try t.expectEqual(ids[w], f.ids[w]);
                    try t.expectEqual(@as(u32, @intCast(keeps[w])), f.keeps[w]);
                }
            }
            const verify_bytes = try v.encode(&.{ 7, 8 }, &.{ &.{5}, &.{6} }, 64, &raw);
            try t.expect(!v.isKeepPayload(verify_bytes, 2));
            const good = try v.encodeKeep(&.{ 7, 8 }, &.{ 2, 5 }, &raw);
            // Mixed sentinel (rows == 0 on window 0, rows == 1 on window 1) is neither keep nor verify
            var mixed: [32]u8 = undefined;
            @memcpy(&mixed, good);
            std.mem.writeInt(u32, mixed[20..24], 1, .little);
            try t.expect(!v.isKeepPayload(&mixed, 2));
            try t.expectError(error.BadRankFrame, v.decode(&mixed, 2, 64));
            try t.expectError(error.BadRankFrame, v.decodeKeep(&mixed, 2));
            try t.expectError(error.BadRankFrame, v.decodeKeep(good, 0));
            try t.expectError(error.BadRankFrame, v.decodeKeep(good, 1));
            try t.expectError(error.BadRankFrame, v.decodeKeep(good[0..28], 2));
            try t.expectError(error.BadRankFrame, v.encodeKeep(&.{ 0, 8 }, &.{ 2, 5 }, &raw));
            try t.expectError(error.BadRankFrame, v.encodeKeep(&.{ 7, 8 }, &.{ 0, 5 }, &raw));
            try t.expectError(error.BadRankFrame, v.encodeKeep(&.{ 7, 8 }, &.{ mtp.max_rows + 1, 5 }, &raw));
            try t.expectError(error.DuplicateRankSequence, v.encodeKeep(&.{ 9, 9 }, &.{ 1, 2 }, &raw));
            try t.expectError(error.BadRankFrame, v.encodeKeep(&.{ 7, 8 }, &.{1}, &raw));
            try t.expectError(error.BadRankFrame, v.encodeKeep(&.{ 7, 8 }, &.{ 1, 2 }, raw[0..16]));
        }

        test "shared verify frame: ensure leaves zero leaks across every host allocation failure" {
            const Ctx = struct {
                fn run(a: std.mem.Allocator) !void {
                    var map: std.AutoHashMapUnmanaged(u64, []u8) = .empty;
                    defer {
                        var it = map.valueIterator();
                        while (it.next()) |buf| a.free(buf.*);
                        map.deinit(a);
                    }
                    const Make = struct {
                        gpa: std.mem.Allocator,
                        fn make(ctx: @This(), i: usize) ![]u8 {
                            const b = try ctx.gpa.alloc(u8, 16 + i);
                            @memset(b, @intCast(i));
                            return b;
                        }
                    };
                    const keys = [_]u64{ 101, 102, 103, 104 };
                    try v.ensure(&map, a, &keys, Make{ .gpa = a }, Make.make);
                    for (keys, 0..) |k, i| try t.expectEqual(@as(usize, 16 + i), map.get(k).?.len);
                }
            };
            try t.checkAllAllocationFailures(t.allocator, Ctx.run, .{});
        }

        pub const KeepRig = struct {
            pub const Tri = @import("cuda_launch.zig").Tri;
            pub const cuda = @import("cuda");
            pub const prompt = @import("cuda_prompt.zig").NS(S);
            pub const ranks = @import("cuda_rank_engine.zig").NS(S);
            pub const batch = @import("cuda_batch.zig").NS(S);
            pub const wire = @import("cuda_rank_wire.zig");
            pub const env = @import("sys").env;
            const Atomic = std.atomic.Value(usize);
            pub threadlocal var rank: usize = 0;
            pub var launches: [2]Atomic = .{ .init(0), .init(0) };
            pub var copies: [2]Atomic = .{ .init(0), .init(0) };
            pub var syncs: [2]Atomic = .{ .init(0), .init(0) };
            pub var graph_clears: [2]Atomic = .{ .init(0), .init(0) };
            pub fn reset() void {
                launches = .{ .init(0), .init(0) };
                copies = .{ .init(0), .init(0) };
                syncs = .{ .init(0), .init(0) };
                graph_clears = .{ .init(0), .init(0) };
            }
            fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
                _ = launches[rank].fetchAdd(1, .monotonic);
                return 0;
            }
            fn copy(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                _ = copies[rank].fetchAdd(1, .monotonic);
                return 0;
            }
            fn query(_: cuda.abi.Stream) callconv(.c) c_int {
                _ = syncs[rank].fetchAdd(1, .monotonic);
                return 0;
            }
            fn destroyExec(_: cuda.abi.GraphExec) callconv(.c) cuda.abi.Result {
                _ = graph_clears[rank].fetchAdd(1, .monotonic);
                return 0;
            }
            fn asyncErr(_: cuda.nccl.Comm, state: *c_int) callconv(.c) c_int {
                state.* = 0;
                return 0;
            }
            fn abort(_: cuda.nccl.Comm) callconv(.c) c_int {
                return 0;
            }
            pub fn driver() cuda.Driver {
                var d: cuda.Driver = undefined;
                d.api.cuLaunchKernel = launch;
                d.api.cuMemcpyDtoDAsync_v2 = copy;
                d.api.cuStreamQuery = query;
                d.api.cuStreamSynchronize = query;
                d.api.cuGraphExecDestroy = destroyExec;
                return d;
            }
            pub fn initEngine(e: *prompt.Engine, d: *cuda.Driver, st: *cuda.Stream) void {
                e.* = undefined;
                e.gpa = t.allocator;
                e.driver = d;
                e.stream = st;
                e.chunk = 64;
                e.heads = .half;
                e.n_layers = 4;
                e.round_graph = .{ .exec = .{ .d = d, .handle = @ptrFromInt(0x9) } };
                e.graphs = .{};
                var bs: batch.Scratch = undefined;
                bs.gq = 0x1000;
                bs.gk = 0x2000;
                bs.gv = 0x3000;
                bs.ggb = 0x4000;
                bs.ys = 0x5000;
                e.batch_s = bs;
                e.batch_k = undefined;
                e.batch_k.pdl = false;
                const f: cuda.Function = .{ .d = d, .handle = @ptrFromInt(1) };
                e.batch_k.shift = f;
                e.batch_k.gdn_h8 = .{ .front = f, .chain = f, .chain_to = f, .chain_tpr = f, .fused = f, .norm = f };
                for (e.layers[0..4], 0..) |*lw, i| {
                    lw.* = undefined;
                    lw.linear = wt.linearLayer(i);
                    lw.heads = .half;
                    lw.cw.ptr = 0x6000;
                    lw.a_log.ptr = 0x7000;
                    lw.dt.ptr = 0x8000;
                }
            }
            pub fn initSession(s: *ranks.Session, e: *prompt.Engine, link: wire.Link, rk: usize) void {
                s.* = .{ .gpa = t.allocator, .rank = rk, .link = link, .collective = undefined, .engine = e, .drafting = true };
                s.collective.failed = false;
                s.collective.round_graph = null;
                s.collective.roce = null;
                s.collective.world = 2;
                s.collective.extra_count = 0;
                s.collective.p2p = null;
                s.collective.comm = @ptrFromInt(rk + 1);
                s.collective.link = s.link;
                s.collective.timeout_ms = 2000;
                s.collective.api.ncclCommGetAsyncError = asyncErr;
                s.collective.api.ncclCommAbort = abort;
            }
            const Snap = struct { fed: usize, hist: [2]i64, rows: usize, open: bool, state0: u64, spare0: u64 };
            const Run = struct { snaps: [2][4]Snap, cmds: u64, syncs: [2]usize, launches: [2]usize, graph_clears: [2]usize };
            pub fn makeSeq(d: *cuda.Driver, st: cuda.Stream, conv: []cuda.DeviceBuffer, state: []cuda.DeviceBuffer, id: u64, fed0: usize, rows: usize, hist0: [2]i64, base: u64) prompt.Seq {
                for (conv, 0..) |*b, i| b.* = .{ .d = d, .ptr = base + i * 0x100, .len = 64, .borrowed = true };
                for (state, 0..) |*b, i| b.* = .{ .d = d, .ptr = base + 0x10000 + i * 0x100, .len = 64, .borrowed = true };
                var q: prompt.Seq = undefined;
                q.stream = st;
                q.media = null;
                q.rank_id = id;
                q.heads = .half;
                q.conv = conv;
                q.state = state;
                q.kc = &.{};
                q.vc = &.{};
                q.ikc = &.{};
                q.pooled = &.{};
                q.paged = null;
                q.carved = .{};
                q.tail = .{ .d = d, .ptr = base + 0x20000, .len = 64, .borrowed = true };
                q.history = hist0;
                q.fed = fed0 + rows;
                q.logits = &.{};
                q.cap = 256;
                q.untaught = false;
                return q;
            }
            pub fn makeDraft(d: *cuda.Driver, st: cuda.Stream, fed0: usize, rows: usize, open: bool, hist0: [2]i64, ids: []const u32, base: u64) mtp.Draft {
                var dr: mtp.Draft = undefined;
                dr.stream = st;
                dr.gpa = t.allocator;
                dr.layout = mtp.Draft.Layout.of(.half);
                dr.saved = .{ .d = d, .ptr = base + 0x30000, .len = 64, .borrowed = true };
                var spare: [S.linear_n]cuda.DeviceBuffer = undefined;
                for (&spare, 0..) |*b, i| b.* = .{ .d = d, .ptr = base + 0x40000 + i * 0x100, .len = 64, .borrowed = true };
                dr.spare = spare;
                dr.keep = .{};
                for (&dr.keep.layers, 0..) |*lk, layer| if (wt.linearLayer(layer)) {
                    const li = wt.linearIndex(layer);
                    lk.hist = base + 0x50000 + li * 0x100;
                    lk.proj = base + 0x60000 + li * 0x100;
                    lk.state_out = dr.spare.?[li].ptr;
                };
                dr.open = open;
                dr.log = null;
                dr.log_first = 0;
                dr.pending = 0;
                dr.loop = null;
                dr.history = hist0;
                dr.fed0 = fed0;
                dr.rows = rows;
                @memcpy(dr.ids[0..rows], ids[0..rows]);
                return dr;
            }
            pub fn openPair() ![2]c_int {
                var pair: [2]c_int = undefined;
                const sp_rc = std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair);
                if (sp_rc != 0) {
                    const e = std.posix.errno(sp_rc);
                    return if (e == .PERM or e == .ACCES) error.SkipZigTest else error.SocketPair;
                }
                errdefer for (pair) |fd| {
                    _ = std.c.close(fd);
                };
                const nb: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
                for (pair) |fd| _ = std.c.fcntl(fd, std.c.F.SETFL, std.c.fcntl(fd, std.c.F.GETFL) | nb);
                // Probe one byte pre-spawn so Unix-socket EPERM sandboxes skip without starting peer threads.
                var probe = [1]u8{0x5a};
                const wr_rc = std.c.send(pair[0], &probe, 1, 0);
                if (wr_rc != 1) {
                    const e = std.posix.errno(wr_rc);
                    return if (e == .PERM or e == .ACCES) error.SkipZigTest else error.SocketPair;
                }
                var got = [1]u8{0};
                const rd_rc = std.c.recv(pair[1], &got, 1, 0);
                if (rd_rc != 1) {
                    const e = std.posix.errno(rd_rc);
                    return if (e == .PERM or e == .ACCES) error.SkipZigTest else error.SocketPair;
                }
                if (got[0] != 0x5a) return error.SocketPair;
                return pair;
            }
            fn runCase(n: usize, win_rows: []const usize, keeps: []const usize, batched: bool, mismatch_peer: bool) !Run {
                _ = env.setenv("TF_FLASHNEXT_WINDOW_GRAPH", "0", 1);
                defer _ = env.unsetenv("TF_FLASHNEXT_WINDOW_GRAPH");
                reset();
                const pair = try openPair();
                defer for (pair) |fd| {
                    _ = std.c.close(fd);
                };
                var drvs = [_]cuda.Driver{ driver(), driver() };
                var sts = [_]cuda.Stream{ .{ .d = &drvs[0], .handle = null }, .{ .d = &drvs[1], .handle = null } };
                var engs: [2]prompt.Engine = undefined;
                for (&engs, &drvs, &sts) |*e, *d, *st| initEngine(e, d, st);
                var sess: [2]ranks.Session = undefined;
                for (&sess, &engs, pair, 0..) |*s, *e, fd, rk| initSession(s, e, .{ .fd = fd }, rk);
                var conv0: [4][wt.linear_n]cuda.DeviceBuffer = undefined;
                var state0: [4][wt.linear_n]cuda.DeviceBuffer = undefined;
                var conv1: [4][wt.linear_n]cuda.DeviceBuffer = undefined;
                var state1: [4][wt.linear_n]cuda.DeviceBuffer = undefined;
                var seq0: [4]prompt.Seq = undefined;
                var seq1: [4]prompt.Seq = undefined;
                var dr0: [4]mtp.Draft = undefined;
                var seq0_ptrs: [4]*prompt.Seq = undefined;
                var dr0_ptrs: [4]*mtp.Draft = undefined;
                defer {
                    sess[1].seqs.deinit(t.allocator);
                    sess[1].windows.deinit(t.allocator);
                }
                for (0..n) |i| {
                    const id: u64 = 10 + i;
                    const fed0: usize = 30 + i * 17;
                    const rows = win_rows[i];
                    const open = rows > 1;
                    const hist0 = [2]i64{ @intCast(100 + i), @intCast(200 + i) };
                    const toks = [_]u32{ @intCast(10 + i), @intCast(20 + i), @intCast(30 + i), @intCast(40 + i), @intCast(50 + i), @intCast(60 + i) };
                    const base = 0x100000 + i * 0x100000;
                    seq0[i] = makeSeq(&drvs[0], sts[0], &conv0[i], &state0[i], id, fed0, rows, hist0, base);
                    seq1[i] = makeSeq(&drvs[1], sts[1], &conv1[i], &state1[i], id, fed0, rows, hist0, base);
                    dr0[i] = makeDraft(&drvs[0], sts[0], fed0, rows, open, hist0, &toks, base);
                    var dr1 = makeDraft(&drvs[1], sts[1], fed0, rows, open, hist0, &toks, base);
                    if (mismatch_peer and i == n - 1) dr1.rows = 1;
                    try sess[1].seqs.put(t.allocator, id, &seq1[i]);
                    try sess[1].windows.put(t.allocator, id, dr1);
                    seq0_ptrs[i] = &seq0[i];
                    dr0_ptrs[i] = &dr0[i];
                }
                const Peer = struct {
                    s: *ranks.Session,
                    tri: Tri,
                    err: ?anyerror = null,
                    fn go(p: *@This()) void {
                        rank = 1;
                        p.s.follow(Tri, p.tri, 0) catch |e| {
                            p.err = e;
                        };
                    }
                };
                var peer: Peer = .{ .s = &sess[1], .tri = .{ .s = sts[1] } };
                const th = try std.Thread.spawn(.{}, Peer.go, .{&peer});
                var peer_joined = false;
                defer if (!peer_joined) {
                    sess[0].poison();
                    th.join();
                };
                rank = 0;
                const tri0: Tri = .{ .s = sts[0] };
                const res = if (batched)
                    v.keepMany(&sess[0], Tri, tri0, seq0_ptrs[0..n], dr0_ptrs[0..n], keeps[0..n])
                else blk: {
                    for (0..n) |i| sess[0].keep(Tri, tri0, seq0_ptrs[i], dr0_ptrs[i], keeps[i]) catch |e| break :blk e;
                    break :blk {};
                };
                const cmds = sess[0].next - 1;
                // Follow-up keep calls on already-settled windows must send zero RPCs, syncs, or graph clears
                if (res) |_| {
                    const sync0_before = syncs[0].load(.monotonic);
                    const clears0_before = graph_clears[0].load(.monotonic);
                    engs[0].round_graph.exec = .{ .d = &drvs[0], .handle = @ptrFromInt(0x9) };
                    if (batched) try v.keepMany(&sess[0], Tri, tri0, seq0_ptrs[0..n], dr0_ptrs[0..n], keeps[0..n]);
                    for (0..n) |i| try sess[0].keep(Tri, tri0, seq0_ptrs[i], dr0_ptrs[i], keeps[i]);
                    try t.expectEqual(cmds, sess[0].next - 1);
                    try t.expectEqual(sync0_before, syncs[0].load(.monotonic));
                    try t.expectEqual(clears0_before, graph_clears[0].load(.monotonic));
                    try t.expect(engs[0].round_graph.exec != null);
                    engs[0].round_graph.exec = null;
                    const h = try sess[0].command(.{ .kind = .stop }, &.{});
                    try sess[0].ack(h);
                } else |_| sess[0].poison();
                peer_joined = true;
                th.join();
                if (mismatch_peer) {
                    try t.expectError(error.RemoteRank, res);
                    try t.expect(peer.err != null and sess[0].stopped and sess[1].stopped);
                    return error.RemoteRank;
                }
                try res;
                try t.expectEqual(@as(?anyerror, null), peer.err);
                var snaps: [2][4]Snap = undefined;
                for (0..n) |i| {
                    const d1 = sess[1].windows.getPtr(10 + i).?;
                    snaps[0][i] = .{ .fed = seq0[i].fed, .hist = seq0[i].history, .rows = dr0[i].rows, .open = dr0[i].open, .state0 = seq0[i].state[0].ptr, .spare0 = dr0[i].spare.?[0].ptr };
                    snaps[1][i] = .{ .fed = seq1[i].fed, .hist = seq1[i].history, .rows = d1.rows, .open = d1.open, .state0 = seq1[i].state[0].ptr, .spare0 = d1.spare.?[0].ptr };
                }
                return .{ .snaps = snaps, .cmds = cmds, .syncs = .{ syncs[0].load(.monotonic), syncs[1].load(.monotonic) }, .launches = .{ launches[0].load(.monotonic), launches[1].load(.monotonic) }, .graph_clears = .{ graph_clears[0].load(.monotonic), graph_clears[1].load(.monotonic) } };
            }
        };

        test "shared verify frame: two-rank keepMany matches solo keep on 1..4 streams and catches faults" {
            if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
            if (comptime S.dims != flashnext_geom.flashnext.dims) return;
            // Heterogeneous 1..4 stream cases: full-accept, partial rollback, and 1-row settled streams
            const Case = struct { n: usize, rows: []const usize, keeps: []const usize, want_cmds: u64, want_sync: usize, solo_cmds: u64, solo_sync: usize, want_clears: usize };
            for ([_]Case{
                .{ .n = 1, .rows = &.{1}, .keeps = &.{1}, .want_cmds = 0, .want_sync = 0, .solo_cmds = 0, .solo_sync = 0, .want_clears = 0 },
                .{ .n = 2, .rows = &.{ 4, 3 }, .keeps = &.{ 2, 3 }, .want_cmds = 1, .want_sync = 1, .solo_cmds = 2, .solo_sync = 1, .want_clears = 1 },
                .{ .n = 3, .rows = &.{ 5, 1, 4 }, .keeps = &.{ 2, 1, 3 }, .want_cmds = 1, .want_sync = 1, .solo_cmds = 2, .solo_sync = 2, .want_clears = 1 },
                .{ .n = 4, .rows = &.{ 2, 5, 1, 4 }, .keeps = &.{ 2, 2, 1, 3 }, .want_cmds = 1, .want_sync = 1, .solo_cmds = 3, .solo_sync = 2, .want_clears = 1 },
                .{ .n = 4, .rows = &.{ 3, 4, 1, 2 }, .keeps = &.{ 3, 4, 1, 2 }, .want_cmds = 1, .want_sync = 0, .solo_cmds = 3, .solo_sync = 0, .want_clears = 1 },
            }) |c| {
                const batch_run = try KeepRig.runCase(c.n, c.rows, c.keeps, true, false);
                const solo_run = try KeepRig.runCase(c.n, c.rows, c.keeps, false, false);
                try t.expectEqual(c.want_cmds, batch_run.cmds);
                try t.expectEqual(c.solo_cmds, solo_run.cmds);
                try t.expectEqual(c.want_sync, batch_run.syncs[0]);
                try t.expectEqual(c.want_sync, batch_run.syncs[1]);
                try t.expectEqual(c.solo_sync, solo_run.syncs[0]);
                try t.expectEqual(c.solo_sync, solo_run.syncs[1]);
                try t.expectEqual(c.want_clears, batch_run.graph_clears[0]);
                try t.expectEqual(c.want_clears, batch_run.graph_clears[1]);
                try t.expectEqual(c.want_clears, solo_run.graph_clears[0]);
                try t.expectEqual(c.want_clears, solo_run.graph_clears[1]);
                try t.expectEqual(solo_run.launches, batch_run.launches);
                for (0..c.n) |i| {
                    try t.expectEqual(batch_run.snaps[0][i], batch_run.snaps[1][i]);
                    try t.expectEqual(solo_run.snaps[0][i], batch_run.snaps[0][i]);
                }
                // Planted negative control: swapping two streams' keep counts produces observable KV-slot drift
                if (c.n >= 2 and c.keeps[0] != c.keeps[1]) {
                    var bad_keeps = [4]usize{ c.keeps[1], c.keeps[0], 1, 1 };
                    for (2..c.n) |i| bad_keeps[i] = c.keeps[i];
                    if (bad_keeps[0] <= c.rows[0] and bad_keeps[1] <= c.rows[1]) {
                        const drifted = try KeepRig.runCase(c.n, c.rows, bad_keeps[0..c.n], true, false);
                        try t.expect(drifted.snaps[0][0].fed != batch_run.snaps[0][0].fed);
                    }
                }
            }
            // Planted negative control: mismatched rank state fails cleanly with RemoteRank and 0 leaks
            try t.expectError(error.RemoteRank, KeepRig.runCase(3, &.{ 4, 3, 5 }, &.{ 2, 2, 3 }, true, true));
            try t.expectError(error.RemoteRank, KeepRig.runCase(3, &.{ 4, 3, 5 }, &.{ 2, 2, 3 }, false, true));
        }

        test "shared verify frame: sharded projectHead coalesces multi-row gather bit-exact and catches stride drift" {
            const head_mod = @import("cuda_batch_head.zig").NS(S);
            const vocab = wt.vocab;
            const a = t.allocator;
            for ([_]usize{ 2, 4 }) |world| {
                const shard = vocab / world;
                for ([_]struct { n: usize, head_rows: usize, want_gathers: usize, want_copies: usize }{
                    .{ .n = 1, .head_rows = 32, .want_gathers = 1, .want_copies = 0 },
                    .{ .n = 6, .head_rows = 32, .want_gathers = 1, .want_copies = world },
                    .{ .n = 6, .head_rows = 8, .want_gathers = 6, .want_copies = 0 },
                }) |c| {
                    const local_buf = try a.alloc(u16, c.head_rows * (vocab / 2));
                    defer a.free(local_buf);
                    @memset(local_buf, 0);
                    const out_buf = try a.alloc(u16, c.n * vocab + 1);
                    defer a.free(out_buf);
                    @memset(out_buf, 0);
                    const Coll = struct {
                        world: usize,
                        shard: usize,
                        gathers: usize = 0,
                        base_local: usize,
                        local: []u16,
                        base_out: usize,
                        out: []u16,
                        pub fn gather(self: *@This(), _: anytype, src: u64, dst: u64, count: usize) !void {
                            self.gathers += 1;
                            const s_off = (@as(usize, @intCast(src)) - self.base_local) / 2;
                            const src_slice = self.local[s_off..][0..count];
                            const dst_is_local = dst >= self.base_local and dst < self.base_local + self.local.len * 2;
                            const dst_slice = if (dst_is_local)
                                self.local[(@as(usize, @intCast(dst)) - self.base_local) / 2 ..][0 .. self.world * count]
                            else
                                self.out[(@as(usize, @intCast(dst)) - self.base_out) / 2 ..][0 .. self.world * count];
                            for (0..self.world) |rk| for (0..count) |j| {
                                dst_slice[rk * count + j] = src_slice[j] ^ @as(u16, @intCast(rk * 0x1111));
                            };
                        }
                    };
                    var coll: Coll = .{ .world = world, .shard = shard, .base_local = @intFromPtr(local_buf.ptr), .local = local_buf, .base_out = @intFromPtr(out_buf.ptr), .out = out_buf };
                    const Pass = struct {
                        s: struct { mixed: u64 = 0, xsm: u64 = 0, head_local: u64, dummy: u64 = 0, cap: usize, head_rows: usize },
                        m: struct { head: struct { n: usize }, collective: ?*Coll },
                        stream: u8 = 0,
                        copies: usize = 0,
                        bad_stride: usize = 0,
                        local: []u16,
                        out: []u16,
                        pub fn lane(p: *@This(), _: u64, _: u64, _: anytype, dst: u64, _: u64, m: usize, _: usize) !usize {
                            const off = (@as(usize, @intCast(dst)) - @intFromPtr(p.local.ptr)) / 2;
                            for (0..m) |r| for (0..p.m.head.n) |col| {
                                p.local[off + r * p.m.head.n + col] = @truncate((r + 1) * 131 + col * 17);
                            };
                            return 1;
                        }
                        pub fn copyCols(p: *@This(), src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) !void {
                            p.copies += 1;
                            const s0 = (@as(usize, @intCast(src)) - @intFromPtr(p.local.ptr)) / 2;
                            const d0 = (@as(usize, @intCast(dst)) - @intFromPtr(p.out.ptr)) / 2 + p.bad_stride;
                            for (0..rows) |r| @memcpy(p.out[d0 + r * dst_pitch ..][0..width], p.local[s0 + r * src_pitch ..][0..width]);
                        }
                    };
                    var p: Pass = .{ .s = .{ .head_local = @intFromPtr(local_buf.ptr), .cap = c.n, .head_rows = c.head_rows }, .m = .{ .head = .{ .n = shard }, .collective = &coll }, .local = local_buf, .out = out_buf };
                    try head_mod.projectHead(&p, @intFromPtr(out_buf.ptr), c.n);
                    try t.expectEqual(c.want_gathers, coll.gathers);
                    try t.expectEqual(c.want_copies, p.copies);
                    for (0..c.n) |r| for (0..world) |rk| for (0..shard) |col| {
                        const want: u16 = @as(u16, @truncate((r + 1) * 131 + col * 17)) ^ @as(u16, @intCast(rk * 0x1111));
                        try t.expectEqual(want, out_buf[r * vocab + rk * shard + col]);
                    };
                    // Planted negative control: wrong rank column offset diverges from per-row reference
                    if (c.want_copies > 0) {
                        p.bad_stride = 1;
                        @memset(out_buf, 0);
                        try head_mod.projectHead(&p, @intFromPtr(out_buf.ptr), c.n);
                        try t.expect(out_buf[0] != @as(u16, @truncate(131)));
                    }
                }
            }
        }
    };
}
