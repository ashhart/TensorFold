//! Host unit tests for Flash Next CUDA TP=4 validation, sharding, 4-rank collectives, and >262k BF16 KV planning.

const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const builtin = @import("builtin");
        const cuda = @import("cuda");
        const core = @import("core");
        const platform = @import("sys");
        const tp_plan = @import("cuda_tp_plan.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const head_mod = @import("cuda_head.zig");
        const exchange = @import("cuda_moe_exchange.zig").NS(S);
        const sizes = @import("cuda_scratch_sizes.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const bytes_mod = @import("cuda_lanes_bytes.zig").NS(S);
        const wire = @import("cuda_rank_wire.zig");
        const group = @import("cuda_rank_group.zig");
        const Collective = @import("cuda_collective.zig").NS(S).Collective;
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const nccl = cuda.nccl;
        const abi = cuda.abi;
        const p = std.posix;

        const expect = std.testing.expect;
        const expectEqual = std.testing.expectEqual;
        const expectEqualSlices = std.testing.expectEqualSlices;
        const expectError = std.testing.expectError;

        fn shapeWithKv4() flashnext_geom.Shape {
            var q = S;
            q.kv_heads = 4;
            q.proj_n = (2 * q.q_heads + 2 * q.kv_heads) * q.head_dim + q.index_heads * q.index_dim + q.index_dim;
            return q;
        }

        test "flashnext tp4: world and rank admission, expert/vocab sharding, and strict KV-head refusal" {
            try expectEqual([3]u32{ 1, 2, 4 }, bytes_mod.worlds.ids);
            for ([_]usize{ 0, 3, 5, 6, 8 }) |bad_w| {
                try expect(!tp_plan.isSupportedWorld(bad_w));
                try expectError(error.FlashNextRanksOverTwo, tp_plan.validateRank(bad_w, 0));
            }
            try expectError(error.BadRank, tp_plan.validateRank(4, 4));
            try expectError(error.BadRank, tp_plan.validateRank(2, 2));

            // TP=1 and TP=2 preserve existing contracts identically.
            const p1 = try tp_plan.planRank(1, 0, true, false, false);
            try expect(p1.heads.eql(.full) and !p1.dense_split and !p1.shard_head);
            try expectEqual(S.experts, p1.experts_count);
            try expectEqual(@as(usize, 1), p1.moe_pad_rows);
            try expectEqual(tp_plan.CollectiveMode.none, p1.collective_mode);

            const p2 = try tp_plan.planRank(2, 1, true, true, true);
            try expect(p2.heads.eql(.half) and p2.dense_split and p2.shard_head);
            try expectEqual(@as(usize, S.experts / 2), p2.experts_first);
            try expectEqual(@as(usize, S.experts / 2), p2.experts_count);
            try expectEqual(@as(usize, S.vocab / 2), p2.head_vocab_rows);
            try expectEqual(@as(usize, 1), p2.moe_pad_rows);
            try expect(p2.roce_default_on);
            try expectEqual(tp_plan.CollectiveMode.two_rank_pair, p2.collective_mode);

            // TP=4 on Flash Next 125B (kv_heads=2): refuses forced 4-way head split, shards 512 experts & 248320 vocab.
            try expect(!tp_plan.canSplitHeads(4));
            try expect(tp_plan.canShardExperts(4));
            try expect(tp_plan.canShardHead(4));
            try expectError(error.UnevenHeadSplit, tp_plan.planRank(4, 0, true, true, false));
            for (0..4) |rank| {
                const p4 = try tp_plan.planRank(4, rank, true, false, true);
                try expect(p4.heads.eql(.full) and !p4.dense_split and p4.shard_head);
                try expectEqual(rank * 128, p4.experts_first);
                try expectEqual(@as(usize, 128), p4.experts_count);
                try expectEqual(@as(usize, S.vocab / 4), p4.head_vocab_rows);
                try expectEqual(@as(u32, 2), p4.kv_heads_per_rank);
                try expectEqual(@as(usize, 3), p4.moe_pad_rows);
                try expect(!p4.roce_default_on); // TP>=3 RoCE is opt-in (TF_ROCE=1)
                try expectEqual(tp_plan.CollectiveMode.multi_rank_ring, p4.collective_mode);
            }
        }

        test "flashnext tp4: shape with 4 KV heads unlocks exact quarter-head GDN and attention split" {
            const s4 = comptime shapeWithKv4();
            const plan4 = @import("cuda_tp_plan.zig").NS(s4);
            const heads4 = @import("cuda_heads.zig").NS(s4).Heads;
            try expect(plan4.canSplitHeads(4));
            const q = try heads4.split(4);
            try expectEqual(@as(u32, 4), q.nk);
            try expectEqual(@as(u32, 12), q.nv);
            try expectEqual(@as(u32, 6), q.q);
            try expectEqual(@as(u32, 1), q.kv);
            const r3 = try plan4.planRank(4, 3, true, true, true);
            try expect(r3.dense_split and r3.heads.eql(q));
            try expectEqual(@as(u32, 1), r3.kv_heads_per_rank);
        }

        test "flashnext tp4: TP=1/TP=2 scratch bytes stay identical and 4-way vocab shards preserve all BF16 bytes" {
            try expectEqual(@as(usize, 1), sizes.extraMoeRows(1));
            try expectEqual(@as(usize, 1), sizes.extraMoeRows(2));
            try expectEqual(@as(usize, 3), sizes.extraMoeRows(4));

            const cap: usize = 512;
            const b_default = batch.Scratch.bytes(cap, .{});
            const b_tp1 = batch.Scratch.bytes(cap, .{ .tp = 1 });
            const b_tp2 = batch.Scratch.bytes(cap, .{ .tp = 2 });
            const b_tp4 = batch.Scratch.bytes(cap, .{ .tp = 4 });
            try expectEqual(b_default, b_tp1);
            try expectEqual(b_default, b_tp2);
            try expectEqual(b_tp2 + 2 * (wt.slots + 1) * wt.dims * 4, b_tp4);

            // 4-way vocab head sharding requires dim(0) % 512 == 0 and preserves exact byte order.
            var bytes: [512 * 32 * 2]u8 = undefined;
            for (&bytes, 0..) |*v, i| v.* = @truncate(i * 29 + (i >> 5));
            const t: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 512, 32, 0, 0, 0 }, .bytes = &bytes };
            const part_bytes = bytes.len / 4;
            for (0..4) |r| {
                const s = try head_mod.shard(t, 4, r);
                try expectEqual(@as(usize, 128), s.dim(0));
                try expectEqualSlices(u8, bytes[r * part_bytes ..][0..part_bytes], s.bytes);
            }
            try expectError(error.BadHeadSharding, head_mod.shard(t, 4, 4));
            try expectError(error.BadHeadSharding, head_mod.shard(t, 3, 0));
            const small: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 256, 32, 0, 0, 0 }, .bytes = bytes[0 .. bytes.len / 2] };
            _ = try head_mod.shard(small, 2, 0);
            try expectError(error.BadHeadSharding, head_mod.shard(small, 4, 0));
        }

        const FakeNccl = struct {
            const Call = struct { kind: enum { scatter, gather, launch }, send: u64 = 0, recv: u64 = 0, count: usize = 0, grid_x: u32 = 0, y_arg: u64 = 0, out_arg: u64 = 0 };
            var calls: [4]Call = undefined;
            var len: usize = 0;

            fn reset() void {
                len = 0;
            }
            fn scatter(send: abi.DevicePtr, recv: abi.DevicePtr, count: usize, _: nccl.DataType, _: nccl.RedOp, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
                calls[len] = .{ .kind = .scatter, .send = send, .recv = recv, .count = count };
                len += 1;
                return 0;
            }
            fn gather(send: abi.DevicePtr, recv: abi.DevicePtr, count: usize, _: nccl.DataType, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
                calls[len] = .{ .kind = .gather, .send = send, .recv = recv, .count = count };
                len += 1;
                return 0;
            }
            fn launch(_: abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
                const y = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
                const out = @as(*const u64, @ptrCast(@alignCast(args.?[2].?))).*;
                calls[len] = .{ .kind = .launch, .grid_x = gx, .y_arg = y, .out_arg = out };
                len += 1;
                return 0;
            }
            fn asyncError(_: nccl.Comm, out: *nccl.Result) callconv(.c) nccl.Result {
                out.* = 0;
                return 0;
            }
            fn abort(_: nccl.Comm) callconv(.c) nccl.Result {
                return 0;
            }
        };

        test "flashnext tp4: 4-rank MoE prompt exchange reduce-scatters uniform blocks and covers every row once" {
            if (builtin.os.tag == .windows) return error.SkipZigTest;
            const dims = wt.dims;
            const slots = wt.slots;
            const row_y = slots * dims * 4;
            const Bufs = struct { y: u64 = 0x1000_0000, wts: u64 = 0x2000_0000, moe_f32: u64 = 0x3000_0000, slots: usize = slots };
            const Pass = struct {
                s: *const Bufs,
                k: struct { moe_sum: cuda.Function, pdl: bool = false },
                stream: cuda.Stream,
                pending_f32: bool = false,
            };
            var d: cuda.Driver = undefined;
            d.api.cuLaunchKernel = FakeNccl.launch;
            const bufs: Bufs = .{};

            for ([_]usize{ 65, 66, 67, 68, 1537, batch.default_chunk, batch.max_chunk }) |n| {
                try expect(exchange.rowSplit(4, n));
                const h = exchange.blockFor(n, 4);
                try expectEqual(4 * h, exchange.clearedRows(4, n));
                try expect(4 * h - n <= sizes.extraMoeRows(4));

                var covered: usize = 0;
                for (0..4) |rank| {
                    var pair: [2]c_int = undefined;
                    if (std.c.socketpair(p.AF.UNIX, p.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
                    defer for (pair) |fd| {
                        _ = std.c.close(fd);
                    };
                    var c: Collective = undefined;
                    c.failed = false;
                    c.round_graph = null;
                    c.roce = null;
                    c.p2p = null;
                    c.comm = @ptrFromInt(0x1000);
                    c.link = .{ .fd = pair[0] };
                    c.extra_count = 0;
                    c.timeout_ms = 1000;
                    c.rank = rank;
                    c.world = 4;
                    c.lib.api.ncclAllGather = FakeNccl.gather;
                    c.api.ncclReduceScatter = FakeNccl.scatter;
                    c.api.ncclCommGetAsyncError = FakeNccl.asyncError;
                    c.api.ncclCommAbort = FakeNccl.abort;

                    var pass: Pass = .{
                        .s = &bufs,
                        .k = .{ .moe_sum = .{ .d = &d, .handle = @ptrFromInt(1) } },
                        .stream = .{ .d = &d, .handle = null },
                    };
                    FakeNccl.reset();
                    try exchange.run(&pass, &c, n);
                    const own = exchange.rankRange(n, 4, rank);
                    try expectEqual(covered, own[0]);
                    covered = own[1];

                    try expectEqual(@as(usize, 3), FakeNccl.len);
                    const rs = FakeNccl.calls[0];
                    try expect(rs.kind == .scatter and rs.send == bufs.y and rs.recv == bufs.y + rank * h * row_y and rs.count == h * slots * dims);
                    const k = FakeNccl.calls[1];
                    try expect(k.kind == .launch and k.grid_x == own[1] - own[0]);
                    try expectEqual(bufs.y + own[0] * row_y, k.y_arg);
                    try expectEqual(bufs.moe_f32 + own[0] * dims * 4, k.out_arg);
                    const ag = FakeNccl.calls[2];
                    try expect(ag.kind == .gather and ag.send == bufs.moe_f32 + rank * h * dims * 4 and ag.recv == bufs.moe_f32 and ag.count == h * dims);
                    try expect(pass.pending_f32);
                }
                try expectEqual(n, covered);
            }
        }

        fn freePort() !u16 {
            const fd = std.c.socket(p.AF.INET, p.SOCK.STREAM | p.SOCK.CLOEXEC, 0);
            if (p.errno(fd) != .SUCCESS) return error.RankSocket;
            defer _ = std.c.close(fd);
            var addr: p.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
            var len: p.socklen_t = @sizeOf(p.sockaddr.in);
            if (std.c.bind(fd, @ptrCast(&addr), len) != 0 or std.c.getsockname(fd, @ptrCast(&addr), &len) != 0) return error.RankBind;
            return std.mem.bigToNative(u16, addr.port);
        }

        test "flashnext tp4: authenticated 4-rank control wire orders peers, agrees on room min, and fans out commands" {
            if (builtin.os.tag != .linux) return error.SkipZigTest;
            const auth = platform.rank_auth;
            const Identity = @import("cuda_rank_engine.zig").NS(S).Identity;
            const secret = try auth.Secret.fromBytes("four-rank-flashnext-control-secret-test");
            const port = try freePort();
            const id: Identity = .{ .config = @splat(1), .index = @splat(2), .program = @splat(3), .checkpoint = @splat(4), .context = 262144, .chunk = 256, .world = 4 };
            const rooms = [_]u64{ 1000, 800, 512, 950 };

            const State = struct {
                err: ?anyerror = null,
                agreed_room: u64 = 0,
                got_seq: u64 = 0,
            };
            const Runner = struct {
                fn go(rank: usize, listen_port: u16, sec: auth.Secret, ident: Identity, local_room: u64, st: *State) void {
                    const peers = wire.Peers.openWorld(std.testing.io, "127.0.0.1", listen_port, 4, rank, 5000, &sec) catch |e| {
                        st.err = e;
                        return;
                    };
                    defer peers.closeAll();
                    const until = wire.deadline(5000);
                    group.exchangeHello(Identity, peers, 4, rank, ident, until) catch |e| {
                        st.err = e;
                        return;
                    };
                    st.agreed_room = group.exchangeRoom(peers.slice(), 4, rank, local_room, until) catch |e| {
                        st.err = e;
                        return;
                    };
                    if (rank == 0) {
                        const cmd: wire.Header = .{ .kind = .create, .sequence = 7, .object = 1, .arg = 4096 };
                        group.sendCommand(peers.slice(), cmd, &.{}, until) catch |e| {
                            st.err = e;
                            return;
                        };
                        group.receiveAcks(peers.slice(), cmd, until) catch |e| {
                            st.err = e;
                            return;
                        };
                        st.got_seq = 7;
                    } else {
                        const h = peers.leader().receiveHeader(until) catch |e| {
                            st.err = e;
                            return;
                        };
                        st.got_seq = h.sequence;
                        peers.leader().sendHeader(.{ .kind = .ack, .sequence = h.sequence, .object = h.object }, until) catch |e| {
                            st.err = e;
                            return;
                        };
                    }
                }
            };

            var states: [4]State = .{ .{}, .{}, .{}, .{} };
            const t0 = try std.Thread.spawn(.{}, Runner.go, .{ 0, port, secret, id, rooms[0], &states[0] });
            // Launch followers in reverse rank order (3, 2, 1) to verify deterministic slot indexing by rank.
            const t3 = try std.Thread.spawn(.{}, Runner.go, .{ 3, port, secret, id, rooms[3], &states[3] });
            const t2 = try std.Thread.spawn(.{}, Runner.go, .{ 2, port, secret, id, rooms[2], &states[2] });
            const t1 = try std.Thread.spawn(.{}, Runner.go, .{ 1, port, secret, id, rooms[1], &states[1] });
            t1.join();
            t2.join();
            t3.join();
            t0.join();
            for (states) |st| {
                try expectEqual(@as(?anyerror, null), st.err);
                try expectEqual(@as(u64, 512), st.agreed_room);
                try expectEqual(@as(u64, 7), st.got_seq);
            }
        }

        test "flashnext tp4: >262k exact BF16 KV and YaRN groundwork plans 262k, 512k, and 1M safely" {
            const per_tok_full = tp_plan.bf16KvBytesPerToken(.full);
            try expectEqual(@as(usize, 28_416), per_tok_full);
            const per_tok_half = tp_plan.bf16KvBytesPerToken(.half);
            try expectEqual(@as(usize, 16_128), per_tok_half);

            const c262 = try tp_plan.planContext(.full, 262_144, 256, 1.0, 256);
            try expectEqual(@as(f32, 1.0), c262.yarn_mscale);
            try expect(c262.fits_pg_i64);
            try expectEqual(@as(u64, 64 << 20), c262.score_scratch_bytes);

            // 512k (factor=2) and 1M (factor=4) exact BF16 KV with YaRN on 4x GB10 (~96 GiB free VRAM/rank).
            const c512 = try tp_plan.planContext(.full, 524_288, 256, 2.0, 256);
            try expect(c512.fits_pg_i64 and c512.yarn_mscale > 1.0);
            try expectEqual(@as(u64, 128 << 20), c512.score_scratch_bytes);
            try expect(c512.streamsFitting(96 << 30, 512 << 20) >= 6);

            const c1m = try tp_plan.planContext(.full, 1_048_576, 256, 4.0, 256);
            try expect(c1m.fits_pg_i64 and c1m.yarn_mscale > c512.yarn_mscale);
            try expectEqual(@as(u64, 256 << 20), c1m.score_scratch_bytes);
            try expect(c1m.streamsFitting(96 << 30, 512 << 20) >= 3);

            // Refusals: >262k without YaRN, YaRN under 262k, >1M over bound, non-multiple-of-4 pages.
            try expectError(error.ContextOverWindow, tp_plan.planContext(.full, 524_288, 256, 1.0, 256));
            try expectError(error.ContextOverWindow, tp_plan.planContext(.full, 1_048_576, 256, 2.0, 256));
            try expectError(error.ContextOverWindow, tp_plan.planContext(.full, 2_097_152, 256, 8.0, 256));
            try expectError(error.UnsupportedYarnConfig, tp_plan.planContext(.full, 262_144, 256, 2.0, 256));
            try expectError(error.BadFlashNextKvPages, tp_plan.planContext(.full, 524_288, 6, 2.0, 256));
        }

        test "flashnext tp4: every follower's stream holds one verification window, the leader its own chain" {
            const seq = @import("cuda_seq_bytes.zig").NS(S);
            const mtp = @import("cuda_mtp.zig").NS(S);
            const cap: usize = 4096;
            const rows: usize = 64;
            const chain: usize = 3;
            for ([_]Heads{ .full, .half }) |h| {
                const own_seq = try seq.seqBytesPaged(cap, 0, h);
                const verify = mtp.Draft.bytes(cap, 1, rows, h);
                try expect(verify > 0);
                var follower_bytes: [5]usize = @splat(0);
                for ([_]bool{ false, true }) |drafts| {
                    for (bytes_mod.worlds.ids) |world| {
                        for (0..4) |rank| {
                            if (rank >= world) continue;
                            const owns = bytes_mod.ownsHead(drafts, world, rank);
                            try expectEqual(drafts and rank == 0, owns);
                            const head_n: ?usize = if (owns) chain else null;
                            const stream = own_seq + bytes_mod.draftStreamBytes(drafts, world, head_n, cap, rows, h);
                            if (!drafts) {
                                try expectEqual(own_seq, stream);
                            } else if (rank == 0) {
                                try expectEqual(own_seq + mtp.Draft.bytes(cap, chain, rows, h), stream);
                            } else {
                                try expectEqual(own_seq + verify, stream);
                                follower_bytes[world] = stream;
                            }
                        }
                    }
                }
                try expectEqual(follower_bytes[2], follower_bytes[4]);
                try expect(follower_bytes[4] > own_seq);
            }
        }
    };
}
