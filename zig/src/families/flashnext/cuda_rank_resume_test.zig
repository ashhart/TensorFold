const geom = @import("cuda_shape.zig");

pub fn NS(comptime S: geom.Shape) type {
    return struct {
        //! Real lane open and follower restore/media commands over a local control pair, with a recording device.
        const std = @import("std");
        const t = std.testing;
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const shared = @import("qwen_vision");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const ranks = @import("cuda_rank_engine.zig").NS(S);
        const wire = @import("cuda_rank_wire.zig");
        const snap = @import("cuda_snap.zig").NS(S);
        const images = @import("cuda_images.zig").NS(S);
        const media = @import("cuda_rank_media.zig").NS(S);
        const Mode = enum { ok, local_restore, peer_restore, transfer };
        const Atomic = std.atomic.Value(usize);
        const Record = struct {
            live: usize = 0,
            bad_free: usize = 0,
            next: u64 = 0x100000,
            pending: bool = false,
            bytes: usize = 0,
            copies: Atomic = .init(0),
            broadcasts: Atomic = .init(0),
            aborted: Atomic = .init(0),
        };
        const Device = struct {
            threadlocal var rank: usize = 0;
            var records: [2]Record = .{ .{}, .{} };
            var mode: Mode = .ok;
            var kept: usize = 0;
            var encoded: usize = 0;
            var offsets: [2]u64 = undefined;
            var follower: *ranks.Session = undefined;

            fn alloc(out: *u64, n: usize) callconv(.c) c_int {
                const r = &records[rank];
                out.* = r.next;
                r.next += n + 256;
                r.live += 1;
                return 0;
            }
            fn free(_: u64) callconv(.c) c_int {
                const r = &records[rank];
                if (r.pending) r.bad_free += 1;
                r.live -= 1;
                return 0;
            }
            fn fill(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn upload(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
                return 0;
            }
            fn uploadAsync(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                return upload(dst, src, n);
            }
            fn copy(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                if (mode == .local_restore and rank == 0) return cuda.abi.error_not_ready;
                _ = records[rank].copies.fetchAdd(1, .release);
                return 0;
            }
            fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
                records[rank].pending = false;
                return 0;
            }
            fn encode(_: *anyopaque, _: []const f32, _: []const shared.Grid, out: u64) anyerror!void {
                try t.expectEqual(@as(usize, 0), rank);
                if (kept != 0) {
                    try t.expect(records[0].copies.load(.acquire) > 0);
                    try t.expect(records[1].copies.load(.acquire) > 0);
                    // The real restore ACK completed before the tower; no media command has reached the peer yet.
                    try t.expectEqual(@as(u64, 3), follower.next);
                    try t.expectEqual(kept, follower.seqs.get(1).?.fed);
                }
                offsets[encoded] = out;
                encoded += 1;
            }
            fn broadcast(_: u64, _: u64, bytes: usize, dtype: cuda.nccl.DataType, root: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) c_int {
                std.debug.assert(dtype == .u8 and root == 0);
                records[rank].bytes = bytes;
                records[rank].pending = true;
                _ = records[rank].broadcasts.fetchAdd(1, .release);
                return 0;
            }
            fn asyncError(_: cuda.nccl.Comm, state: *c_int) callconv(.c) c_int {
                const peer = 1 - rank;
                state.* = if (records[peer].aborted.load(.acquire) != 0 or mode == .transfer) 5 else if (records[peer].broadcasts.load(.acquire) == 0) 7 else 0;
                return 0;
            }
            fn abort(_: cuda.nccl.Comm) callconv(.c) c_int {
                records[rank].aborted.store(1, .release);
                return 0;
            }
            fn driver() cuda.Driver {
                var d: cuda.Driver = undefined;
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemsetD8Async = fill;
                d.api.cuMemcpyHtoD_v2 = upload;
                d.api.cuMemcpyHtoDAsync_v2 = uploadAsync;
                d.api.cuMemcpyDtoDAsync_v2 = copy;
                d.api.cuStreamSynchronize = sync;
                d.api.cuStreamQuery = sync;
                return d;
            }
        };

        fn engine(d: *cuda.Driver, stream: *cuda.Stream, v: *images.Vision) prompt.Engine {
            var e: prompt.Engine = undefined;
            e.gpa = t.allocator;
            e.driver = d;
            e.stream = stream;
            e.chunk = 16;
            e.eos = 7;
            e.round_graph = .{};
            e.heads = .full;
            e.loop = null;
            e.carve = null;
            e.image_factory = v;
            return e;
        }

        fn vision(d: *cuda.Driver, stream: cuda.Stream) images.Vision {
            var v: images.Vision = undefined;
            v.a = t.allocator;
            v.limits = .{};
            const f: cuda.Function = .{ .d = d, .handle = null };
            v.prep = f;
            v.pool = f;
            v.prep_paged = f;
            v.pool_paged = f;
            v.encoder = .{ .ctx = undefined, .driver = d, .stream = stream, .splice = f, .encode = Device.encode, .config = .{ .hidden = 1024, .heads = 16, .depth = 24, .intermediate = 4096, .out_hidden = S.dims, .image_token = 50, .vision_start = 52, .vision_end = 53 } };
            return v;
        }

        fn session(e: *prompt.Engine, fd: c_int, rank: usize) ranks.Session {
            var s: ranks.Session = .{ .gpa = t.allocator, .rank = rank, .link = .{ .fd = fd }, .collective = undefined, .engine = e };
            s.collective.failed = false;
            s.collective.round_graph = null;
            s.collective.rank = rank;
            s.collective.world = 2;
            s.collective.roce = null;
            s.collective.world = 2;
            s.collective.extra_count = 0;
            s.collective.p2p = null;
            s.collective.comm = @ptrFromInt(rank + 1);
            s.collective.link = s.link;
            s.collective.timeout_ms = 1000;
            s.collective.lib.api.ncclBroadcast = Device.broadcast;
            s.collective.api.ncclCommGetAsyncError = Device.asyncError;
            s.collective.api.ncclCommAbort = Device.abort;
            return s;
        }

        pub fn Cases(comptime Cuda: type) type {
            return struct {
                fn yieldBeforePass(_: *anyopaque) bool {
                    return true;
                }

                fn open(self: *Cuda, s: *lanes.Stream) !void {
                    s.yield_check = .{ .ptr = self, .check = yieldBeforePass };
                    const be = self.backend();
                    be.vtable.prefill(be.ptr, s) catch |err| switch (err) {
                        error.Yielded => return,
                        else => return err,
                    };
                    return error.ExpectedYield;
                }

                const Peer = struct {
                    rank: *ranks.Session,
                    tri: @typeInfo(@TypeOf(Cuda.tri)).@"fn".return_type.?,
                    result: ?anyerror = null,
                    fn run(p: *@This()) void {
                        Device.rank = 1;
                        p.rank.follow(@TypeOf(p.tri), p.tri, 0) catch |err| {
                            p.result = err;
                        };
                    }
                };

                fn run(kept_at: ?usize, count: usize, mode: Mode) !void {
                    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
                    const a = t.allocator;
                    Device.rank = 0;
                    Device.records = .{ .{}, .{} };
                    Device.mode = mode;
                    Device.kept = kept_at orelse 0;
                    Device.encoded = 0;
                    var pair: [2]c_int = undefined;
                    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
                    defer for (pair) |fd| {
                        _ = std.c.close(fd);
                    };
                    const nonblock: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
                    for (pair) |fd| {
                        const flags = std.c.fcntl(fd, std.c.F.GETFL);
                        if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) return error.Nonblocking;
                    }
                    var drivers = [_]cuda.Driver{ Device.driver(), Device.driver() };
                    var streams = [_]cuda.Stream{ .{ .d = &drivers[0], .handle = null }, .{ .d = &drivers[1], .handle = null } };
                    var visions = [_]images.Vision{ vision(&drivers[0], streams[0]), vision(&drivers[1], streams[1]) };
                    var engines = [_]prompt.Engine{ engine(&drivers[0], &streams[0], &visions[0]), engine(&drivers[1], &streams[1], &visions[1]) };
                    var sessions = [_]ranks.Session{ session(&engines[0], pair[0], 0), session(&engines[1], pair[1], 1) };
                    Device.follower = &sessions[1];
                    var saved: [2]snap.Snap = undefined;
                    for (&saved, 0..) |*s, i| s.* = .{ .rank_id = 99, .at = kept_at orelse 0, .history = .{ 8, 9 }, .head = false, .buf = .{ .d = &drivers[i], .ptr = 0x100, .len = 1, .borrowed = true } };
                    if (kept_at != null and mode != .peer_restore) try sessions[1].saved.put(a, 99, &saved[1]);
                    var self: Cuda = undefined;
                    self.gpa = a;
                    self.context = 64;
                    self.engine = &engines[0];
                    self.stream = streams[0];
                    self.ranks = &sessions[0];
                    self.head = null;
                    self.dflash = null;
                    self.vision = &visions[0];
                    self.lanes = .empty;
                    self.parts = .{};
                    self.kv = .{};
                    self.set = null;
                    const pixels = try a.alloc(f32, 16 * shared.patch_width);
                    defer a.free(pixels);
                    @memset(pixels, 0.25);
                    const ims = [_]lanes.stream.Image{ .{ .pixels = pixels, .gh = 4, .gw = 4, .tokens = 4, .at = 2 }, .{ .pixels = pixels[0 .. 4 * shared.patch_width], .gh = 2, .gw = 2, .tokens = 1, .at = 10 } };
                    const ids = [_]u32{ 7, 52, 50, 50, 50, 50, 53, 8, 9, 52, 50, 53, 8, 9 };
                    var s = try lanes.Stream.init(a, .{ .id = "rank-images", .prompt = ids[0..if (count == 1) 9 else ids.len], .max_new = 4, .drafts = false, .reuse = if (kept_at) |at| .{ .saved = &saved[0], .at = @intCast(at) } else .{}, .images = ims[0..count] });
                    defer s.deinit(a);
                    var peer: Peer = .{ .rank = &sessions[1], .tri = self.tri() };
                    const thread = try std.Thread.spawn(.{}, Peer.run, .{&peer});
                    const opened = open(&self, &s);
                    var stop_error: ?anyerror = null;
                    if (opened) |_| stop: {
                        const h = sessions[0].command(.{ .kind = .stop }, &.{}) catch |err| {
                            stop_error = err;
                            sessions[0].poison();
                            break :stop;
                        };
                        sessions[0].ack(h) catch |err| {
                            stop_error = err;
                            sessions[0].poison();
                        };
                    } else |_| sessions[0].poison();
                    thread.join();
                    defer {
                        Device.rank = 0;
                        sessions[0].stopped = true;
                        const be = self.backend();
                        be.vtable.release(be.ptr, &s);
                        self.lanes.deinit(a);
                        Device.rank = 1;
                        var qs = sessions[1].seqs.valueIterator();
                        while (qs.next()) |q| {
                            q.*.deinit(a);
                            a.destroy(q.*);
                        }
                        sessions[1].seqs.deinit(a);
                        sessions[1].saved.deinit(a);
                        Device.rank = 0;
                        for (Device.records) |r| {
                            t.expectEqual(@as(usize, 0), r.live) catch @panic("device allocation leak");
                            t.expectEqual(@as(usize, 0), r.bad_free) catch @panic("features freed before drain");
                            t.expect(!r.pending) catch @panic("pending collective");
                        }
                    }
                    if (stop_error) |err| return err;
                    if (mode != .ok) {
                        if (mode == .transfer) {
                            if (opened) |_| return error.ExpectedTransferFailure else |err| try t.expect(err == error.NcclFailed or err == error.RankDisconnected);
                        } else try t.expectError(if (mode == .local_restore) error.NotReady else error.RemoteRank, opened);
                        try t.expect(peer.result != null);
                        try t.expect(sessions[0].stopped and sessions[1].stopped);
                        try t.expectEqual(@as(u32, 0), self.lanes.count());
                        if (mode != .transfer) {
                            try t.expectEqual(@as(usize, 0), Device.encoded);
                            for (&Device.records) |*r| try t.expectEqual(@as(usize, 0), r.broadcasts.load(.acquire));
                        }
                        return;
                    }
                    try opened;
                    const l = try self.lane(&s);
                    try t.expectEqual(@as(?anyerror, null), peer.result);
                    const q = sessions[1].seqs.get(1).?;
                    try t.expectEqual(kept_at orelse 0, l.seq.fed);
                    try t.expectEqual(l.seq.fed, q.fed);
                    try t.expectEqual(l.seq.fed, l.filled.?);
                    try t.expectEqual(@as(u32, @intCast(l.seq.fed)), s.cached);
                    try t.expectEqual(l.seq.history, q.history);
                    try t.expectEqual(sessions[0].next, sessions[1].next);
                    try t.expectEqual(@as(u64, if (kept_at == null) 4 else 5), sessions[0].next);
                    const expected: usize = @intFromBool((kept_at orelse 0) < 6) + @as(usize, @intFromBool(count == 2 and (kept_at orelse 0) < 11));
                    try t.expectEqual(expected, Device.encoded);
                    if (count == 2 and kept_at != null and kept_at.? >= 6) try t.expectEqual(l.seq.media.?.image.features.ptr + 4 * S.dims * 2, Device.offsets[0]);
                    try t.expectEqual(l.seq.media.?.image.plan.rows, q.media.?.image.plan.rows);
                    try t.expectEqualSlices(i32, l.seq.media.?.image.plan.src, q.media.?.image.plan.src);
                    for (&Device.records) |*r| {
                        try t.expectEqual(@as(usize, 1), r.broadcasts.load(.acquire));
                        try t.expectEqual(@as(usize, if (count == 1) 4 else 5) * S.dims * 2, r.bytes);
                    }
                }

                test "rank cache restore: lane open waits for both restores and ACK before suffix image encoding and media" {
                    try run(null, 2, .ok);
                    try run(1, 1, .ok);
                    try run(3, 1, .ok);
                    try run(6, 1, .ok);
                    try run(6, 2, .ok);
                }

                test "rank cache restore: local or peer restore failure sends no media and transfer failure drains both ranks" {
                    try run(6, 2, .local_restore);
                    try run(6, 2, .peer_restore);
                    try run(6, 2, .transfer);
                }

                test "rank cache restore: invalid and passed media frames allocate nothing and never enter a collective" {
                    Device.rank = 0;
                    Device.records = .{ .{}, .{} };
                    var d = Device.driver();
                    var stream: cuda.Stream = .{ .d = &d, .handle = null };
                    var v = vision(&d, stream);
                    var e = engine(&d, &stream, &v);
                    var r: ranks.Session = undefined;
                    r.engine = &e;
                    var q: prompt.Seq = undefined;
                    q.media = null;
                    q.cap = 64;
                    var raw: [12]u8 = undefined;
                    for ([_]u32{ 2, 4, 4 }, 0..) |x, i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], x, .little);
                    const h: wire.Header = .{ .kind = .media, .object = 1, .arg = 12, .bytes = raw.len };
                    for ([_]usize{ 12, 13 }) |fed| {
                        q.fed = fed;
                        try t.expectError(error.BadRankFrame, media.receive(&r, &q, h, &raw));
                    }
                    q.fed = 5;
                    q.cap = 11;
                    try t.expectError(error.BadRankFrame, media.receive(&r, &q, h, &raw));
                    q.cap = 64;
                    try t.expectError(error.BadRankFrame, media.receive(&r, &q, h, raw[0..11]));
                    std.mem.writeInt(u32, raw[0..4], 0, .little);
                    try t.expectError(error.BadImagePlaceholders, media.receive(&r, &q, h, &raw));
                    try t.expect(q.media == null);
                    try t.expectEqual(@as(usize, 0), Device.records[0].live);
                    try t.expectEqual(@as(usize, 0), Device.records[0].broadcasts.load(.acquire));
                }
            };
        }
    };
}
