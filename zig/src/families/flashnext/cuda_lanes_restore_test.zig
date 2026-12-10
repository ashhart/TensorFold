const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const snap = @import("cuda_snap.zig").NS(S);
        const pages = @import("cuda_pages.zig").NS(S);
        const ranks = @import("cuda_rank_engine.zig").NS(S);
        const wire = @import("cuda_rank_wire.zig");

        // Virtual device addresses; these callbacks never open CUDA or dereference device memory.
        const Device = struct {
            var next: u64 = 0x100000;
            var copies: usize = 0;
            var copy_src: [8192]u64 = undefined;
            var copy_dst: [8192]u64 = undefined;
            var copy_len: [8192]usize = undefined;

            fn alloc(out: *u64, n: usize) callconv(.c) c_int {
                out.* = next;
                next += n + 256;
                return 0;
            }
            fn free(_: u64) callconv(.c) c_int {
                return 0;
            }
            fn fill(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn upload(_: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn copy(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                std.debug.assert(copies < copy_src.len);
                copy_dst[copies] = dst;
                copy_src[copies] = src;
                copy_len[copies] = n;
                copies += 1;
                return 0;
            }
            fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn driver() cuda.Driver {
                var d: cuda.Driver = undefined;
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemsetD8Async = fill;
                d.api.cuMemcpyHtoDAsync_v2 = upload;
                d.api.cuMemcpyDtoDAsync_v2 = copy;
                d.api.cuStreamSynchronize = sync;
                return d;
            }
        };

        pub fn fakeDriver() cuda.Driver {
            Device.next = 0x100000;
            Device.copies = 0;
            return Device.driver();
        }

        fn copyExists(dst: u64, src: u64, n: usize) bool {
            for (0..Device.copies) |i| if (Device.copy_dst[i] == dst and Device.copy_src[i] == src and Device.copy_len[i] == n) return true;
            return false;
        }

        /// Confirm that a logical cache part was restored page by page through its current page table.
        fn expectPagedRows(paged: pages.Paged, part: pages.Part, layer: usize, snap_base: u64, snap_offset: u64, row_count: usize, row_bytes: usize) !void {
            const rows_per_page = pages.rows(part, paged.tokens);
            var first: usize = 0;
            while (first < row_count) {
                const count = @min(rows_per_page - first % rows_per_page, row_count - first);
                const dst = paged.rowAt(layer, part, first);
                const src = snap_base + snap_offset + @as(u64, @intCast(first * row_bytes));
                try std.testing.expect(copyExists(dst, src, count * row_bytes));
                first += count;
            }
        }

        /// Exercise the actual lane open and explicit snapshot entry points with a CPU control peer.
        pub fn run(comptime Cuda: type, comptime open: anytype, comptime restore: anytype, comptime drop: anytype, explicit: bool, drafting: bool, with_head: bool) !void {
            if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // the peer rank is a Unix socket pair
            const a = std.testing.allocator;
            Device.next = 0x100000;
            Device.copies = 0;
            var driver = Device.driver();
            var stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var engine: prompt.Engine = undefined;
            engine.gpa = a;
            engine.driver = &driver;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.heads = .full;
            engine.loop = null;
            engine.carve = null;
            var pair: [2]std.posix.socket_t = undefined;
            if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
            defer _ = std.c.close(pair[0]);
            defer _ = std.c.close(pair[1]);
            const nonblock: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
            for (pair) |fd| {
                const flags = std.c.fcntl(fd, std.c.F.GETFL);
                if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) return error.Nonblocking;
            }
            const peer: wire.Link = .{ .fd = pair[1] };
            // A successful create, followed by a successful restore if the lane attempts it.
            try peer.sendHeader(.{ .kind = .ack, .sequence = 1, .object = 1 }, wire.deadline(1000));
            try peer.sendHeader(.{ .kind = .ack, .sequence = 2, .object = 1 }, wire.deadline(1000));
            var rank: ranks.Session = .{ .gpa = a, .rank = 0, .link = .{ .fd = pair[0] }, .collective = undefined, .engine = &engine };
            rank.collective.failed = false;
            rank.collective.round_graph = null;
            rank.collective.roce = null;
            rank.collective.world = 2;
            rank.collective.extra_count = 0;
            rank.collective.p2p = null;
            var ids = [_]u32{1};
            var head: mtp.Head = undefined;
            head.ids = &ids;
            var self: Cuda = undefined;
            self.gpa = a;
            self.context = 4096;
            self.engine = &engine;
            self.stream = stream;
            self.ranks = &rank;
            self.head = if (drafting) &head else null;
            self.dflash = null;
            self.lanes = .empty;
            self.parts = .{};
            self.kv = .{};
            defer self.lanes.deinit(a);
            const prompt_ids = try a.alloc(u32, 2052);
            defer a.free(prompt_ids);
            @memset(prompt_ids, 1);
            var kept: snap.Snap = .{ .rank_id = 99, .buf = undefined, .at = 2051, .history = .{ 8, 9 }, .head = with_head };
            kept.buf.ptr = 0x100;
            var s = try lanes.Stream.init(a, .{ .id = "restore", .prompt = prompt_ids, .max_new = 1, .drafts = drafting, .reuse = if (explicit) .{} else .{ .saved = &kept, .at = 2051 } });
            defer s.deinit(a);
            const lane = try open(&self, &s);
            defer {
                rank.stopped = true;
                drop(&self, lane);
            }
            const refused = drafting and !with_head; // a state without the head's rows can't serve a drafting stream
            if (explicit) {
                if (refused) {
                    try std.testing.expectError(error.NoHeadState, restore(&self, &s, &kept));
                } else try restore(&self, &s, &kept);
            }
            const created = try peer.receiveHeader(wire.deadline(1000));
            try std.testing.expectEqual(wire.Kind.create, created.kind);
            try std.testing.expectEqual(@as(u64, 1), created.object);
            if (refused) {
                try std.testing.expectEqual(@as(usize, 0), lane.seq.fed);
                try std.testing.expectEqual(@as(usize, 0), lane.draft.?.len);
                try std.testing.expectEqual(@as(usize, 0), lane.filled.?);
                try std.testing.expectEqual(@as(u32, 0), s.cached);
                try std.testing.expectEqual(!explicit, s.reuse_failed);
                try std.testing.expectEqual(@as(u64, 2), rank.next);
                try std.testing.expectEqual(@as(usize, 0), Device.copies);
                try std.testing.expectEqual([2]i64{ 7, 7 }, lane.seq.history);
            } else {
                const resumed = try peer.receiveHeader(wire.deadline(1000));
                try std.testing.expectEqual(wire.Kind.restore, resumed.kind);
                try std.testing.expectEqual(@as(u64, 1), resumed.object);
                try std.testing.expectEqual(kept.rank_id, resumed.arg);
                try std.testing.expectEqual(@as(usize, 2051), lane.seq.fed);
                if (drafting) {
                    try std.testing.expectEqual(@as(usize, 2051), lane.draft.?.len);
                    try std.testing.expectEqual(@as(usize, 0), lane.draft.?.drafted);
                } else try std.testing.expect(lane.draft == null);
                try std.testing.expect(!s.reuse_failed);
                try std.testing.expectEqual(@as(u64, 3), rank.next);
                try std.testing.expect(Device.copies > 0);
                try std.testing.expectEqual([2]i64{ 8, 9 }, lane.seq.history);

                // Restore 512 blocks plus three tail rows through reversed 128-token pages.
                const layout = snap.order(kept.at, with_head, lane.seq.heads);
                try std.testing.expectEqual(@as(usize, 3), kept.at % layout.p[5].per);
                try std.testing.expectEqual(@as(usize, 512), layout.p[5].n / layout.p[5].row);
                var offsets: [11]u64 = @splat(0);
                for (0..layout.len) |i| offsets[i] = if (i == 0) 0 else offsets[i - 1] + @as(u64, @intCast(layout.p[i - 1].layers * layout.p[i - 1].n));
                if (lane.seq.paged) |paged| {
                    try std.testing.expectEqual(try pages.pageTest(), paged.tokens);
                    try std.testing.expect(paged.ids.len > 1);
                    try std.testing.expectEqual(@as(u32, @intCast(paged.ids.len - 1)), paged.ids[0]);
                    try std.testing.expectEqual(@as(u32, 0), paged.ids[paged.ids.len - 1]);
                    for (0..layout.p[4].layers) |layer| {
                        const raw_offset = offsets[4] + @as(u64, @intCast(layer * layout.p[4].n));
                        try expectPagedRows(paged, .index, layer, kept.buf.ptr, raw_offset, layout.p[4].n / layout.p[4].row, layout.p[4].row);
                        const pooled_offset = offsets[5] + @as(u64, @intCast(layer * layout.p[5].n));
                        try expectPagedRows(paged, .pooled, layer, kept.buf.ptr, pooled_offset, layout.p[5].n / layout.p[5].row, layout.p[5].row);
                    }
                } else {
                    for (0..layout.p[4].layers) |layer| {
                        const raw = kept.buf.ptr + offsets[4] + layer * layout.p[4].n;
                        const pooled = kept.buf.ptr + offsets[5] + layer * layout.p[5].n;
                        try std.testing.expect(copyExists(lane.seq.ikc[layer].ptr, raw, layout.p[4].n));
                        try std.testing.expect(copyExists(lane.seq.pooled[layer].ptr, pooled, layout.p[5].n));
                    }
                }
                if (drafting and with_head) {
                    try std.testing.expect(copyExists(lane.draft.?.ikc.ptr, kept.buf.ptr + offsets[9], layout.p[9].n));
                    try std.testing.expect(copyExists(lane.draft.?.pooled.ptr, kept.buf.ptr + offsets[10], layout.p[10].n));
                    try std.testing.expectEqual(@as(usize, 0), lane.draft.?.drafted);
                }
            }
        }

        /// A follower rank's real frame loop over a virtual device: `frames`, then `check` on its sequence and window.
        fn follower(comptime Cuda: type, frames: []const wire.Header, setup: *const fn (*prompt.Seq, *mtp.Draft) void, check: *const fn (*ranks.Session, *prompt.Seq, *mtp.Draft) anyerror!void, want: ?anyerror) !void {
            if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // the leader is a Unix socket pair
            const a = std.testing.allocator;
            Device.next = 0x100000;
            Device.copies = 0;
            var driver = Device.driver();
            var stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var engine: prompt.Engine = undefined;
            engine.gpa = a;
            engine.driver = &driver;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.heads = .full;
            engine.loop = null;
            engine.round_graph = .{};
            engine.carve = null;
            var pair: [2]std.posix.socket_t = undefined;
            if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
            defer _ = std.c.close(pair[0]);
            defer _ = std.c.close(pair[1]);
            const nonblock: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
            for (pair) |fd| {
                const flags = std.c.fcntl(fd, std.c.F.GETFL);
                if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) return error.Nonblocking;
            }
            const leader: wire.Link = .{ .fd = pair[1] };
            for (frames) |h| try leader.sendHeader(h, wire.deadline(1000));
            var rank: ranks.Session = .{ .gpa = a, .rank = 1, .link = .{ .fd = pair[0] }, .collective = undefined, .engine = &engine, .drafting = true };
            rank.collective.failed = false;
            rank.collective.round_graph = null;
            rank.collective.roce = null;
            rank.collective.world = 2;
            rank.collective.extra_count = 0;
            rank.collective.p2p = null;
            rank.collective.comm = null;
            defer rank.seqs.deinit(a);
            defer rank.windows.deinit(a);
            defer rank.saved.deinit(a);
            const q = try a.create(prompt.Seq);
            defer a.destroy(q);
            q.* = try engine.newSeq(64);
            defer q.deinit(a);
            q.rank_id = 1;
            q.fed = 2;
            q.history = .{ 8, 9 };
            try rank.seqs.put(a, 1, q);
            try rank.windows.put(a, 1, try mtp.Draft.init(a, &driver, stream, 64, 1, engine.chunk, .full));
            const w = rank.windows.getPtr(1).?;
            defer w.deinit();
            defer w.log = null;
            setup(q, w);
            var self: Cuda = undefined;
            self.set = null;
            self.stream = stream;
            const tri = self.tri();
            const done = rank.follow(@TypeOf(tri), tri, 0);
            if (want) |err| {
                try std.testing.expectError(err, done);
            } else try done;
            try check(&rank, q, w);
        }

        /// Each case runs independently in the CUDA family's standard host test root.
        pub fn Cases(comptime Cuda: type, comptime open: anytype, comptime restore: anytype, comptime drop: anytype) type {
            return struct {
                test "rank cache restore: drafted open refuses a plain snapshot before rank restore" {
                    try run(Cuda, open, restore, drop, false, true, false);
                }

                test "rank cache restore: explicit drafted restore refuses a plain snapshot" {
                    try run(Cuda, open, restore, drop, true, true, false);
                }

                test "rank cache restore: drafted open resumes a snapshot with the head's rows on every rank" {
                    try run(Cuda, open, restore, drop, false, true, true);
                }

                test "rank cache restore: explicit drafted restore resumes a snapshot with the head's rows" {
                    try run(Cuda, open, restore, drop, true, true, true);
                }

                test "rank cache restore: plain open retains the rank restore command" {
                    try run(Cuda, open, restore, drop, false, false, false);
                }

                test "rank cache restore: explicit plain restore retains the rank command" {
                    try run(Cuda, open, restore, drop, true, false, false);
                }

                test "rank cache restore: a plain stream resumes a snapshot with the head's rows" {
                    try run(Cuda, open, restore, drop, false, false, true);
                }

                test "rank cache save: a follower's window flushes before its copy, and an open one refuses" {
                    const frames = [_]wire.Header{.{ .kind = .save, .sequence = 1, .object = 1, .arg = 5 }};
                    try follower(Cuda, &frames, struct {
                        fn setup(_: *prompt.Seq, w: *mtp.Draft) void {
                            w.log = w.kc; // flushLate refuses an open window with pending rows before any launch
                            w.pending = 1;
                            w.open = true;
                        }
                    }.setup, struct {
                        fn check(rank: *ranks.Session, _: *prompt.Seq, _: *mtp.Draft) !void {
                            try std.testing.expectEqual(@as(usize, 0), Device.copies);
                            try std.testing.expectEqual(@as(u32, 0), rank.saved.count());
                        }
                    }.check, error.CannotRewind);
                }

                test "rank cache restore: a follower saves, and a restore starts its window over" {
                    const frames = [_]wire.Header{
                        .{ .kind = .save, .sequence = 1, .object = 1, .arg = 5 },
                        .{ .kind = .restore, .sequence = 2, .object = 1, .arg = 5 },
                        .{ .kind = .stop, .sequence = 3 },
                    };
                    try follower(Cuda, &frames, struct {
                        fn setup(_: *prompt.Seq, w: *mtp.Draft) void {
                            w.len = 9; // the follower's window never holds the head's rows, and its counters don't outlive a restore
                            w.rows = 1;
                        }
                    }.setup, struct {
                        fn check(rank: *ranks.Session, q: *prompt.Seq, w: *mtp.Draft) !void {
                            try std.testing.expect(Device.copies > 0);
                            try std.testing.expectEqual(@as(u32, 1), rank.saved.count());
                            try std.testing.expectEqual(@as(usize, 2), q.fed);
                            try std.testing.expectEqual([2]i64{ 8, 9 }, q.history);
                            try std.testing.expectEqual(@as(usize, 0), w.rows);
                            try std.testing.expectEqual(@as(usize, 0), w.pending);
                            try std.testing.expectEqual(@as(usize, 0), w.len);
                            var it = rank.saved.valueIterator();
                            while (it.next()) |kept| snap.drop(rank.gpa, rank.engine.stream.*, kept.*);
                        }
                    }.check, null);
                }
            };
        }
    };
}
