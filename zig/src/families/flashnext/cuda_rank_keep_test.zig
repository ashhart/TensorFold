//! Socket-free host tests for Flash Next TP settled-window early return and follower sync policy (#7090).
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const v = @import("cuda_rank_verify.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const KeepRig = @import("cuda_rank_verify_test.zig").NS(S).KeepRig;
        const t = std.testing;

        test "shared verify frame: settled keep short-circuits without sockets and follower syncs only on rollback" {
            if (comptime S.dims != flashnext_geom.flashnext.dims) return;
            _ = KeepRig.env.setenv("TF_FLASHNEXT_WINDOW_GRAPH", "0", 1);
            defer _ = KeepRig.env.unsetenv("TF_FLASHNEXT_WINDOW_GRAPH");
            KeepRig.reset();
            KeepRig.rank = 0;
            var d = KeepRig.driver();
            var st: KeepRig.cuda.Stream = .{ .d = &d, .handle = null };
            var eng: KeepRig.prompt.Engine = undefined;
            KeepRig.initEngine(&eng, &d, &st);
            var s: KeepRig.ranks.Session = undefined;
            KeepRig.initSession(&s, &eng, KeepRig.wire.Link.invalid, 0);
            defer {
                s.seqs.deinit(t.allocator);
                s.windows.deinit(t.allocator);
            }
            var conv: [wt.linear_n]KeepRig.cuda.DeviceBuffer = undefined;
            var state: [wt.linear_n]KeepRig.cuda.DeviceBuffer = undefined;
            var q = KeepRig.makeSeq(&d, st, &conv, &state, 77, 10, 4, .{ 1, 2 }, 0x100000);
            var dr = KeepRig.makeDraft(&d, st, 10, 4, true, .{ 1, 2 }, &.{ 1, 2, 3, 4 }, 0x100000);
            const tri0: KeepRig.Tri = .{ .s = st };

            // Pre-wire fail-closed checks on leader without opening any socket.
            try t.expectError(error.CannotRewind, v.keepMany(&s, KeepRig.Tri, tri0, &.{&q}, &.{&dr}, &.{5}));
            try t.expectError(error.CannotRewind, s.keep(KeepRig.Tri, tri0, &q, &dr, 0));
            try t.expectError(error.CannotRewind, s.keep(KeepRig.Tri, tri0, &q, &dr, 5));
            try t.expectError(error.DuplicateRankSequence, v.keepMany(&s, KeepRig.Tri, tri0, &.{ &q, &q }, &.{ &dr, &dr }, &.{ 2, 2 }));
            dr.open = false;
            try t.expectError(error.CannotRewind, v.keepMany(&s, KeepRig.Tri, tri0, &.{&q}, &.{&dr}, &.{2}));
            try t.expectError(error.CannotRewind, s.keep(KeepRig.Tri, tri0, &q, &dr, 2));

            // Settled window (!open and count == rows): zero wire sends, zero syncs, zero round_graph clears.
            try v.keepMany(&s, KeepRig.Tri, tri0, &.{&q}, &.{&dr}, &.{4});
            try s.keep(KeepRig.Tri, tri0, &q, &dr, 4);
            try t.expectEqual(@as(u64, 1), s.next);
            try t.expectEqual(@as(usize, 0), KeepRig.syncs[0].load(.monotonic));
            try t.expectEqual(@as(usize, 0), KeepRig.graph_clears[0].load(.monotonic));
            try t.expect(eng.round_graph.exec != null);

            dr.open = true;
            dr.layout.heads = .full;
            try t.expectError(error.DraftHeads, v.keepMany(&s, KeepRig.Tri, tri0, &.{&q}, &.{&dr}, &.{2}));
            try t.expectError(error.DraftHeads, s.keep(KeepRig.Tri, tri0, &q, &dr, 2));
            dr.layout.heads = .half;
            q.rank_id = 0;
            try t.expectError(error.BadRankFrame, s.keep(KeepRig.Tri, tri0, &q, &dr, 2));
            try t.expectEqual(@as(u64, 1), s.next);
            try t.expect(eng.round_graph.exec != null);

            // Socket-free follower keepOneReceive & keepManyReceive checks.
            q.rank_id = 77;
            s.rank = 1;
            try s.seqs.put(t.allocator, 77, &q);
            dr.open = false;
            try s.windows.put(t.allocator, 77, dr);
            try v.keepOneReceive(&s, KeepRig.Tri, tri0, .{ .kind = .keep, .object = 77, .arg = 4 });
            try t.expectEqual(@as(usize, 0), KeepRig.syncs[0].load(.monotonic));
            try t.expectEqual(@as(usize, 0), KeepRig.launches[0].load(.monotonic));
            try t.expectEqual(@as(usize, 0), KeepRig.graph_clears[0].load(.monotonic));
            try t.expectError(error.CannotRewind, v.keepOneReceive(&s, KeepRig.Tri, tri0, .{ .kind = .keep, .object = 77, .arg = 2 }));

            // Full-accept settlement on follower closes the window with zero stream syncs and without touching Link.
            s.windows.getPtr(77).?.open = true;
            try v.keepOneReceive(&s, KeepRig.Tri, tri0, .{ .kind = .keep, .object = 77, .arg = 4 });
            try t.expect(!s.windows.getPtr(77).?.open);
            try t.expectEqual(@as(usize, 0), KeepRig.syncs[0].load(.monotonic));
            try t.expect(!s.collective.failed);

            var raw: [v.max_keep_bytes]u8 = undefined;
            s.windows.getPtr(77).?.rows = 4;
            s.windows.getPtr(77).?.open = true;
            const full_pl = try v.encodeKeep(&.{77}, &.{4}, &raw);
            try v.keepManyReceive(&s, KeepRig.Tri, tri0, .{ .kind = .verify_many, .arg = 1, .bytes = @intCast(full_pl.len) }, full_pl);
            try t.expect(!s.windows.getPtr(77).?.open);
            try t.expectEqual(@as(usize, 0), KeepRig.syncs[0].load(.monotonic));
            try t.expect(!s.collective.failed);

            // Partial rollback on follower runs replay and enters collective.finish (1 sync per partial keep).
            var raw_part: [v.max_keep_bytes]u8 = undefined;
            const part_pl = try v.encodeKeep(&.{77}, &.{2}, &raw_part);
            if (comptime @import("builtin").os.tag != .windows) {
                if (KeepRig.openPair()) |pair| {
                    defer for (pair) |fd| {
                        _ = std.c.close(fd);
                    };
                    s.link = .{ .fd = pair[0] };
                    s.collective.link = s.link;

                    s.windows.getPtr(77).?.rows = 4;
                    s.windows.getPtr(77).?.open = true;
                    try v.keepOneReceive(&s, KeepRig.Tri, tri0, .{ .kind = .keep, .object = 77, .arg = 2 });
                    try t.expect(!s.windows.getPtr(77).?.open);
                    try t.expectEqual(@as(usize, 1), KeepRig.syncs[0].load(.monotonic));

                    // Batched keepManyReceive full-accept adds 0 syncs; partial rollback adds 1 sync.
                    s.windows.getPtr(77).?.rows = 4;
                    s.windows.getPtr(77).?.open = true;
                    try v.keepManyReceive(&s, KeepRig.Tri, tri0, .{ .kind = .verify_many, .arg = 1, .bytes = @intCast(full_pl.len) }, full_pl);
                    try t.expect(!s.windows.getPtr(77).?.open);
                    try t.expectEqual(@as(usize, 1), KeepRig.syncs[0].load(.monotonic));

                    s.windows.getPtr(77).?.open = true;
                    try v.keepManyReceive(&s, KeepRig.Tri, tri0, .{ .kind = .verify_many, .arg = 1, .bytes = @intCast(part_pl.len) }, part_pl);
                    try t.expect(!s.windows.getPtr(77).?.open);
                    try t.expectEqual(@as(usize, 2), KeepRig.syncs[0].load(.monotonic));
                    return;
                } else |err| {
                    if (err != error.SkipZigTest) return err;
                }
            }
            // Socket-restricted fallback (Windows / EPERM): partial rollback must still enter collective.finish.
            s.windows.getPtr(77).?.rows = 4;
            s.windows.getPtr(77).?.open = true;
            const want_err = if (@import("builtin").os.tag == .windows) error.RankPlatform else error.RankDisconnected;
            try t.expectError(want_err, v.keepOneReceive(&s, KeepRig.Tri, tri0, .{ .kind = .keep, .object = 77, .arg = 2 }));
            try t.expect(!s.windows.getPtr(77).?.open);
            try t.expect(s.collective.failed);
        }
    };
}
