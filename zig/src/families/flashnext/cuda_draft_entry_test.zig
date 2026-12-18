const geometry = @import("cuda_shape.zig");

pub fn NS(comptime S: geometry.Shape) type {
    return struct {
        const std = @import("std");
        const t = std.testing;
        const lanes = @import("lanes");
        const be = lanes.backend;
        const mtp = @import("cuda_mtp.zig").NS(S);
        const draft = @import("cuda_lanes_draft.zig").NS(S);
        const max = @import("cuda_mtp_ops.zig").NS(S).max_lanes;
        const Lane = struct {
            seq: struct { cap: usize = 100, fed: usize = 10 } = .{},
            draft: ?mtp.Draft = null,
            chain: mtp.Chain = .{},
        };
        const Fake = struct {
            streams: [max + 1]lanes.Stream = undefined,
            entries: [max + 1]Lane = undefined,
            depth: usize = 6,
            depth_greedy: usize = 8,
            confidence: f64 = -0.4,
            lookups: usize = 0,
            values: usize = 0,
            rollbacks: usize = 0,
            many: usize = 0,
            singles: usize = 0,
            counts: [max]usize = @splat(0),

            fn init(f: *Fake, requests: []be.DraftRequest, fed: usize) void {
                f.* = .{};
                for (requests, 0..) |*r, i| {
                    f.streams[i] = undefined;
                    f.streams[i].sampling = null;
                    var d: mtp.Draft = undefined;
                    d.media = null;
                    d.open = false;
                    d.rows = 0;
                    d.prompt_last = 100 + i;
                    d.streams.ptr = 200 + i;
                    f.entries[i] = .{ .seq = .{ .cap = 100, .fed = fed }, .draft = d };
                    r.* = .{ .stream = &f.streams[i], .follow = &.{}, .first = .{ .value = @intCast(i) }, .rows = null, .start = 0, .position = fed + 1, .depth = 8 };
                }
            }
            pub fn lane(f: *Fake, stream: *lanes.Stream) !*Lane {
                f.lookups += 1;
                for (&f.streams, &f.entries) |*s, *l| if (s == stream) return l;
                return error.UnknownStream;
            }
            pub fn ops(f: *Fake) *Fake {
                return f;
            }
            pub fn value(f: *Fake, feed: be.Feed) u32 {
                f.values += 1;
                return feed.value;
            }
            pub fn rollback(f: *Fake, _: anytype, _: *mtp.Draft, _: usize) !void {
                f.rollbacks += 1;
            }
            pub fn draft(f: *Fake, _: *mtp.Draft, _: []const u32, _: u64, _: u64, count: usize, _: ?mtp.Sampling, _: f64, out: *mtp.Chain) !void {
                f.singles += 1;
                f.counts[0] = count;
                out.n = count;
            }
            pub fn draftMany(f: *Fake, ds: []const *mtp.Draft, next: []const []const u32, rows: []const u64, counts: []const usize, positions: []const u64, _: []const ?mtp.Sampling, _: []const f64, outs: []const *mtp.Chain) !void {
                f.many += 1;
                for (ds, next, rows, counts, positions, outs) |d, ns, row, count, pos, out| {
                    const i: usize = ns[0];
                    try t.expectEqual(&f.entries[i].draft.?, d);
                    try t.expectEqual(@as(u32, @intCast(i)), ns[0]);
                    try t.expectEqual(@as(u64, 100 + i), row);
                    try t.expectEqual(@as(u64, f.entries[i].seq.fed + 1), pos);
                    try t.expectEqual(&f.entries[i].chain, out);
                    f.counts[i] = count;
                    out.n = i + 1;
                }
            }
        };

        test "indexed suffix: Flash Next absorbs depth-zero requests beside ordinary MTP chains" {
            var requests: [2]be.DraftRequest = undefined;
            var f: Fake = undefined;
            f.init(&requests, 10);
            requests[0].depth = 0;
            try draft.single(&f, requests[0], draft.rule(&f, 1));
            try t.expectEqual(@as(usize, 1), f.singles);
            try t.expectEqual(@as(usize, 0), f.entries[0].chain.n);
            try t.expectEqual(@as(usize, 0), f.counts[0]);
            try t.expectEqual(@as(usize, 1), f.values);
            var done: [2]bool = @splat(false);
            try draft.batched(&f, &requests, &done);
            try t.expectEqualSlices(bool, &.{ true, true }, &done);
            try t.expectEqual(@as(usize, 0), f.counts[0]);
            try t.expectEqual(@as(usize, 8), f.counts[1]);
        }

        test "Flash Next long context: production batching rejects widths and short done before any operation" {
            var requests: [max + 1]be.DraftRequest = undefined;
            var f: Fake = undefined;
            f.init(&requests, 10);
            var done: [max + 1]bool = @splat(false);
            for ([_]usize{ 0, 1, max + 1 }) |n| try draft.batched(&f, requests[0..n], &done);
            try draft.batched(&f, requests[0..2], done[0..1]);
            try t.expectEqual(@as(usize, 0), f.lookups + f.values + f.rollbacks + f.many);
            for (done) |value| try t.expect(!value);
        }

        test "Flash Next long context: production batching maps valid widths and capacity counts" {
            for ([_]usize{ 2, 8, max }) |n| for ([_]usize{ 10, 98, 99, 100, 101 }) |fed| {
                var requests: [max]be.DraftRequest = undefined;
                var f: Fake = undefined;
                f.init(requests[0..n], fed);
                var done: [max]bool = @splat(false);
                try draft.batched(&f, requests[0..n], &done);
                try t.expectEqual(@as(usize, 1), f.many);
                const expected: usize = if (fed == 10) (if (n <= draft.default_wide) 8 else 6) else if (fed == 98) 1 else 0;
                for (0..n) |i| {
                    try t.expect(done[i]);
                    try t.expectEqual(expected, f.counts[i]);
                    try t.expectEqual(i + 1, f.entries[i].chain.n);
                }
                for (done[n..]) |value| try t.expect(!value);
            };
        }

        test "Flash Next long context: production batching maps sparse eligible requests to their own done slots" {
            var requests: [5]be.DraftRequest = undefined;
            var f: Fake = undefined;
            f.init(&requests, 10);
            var excluded: lanes.shape.Shape = undefined;
            for ([_]usize{ 0, 2, 4 }) |i| requests[i].lanes = &excluded;
            var done: [5]bool = @splat(false);
            try draft.batched(&f, &requests, &done);
            try t.expectEqual(@as(usize, 1), f.many);
            try t.expectEqualSlices(bool, &.{ false, true, false, true, false }, &done);
            try t.expectEqual(@as(usize, 2), f.entries[1].chain.n);
            try t.expectEqual(@as(usize, 4), f.entries[3].chain.n);
        }

        test "Flash Next long context: actual per-stream fallback preserves depth and saturates capacity" {
            for ([_]usize{ 10, 98, 99, 100, 101 }) |fed| {
                var requests: [1]be.DraftRequest = undefined;
                var f: Fake = undefined;
                f.init(&requests, fed);
                try draft.single(&f, requests[0], draft.rule(&f, 1));
                try t.expectEqual(@as(usize, 1), f.singles);
                try t.expectEqual(@as(usize, if (fed == 10) 8 else if (fed == 98) 1 else 0), f.counts[0]);
            }
        }
    };
}
