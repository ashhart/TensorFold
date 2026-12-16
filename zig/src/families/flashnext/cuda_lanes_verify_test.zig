const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Shared verify dispatch with a recording owner: TP=2 groups go to the ranks, a lone window verifies alone.
        const std = @import("std");
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const verify = @import("cuda_lanes_verify.zig").NS(S);
        const be = lanes.backend;
        const t = std.testing;

        /// Each call a pass made: 0 a lone verify, else a shared pass of that many windows (100 + n on the ranks).
        const Log = struct {
            calls: [16]usize = undefined,
            n: usize = 0,
            draw_groups: usize = 0,
            /// Each penalize call: its windows, then 1000 if shared (the order against passes and draws in `order`).
            pens: [8]usize = undefined,
            pens_n: usize = 0,
            order: [32]u8 = undefined, // 'v' a pass, 'p' penalties, 'd' a draw group or a lone draw
            order_n: usize = 0,
            fn mark(l: *Log, c: u8) void {
                l.order[l.order_n] = c;
                l.order_n += 1;
            }
            fn add(l: *Log, v: usize) void {
                l.calls[l.n] = v;
                l.n += 1;
                l.mark('v');
            }
        };

        const Owner = struct {
            const Lane = struct { seq: prompt.Seq = undefined, draft: ?mtp.Draft = @as(mtp.Draft, undefined) }; // a set optional: windows() unwraps it
            const Ranks = struct {
                log: *Log,
                pub fn verifyMany(r: *Ranks, comptime Tri: type, _: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, idss: []const []const u32, _: u64) !void {
                    try t.expect(seqs.len == ds.len and seqs.len == idss.len);
                    r.log.add(100 + seqs.len);
                }
            };
            const Ops = struct {
                log: *Log,
                pub fn verify(o: Ops, _: *prompt.Seq, _: *mtp.Draft, _: []const u32) !void {
                    o.log.add(0);
                }
                pub fn verifyMany(o: Ops, seqs: []const *prompt.Seq, _: []const *mtp.Draft, _: []const []const u32, _: u64) !void {
                    o.log.add(seqs.len);
                }
                pub fn drawsMany(o: Ops, _: u64, _: []const *mtp.Draft, _: []const ?mtp.Sampling, _: []const []const u32, _: []const []u32) !void {
                    o.log.draw_groups += 1;
                    o.log.mark('d');
                }
                pub fn draws(o: Ops, _: *mtp.Draft, _: anytype, _: []const u32, _: []u32) !void {
                    o.log.mark('d');
                }
            };
            log: Log = .{},
            lanes_: [4]Lane = .{ .{}, .{}, .{}, .{} },
            streams: [4]lanes.Stream = undefined,
            ranks: ?*Ranks = null,
            logits: struct { ptr: u64 = 0x1000 } = .{},

            pub fn lane(o: *Owner, s: *lanes.Stream) !*Lane {
                for (&o.streams, 0..) |*x, i| if (x == s) return &o.lanes_[i];
                return error.UnknownStream;
            }
            pub fn penalize(o: *Owner, _: []const be.Window, which: []const usize, ds: []const *mtp.Draft, shared: bool) !void {
                try t.expectEqual(which.len, ds.len);
                o.log.pens[o.log.pens_n] = which.len + @as(usize, if (shared) 1000 else 0);
                o.log.pens_n += 1;
                o.log.mark('p');
            }
            pub fn tri(_: *Owner) u8 {
                return 0;
            }
            pub fn ops(o: *Owner) Ops {
                return .{ .log = &o.log };
            }
        };

        fn run(o: *Owner, rows: []const usize, cap: usize) !void {
            return runPenalized(o, rows, cap, &.{});
        }

        /// `penalized`: the windows whose streams have presence or frequency penalties.
        fn runPenalized(o: *Owner, rows: []const usize, cap: usize, penalized: []const usize) !void {
            var wins: [4]be.Window = undefined;
            var out: [4]be.Verified = undefined;
            var sampled: [4][mtp.max_rows]u32 = undefined;
            var drafted: [4]usize = undefined;
            var row_ids: [4][mtp.max_rows]u32 = undefined;
            for (rows, 0..) |r, i| {
                o.streams[i].sampling = null;
                o.streams[i].penalties = if (std.mem.indexOfScalar(usize, penalized, i) != null) .{ .presence = 1.5 } else .{};
                wins[i] = .{ .stream = &o.streams[i], .pending = 0, .held = @intCast(r - 1), .tokens = &.{}, .parents = null, .positions = &.{} };
                out[i] = .{ .sampled = &sampled[i], .drafts = &.{} };
                drafted[i] = i;
                row_ids[i] = @splat(1);
            }
            o.log = .{};
            try verify.windows(o, wins[0..rows.len], out[0..rows.len], drafted[0..rows.len], row_ids[0..rows.len], cap);
        }

        test "shared verify dispatch: at TP=2 a group goes to the ranks, a lone window and a split group verify alone" {
            var log: Log = .{};
            var ranks: Owner.Ranks = .{ .log = &log };
            var o: Owner = .{};
            o.ranks = &ranks;
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqual(@as(usize, 1), log.n);
            try t.expectEqual(@as(usize, 103), log.calls[0]);
            try t.expectEqual(@as(usize, 0), o.log.n);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            log = .{};
            try run(&o, &.{4}, 64);
            try t.expectEqual(@as(usize, 0), log.n);
            try t.expectEqualSlices(usize, &.{0}, o.log.calls[0..o.log.n]);
            // a cap of 4 rows splits two 3-row windows into two lone verifies
            try run(&o, &.{ 3, 3 }, 4);
            try t.expectEqual(@as(usize, 0), log.n);
            try t.expectEqualSlices(usize, &.{ 0, 0 }, o.log.calls[0..o.log.n]);
            // one rank: the shared pass stays on this engine
            o.ranks = null;
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqualSlices(usize, &.{3}, o.log.calls[0..o.log.n]);
            try t.expectEqual(@as(usize, 1), o.log.draw_groups);
        }

        test "shared verify dispatch: TF_FLASHNEXT_TP_SHARED_DRAWS=1 draws a TP=2 group at once; unset keeps each window's draw" {
            const root = @import("cuda_lanes_verify.zig");
            defer root.tp_draws.store(0, .monotonic);
            var log: Log = .{};
            var ranks: Owner.Ranks = .{ .log = &log };
            var o: Owner = .{};
            o.ranks = &ranks;
            root.tp_draws.store(1, .monotonic);
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            try t.expectEqualStrings("ddd", o.log.order[0..o.log.order_n]);
            root.tp_draws.store(2, .monotonic);
            log = .{};
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqualSlices(usize, &.{103}, log.calls[0..log.n]);
            try t.expectEqual(@as(usize, 0), o.log.n);
            try t.expectEqual(@as(usize, 1), o.log.draw_groups);
            try t.expectEqualStrings("d", o.log.order[0..o.log.order_n]);
            // a lone window and a split group still draw alone; penalties follow the draw's choice
            try run(&o, &.{4}, 64);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            try run(&o, &.{ 3, 3 }, 4);
            try t.expectEqual(@as(usize, 0), o.log.draw_groups);
            try runPenalized(&o, &.{ 2, 3, 2 }, 64, &.{1});
            try t.expectEqualSlices(usize, &.{1003}, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualStrings("pd", o.log.order[0..o.log.order_n]);
        }

        test "shared verify dispatch: TF_FLASHNEXT_TP_SHARED_DRAWS is exactly 0 or 1, off when unset" {
            const env = @import("sys").environment;
            const name = @import("cuda_lanes_verify.zig").tp_shared_draws;
            try t.expect(!try env.value(bool, name, null, false));
            try t.expect(!try env.value(bool, name, "0", false));
            try t.expect(try env.value(bool, name, "1", false));
            for ([_][]const u8{ "", " ", "2", "on", "true", "1 " }) |raw| try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
        }

        test "shared verify dispatch: penalized windows are lowered after their pass and before any draw; none: no call" {
            var o: Owner = .{};
            try run(&o, &.{ 2, 3, 2 }, 64);
            try t.expectEqual(@as(usize, 0), o.log.pens_n);
            // a shared pass: one call over the group, shared, between the pass and the group's draws
            try runPenalized(&o, &.{ 2, 3, 2 }, 64, &.{1});
            try t.expectEqualSlices(usize, &.{1003}, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualStrings("vpd", o.log.order[0..o.log.order_n]);
            // a split group: each lone pass, then its penalties, then its lone draw
            try runPenalized(&o, &.{ 3, 3 }, 4, &.{ 0, 1 });
            try t.expectEqualSlices(usize, &.{ 1, 1 }, o.log.pens[0..o.log.pens_n]);
            try t.expectEqualStrings("vpdvpd", o.log.order[0..o.log.order_n]);
            // a group with no penalized window in it makes no call
            try runPenalized(&o, &.{ 3, 3 }, 4, &.{1});
            try t.expectEqualStrings("vdvpd", o.log.order[0..o.log.order_n]);
        }
    };
}
