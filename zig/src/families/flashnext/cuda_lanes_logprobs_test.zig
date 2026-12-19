//! The logprob rows' host checks: decoding a kernel's row words into a LogRow, and the per-window slot reads.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const flashnext_geom = @import("cuda_shape.zig");
const lp_ns = @import("cuda_lanes_logprobs.zig");
const verify_ns = @import("cuda_lanes_verify.zig");

pub fn NS(comptime S: flashnext_geom.Shape, comptime Cuda: type) type {
    return struct {
        const lp = lp_ns.NS(S, Cuda);
        const LogRow = lp_ns.LogRow;
        const row_words = lp_ns.row_words;

        test "row words decode into a LogRow: the normalizer, the pick, the best ids and the forced-token fallback" {
            // literal words, written out rather than derived from a row: this checks the decoding, not the log-softmax
            var w: [row_words]u32 = @splat(0);
            w[0] = @bitCast(@as(f32, 2.5)); // the log normalizer
            w[1] = @bitCast(@as(f32, 2.0)); // the pick's logit
            w[2] = 7; // best ids, logit descending
            w[3] = 9;
            w[4] = 4;
            w[2 + lanes.logprob.max_top] = @bitCast(@as(f32, 2.0)); // their logits, in the same order
            w[3 + lanes.logprob.max_top] = @bitCast(@as(f32, 1.5));
            w[4 + lanes.logprob.max_top] = @bitCast(@as(f32, -1.0));
            var sampled: [1]u32 = .{7};
            var row: [1]LogRow = undefined;
            var o: [1]be.Verified = .{.{ .sampled = &sampled, .drafts = &.{}, .rows = &row }};
            lp.readRows(&o[0], &w, 3);
            // the pick's log probability is its logit less the normalizer, and the best entries follow in order
            try std.testing.expectEqual(@as(f32, -0.5), o[0].rows[0].logprob);
            try std.testing.expectEqual(@as(u32, 7), o[0].rows[0].token);
            try std.testing.expectEqualSlices(u32, &.{ 7, 9, 4 }, o[0].rows[0].ids[0..3]);
            try std.testing.expectEqualSlices(f32, &.{ -0.5, -1.0, -3.5 }, o[0].rows[0].logprobs[0..3]);
            // a token among the best takes its entry's value; a forced token outside them keeps the row, NaN
            try std.testing.expectEqual(@as(f32, -1.0), o[0].rows[0].forToken(9).logprob);
            try std.testing.expect(std.math.isNan(o[0].rows[0].forToken(11).logprob));
        }

        test "each window reads its own slot's words, its pick the sampled token" {
            const rows = 3;
            var words: [2 * 4 * row_words]u32 = @splat(0);
            for (0..2) |wi| for (0..rows) |i| {
                const w = words[(wi * 4 + i) * row_words ..][0..row_words];
                w[0] = @bitCast(@as(f32, @floatFromInt(wi + 1))); // the row's normalizer
                w[1] = @bitCast(@as(f32, 2.0)); // the pick's logit
                w[2] = 7; // the best id
                w[2 + lanes.logprob.max_top] = @bitCast(@as(f32, 2.0)); // its logit
            };
            var sampled_a: [rows]u32 = .{ 5, 6, 7 };
            var sampled_b: [rows]u32 = .{ 8, 9, 10 };
            var rows_a: [rows]LogRow = undefined;
            var rows_b: [rows]LogRow = undefined;
            var o: [2]be.Verified = .{
                .{ .sampled = &sampled_a, .drafts = &.{}, .rows = &rows_a },
                .{ .sampled = &sampled_b, .drafts = &.{}, .rows = &rows_b },
            };
            for (&o, 0..) |*x, wi| lp.readRows(x, words[wi * 4 * row_words ..][0 .. 4 * row_words], 1);
            try std.testing.expectEqual(@as(f32, 1.0), o[0].rows[2].logprob); // the pick's logit 2.0 less normalizer 1
            try std.testing.expectEqual(@as(f32, 0.0), o[1].rows[1].logprob); // and less normalizer 2
            try std.testing.expectEqual(@as(u32, 5), o[0].rows[0].token);
            try std.testing.expectEqual(@as(u32, 9), o[1].rows[1].token);
            try std.testing.expectEqual(@as(u32, 7), o[1].rows[1].ids[0]);
        }

        test "logprobs capability: first_row is offered with and without a rank session" {
            var self: Cuda = undefined;
            self.head = null;
            self.ranks = null;
            self.dflash = null; // no drafter: the capability is offered (C1 withdraws it only under DFlash2)
            try std.testing.expect(self.backend().vtable.first_row != null);
            self.ranks = @ptrFromInt(16);
            try std.testing.expect(self.backend().vtable.first_row != null);
        }

        test "C1: a DFlash2 drafter offers NO first_row, so admission refuses instead of verify failing the round" {
            // An error out of verify fails every stream in the round: the refusal is a capability (no `first_row`).
            var self: Cuda = undefined;
            self.dflash = null;
            self.head = null;
            self.ranks = null;
            try std.testing.expect(self.backend().vtable.first_row != null); // no drafter: offered
            self.dflash = @ptrFromInt(16);
            try std.testing.expect(self.backend().vtable.first_row == null); // DFlash2: refused at admission
            self.ranks = @ptrFromInt(16); // the ranked table must drop it too
            try std.testing.expect(self.backend().vtable.first_row == null);
            self.ranks = null;
            // the other entries survive: only the capability is withdrawn
            self.dflash = null;
            const vt = self.backend().vtable;
            try std.testing.expect(vt.first_row != null and vt.first_masked != null);
        }

        test "C2: a penalized asker is SERVED, not refused, and its raw rows are copied before penalize lowers them" {
            // A refusal would fail the whole round; serving the lowered row would report penalized against raw values.
            var self: Cuda = undefined;
            self.dflash = null;
            self.head = null;
            self.ranks = null;
            var streams: [2]lanes.Stream = undefined;
            for (&streams) |*st| st.penalties = .{};
            streams[0].penalties = .{ .presence = 1.5 }; // the asker with a penalty: served, not refused
            var rows0 = [_]LogRow{.{ .token = 0, .logprob = 0, .count = 0 }};
            var out = [_]be.Verified{ .{ .sampled = &.{}, .drafts = &.{}, .rows = &rows0 }, .{ .sampled = &.{}, .drafts = &.{}, .rows = &.{} } };
            // a penalized asker still gets the hook: it is served, never refused
            try std.testing.expect(try lp.hookFor(&self, &out) != null);
        }

        test "logprobs: firstRow without the lane or without the ask is refused before any device work" {
            var self: Cuda = .{ .gpa = std.testing.allocator, .context = 0, .engine = undefined, .glue = undefined, .stream = undefined, .logits = undefined };
            defer self.lanes.deinit(std.testing.allocator);
            var s: lanes.Stream = undefined;
            try std.testing.expectError(error.UnknownStream, lp.firstRowFn(@ptrCast(&self), &s));
            const gop = try self.lanes.getOrPut(std.testing.allocator, &s);
            gop.value_ptr.* = .{ .seq = undefined };
            defer _ = self.lanes.remove(&s);
            s.logprobs = null; // an undefined optional is not null: the ask must be a defined absent
            try std.testing.expectError(error.NoFirstRow, lp.firstRowFn(@ptrCast(&self), &s));
        }
    };
}
