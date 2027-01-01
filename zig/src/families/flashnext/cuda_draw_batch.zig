const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Shared verify reductions have one completion; row checks and draws retain stream order.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const draw = @import("cuda_mtp_draw.zig").NS(S);
        const vocab = @import("cuda_prompt_wt.zig").NS(S).vocab;
        const environment = @import("sys").environment;
        const full = @import("core").proposal_rows.Scores{ .vocab = vocab, .logical = vocab, .stride = vocab };
        pub const rows_max = mtp.round_rows;
        pub const vals_at = rows_max * 16;
        pub const cols_at = vals_at + rows_max * draw.topk_max * 2;
        pub const bytes = cols_at + rows_max * draw.topk_max * 4;

        pub fn setting(raw: ?[]const u8) !bool {
            return environment.value(bool, "TF_FLASHNEXT_BATCH_DRAWS", raw, true);
        }
        pub fn enabled() !bool {
            return environment.read(bool, "TF_FLASHNEXT_BATCH_DRAWS", true);
        }

        pub const Batch = struct {
            device: cuda.DeviceBuffer,
            scores: cuda.DeviceBuffer,
            host: []align(8) u8,
            on: bool,
            waiter: ?*cuda.host_wait.Waiter = null,
            pub fn init(a: std.mem.Allocator, driver: *cuda.Driver, on: bool, columns: usize) !Batch {
                var b = try cuda.DeviceBuffer.alloc(driver, bytes);
                errdefer b.free();
                var scores = try cuda.DeviceBuffer.alloc(driver, @import("cuda_draft_draw.zig").NS(S).scoreBytes(columns));
                errdefer scores.free();
                const words = try a.alloc(u64, bytes / 8);
                errdefer a.free(words);
                const waiter = try a.create(cuda.host_wait.Waiter);
                waiter.* = .{};
                return .{ .scores = scores, .device = b, .host = std.mem.sliceAsBytes(words), .on = on, .waiter = waiter };
            }
            pub fn deinit(b: *Batch, a: std.mem.Allocator) void {
                if (b.waiter) |w| {
                    w.deinit();
                    a.destroy(w);
                }
                b.scores.free();
                b.device.free();
                a.free(std.mem.bytesAsSlice(u64, b.host));
            }
            /// Waits for `st` through the owned WFE waiter when present, else `st.synchronize()`.
            pub fn sync(b: Batch, st: cuda.Stream) !void {
                if (b.waiter) |w| return w.synchronize(st);
                return st.synchronize();
            }
            pub fn best(b: Batch, row: usize) [4]f32 {
                return std.mem.bytesToValue([4]f32, b.host[row * 16 ..][0..16]);
            }
            pub fn vals(b: Batch, row: usize, k: usize) []const u16 {
                return @alignCast(std.mem.bytesAsSlice(u16, b.host[vals_at + row * k * 2 ..][0 .. k * 2]));
            }
            pub fn cols(b: Batch, row: usize, k: usize) []const i32 {
                return @alignCast(std.mem.bytesAsSlice(i32, b.host[cols_at + row * k * 4 ..][0 .. k * 4]));
            }
        };

        /// A different top_k falls back; a prefix of another K's column-ordered set would change the draw.
        pub fn matching(sm: ?mtp.Sampling, masks: []const u32, k: usize) bool {
            return masks.len == 0 and (!mtp.isSampled(sm) or (draw.usable(sm.?) and sm.?.top_k == k));
        }

        /// A plain draft's draws read its own scores, so its rows go there; a paged one's read them in place.
        fn ownRows(st: cuda.Stream, d: *mtp.Draft, scores: u64, row0: usize) !void {
            if (d.logit_paged) return;
            try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(d.logits.ptr, scores + row0 * vocab * 2, d.rows * vocab * 2, st.handle), "cuMemcpyDtoDAsync");
        }

        pub fn drawsMany(h: anytype, st: cuda.Stream, a: std.mem.Allocator, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32) !void {
            return drawsManyReady(h, st, a, scores, ds, sms, masks, outs, false);
        }

        pub fn drawsManyReady(h: anytype, st: cuda.Stream, a: std.mem.Allocator, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32, best_ready: bool) !void {
            if (ds.len != sms.len or ds.len != masks.len or ds.len != outs.len) return error.ProposalScoreShape;
            const b = h.draw_batch;
            // Precomputed greedy argmax is only valid for shared, unmasked, un-sampled batches.
            if (best_ready) {
                if (!b.on or ds.len <= 1) return error.ProposalScoreShape;
                for (sms, masks) |sm, mask| {
                    if (mtp.isSampled(sm) or mask.len != 0) return error.ProposalScoreShape;
                }
            }
            var rows: usize = 0;
            var k: usize = 0;
            var greedy = false;
            for (ds, sms, masks) |d, sm, mask| {
                rows += d.rows;
                if (mask.len != 0) continue;
                if (!mtp.isSampled(sm)) greedy = true else if (k == 0 and draw.usable(sm.?)) k = sm.?.top_k;
            }
            if (rows > rows_max) return error.ProposalScoreShape;
            // a lone stream has nothing to share: its own draw skips the group's whole-buffer download
            const group = b.on and ds.len > 1;
            if (group and (greedy or k != 0)) {
                if (greedy and !best_ready) try h.best(st, scores, vocab, vocab, rows, b.device.ptr);
                if (k != 0) try h.topk(st, scores, vocab, vocab, rows, k, b.device.ptr + vals_at, b.device.ptr + cols_at);
                try b.sync(st);
                try cuda.memory.download(st.d, b.device.ptr, b.host);
            }
            var row0: usize = 0;
            for (ds, sms, masks, outs) |d, sm, mask, out| {
                defer row0 += d.rows;
                if (!group or !matching(sm, mask, k)) {
                    try ownRows(st, d, scores, row0);
                    try draw.draws(h, st, a, d, sm, mask, out);
                    continue;
                }
                var pending: [mtp.max_rows]u32 = undefined;
                if (mtp.isSampled(sm)) {
                    for (pending[0..d.rows], 0..) |*tok, r| tok.* = draw.drawTopk(a, b.vals(row0 + r, k), b.cols(row0 + r, k), null, d.fed0 + 1 + r, sm.?) catch |err| {
                        if (err == error.ProposalNonfinite) {
                            try ownRows(st, d, scores, row0);
                            try draw.badCandidates(h, st, d, r);
                        }
                        return err;
                    };
                } else {
                    for (0..d.rows) |r| _ = full.pickBest(b.best(row0 + r)) catch |err| {
                        draw.badVerify(d, r, b.best(row0 + r), null, false);
                        return err;
                    };
                    for (pending[0..d.rows], 0..) |*tok, r| tok.* = try full.pickBest(b.best(row0 + r));
                }
                @memcpy(out[0..d.rows], pending[0..d.rows]);
            }
        }

        test "Flash Next batch draws: the environment flag rejects bad values by name" {
            try std.testing.expect(try setting(null));
            try std.testing.expect(try setting("1"));
            try std.testing.expect(!try setting("0"));
            for ([_][]const u8{ "", "2", "true", "-1", " 1" }) |s| try std.testing.expectError(error.InvalidEnvironment, setting(s));
        }
    };
}
