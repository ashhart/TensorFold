const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Target-side verify, rollback, and reduction helpers for Flash Next's external DFlash2 drafter.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_bytes = @import("cuda_mtp_bytes.zig").NS(S);
        const mtp_draw = @import("cuda_mtp_draw.zig").NS(S);
        const draw_batch = @import("cuda_draw_batch.zig").NS(S);
        const roll = @import("cuda_mtp_roll.zig").NS(S);

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
            if (n == 0) return;
            try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
        }

        fn lateCtl(stream: cuda.Stream, d: *const mtp.Draft) !void {
            try stream.d.check(stream.d.api.cuMemsetD32Async(d.log.?.ptr, d.log_first | d.pending << 16, 1, stream.handle), "cuMemsetD32Async");
        }

        /// Lightweight target-verify reduction helpers matching mtp.Head's interface for draws/drawsMany.
        pub const Verify = struct {
            verify_mod: cuda.Module,
            best_fn: cuda.Function,
            split_fns: [2]cuda.Function,
            split: ?cuda.DeviceBuffer,
            topk_fn: cuda.Function,
            draw_batch: draw_batch.Batch,

            pub fn init(gpa: std.mem.Allocator, driver: *const cuda.Driver) !Verify {
                var verify_mod = try cuda.Module.load(driver, cuda.kernels.flashnext_mtp);
                errdefer verify_mod.unload();
                const best_fn = try verify_mod.function("fn_row_best");
                const split_fns = .{ try verify_mod.function("fn_row_best_max"), try verify_mod.function("fn_row_best_sum") };
                const topk_fn = try verify_mod.function("fn_row_topk");
                const zeros = try gpa.alloc(u8, mtp_bytes.split_bytes);
                defer gpa.free(zeros);
                @memset(zeros, 0);
                var split = try cuda.DeviceBuffer.fromHost(driver, zeros);
                errdefer split.free();
                const batch_on = try draw_batch.enabled();
                var db = try draw_batch.Batch.init(gpa, @constCast(driver), batch_on, 1);
                errdefer db.deinit(gpa);
                return .{
                    .verify_mod = verify_mod,
                    .best_fn = best_fn,
                    .split_fns = split_fns,
                    .split = split,
                    .topk_fn = topk_fn,
                    .draw_batch = db,
                };
            }

            pub fn deinit(self: *Verify, gpa: std.mem.Allocator) void {
                self.draw_batch.deinit(gpa);
                if (self.split) |*b| b.free();
                self.verify_mod.unload();
                self.* = undefined;
            }

            fn bestSplit(self: *const Verify, stream: cuda.Stream, scratch_ptr: u64, scores: u64, v: usize, ld: usize, rows: usize, out: u64) !void {
                const part = scratch_ptr;
                const sums = part + mtp.round_rows * 32 * 8;
                const done = sums + mtp.round_rows * 32 * 4;
                const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = 32 };
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(cint(v));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(part);
                try cuda.launch.launch(self.split_fns[0], .{ .grid = grid, .block = .{ .x = 32 } }, stream, &a);
                var b: cuda.Args = .{};
                b.add(scores);
                b.add(cint(v));
                b.add(@as(c_longlong, @intCast(ld)));
                b.add(part);
                b.add(sums);
                b.add(done);
                b.add(out);
                try cuda.launch.launch(self.split_fns[1], .{ .grid = grid, .block = .{ .x = 32 } }, stream, &b);
            }

            pub fn topk(self: *const Verify, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, k: usize, out_v: u64, out_c: u64) !void {
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(cint(v));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(cint(k));
                a.add(out_v);
                a.add(out_c);
                try cuda.launch.launch(self.topk_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a);
            }

            pub fn best(self: *const Verify, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, out: u64) !void {
                if (self.split) |b| if (rows > 0 and rows <= mtp.round_rows) return self.bestSplit(stream, b.ptr, scores, v, ld, rows, out);
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(cint(v));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(out);
                try cuda.launch.launch(self.best_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a);
            }

            fn bestHook(ctx: *const anyopaque, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, out: u64) anyerror!void {
                const self: *const Verify = @ptrCast(@alignCast(ctx));
                return self.best(stream, scores, v, ld, rows, out);
            }

            pub fn draws(self: *const Verify, gpa: std.mem.Allocator, stream: cuda.Stream, d: *mtp.Draft, sm: ?mtp.Sampling, masks: []const u32, out: []u32) !void {
                return mtp_draw.draws(self, stream, gpa, d, sm, masks, out);
            }

            pub fn drawsMany(self: *const Verify, gpa: std.mem.Allocator, stream: cuda.Stream, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32) !void {
                return draw_batch.drawsMany(self, stream, gpa, scores, ds, sms, masks, outs);
            }

            pub fn drawsManyReady(self: *const Verify, gpa: std.mem.Allocator, stream: cuda.Stream, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32, ready: bool) !void {
                return draw_batch.drawsManyReady(self, stream, gpa, scores, ds, sms, masks, outs, ready);
            }
        };

        /// Flush pending DeltaNet log rows into the sequence's states in place.
        pub fn flushLate(e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft) !void {
            if (d.log == null or d.pending == 0) return;
            if (d.open) return error.CannotRewind;
            try lateCtl(stream, d);
            var li: usize = 0;
            for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
                if (!lw.linear) continue;
                defer li += 1;
                const lk = d.keep.layers[layer];
                var a: cuda.Args = .{};
                a.add(@as(u64, 0));
                a.add(lk.log);
                a.add(lk.log_ctl);
                a.add(cint(batch.late_rows));
                a.add(cint(batch.late_rows));
                a.add(seq.state[li].ptr);
                a.add(seq.state[li].ptr);
                a.add(cint(0));
                a.add(@as(u64, 0));
                try cuda.launch.launch(e.batch_k.chain_late, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
            }
            d.log_first = 0;
            d.pending = 0;
        }

        fn lateBefore(e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, n: usize) !bool {
            if (d.log == null) return n > 1;
            if (d.pending + n > batch.late_rows) try flushLate(e, stream, seq, d);
            if (n == 1 and d.pending == 0) return false;
            try lateCtl(stream, d);
            return true;
        }

        /// Drains `stream` before clearing a held decode graph; skips draining when none is held.
        fn clearRoundGraph(e: *prompt.Engine, stream: cuda.Stream) !void {
            if (e.round_graph.exec == null) return;
            const d = cuda.keyed_graph.drain(stream);
            if (d.drained) e.round_graph.clear();
            if (d.err) |err| return err;
        }

        /// Lone target verify pass over `ids` capturing rollback state + target taps.
        pub fn verify(comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, vops: *const Verify, taps: batch.Taps, ids: []const u32) !void {
            try clearRoundGraph(e, stream);
            const n = ids.len;
            if (!mtp.rowsOk(n)) return error.WindowTooWide;
            if (seq.fed + n > seq.cap) return error.PromptTooLong;
            if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            d.settle(seq);
            const keeps = try lateBefore(e, stream, seq, d, n);
            d.fed0 = seq.fed;
            d.rows = n;
            d.history = seq.history;
            @memcpy(d.ids[0..n], ids);
            const gtail = @import("cuda_graph_tail.zig").NS(S);
            const folded = gtail.on() and e.collective == null and !parts.verifyHostLogits();
            const best_in = folded and d.best_ahead;
            d.best_ahead = false;
            d.best_queued = false;
            const tail: gtail.Tail = .{
                .before = if (keeps) .{ .dst = d.saved.ptr + d.layout.tail_at, .src = seq.tail.ptr, .n = wt.ple_tail_n * wt.wide * 2 } else .{},
                .after = if (keeps) .{ .dst = d.saved.ptr + d.layout.nrow_at, .n = n * wt.wide * 2 } else .{},
                .best_ctx = if (best_in) vops else null,
                .best_fn = if (best_in) Verify.bestHook else null,
                .scores = if (best_in) d.logits.ptr else 0,
                .vocab = if (best_in) wt.vocab else 0,
                .rows = if (best_in) n else 0,
                .best = if (best_in) d.best.ptr else 0,
            };
            const hooks: batch.Hooks = .{
                .logits = .all,
                .logits_out = d.logits.ptr,
                .keep = if (keeps) &d.keep else null,
                .taps = taps,
                .tail = if (folded) &tail else null,
                .host_logits = parts.verifyHostLogits(),
                .scratch_origin = .dflash2_verify,
            };
            if (!folded and keeps) try copyAsync(stream, d.saved.ptr + d.layout.tail_at, seq.tail.ptr, wt.ple_tail_n * wt.wide * 2);
            try e.forward(Tri, tri, seq, ids, hooks);
            if (!folded and keeps) try copyAsync(stream, d.saved.ptr + d.layout.nrow_at, e.batch_s.?.ple_nrow, n * wt.wide * 2);
            d.best_queued = best_in;
            d.open = keeps;
        }

        /// Shared multi-stream target verify pass capturing per-lane rollback state + target taps.
        pub fn verifyMany(comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, taps_ptrs: []const u64, tap_spec: batch.Taps, idss: []const []const u32, out: u64) !void {
            return verifyManyBest(Tri, tri, e, stream, seqs, ds, taps_ptrs, tap_spec, idss, out, null);
        }

        pub fn verifyManyBest(comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, taps_ptrs: []const u64, tap_spec: batch.Taps, idss: []const []const u32, out: u64, greedy_best: ?@import("cuda_head_screen.zig").NS(S).GreedyBestOut) !void {
            for (seqs, idss, ds) |seq, ids, d| {
                if (!mtp.rowsOk(ids.len)) return error.WindowTooWide;
                if (seq.fed + ids.len > seq.cap) return error.PromptTooLong;
                if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            }
            try clearRoundGraph(e, stream);
            const wins = try e.gpa.alloc(prompt.Engine.Window, seqs.len);
            defer e.gpa.free(wins);
            for (seqs, ds, taps_ptrs, idss, wins) |seq, d, taps_ptr, ids, *w| {
                const n = ids.len;
                d.settle(seq);
                const keeps = try lateBefore(e, stream, seq, d, n);
                d.fed0 = seq.fed;
                d.rows = n;
                d.history = seq.history;
                @memcpy(d.ids[0..n], ids);
                if (keeps) try copyAsync(stream, d.saved.ptr + d.layout.tail_at, seq.tail.ptr, wt.ple_tail_n * wt.wide * 2);
                w.* = .{ .seq = seq, .ids = ids, .keep = if (keeps) &d.keep else null, .logits = 0, .taps = taps_ptr };
            }
            try e.windowsWithTapsBest(Tri, tri, wins, out, greedy_best, tap_spec);
            var row0: usize = 0;
            for (ds, idss, wins) |d, ids, w| {
                const keeps = w.keep != null;
                if (keeps) try copyAsync(stream, d.saved.ptr + d.layout.nrow_at, e.batch_s.?.ple_nrow + row0 * wt.wide * 2, ids.len * wt.wide * 2);
                d.open = keeps;
                row0 += ids.len;
            }
        }

        /// Rollback GDN/QSA/PLE state to the first `keep` rows of the last verify window (idempotent).
        pub fn rollback(e: *prompt.Engine, st: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, keep: usize) !void {
            try clearRoundGraph(e, st);
            if (keep == 0 or keep > d.rows) return error.CannotRewind;
            if (keep == d.rows) return d.settle(seq);
            if (!d.open) return error.CannotRewind;
            const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
            const k = &e.batch_k;
            if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
            for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
                _ = try k.gdnSet(lw.heads);
                if (!lw.heads.eql(seq.heads)) return error.DraftHeads;
            };
            seq.fed = d.fed0 + keep;
            var hist = d.history;
            for (d.ids[0..keep]) |t| hist = .{ hist[1], t };
            seq.history = hist;
            if (d.log != null) {
                const Rig = struct {
                    e: *prompt.Engine,
                    st: cuda.Stream,
                    pub fn stream(r: @This()) cuda.Stream {
                        return r.st;
                    }
                };
                try roll.lateRoll(Rig{ .e = e, .st = st }, seq, d, keep);
                d.keptLate(keep);
                d.rows = keep;
                d.open = false;
                return;
            }
            try roll.replay(e, s, seq, d, keep);
            d.rows = keep;
            d.open = false;
        }
    };
}
