const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A partial keep: the kept rows replayed over the DeltaNet layers (as a graph), or moved on with pending rows.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const loop_graphs = @import("cuda_loop_graphs.zig").NS(S);
        const std = @import("std");

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// fn_late_roll: each DeltaNet layer's conv window and the n-gram tail from their saved copies, `keep` rows on.
        pub fn lateRoll(o: anytype, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
            var t: parts.RollJobs = .{};
            var n: usize = 0;
            const proj_stride: c_longlong = @intCast(if (d.log != null) gdn.conv_dim else gdn.proj_width);
            for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
                if (!lw.linear) continue;
                const lk = d.keep.layers[layer];
                t.j[n] = .{ .win = seq.conv[n].ptr, .hist = lk.hist, .rows = lk.proj, .stride = proj_stride, .taps = @intCast(gdn.taps - 1), .c = @intCast(gdn.conv_dim) };
                n += 1;
            }
            t.j[n] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wt.wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wt.wide) };
            n += 1;
            t.n = @intCast(n);
            try rollJobs(o, &t, keep);
            // --loop-adapter: extra pass DeltaNet slots past linear_n move the same way (own saved rows)
            if (d.loop) |*x| {
                var u: parts.RollJobs = .{};
                for (0..x.slots.len) |j| {
                    const lk = x.keepOf(j);
                    u.j[@intCast(u.n)] = .{ .win = seq.conv[wt.linear_n + j].ptr, .hist = lk.hist, .rows = lk.proj, .stride = proj_stride, .taps = @intCast(gdn.taps - 1), .c = @intCast(gdn.conv_dim) };
                    u.n += 1;
                    if (u.n == parts.roll_jobs_max or j + 1 == x.slots.len) {
                        try rollJobs(o, &u, keep);
                        u = .{};
                    }
                }
            }
        }

        fn rollJobs(o: anytype, t: *const parts.RollJobs, keep: usize) !void {
            if (t.n == 0) return;
            var a: cuda.Args = .{};
            a.add(t.*);
            a.add(cint(keep));
            const widest = @max(gdn.conv_dim, wt.wide);
            try cuda.launch.launch(o.e.batch_k.late_roll, .{ .pdl = o.e.batch_k.pdl, .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(t.n) }, .block = .{ .x = 256 } }, o.e.stream.*, &a);
        }

        /// The kept rows replayed on the window's start state (device work alone: a graph holds it).
        const Replay = struct {
            e: *prompt.Engine,
            st: cuda.Stream,
            s: *parts.Scratch,
            seq: *prompt.Seq,
            d: *Draft,
            keep: usize,

            pub fn run(r: @This()) !void {
                const k = &r.e.batch_k;
                try copyAsync(r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.tail_at, wt.ple_tail_n * wt.wide * 2);
                try shift(k, r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.nrow_at, wt.wide, r.keep, wt.ple_tail_n, wt.wide);
                var li: usize = 0;
                for (r.e.layers[0..r.e.n_layers], 0..) |*lw, layer| {
                    if (!lw.linear) continue;
                    defer li += 1;
                    try r.slot(lw, li, r.d.keep.layers[layer]);
                }
                // --loop-adapter: each extra pass's DeltaNet slots past linear_n, on their base layer's weights
                if (r.d.loop) |*x| for (x.slots, 0..) |sl, j| try r.slot(&r.e.layers[sl.layer], wt.linear_n + j, x.keeps[sl.pass - 1].layers[sl.layer]);
            }

            /// One DeltaNet slot `li`: its conv window back from `lk`, the kept rows fronted and chained on its state.
            fn slot(r: @This(), lw: anytype, li: usize, lk: parts.LayerKeep) !void {
                const k = &r.e.batch_k;
                const rs = r.s;
                // the sequence's state is still the window's start (the pass wrote its end state to the spare)
                const h = lw.heads;
                const g = try k.gdnSet(h);
                try copyAsync(r.st, r.seq.conv[li].ptr, lk.hist, r.d.layout.conv);
                var f: cuda.Args = .{};
                for ([_]u64{ lk.proj, r.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, rs.gq, rs.gk, rs.gv, rs.ggb }) |v| f.add(v);
                try cuda.launch.launch(g.front, .{ .pdl = k.pdl, .grid = .{ .x = @intCast(r.keep), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, r.st, &f);
                var a: cuda.Args = .{};
                for ([_]u64{ rs.gq, rs.gk, rs.gv, rs.ggb, r.seq.state[li].ptr }) |v| a.add(v);
                a.add(cint(r.keep));
                a.add(rs.ys);
                try cuda.launch.launch(g.chain, .{ .pdl = k.pdl, .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, r.st, &a);
                try shift(k, r.st, r.seq.conv[li].ptr, lk.proj, h.projWidth(), r.keep, gdn.taps - 1, h.convDim());
            }
        };

        /// The replay of `keep` kept rows; its ~146 launches as one graph.
        pub fn replay(e: *prompt.Engine, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
            return graphed(e, s, seq, d, keep, Replay{ .e = e, .st = e.stream.*, .s = s, .seq = seq, .d = d, .keep = keep });
        }

        /// `r` as the engine's rollback graph for these buffers and rows.
        pub fn graphed(e: anytype, s: *const parts.Scratch, seq: anytype, d: anytype, keep: usize, r: anytype) !void {
            if (!window_graph.enabled()) return r.run();
            var key: window_graph.RollbackKey = .init(seq, d, keep, s);
            // --loop-adapter: extra slot states are already in key; each extra pass Keep (saved rows) joins
            if (looped(d)) {
                if (!loop_graphs.graphsOn()) return r.run();
                var g: loop_graphs.Digest = .{};
                g.keep(&d.keep);
                key = loop_graphs.extend(key, g.final());
            }
            try e.graphs.rollback.run(e.gpa, e.stream.*, key, r);
        }

        fn looped(d: anytype) bool {
            const D = @TypeOf(d.*);
            return @hasField(D, "loop") and d.loop != null;
        }

        fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
            if (n == 0) return;
            try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
        }

        fn shift(k: *const parts.Kernels, st: cuda.Stream, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
            var a: cuda.Args = .{};
            a.add(win);
            a.add(rows_ptr);
            a.add(@as(c_longlong, @intCast(stride)));
            a.add(cint(n));
            a.add(cint(taps));
            a.add(cint(c));
            try cuda.launch.launch(k.shift, .{ .pdl = k.pdl, .grid = .{ .x = @intCast((c + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
        }
    };
}
