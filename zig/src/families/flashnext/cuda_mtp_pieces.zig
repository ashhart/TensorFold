//! The draft head's passes as kernels alone (their ids staged first), so a graph can hold them on any rank.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const window_graph = @import("cuda_window_graph.zig");
const zs = @import("cuda_zero_slice.zig");
const gdn_rec = @import("cuda_gdn_recover.zig");
const parts = @import("cuda_batch_state.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const eps = wt.eps;
const fc_sk = mtp.fc_sk;
const pss_n = mtp.pss_n;

/// One piece of forwardHead: the head's layer over `m` rows from `input` (main-model streams), scored when `score`.
pub fn Piece(comptime O: type, comptime P: type) type {
    return struct {
        o: O,
        p: *P,
        d: *mtp.Draft,
        input: u64,
        m: usize,
        last: bool,
        score: bool,
        /// A prompt piece keeps only its KV/indexer caches; its proposal outputs are never read.
        kv_only: bool = false,

        pub fn run(r: @This()) !void {
            const pp = r.p;
            const ps = pp.s;
            const ee = r.o.e;
            const t = r.o.tri;
            const hh = r.o.h;
            const m = r.m;
            pp.pending = null;
            // the embedding branch: the token's row (stream 0 of the four copies), normed, fc_embedding
            if (ee.table.dense) {
                try t.embedDense(ps.ids, ee.table.w.ptr, ps.ple_keys, dims, streams, m);
            } else {
                try t.embed(ps.ids, ee.table.w.ptr, ee.table.s.ptr, ee.table.b.ptr, ps.ple_keys, dims, streams, m);
            }
            try @import("cuda_media.zig").injectNext(r.d.media, ee.stream.*, ps.ple_keys, r.d.len, m);
            try t.rmsnorm(ps.ple_keys, hh.norm_e.ptr, ps.mixed, ps.xsm, eps, wide, m, dims, dims);
            const esk = try pp.lane(ps.mixed, ps.xsm, hh.fc_e, ps.dummy, ps.part, m, fc_sk);
            try pp.sumSlices(ps.part, ps.branch, true, m * dims, esk);
            // the hidden branch: the four streams normed as one row, fc_hidden on each stream
            try t.rmsnorm(r.input, hh.norm_h.ptr, ps.norm, ps.gq, eps, wide, m, wide, wide);
            const hsk = try pp.lane(ps.norm, ps.gq, hh.fc_h, ps.dummy, ps.part, streams * m, fc_sk);
            try pp.sumSlices(ps.part, ps.ple_gated, true, streams * m * dims, hsk);
            try t.addStreams(ps.branch, ps.ple_gated, ps.h, m, dims, streams);
            // the layer: attention over the head's own cache, its experts
            try pp.writeback(0, m);
            try pp.readout(hh.layer.attn_hc, 0, m);
            if (r.kv_only) {
                try pp.attnBlockCache(&hh.layer, 0);
                return;
            }
            try pp.attnBlock(&hh.layer, 0);
            try t.hcWriteback(ps.h, ps.h, ps.pss, ps.part, "*fp32", ps.inj, ps.dummy, "*bf16", ps.dummy, "*bf16", m * dims, m, dims, streams, 4, 1, 1, pp.out_slices);
            // the cache is written; only the call's last row reaches d.out, so the experts run on it alone
            if (!r.last) return;
            if (m > 1) {
                try pp.copy(ps.h, ps.h + (m - 1) * wide * 2, wide * 2);
                try pp.copy(ps.pss, ps.pss + (m - 1) * pss_n * 4, pss_n * 4);
                pp.rows = 1;
            }
            try pp.readout(hh.layer.mlp_hc, 0, 1);
            try pp.moeBlock(&hh.layer);
            pp.pending = 0;
            try pp.writeback(0, 1);
            try pp.copy(r.d.out.ptr, ps.h, wide * 2);
            if (!r.score) return;
            // the last row's streams and sums are at row 0, where the captured kernels' pointers stay aligned
            try pp.readout(hh.mixer, 0, 1);
            try hh.project(pp, ps.mixed, ps.xsm, r.d.dlogits.ptr, 1);
        }
    };
}

/// A piece as its graph, keyed by what its kernels read (eagerly with media); the head's layer runs no collective.
pub fn runPiece(one: anytype, score_rows: u64) !void {
    const e = one.o.e;
    const d = one.d;
    const s = one.p.s;
    if (comptime @hasField(@TypeOf(one.o), "h")) {
        const hh = one.o.h;
        if (zs.spends(hh.fc_e.native != null, fc_sk, one.m, dims, s.cap) or
            zs.spends(hh.fc_h.native != null, fc_sk, streams * one.m, dims, s.cap))
        {
            s.part_zero = false;
        }
    }
    if (one.kv_only or !window_graph.enabled() or d.media != null) return one.run();
    const key: window_graph.HeadKey = .init(d, one.m, one.last, one.score, one.input, s, score_rows);
    try e.graphs.head.run(e.gpa, e.stream.*, key, one);
}

/// A group of lanes' rows in one head pass (headGroup), `total` rows staged: each lane's last row its own.
pub fn Group(comptime O: type, comptime P: type, comptime G: type) type {
    return struct {
        o: O,
        p: *P,
        group: G,
        total: usize,

        pub fn run(r: @This()) !void {
            const pp = r.p;
            const ps = pp.s;
            const ee = r.o.e;
            const t = r.o.tri;
            const hh = r.o.h;
            const tot = r.total;
            const rec = if (r.group.ds.len >= 2 and r.group.ds.len <= gdn_rec.max_lanes) pp.k.gdn_recover else null;
            const dev_ok = if (@hasField(@TypeOf(ps.*), "lanes_dev_head_ok")) ps.lanes_dev_head_ok and rec != null else false;
            pp.pending = null;
            if (ee.table.dense) {
                try t.embedDense(ps.ids, ee.table.w.ptr, ps.ple_keys, dims, streams, tot);
            } else {
                try t.embed(ps.ids, ee.table.w.ptr, ee.table.s.ptr, ee.table.b.ptr, ps.ple_keys, dims, streams, tot);
            }
            try t.rmsnorm(ps.ple_keys, hh.norm_e.ptr, ps.mixed, ps.xsm, eps, wide, tot, dims, dims);
            const esk = try pp.lane(ps.mixed, ps.xsm, hh.fc_e, ps.dummy, ps.part, tot, fc_sk);
            try pp.sumSlices(ps.part, ps.branch, true, tot * dims, esk);
            // each lane's rows of main-model streams, side by side (the head reads them as one block of rows)
            var row0: usize = 0;
            if (dev_ok) {
                var widest: usize = 0;
                for (r.group.nexts) |nx| widest = @max(widest, nx.len);
                try rec.?.batchCopyBytesDev(pp.stream, ps.lanes_dev + parts.dev_head_in_off, widest * wide * 2, r.group.ds.len);
            } else if (rec) |rc| {
                var copies: gdn_rec.CopyU4Batch = .{};
                for (r.group.rows, r.group.nexts) |rw, nx| {
                    const dst = ps.ple_nrow + row0 * wide * 2;
                    const bytes = nx.len * wide * 2;
                    if (((dst | rw | bytes) & 15) == 0) {
                        copies.item[@intCast(copies.n)] = .{ .dst = dst, .src = rw, .n_u4 = @intCast(bytes / 16) };
                        copies.n += 1;
                    } else try pp.copy(dst, rw, bytes);
                    row0 += nx.len;
                }
                if (copies.n > 0) try rc.batchCopyU4(pp.stream, copies);
            } else {
                for (r.group.rows, r.group.nexts) |rw, nx| {
                    try pp.copy(ps.ple_nrow + row0 * wide * 2, rw, nx.len * wide * 2);
                    row0 += nx.len;
                }
            }
            try t.rmsnorm(ps.ple_nrow, hh.norm_h.ptr, ps.norm, ps.gq, eps, wide, tot, wide, wide);
            const hsk = try pp.lane(ps.norm, ps.gq, hh.fc_h, ps.dummy, ps.part, streams * tot, fc_sk);
            try pp.sumSlices(ps.part, ps.ple_gated, true, streams * tot * dims, hsk);
            try t.addStreams(ps.branch, ps.ple_gated, ps.h, tot, dims, streams);
            try pp.writeback(0, tot);
            try pp.readout(hh.layer.attn_hc, 0, tot);
            try pp.attnBlock(&hh.layer, 0);
            try t.hcWriteback(ps.h, ps.h, ps.pss, ps.part, "*fp32", ps.inj, ps.dummy, "*bf16", ps.dummy, "*bf16", tot * dims, tot, dims, streams, 4, 1, 1, pp.out_slices);
            try pp.readout(hh.layer.mlp_hc, 0, tot);
            try pp.moeBlock(&hh.layer);
            pp.pending = 0;
            try pp.writeback(0, tot);
            // each lane's last row: its d.out, and gathered to row i for the draft head (row i <= its last row)
            row0 = 0;
            if (dev_ok) {
                const lanes_n = r.group.ds.len;
                try rec.?.batchCopyU4Dev(pp.stream, ps.lanes_dev + parts.dev_head_dout_off, (wide * 2) / 16, lanes_n);
                if (r.group.scores and tot > lanes_n) {
                    try rec.?.batchCopyU4Dev(pp.stream, ps.lanes_dev + parts.dev_head_h_off, (wide * 2) / 16, lanes_n);
                    try pp.copy(ps.h, ps.ple_nrow, lanes_n * wide * 2);
                    try rec.?.batchCopyU4Dev(pp.stream, ps.lanes_dev + parts.dev_head_pss_off, (pss_n * 4) / 16, lanes_n);
                    try pp.copy(ps.pss, ps.ple_part, lanes_n * pss_n * 4);
                }
            } else if (rec) |rc| {
                var dout_cp: gdn_rec.CopyU4Batch = .{};
                var h_cp: gdn_rec.CopyU4Batch = .{};
                var pss_cp: gdn_rec.CopyU4Batch = .{};
                var any_gather = false;
                for (r.group.ds, r.group.nexts, 0..) |d, nx, i| {
                    const last = row0 + nx.len - 1;
                    const h_src = ps.h + last * wide * 2;
                    if (((d.out.ptr | h_src | (wide * 2)) & 15) == 0) {
                        dout_cp.item[@intCast(dout_cp.n)] = .{ .dst = d.out.ptr, .src = h_src, .n_u4 = @intCast((wide * 2) / 16) };
                        dout_cp.n += 1;
                    } else try pp.copy(d.out.ptr, h_src, wide * 2);
                    if (r.group.scores) {
                        if (last != i) any_gather = true;
                        h_cp.item[@intCast(h_cp.n)] = .{ .dst = ps.ple_nrow + i * wide * 2, .src = h_src, .n_u4 = @intCast((wide * 2) / 16) };
                        h_cp.n += 1;
                        pss_cp.item[@intCast(pss_cp.n)] = .{ .dst = ps.ple_part + i * pss_n * 4, .src = ps.pss + last * pss_n * 4, .n_u4 = @intCast((pss_n * 4) / 16) };
                        pss_cp.n += 1;
                    }
                    row0 += nx.len;
                }
                if (dout_cp.n > 0) try rc.batchCopyU4(pp.stream, dout_cp);
                if (r.group.scores and any_gather) {
                    const lanes_n = r.group.ds.len;
                    try rc.batchCopyU4(pp.stream, h_cp);
                    try pp.copy(ps.h, ps.ple_nrow, lanes_n * wide * 2);
                    try rc.batchCopyU4(pp.stream, pss_cp);
                    try pp.copy(ps.pss, ps.ple_part, lanes_n * pss_n * 4);
                }
            } else {
                for (r.group.ds, r.group.nexts, 0..) |d, nx, i| {
                    const last = row0 + nx.len - 1;
                    try pp.copy(d.out.ptr, ps.h + last * wide * 2, wide * 2);
                    if (r.group.scores and last != i) {
                        try pp.copy(ps.h + i * wide * 2, ps.h + last * wide * 2, wide * 2);
                        try pp.copy(ps.pss + i * pss_n * 4, ps.pss + last * pss_n * 4, pss_n * 4);
                    }
                    row0 += nx.len;
                }
            }
            if (!r.group.scores) return;
            const lanes_n = r.group.ds.len;
            try pp.readout(hh.mixer, 0, lanes_n);
            const n_ids = hh.ids.len;
            _ = try pp.lane(ps.mixed, ps.xsm, hh.draft, ps.head_local, ps.dummy, lanes_n, 1);
            if (dev_ok) {
                try rec.?.batchCopyBytesDev(pp.stream, ps.lanes_dev + parts.dev_head_log_off, n_ids * 2, lanes_n);
            } else if (rec) |rc| {
                var log_cp: gdn_rec.CopyU4Batch = .{};
                const bytes = n_ids * 2;
                for (r.group.ds, 0..) |d, i| {
                    const src = ps.head_local + i * bytes;
                    if (((d.dlogits.ptr | src | bytes) & 15) == 0) {
                        log_cp.item[@intCast(log_cp.n)] = .{ .dst = d.dlogits.ptr, .src = src, .n_u4 = @intCast(bytes / 16) };
                        log_cp.n += 1;
                    } else try pp.copy(d.dlogits.ptr, src, bytes);
                }
                if (log_cp.n > 0) try rc.batchCopyU4(pp.stream, log_cp);
            } else {
                for (r.group.ds, 0..) |d, i| try pp.copy(d.dlogits.ptr, ps.head_local + i * n_ids * 2, n_ids * 2);
            }
            const rk_opt = if (@hasField(@TypeOf(r.group), "reduce_k")) r.group.reduce_k else null;
            if (rk_opt) |rk| {
                const draft_draw = @import("cuda_draft_draw.zig");
                const mtp_draft = @import("cuda_mtp_draft.zig");
                const dev = hh.draw_batch.device.ptr;
                try hh.best(pp.stream, ps.head_local, n_ids, n_ids, lanes_n, dev);
                if (rk != 0) try hh.topk(pp.stream, ps.head_local, n_ids, n_ids, lanes_n, rk, dev + mtp_draft.valsAt(draft_draw.lanes_max), dev + mtp_draft.colsAt(draft_draw.lanes_max));
            }
        }
    };
}

/// A group as its graph, keyed by each lane's draft buffers, rows and geometry, then the scratch.
pub fn runGroup(run: anytype, score_rows: u64) !void {
    const e = run.o.e;
    const s = run.p.s;
    if (comptime @hasField(@TypeOf(run.o), "h")) {
        const hh = run.o.h;
        if (zs.spends(hh.fc_e.native != null, fc_sk, run.total, dims, s.cap) or
            zs.spends(hh.fc_h.native != null, fc_sk, streams * run.total, dims, s.cap))
        {
            s.part_zero = false;
        }
    }
    if (!window_graph.enabled()) return run.run();
    const rk_opt = if (@hasField(@TypeOf(run.group), "reduce_k")) run.group.reduce_k else null;
    const dev_ok = if (@hasField(@TypeOf(s.*), "lanes_dev_head_ok")) s.lanes_dev_head_ok else false;
    const best_dev = if (rk_opt != null and @hasField(@TypeOf(run.o), "h")) run.o.h.draw_batch.device.ptr else 0;
    const key: window_graph.HeadManyKey = .initPooled(run.group.ds, run.group.nexts, run.group.rows, run.total, run.group.scores, s, score_rows, rk_opt, dev_ok, best_dev);
    try e.graphs.head_many.run(e.gpa, e.stream.*, key, run);
}
