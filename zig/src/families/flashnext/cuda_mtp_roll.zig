//! A partial keep: the kept rows replayed over the DeltaNet layers (as a graph), or moved on with pending rows.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const window_graph = @import("cuda_window_graph.zig");
const std = @import("std");

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// fn_late_roll: each DeltaNet layer's conv window and the n-gram tail from their saved copies, `keep` rows on.
pub fn lateRoll(o: anytype, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    var t: parts.RollJobs = .{};
    var n: usize = 0;
    const proj_stride = if (d.recover_ssm) gdn.conv_dim else gdn.proj_width;
    for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        const lk = d.keep.layers[layer];
        t.j[n] = .{ .win = seq.conv[n].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(proj_stride), .taps = @intCast(gdn.taps - 1), .c = @intCast(gdn.conv_dim) };
        n += 1;
    }
    t.j[n] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wt.wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wt.wide) };
    n += 1;
    t.n = @intCast(n);
    var a: cuda.Args = .{};
    a.add(t);
    a.add(cint(keep));
    const widest = @max(gdn.conv_dim, wt.wide);
    try cuda.launch.launch(o.e.batch_k.late_roll, .{ .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(n) }, .block = .{ .x = 256 } }, o.e.stream.*, &a);
}

/// Batched fn_late_roll across multiple streams in one upload + one launch (fallbacks to single-lane rollback).
pub fn lateRollMany(o: anytype, seqs: []const *prompt.Seq, ds: []const *Draft, keeps: []const usize) !void {
    const e = o.e;
    const k = &e.batch_k;
    const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
    const lrl = k.late_roll_lanes orelse {
        for (seqs, ds, keeps) |seq, d, kp| try o.rollback(seq, d, kp);
        return;
    };
    const linear_n = wt.linear_n;
    const jobs_per_lane = linear_n + 1;
    if (ds.len == 0) return;
    if (ds.len == 1 or ds.len * jobs_per_lane > parts.dev_roll_max) {
        for (seqs, ds, keeps) |seq, d, kp| try o.rollback(seq, d, kp);
        return;
    }
    for (seqs, ds, keeps) |seq, d, kp| {
        if (kp == 0 or kp > d.rows) return error.CannotRewind;
        if (kp < d.rows and (!d.open or d.log == null)) return error.CannotRewind;
        if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
    }
    for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
        _ = try k.gdnSet(lw.heads);
        if (!lw.heads.eql(seqs[0].heads)) return error.DraftHeads;
    };
    try s.ready();
    const dev = s.hostLanesDev();
    const jobs: []parts.RollBatchJob = @alignCast(std.mem.bytesAsSlice(parts.RollBatchJob, dev[parts.dev_roll_off .. parts.dev_roll_off + parts.dev_roll_max * @sizeOf(parts.RollBatchJob)]));
    var nj: usize = 0;
    for (seqs, ds, keeps) |seq, d, kp| {
        seq.fed = d.fed0 + kp;
        var hist = d.history;
        for (d.ids[0..kp]) |t| hist = .{ hist[1], t };
        seq.history = hist;
        if (kp == d.rows) {
            d.settle(seq);
            continue;
        }
        var li: usize = 0;
        const proj_stride = if (d.recover_ssm) gdn.conv_dim else gdn.proj_width;
        for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
            if (!lw.linear) continue;
            const lk = d.keep.layers[layer];
            jobs[nj] = .{ .win = seq.conv[li].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(proj_stride), .taps = @intCast(gdn.taps - 1), .c = @intCast(gdn.conv_dim), .keep = @intCast(kp) };
            nj += 1;
            li += 1;
        }
        jobs[nj] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wt.wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wt.wide), .keep = @intCast(kp) };
        nj += 1;
        d.keptLate(kp);
        d.rows = kp;
        d.open = false;
    }
    if (nj == 0) return;
    const dst = s.lanes_dev + parts.dev_roll_off;
    try s.upload(dst, std.mem.sliceAsBytes(jobs[0..nj]));
    try s.uploaded();
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(cint(nj));
    const widest = @max(gdn.conv_dim, wt.wide);
    try cuda.launch.launch(lrl, .{ .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(nj) }, .block = .{ .x = 256 } }, e.stream.*, &a);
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
        const rs = r.s;
        try copyAsync(r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.tail_at, wt.ple_tail_n * wt.wide * 2);
        try shift(k, r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.nrow_at, wt.wide, r.keep, wt.ple_tail_n, wt.wide);
        var li: usize = 0;
        for (r.e.layers[0..r.e.n_layers], 0..) |*lw, layer| {
            if (!lw.linear) continue;
            defer li += 1;
            // the sequence's state is still the window's start (the pass wrote its end state to the spare)
            const lk = r.d.keep.layers[layer];
            const h = lw.heads;
            const g = try k.gdnSet(h);
            try copyAsync(r.st, r.seq.conv[li].ptr, lk.hist, r.d.layout.conv);
            var f: cuda.Args = .{};
            for ([_]u64{ lk.proj, r.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, rs.gq, rs.gk, rs.gv, rs.ggb }) |v| f.add(v);
            try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(r.keep), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, r.st, &f);
            var a: cuda.Args = .{};
            for ([_]u64{ rs.gq, rs.gk, rs.gv, rs.ggb, r.seq.state[li].ptr }) |v| a.add(v);
            a.add(cint(r.keep));
            a.add(rs.ys);
            try cuda.launch.launch(g.chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, r.st, &a);
            try shift(k, r.st, r.seq.conv[li].ptr, lk.proj, h.projWidth(), r.keep, gdn.taps - 1, h.convDim());
        }
    }
};

/// The replay of `keep` kept rows; its ~146 launches as one graph on each rank, keyed by every buffer they touch.
pub fn replay(e: *prompt.Engine, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    return graphed(e, s, seq, d, keep, Replay{ .e = e, .st = e.stream.*, .s = s, .seq = seq, .d = d, .keep = keep });
}

/// `r` (no collective runs in it) as the engine's rollback graph for these buffers and rows, or eagerly when off.
pub fn graphed(e: anytype, s: *const parts.Scratch, seq: anytype, d: anytype, keep: usize, r: anytype) !void {
    if (!window_graph.enabled()) return r.run();
    const key: window_graph.RollbackKey = .init(seq, d, keep, s);
    try e.graphs.rollback.run(e.gpa, e.stream.*, key, r);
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
    try cuda.launch.launch(k.shift, .{ .grid = .{ .x = @intCast((c + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
}
