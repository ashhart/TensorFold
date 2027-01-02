//! Lossless Block Verification pipeline helpers over sampling_pipe.Pipe.
const std = @import("std");
const tp = @import("tp");
const smp = @import("dsv41_serve").sampling;
const pipe = @import("sampling_pipe.zig");

/// Lossless Block Verification (Sun et al., ICLR 2025) over rows [0, n) of `lg` under `s` (T > 0). Runs the ex...
pub fn chooseBlockVerify(
    p: *pipe.Pipe,
    dev: pipe.Device,
    lg: u64,
    n: usize,
    s: pipe.Sampling,
    positions: ?[]const u64,
    drafts: []const u32,
    draft_q: *const @import("draft/block_verify.zig").DraftBlock,
    out: []u32,
) !void {
    const bv = @import("draft/block_verify.zig");
    std.debug.assert(out.len >= n and n >= 2 and drafts.len == n - 1 and draft_q.len >= n - 1);
    const W: usize = p.comm.world();
    const V: usize = p.V;
    const count: usize = pipe.countOf(s, p.vocab, p.nucleus);
    const k = @min(count, p.min_cols);
    p.whole_rows = 0;
    // Fall back to standard choose if full-vocab path or unsupported unfiltered mode
    if ((s.temperature > 0 and s.top_k == 0 and (s.top_p <= 0 or s.top_p >= 1) and s.min_p <= 0) or
        k > pipe.max_k or p.stride > pipe.max_cols or (p.stride != p.min_cols and count > p.min_cols) or n > bv.max_block_rows + 1)
    {
        return p.choose(dev, lg, n, s, positions, out);
    }
    const nuc = smp.isNucleus(s) and p.nucleus > 0;
    const vt = dev.vtable;
    const stream = vt.stream(dev.ptr);
    const row_f32 = 2 * k;
    const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
    const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
    try vt.top(dev.ptr, lg, n, V, k, p.lo orelse @intCast(p.comm.rank() * V), packed_);
    try p.comm.allGather(packed_, gathered, n * row_f32, .f32, stream);
    var stats_dev: u64 = 0;
    if (nuc) {
        const st = try vt.scratch(dev.ptr, 2, 16 * n);
        stats_dev = try vt.scratch(dev.ptr, 3, 16 * W * n);
        try vt.stats(dev.ptr, lg, n, V, s.temperature, st);
        try p.comm.allGather(st, stats_dev, 2 * n, .f64, stream);
    }
    const cand_bytes = 4 * W * n * row_f32;
    const stat_bytes: usize = if (nuc) 16 * W * n else 0;
    const host = try p.hostBytes(cand_bytes + stat_bytes);
    const taken = if (p.after_gather) |h| try h.run(h.ctx, gathered, n, k, count, host[0..cand_bytes]) else false;
    if (!taken) try vt.download(dev.ptr, gathered, host[0..cand_bytes]);
    if (nuc) try vt.download(dev.ptr, stats_dev, host[cand_bytes..][0..stat_bytes]);
    const cand: smp.Candidates = .{ .data = @alignCast(std.mem.bytesAsSlice(f32, host[0..cand_bytes])), .world = @intCast(W), .rows = @intCast(n), .k = @intCast(k) };
    const all_stats: []const f64 = if (nuc) @alignCast(std.mem.bytesAsSlice(f64, host[cand_bytes..][0..stat_bytes])) else &.{};
    var stats: [tp.host.max_ranks][2]f64 = undefined;

    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    var p_rows: [bv.max_block_rows + 1]bv.TargetRow = undefined;
    var need_full = false;
    p.full.clearRetainingCapacity();
    for (0..n) |r| {
        const m = cand.row(@intCast(r), p.values, p.ids);
        if (nuc) for (stats[0..W], 0..) |*st, w| {
            st.* = .{ all_stats[2 * (w * n + r)], all_stats[2 * (w * n + r) + 1] };
        };
        const row: smp.Row = .{ .values = p.values[0..m], .ids = p.ids[0..m], .stats = if (nuc) stats[0..W] else &.{}, .count = count };
        const ids_buf = try aa.alloc(u32, m);
        const probs_buf = try aa.alloc(f64, m);
        if (p.picker.rowDist(row, s, ids_buf, probs_buf)) |nr| {
            p_rows[r] = .{ .ids = ids_buf[0..nr], .probs = probs_buf[0..nr] };
        } else {
            need_full = true;
            try p.full.append(p.gpa, @intCast(r));
        }
    }
    if (need_full) {
        // Keep follower in exact sync on wholeRows, and fall back to standard exact-match picks for this rare row
        for (0..n) |r| {
            const m = cand.row(@intCast(r), p.values, p.ids);
            if (nuc) for (stats[0..W], 0..) |*st, w| {
                st.* = .{ all_stats[2 * (w * n + r)], all_stats[2 * (w * n + r) + 1] };
            };
            const row: smp.Row = .{ .values = p.values[0..m], .ids = p.ids[0..m], .stats = if (nuc) stats[0..W] else &.{}, .count = count };
            switch (p.picker.pick(row, if (positions) |ps| ps[r] else 0, s)) {
                .token => |t| out[r] = t,
                .full_row => {},
            }
        }
        return p.wholeRows(dev, lg, s, 0, positions, out);
    }
    const pos0 = if (positions) |ps| ps[0] else 0;
    _ = bv.verify(drafts, draft_q.rows[0 .. n - 1], p_rows[0..n], s.seed, pos0, out[0..n]);
}

/// Callback invoked on rank 0 right before a rare single-row wholeRow collective in `chooseBlockVerifyUnfilter...
pub const WholeRowNotify = struct {
    ctx: *anyopaque,
    notify: *const fn (ctx: *anyopaque, row_idx: u32) anyerror!void,
};

/// Follower side of unfiltered Block Verification gather: runs top-k + stats allGather only (no host download).
pub fn bvUnfilteredFollow(p: *pipe.Pipe, dev: pipe.Device, lg: u64, n: usize, s: pipe.Sampling) !void {
    const W: usize = p.comm.world();
    const V: usize = p.V;
    const k: usize = @min(@as(usize, p.nucleus), p.min_cols);
    const vt = dev.vtable;
    const stream = vt.stream(dev.ptr);
    const row_f32 = 2 * k;
    const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
    const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
    try vt.top(dev.ptr, lg, n, V, k, p.lo orelse @intCast(p.comm.rank() * V), packed_);
    try p.comm.allGather(packed_, gathered, n * row_f32, .f32, stream);
    const st = try vt.scratch(dev.ptr, 2, 16 * n);
    const stats_dev = try vt.scratch(dev.ptr, 3, 16 * W * n);
    try vt.stats(dev.ptr, lg, n, V, s.temperature, st);
    try p.comm.allGather(st, stats_dev, 2 * n, .f64, stream);
}

/// Follower side of a rare single-row wholeRow gather during unfiltered Block Verification.
pub fn bvWholeRowFollow(p: *pipe.Pipe, dev: pipe.Device, row: u64) !void {
    const W: usize = p.comm.world();
    const V: usize = p.V;
    const vt = dev.vtable;
    const stride: usize = p.stride;
    const recv = try vt.scratch(dev.ptr, 4, 4 * W * stride);
    var send = row;
    if (stride != p.min_cols) {
        const padded = try vt.scratch(dev.ptr, 5, 4 * stride);
        const pad = vt.pad orelse return error.UnevenDeviceUnsupported;
        try pad(dev.ptr, row, V, stride, padded);
        send = padded;
    }
    try p.comm.allGather(send, recv, stride, .f32, vt.stream(dev.ptr));
}

/// Gather a single full row to host f32 slice (rank 0, after notifying follower via `on_whole`).
fn gatherWholeRowValues(p: *pipe.Pipe, dev: pipe.Device, row: u64) ![]const f32 {
    const W: usize = p.comm.world();
    const V: usize = p.V;
    const vt = dev.vtable;
    const stride: usize = p.stride;
    const recv = try vt.scratch(dev.ptr, 4, 4 * W * stride);
    const host = try p.hostBytes(4 * W * stride);
    var send = row;
    if (stride != p.min_cols) {
        const padded = try vt.scratch(dev.ptr, 5, 4 * stride);
        const pad = vt.pad orelse return error.UnevenDeviceUnsupported;
        try pad(dev.ptr, row, V, stride, padded);
        send = padded;
    }
    try p.comm.allGather(send, recv, stride, .f32, vt.stream(dev.ptr));
    try vt.download(dev.ptr, recv, host);
    const vals: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, host));
    p.whole_rows += 1;
    if (stride == p.min_cols) return vals[0..p.vocab];
    // Compact uneven rank slices into p.values[0..p.vocab]
    const partition = @import("partition.zig");
    var dst: usize = 0;
    for (0..W) |w| {
        const part = try partition.share(p.vocab, @intCast(w), @intCast(W));
        @memcpy(p.values[dst..][0..part.len], vals[w * stride ..][0..part.len]);
        dst += part.len;
    }
    return p.values[0..p.vocab];
}

/// 100% lossless Block Verification for unfiltered full-vocab (T > 0, top_k=0, top_p>=1, min_p<=0). Gathers to...
pub fn chooseBlockVerifyUnfiltered(
    p: *pipe.Pipe,
    dev: pipe.Device,
    lg: u64,
    n: usize,
    s: pipe.Sampling,
    positions: ?[]const u64,
    drafts: []const u32,
    draft_q: *const @import("draft/block_verify.zig").DraftBlock,
    out: []u32,
    on_whole: WholeRowNotify,
) !void {
    const bv = @import("draft/block_verify.zig");
    std.debug.assert(out.len >= n and n >= 2 and drafts.len == n - 1 and draft_q.len >= n - 1);
    const W: usize = p.comm.world();
    const V: usize = p.V;
    const k: usize = @min(@as(usize, p.nucleus), p.min_cols);
    p.whole_rows = 0;
    const vt = dev.vtable;
    const stream = vt.stream(dev.ptr);
    const row_f32 = 2 * k;
    const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
    const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
    try vt.top(dev.ptr, lg, n, V, k, p.lo orelse @intCast(p.comm.rank() * V), packed_);
    try p.comm.allGather(packed_, gathered, n * row_f32, .f32, stream);
    const st = try vt.scratch(dev.ptr, 2, 16 * n);
    const stats_dev = try vt.scratch(dev.ptr, 3, 16 * W * n);
    try vt.stats(dev.ptr, lg, n, V, s.temperature, st);
    try p.comm.allGather(st, stats_dev, 2 * n, .f64, stream);

    const cand_bytes = 4 * W * n * row_f32;
    const stat_bytes = 16 * W * n;
    const host = try p.hostBytes(cand_bytes + stat_bytes);
    try vt.download(dev.ptr, gathered, host[0..cand_bytes]);
    try vt.download(dev.ptr, stats_dev, host[cand_bytes..][0..stat_bytes]);
    const cand: smp.Candidates = .{ .data = @alignCast(std.mem.bytesAsSlice(f32, host[0..cand_bytes])), .world = @intCast(W), .rows = @intCast(n), .k = @intCast(k) };
    const all_stats: []const f64 = @alignCast(std.mem.bytesAsSlice(f64, host[cand_bytes..][0..stat_bytes]));
    var stats: [tp.host.max_ranks][2]f64 = undefined;

    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    var p_rows: [bv.max_block_rows + 1]bv.TargetRow = undefined;
    var row_ids_bufs: [bv.max_block_rows + 1][]u32 = undefined;
    var row_probs_bufs: [bv.max_block_rows + 1][]f64 = undefined;
    var row_max: [bv.max_block_rows + 1]f64 = undefined;
    var row_z: [bv.max_block_rows + 1]f64 = undefined;
    var need_q_whole: [bv.max_block_rows + 1]bool = @splat(false);
    var need_full_whole: [bv.max_block_rows + 1]bool = @splat(false);
    const t = @max(s.temperature, 1e-6);

    // Pass 1: read all rows from `cand` and `all_stats` BEFORE any `gatherWholeRowValues` can touch `p.host`.
    for (0..n) |r| {
        const m = cand.row(@intCast(r), p.values, p.ids);
        for (stats[0..W], 0..) |*sr, w| {
            sr.* = .{ all_stats[2 * (w * n + r)], all_stats[2 * (w * n + r) + 1] };
        }
        const row: smp.Row = .{ .values = p.values[0..m], .ids = p.ids[0..m], .stats = stats[0..W], .count = @intCast(k) };
        // Allocate extra room (+max_q_cands) in case a rare draft token outside top-k must be appended from wh...
        const ids_buf = try aa.alloc(u32, m + bv.max_q_cands);
        const probs_buf = try aa.alloc(f64, m + bv.max_q_cands);
        row_ids_bufs[r] = ids_buf;
        row_probs_bufs[r] = probs_buf;
        if (p.picker.rowDistFullTail(row, s, ids_buf[0..m], probs_buf[0..m])) |res| {
            row_max[r] = res.global_max;
            row_z[r] = res.global_z;
            p_rows[r] = .{ .ids = ids_buf[0..res.n], .probs = probs_buf[0..res.n], .tail_prob = res.tail_prob };
            if (r + 1 < n and !p_rows[r].hasAll(&draft_q.rows[r])) {
                need_q_whole[r] = true;
            }
        } else {
            need_full_whole[r] = true;
        }
    }

    // Pass 2: rare wholeRow fetches (safe to reuse `p.host` now that `cand`/`all_stats` are done).
    for (0..n) |r| {
        if (need_full_whole[r]) {
            try on_whole.notify(on_whole.ctx, @intCast(r));
            const full_vals = try gatherWholeRowValues(p, dev, lg + 4 * @as(u64, r) * p.V);
            for (p.ids[0..p.vocab], 0..) |*id, i| id.* = @intCast(i);
            const full_row: smp.Row = .{ .values = full_vals[0..p.vocab], .ids = p.ids[0..p.vocab], .stats = &.{}, .count = p.vocab };
            const f_ids = try aa.alloc(u32, p.vocab);
            const f_probs = try aa.alloc(f64, p.vocab);
            const nr = p.picker.rowDist(full_row, s, f_ids, f_probs) orelse {
                f_ids[0] = 0;
                f_probs[0] = 1.0;
                p_rows[r] = .{ .ids = f_ids[0..1], .probs = f_probs[0..1], .tail_prob = 0.0 };
                continue;
            };
            p_rows[r] = .{ .ids = f_ids[0..nr], .probs = f_probs[0..nr], .tail_prob = 0.0 };
        } else if (need_q_whole[r]) {
            try on_whole.notify(on_whole.ctx, @intCast(r));
            const full_vals = try gatherWholeRowValues(p, dev, lg + 4 * @as(u64, r) * p.V);
            const ids_buf = row_ids_bufs[r];
            const probs_buf = row_probs_bufs[r];
            var nr = p_rows[r].ids.len;
            var tail_p = p_rows[r].tail_prob;
            const m_scaled = row_max[r] / t;
            for (draft_q.rows[r].ids[0..draft_q.rows[r].n], draft_q.rows[r].probs[0..draft_q.rows[r].n]) |qid, qp| {
                if (qp <= 0.0 or qid >= p.vocab) continue;
                var found = false;
                for (ids_buf[0..nr]) |pid| if (pid == qid) {
                    found = true;
                    break;
                };
                if (!found and nr < ids_buf.len) {
                    const lv = full_vals[qid];
                    const pr = if (std.math.isFinite(lv)) @exp(@as(f64, lv) / t - m_scaled) / row_z[r] else 0.0;
                    ids_buf[nr] = qid;
                    probs_buf[nr] = pr;
                    tail_p = @max(0.0, tail_p - pr);
                    nr += 1;
                }
            }
            p_rows[r] = .{ .ids = ids_buf[0..nr], .probs = probs_buf[0..nr], .tail_prob = tail_p };
        }
    }

    const pos0 = if (positions) |ps| ps[0] else 0;
    const vr = bv.verifyWithTail(drafts, draft_q.rows[0 .. n - 1], p_rows[0..n], s.seed, pos0, out[0..n]);
    if (vr.tail_row) |tr| {
        try on_whole.notify(on_whole.ctx, @intCast(tr));
        const full_vals = try gatherWholeRowValues(p, dev, lg + 4 * @as(u64, tr) * p.V);
        out[tr] = p.picker.pickTail(full_vals, p.vocab, s, p_rows[tr].ids, vr.tail_u);
    }
}
