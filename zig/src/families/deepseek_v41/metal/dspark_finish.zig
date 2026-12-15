//! A DSpark pass's results from the GPU chain: drafts, confidences and candidates into each ask's proposal.
const std = @import("std");
const host = @import("dsv41");
const dspark = @import("dspark.zig");

const Pass = dspark.Pass;
const Launch = dspark.Launch;
const Proposal = dspark.Proposal;

/// A GPU chain's results: drafts and confidences as left on GPU; top-K GPU candidates copied directly for trees.
pub fn gpu(x: *Pass, l: *const Launch, out: []Proposal, k: usize) !void {
    const n: usize = x.headRowsOf(l);
    const B: usize = x.c.dspark_block;
    const m = &x.mk.?;
    const total_out = (l.rows / l.n) * @as(u32, @intCast(n));
    const drafts = m.o.drafts(total_out);
    const conf = m.o.conf(total_out);
    const gpu_cands = (l.use_topk or x.opt.tree_cands) and m.topk > 0 and k == m.topk;
    var cpu_cand: ?[]i32 = null;
    var cpu_base: ?[]f32 = null;
    defer if (cpu_cand) |b| x.a.free(b);
    defer if (cpu_base) |b| x.a.free(b);
    for (l.asks, out, 0..) |a, *o, j| {
        if (o.drafts.len != B or o.conf.len != B) return error.BadOutput;
        @memcpy(o.drafts[0..n], drafts[j * n ..][0..n]);
        @memcpy(o.conf[0..n], conf[j * n ..][0..n]);
        x.adapt.record(a.slot, @intCast(n), x.opt.narrow, x.c.dspark_block, o.conf[0..n]);
        @memset(o.drafts[n..], o.drafts[n - 1]);
        @memset(o.conf[n..], 0);
        if (o.cand == null and o.base == null) continue;
        if (gpu_cands) {
            try copyCands(o, B, k, m.o.cand(l.rows, k)[j * n * k ..][0 .. n * k], m.o.base(l.rows, k)[j * n * k ..][0 .. n * k]);
            if (x.opt.tree_cands and !l.use_topk and m.t.use_q4 and m.p.z_q4_top4 != null and k >= 5) {
                const sids = m.o.sibIds(l.asks.len)[j * 4 ..][0..4];
                const sps = m.o.sibProbs(l.asks.len)[j * 4 ..][0..4];
                if (o.cand) |cd| {
                    for (0..4) |ci| cd[ci] = if (sids[ci] == 0xFFFFFFFF) -1 else @intCast(sids[ci]);
                    cd[4] = -2; // sentinel: exact full-vocab Markov step-0 (id, prob)
                }
                if (o.base) |bs| {
                    for (0..4) |ci| bs[ci] = sps[ci];
                }
            }
            continue;
        }
        if (cpu_cand == null) {
            cpu_cand = try x.a.alloc(i32, n * k);
            cpu_base = try x.a.alloc(f32, n * k);
        }
        const logits = x.b.logitsOf(x.c, l.rows);
        try host.dspark.candidateRows(logits[j * n * x.c.vocab ..][0 .. n * x.c.vocab], x.c.vocab, k, cpu_cand.?, cpu_base.?);
        try copyCands(o, B, k, cpu_cand.?, cpu_base.?);
    }
}

/// An ask's top-K candidates and base probabilities, padded to the whole block.
pub fn copyCands(o: *Proposal, B: usize, k: usize, cd: []const i32, cv: []const f32) !void {
    if (o.cand) |t| {
        if (t.len != B * k) return error.BadOutput;
        @memcpy(t[0..cd.len], cd);
        @memset(t[cd.len..], -1);
    }
    if (o.base) |t| {
        if (t.len != B * k) return error.BadOutput;
        @memcpy(t[0..cv.len], cv);
        @memset(t[cv.len..], -std.math.inf(f32));
    }
}
