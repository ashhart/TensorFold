//! The drafter's proposal post-processing: candidates and the Markov chain over a launch's head outputs.
const std = @import("std");
const host = @import("dsv41");
const dspark = @import("dspark.zig");
const mkv = @import("markov.zig");

const Pass = dspark.Pass;
const Launch = dspark.Launch;
const Proposal = dspark.Proposal;

/// Candidates and the Markov chain over a launch's head outputs, each ask's results into `out` (its order).
pub fn finish(x: *Pass, l: *const Launch, out: []Proposal) !void {
    const start = if (x.prof) |p| p.clock() else 0;
    defer if (x.prof) |p| p.event(.finish, p.clock() -| start);
    const n: usize = l.n;
    const B: usize = x.c.dspark_block;
    const k: usize = @min(x.opt.candidates, x.c.vocab);
    const D: usize = x.c.hidden;
    const V: usize = x.c.vocab;
    if (out.len != l.asks.len) return error.BadOutput;
    if (l.gpu) return finishGpu(x, l, out, k);
    var arena = std.heap.ArenaAllocator.init(x.a);
    defer arena.deinit();
    const sa = arena.allocator();
    const logits = x.b.logitsOf(x.c, l.rows);
    const hf: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, x.b.bytes(x.b.hf, 2 * l.rows * D)));
    const cand = try sa.alloc(i32, l.rows * k);
    const base = try sa.alloc(f32, l.rows * k);
    const hid = try sa.alloc(f32, n * D);
    const mk = x.markov();
    try host.dspark.candidateRows(logits, V, k, cand, base);
    for (l.asks, out, 0..) |a, *o, j| {
        if (o.drafts.len != B or o.conf.len != B) return error.BadOutput;
        const cd = cand[j * n * k ..][0 .. n * k];
        const cv = base[j * n * k ..][0 .. n * k];
        for (hid[0 .. n * D], hf[j * n * D ..][0 .. n * D]) |*h, v| h.* = host.dspark.bf16(v);
        try host.dspark.chain(sa, mk, cd, cv, k, a.anchor, a.params, if (mk.conf != null) hid[0 .. n * D] else null, o.drafts[0..n], o.conf[0..n]);
        x.adapt.record(a.slot, l.n, x.opt.narrow, x.c.dspark_block, o.conf[0..n]);
        @memset(o.drafts[n..], o.drafts[n - 1]);
        @memset(o.conf[n..], 0);
        try copyCands(o, B, k, cd, cv);
    }
}

/// A GPU chain's results: drafts and confidences as left on GPU; top-K GPU candidates copied directly for trees.
fn finishGpu(x: *Pass, l: *const Launch, out: []Proposal, k: usize) !void {
    const n: usize = l.n;
    const B: usize = x.c.dspark_block;
    const m = &x.mk.?;
    const drafts = m.o.drafts(l.rows);
    const conf = m.o.conf(l.rows);
    const gpu_cands = (l.use_topk and m.topk > 0 and k == m.topk) or mkv.readsSelect(m.o.topk, l.rows / l.n, l.n, k);
    var cpu_cand: ?[]i32 = null;
    var cpu_base: ?[]f32 = null;
    defer if (cpu_cand) |b| x.a.free(b);
    defer if (cpu_base) |b| x.a.free(b);
    for (l.asks, out, 0..) |a, *o, j| {
        if (o.drafts.len != B or o.conf.len != B) return error.BadOutput;
        @memcpy(o.drafts[0..n], drafts[j * n ..][0..n]);
        @memcpy(o.conf[0..n], conf[j * n ..][0..n]);
        x.adapt.record(a.slot, l.n, x.opt.narrow, x.c.dspark_block, o.conf[0..n]);
        @memset(o.drafts[n..], o.drafts[n - 1]);
        @memset(o.conf[n..], 0);
        if (o.cand == null and o.base == null) continue;
        if (gpu_cands) {
            try copyCands(o, B, k, m.o.cand(l.rows, k)[j * n * k ..][0 .. n * k], m.o.base(l.rows, k)[j * n * k ..][0 .. n * k]);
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

fn copyCands(o: *Proposal, B: usize, k: usize, cd: []const i32, cv: []const f32) !void {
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
