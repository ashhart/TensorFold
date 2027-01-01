//! GLM-5.3-Flash's shared-round MTP: segmented head forward across active streams and one batched draw per level.

const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const glue = @import("cuda_glue.zig");
const embed_file = @import("cuda_embed_file.zig");
const latent = @import("cuda_latent.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const engine = @import("cuda_engine.zig");
const types = @import("cuda_engine_types.zig");
const pick = @import("cuda_engine_pick.zig");
const sampler = @import("cuda_sampler.zig");
const chance = @import("cuda_mtp_chance.zig");
const prompt_hold = @import("cuda_prompt_hold.zig");
const Engine = engine.Engine;

pub const DraftPart = @import("cuda_mtp_lanes.zig").DraftPart;

/// Segmented MTP: shared projections and MoE, with per-stream KV writes, attention and proposing heads.
pub fn mtpMode(f: *const fw.Forward, ids: []const i32, hidden: []const u64, propose: bool) !void {
    const n = ids.len;
    if (f.ranks.len == 0 or hidden.len != f.ranks.len) return error.BadWindow;
    const seg0 = f.ranks[0].segs;
    if (seg0.len == 0) return error.BadWindow;
    var at0: usize = 0;
    var k_prop: usize = 0;
    var prop_rows: usize = 0;
    for (seg0) |g| {
        if (g.row0 != at0 or g.rows == 0 or g.rows > fw.window_rows) return error.BadWindow;
        at0 += g.rows;
        if (propose and g.propose) {
            k_prop += 1;
            prop_rows = g.row0 + g.rows;
        }
    }
    if (at0 != n) return error.BadWindow;
    if (!f.ranks[0].b.prefill and k_prop > engine.max_shared) return error.WindowTooWide;
    const c = &f.ranks[0].w.config;
    try fw.checkTokenIds(ids, c.vocab);
    const D: usize = c.hidden;
    for (f.ranks, hidden) |r, h| {
        if (r.w.mtp == null) return error.NoMtpHead;
        if (n == 0 or n > r.b.rows or r.b.prefill or r.segs.len != seg0.len) return error.BadWindow;
        for (r.segs, seg0) |g, g0| {
            if (g.row0 != g0.row0 or g.rows != g0.rows or g.propose != g0.propose) return error.BadWindow;
            try g.st.readyMtp(f.stream, g.rows);
        }
        if (r.w.table) |*t| try t.send(f.d, ids, 0, f.stream);
        try cuda.copy_source.enqueue(f.d, r.b.ids, std.mem.sliceAsBytes(ids), f.stream);
        if (h != r.b.hin) try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(r.b.hin, h, n * D * 2, f.stream.handle), "cuMemcpyDtoDAsync");
        const m = r.w.mtp.?;
        const b = r.b;
        try embed_file.embed(f.set(), f.stream, r.w, b.ids, 0, b.me, n, D, 1);
        for (r.segs) |g| {
            if (f.images) |im| try im.v.splice(f.stream, g.image_slot, g.st.mtp_len + 1, g.st.mtp_len + 1 + g.rows, b.me + g.row0 * D * 2, 1);
            if (g.st.mtp_len == 0) try f.d.check(f.d.api.cuMemsetD8Async(b.me + g.row0 * D * 2, 0, D * 2, f.stream.handle), "cuMemsetD8Async");
        }
        try glue.rmsnorm(f.set(), f.stream, b.me, D, m.enorm, b.mcat, 2 * D, null, c.eps, n, D);
        try glue.rmsnorm(f.set(), f.stream, b.hin, D, m.hnorm, b.mcat + D * 2, 2 * D, null, c.eps, n, D);
        try @import("cuda_proj.zig").matmul(f.set(), f.stream, m.eh, b.mcat, 2 * D, b.mx, b.kda.mm_part, n, D, 2 * D, false);
        try glue.rmsnormBy(f.set(), f.stream, b.mx, D, m.layer.in_norm, b.normed, D, b.xs, c.eps, n, D);
        const a = m.layer.mixer.mla;
        var sparse_any = false;
        for (r.segs) |g| if (propose and g.propose) {
            sparse_any = sparse_any or dsa_block.sparseRows(a, g.st.mtp_len, g.rows);
        };
        try dsa_block.prepare(f.set(), f.stream, a, b.dsa, b.normed, D, n, sparse_any);
        const dk: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops() };
        for (r.segs) |g| {
            if (propose and g.propose) {
                const nch = @min(latent.chunksFor(g.st.mtp_len + g.rows), b.nch);
                try dsa_block.attend(dk, f.stream, a, g.st.mtp_caches, b.dsa, g.row0, g.rows, g.st.mtp_pos_dev, g.st.mtp_len, nch, b.part_rows);
            } else {
                try dsa_block.writeKeysAt(dk, f.stream, a, g.st.mtp_caches, b.dsa, g.row0, g.rows, g.st.mtp_pos_dev);
                if (g.row0 < prop_rows) try f.d.check(f.d.api.cuMemsetD8Async(b.dsa.ol + g.row0 * a.heads * a.lw * 2, 0, g.rows * a.heads * a.lw * 2, f.stream.handle), "cuMemsetD8Async");
            }
        }
        if (k_prop > 0) {
            try latent.expandV(f.set(), f.stream, b.dsa.ol, a.wv, b.dsa.vn, prop_rows, a.heads, a.dv, a.lw);
            try dsa_block.fill(f.set(), f.stream, a, b.dsa, 0, prop_rows, fw.Forward.slot(r, prop_rows));
        }
    }
    if (k_prop == 0) return;
    try f.resolve(prop_rows);
    for (f.ranks) |r| {
        const m = r.w.mtp.?;
        const b = r.b;
        try glue.residualAdd(f.set(), f.stream, b.mx, b.mx, b.gathered, prop_rows, D, r.w.share.world);
        try glue.rmsnormBy(f.set(), f.stream, b.mx, D, m.layer.post_norm, b.normed, D, b.xs, c.eps, prop_rows, D);
        try f.ffn(r, m.layer, prop_rows, fw.Forward.slot(r, prop_rows));
    }
    try f.resolve(prop_rows);
    for (f.ranks) |r| {
        const m = r.w.mtp.?;
        const b = r.b;
        try glue.residualAdd(f.set(), f.stream, b.mx, b.mx, b.gathered, prop_rows, D, r.w.share.world);
        var src = b.mx;
        if (prop_rows != k_prop) {
            var p: usize = 0;
            for (r.segs) |g| if (g.propose) {
                try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(b.normed + p * D * 2, b.mx + (g.row0 + g.rows - 1) * D * 2, D * 2, f.stream.handle), "cuMemcpyDtoDAsync");
                p += 1;
            };
            src = b.normed;
        }
        try glue.rmsnorm(f.set(), f.stream, src, D, m.norm, b.fnormed, D, b.fxs, c.eps, k_prop, D);
        try m.draft.project(f.set(), &f.m.q4, if (f.m.tfq3) |*x| x else null, f.stream, b.fnormed, b.fxs, b.logits, k_prop);
    }
}

/// Refuse malformed cohorts before any bind, keep, cache update or device enqueue.
pub fn validate(e: *const Engine, parts: []const DraftPart) !void {
    if (parts.len > 1) try @import("cuda_kv_ranks.zig").refuseShared(&e.c); // one part drafts alone
    if (!e.mtpHead()) return error.NoDraftHead;
    if (parts.len == 0 or parts.len > engine.max_shared) return error.WindowTooWide;
    var rows: usize = 0;
    for (parts, 0..) |p, i| {
        if (p.kept > fw.window_rows) return error.BadCommit;
        if (p.depth > engine.max_drafts) return error.TooDeep;
        if (p.follow.len == 0 or p.follow.len > fw.window_rows) return error.WindowTooWide;
        if (p.from_prompt and p.follow.len != 1) return error.WindowTooWide;
        if (p.out.len < p.depth) return error.WindowTooWide;
        if (p.chances) |ch| if (ch.len < p.depth) return error.WindowTooWide;
        if (p.slot >= e.seqs.items.len or e.seqs.items[p.slot] == null) return error.UnknownSlot;
        for (parts[0..i]) |q| if (q.slot == p.slot) return error.SlotTwice;
        rows += p.follow.len;
        if (rows > fw.window_rows) return error.WindowTooWide;
        const seq = e.seqs.items[p.slot].?;
        const st = &seq.st;
        if (p.kept > 0) {
            if (p.kept > st.pending or (st.prompt and p.kept != st.pending)) return error.BadCommit;
            if (!st.prompt and st.kda_layers > 0) {
                if (st.cur.len == 0) return error.BadWindow;
                for (st.cur) |cur| if (cur != st.cur[0]) return error.KdaLayersOutOfStep;
            }
        }
        if (seq.in_head > st.mtp_len) return error.BadWindow;
        const at = st.mtp_len - seq.in_head;
        const grow = p.follow.len + (p.depth -| 1);
        if (at > st.capacity or grow > st.capacity - at) return error.PastCapacity;
    }
    if (e.w.mtp == null) return error.NoMtpHead;
    const bm = if (e.bm) |*b| b else return error.NoDraftHead;
    if (bm.prefill or rows > bm.rows) return error.BadWindow;
}

/// Segmented MTP absorb and chained level draws across `parts` on this TP rank.
pub fn draftShared(e: *Engine, parts: []const DraftPart) !void {
    try validate(e, parts);
    if (parts.len == 1) {
        const p = parts[0];
        try e.bind(p.slot);
        if (p.kept > 0) try e.keep(p.kept);
        return e.draft(p.from_prompt, p.follow, p.depth, p.out, p.chances);
    }
    var seqs: [engine.max_shared]*types.Seq = undefined;
    var hiddens: [engine.max_shared]u64 = undefined;
    for (parts, 0..) |p, i| {
        try e.bind(p.slot);
        if (p.kept > 0) try e.keep(p.kept);
        const seq = e.cur;
        seqs[i] = seq;
        hiddens[i] = if (p.from_prompt) prompt_hold.input(e) else seq.rows_at;
        try seq.st.setMtpLen(e.stream, seq.st.mtp_len - seq.in_head);
        seq.in_head = 0;
    }
    var order: [engine.max_shared]usize = undefined; // deepest first so each level's live streams form a prefix
    for (parts, 0..) |p, i| {
        var at = i;
        while (at > 0 and parts[order[at - 1]].depth < p.depth) : (at -= 1) order[at] = order[at - 1];
        order[at] = i;
    }
    const max_depth = parts[order[0]].depth;
    var d0: usize = 0;
    while (d0 < parts.len and parts[order[d0]].depth > 0) : (d0 += 1) {}
    const D = e.c.hidden;
    const bm = if (e.bm) |*b| b else return error.NoDraftHead;
    var one: [1]fw.Rank = undefined;
    var f = e.view(bm, &one);
    var segs: [engine.max_shared]fw.Seg = undefined;
    var ids_buf: [fw.window_rows]u32 = undefined;
    var rows: usize = 0;
    for (order[0..parts.len], 0..) |idx, i| {
        const p = parts[idx];
        try e.copy(bm.hin + rows * D * 2, hiddens[idx], p.follow.len * D * 2);
        @memcpy(ids_buf[rows..][0..p.follow.len], p.follow);
        segs[i] = .{ .st = &seqs[idx].st, .row0 = rows, .rows = p.follow.len, .propose = p.depth > 0, .image_slot = p.slot };
        rows += p.follow.len;
    }
    one[0] = .{ .w = &e.w, .st = segs[0].st, .b = bm, .segs = segs[0..parts.len] };
    try f.mtpMode(@ptrCast(ids_buf[0..rows]), &.{bm.hin}, max_depth > 0);
    for (segs[0..parts.len]) |g| try g.st.setMtpLen(e.stream, g.st.mtp_len + g.rows);
    if (max_depth == 0) {
        if (e.images) |v| try v.activate(e.slot);
        return;
    }
    var live = d0;
    for (0..max_depth) |j| {
        while (live > 0 and parts[order[live - 1]].depth <= j) : (live -= 1) {}
        try drawLevel(e, bm.logits, order[0..live], parts, &seqs, j);
        var next_live = live;
        while (next_live > 0 and parts[order[next_live - 1]].depth <= j + 1) : (next_live -= 1) {}
        if (next_live > 0) {
            for (order[0..next_live], 0..) |idx, r| {
                ids_buf[r] = parts[idx].out[j];
                segs[r] = .{ .st = &seqs[idx].st, .row0 = r, .rows = 1, .propose = true, .image_slot = parts[idx].slot };
            }
            one[0] = .{ .w = &e.w, .st = segs[0].st, .b = bm, .segs = segs[0..next_live] };
            try f.mtp(@ptrCast(ids_buf[0..next_live]), &.{bm.fnormed});
            for (order[0..next_live]) |idx| {
                try seqs[idx].st.setMtpLen(e.stream, seqs[idx].st.mtp_len + 1);
                seqs[idx].in_head += 1;
            }
        }
    }
    if (e.images) |v| try v.activate(e.slot);
}

/// Draws one level across `order` with one synchronization for greedy, confidence and sampled streams.
fn drawLevel(e: *Engine, logits: u64, order: []const usize, parts: []const DraftPart, seqs: *const [engine.max_shared]*types.Seq, level: usize) !void {
    if (e.structured) {
        for (order, 0..) |idx, row| {
            const p = parts[idx];
            try e.bind(p.slot);
            try e.drawWhole(logits + row * e.share.vocab.len() * 2, 1, seqs[idx].st.pos + 1 + level, 0, p.out[level..][0..1]);
            if (p.chances) |c| {
                c[level] = if (seqs[idx].sampling != null and e.share.rank == 0) try chance.scoreOne(e) else 1;
            }
        }
        return;
    }
    var g_rows: [engine.max_shared]usize = undefined;
    var g_idx: [engine.max_shared]usize = undefined;
    var g_sums: [engine.max_shared]bool = undefined;
    var s_rows: [engine.max_shared]usize = undefined;
    var s_idx: [engine.max_shared]usize = undefined;
    var s_rules: [engine.max_shared]sampler.Rule = undefined;
    var s_firsts: [engine.max_shared]u64 = undefined;
    var ng: usize = 0;
    var ns: usize = 0;
    var score = false;
    for (order, 0..) |idx, row| {
        const p = parts[idx];
        if (seqs[idx].sampling) |s| {
            score = score or (p.chances != null and e.share.rank == 0);
            s_rows[ns] = row;
            s_idx[ns] = idx;
            s_rules[ns] = sampler.rule(s);
            s_firsts[ns] = seqs[idx].st.pos + 1 + level;
            ns += 1;
        } else {
            g_rows[ng] = row;
            g_idx[ng] = idx;
            g_sums[ng] = p.chances != null;
            ng += 1;
        }
    }
    if (ng > 0) try pick.launchGreedyIndexed(e, logits, g_rows[0..ng], g_sums[0..ng]);
    if (ns > 0) {
        try e.smp.gatherIndexed(e.stream, e.exchange(), e.spans, e.share.rank, logits, s_rows[0..ns], e.smp.full.ptr);
        try e.smp.launchMany(e.stream, s_rules[0..ns], s_firsts[0..ns]);
        if (score) try chance.score(e, ns);
    }
    try e.stream.synchronize();
    try e.checkGathers();
    if (ng > 0) {
        var g_toks: [engine.max_shared]u32 = undefined;
        var g_ch: [engine.max_shared]f64 = undefined;
        try pick.finishGreedyRows(e, ng, g_sums[0..ng], g_toks[0..ng], g_ch[0..ng]);
        for (g_idx[0..ng], g_toks[0..ng], g_ch[0..ng]) |idx, tok, ch| {
            parts[idx].out[level] = tok;
            if (parts[idx].chances) |c| c[level] = ch;
        }
    }
    if (ns > 0) {
        var s_toks: [engine.max_shared]u32 = undefined;
        try e.smp.tok.download(0, std.mem.sliceAsBytes(s_toks[0..ns]));
        for (s_idx[0..ns], s_toks[0..ns], 0..) |idx, tok, row| {
            parts[idx].out[level] = tok;
            if (parts[idx].chances) |c| c[level] = if (score) chance.share(e.prompt_out.slice(u32), row) else 1;
        }
    }
}
