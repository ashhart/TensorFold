//! Sparse MLA indexer selection and attention dispatches extracted from forward.zig (bf16 paths unchanged).
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");
const Ref = @import("weights.zig").Ref;

const ScoreArgs = extern struct { p0: u32, q_stride: u32, w_stride: u32, s_stride: u32, rows: u32 };
const SelectArgs = extern struct { p0: u32, top: u32, width: u32, s_stride: u32, i_stride: u32 };

/// glm_select.metal's CAP (the merge's candidates; shorter rows select whole) and SPAN (a mark group's blocks).
const select_cap = 3072;
const select_marks = 8192; // blocks (32,768 tokens) past which marking and merging beat one group a row (M5 Ultra)
const select_span = 4096;
const select_threads = 512; // a merge group's threads (T2)

pub fn bind(e: mtl.ComputeEncoder, first: usize, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, first + i);
}

pub fn size(w: usize, h: usize, d: usize) mtl.Size {
    return mtl.Size.of(w, h, d);
}

/// A stream's rows [first, rows) past index_topk keys: fp32 block scores, top blocks in order, the tail, sparse kernel.
pub fn attendSparse(x: anytype, e: mtl.ComputeEncoder, mi: usize, g: anytype, first: u32, do_select: bool) void {
    const c = x.c;
    const sc = x.sc;
    const n = g.rows - first;
    const r: usize = g.row0 + first; // the first sparse row's place in the window
    if (do_select) selectKeys(x, e, mi, sc.qp.at((r * c.qrProj() + c.mla_heads * c.nope) * 2), c.qrProj(), sc.iw.at(r * c.i_heads * 2), sc.sscore, sc.indices, n, g.pos + first);
    const ql = sc.ql.at(r * c.mla_heads * c.kv_lora * 2);
    const att = sc.att.at(r * c.mla_heads * c.kv_lora * 2);
    if (c.tp > 1) return attendIndexed(x, e, mi, ql, sc.indices, att, n, g.pos + g.rows);
    attendBlocks(x, e, mi, ql, sc.indices, att, n, g.pos + g.rows);
}

/// `n` rows' 64 heads over their keys on tensor units: a softmax per block of attn_span entries, then blocks in order.
fn attendBlocks(x: anytype, e: mtl.ComputeEncoder, mi: usize, ql: Ref, indices: Ref, out: Ref, n: u32, key_length: u32) void {
    const c = x.c;
    const k = x.k;
    const blocks = c.attnBlocks();
    const vals = @as(usize, n) * blocks * c.mla_heads * c.kv_lora * 4;
    const marks = @as(usize, n) * blocks * c.mla_heads * 4;
    const part = x.sc.apart;
    e.setPipeline(k.sparse_split);
    bind(e, 0, .{ ql, x.s.mla[mi].keys, indices });
    e.setValue(@as(f32, 1.0 / 16.0), 3);
    e.setValue([4]i32{ @intCast(c.keyWidth()), @intCast(key_length), cfg.attn_span, 0 }, 4);
    bind(e, 5, .{ part, part.at(vals), part.at(vals + marks) });
    e.dispatchGroups(size(c.mla_heads / 16, blocks, n), size(128, 1, 1));
    e.setPipeline(k.sparse_combine);
    bind(e, 0, .{ part, part.at(vals), part.at(vals + marks) });
    e.setValue(@as(i32, @intCast(blocks)), 3);
    bind(e, 4, .{out});
    e.dispatchGroups(size(c.mla_heads, n, 1), size(128, 1, 1));
}

/// Key lists for `n` rows at positions p0.. past index_topk keys (indexer queries `iq` a row `q_stride` apart).
pub fn selectKeys(x: anytype, e: mtl.ComputeEncoder, mi: usize, iq: Ref, q_stride: u32, iw: Ref, scores: Ref, indices: Ref, n: u32, p0: u32) void {
    const c = x.c;
    const k = x.k;
    const s_stride = x.s.cap / c.kpool + 1;
    const most = (p0 + n) / c.kpool; // the last row's blocks
    e.setPipeline(k.index_decode); // a row's heads as the tensor op's rows (glm_index_nax.metal)
    bind(e, 0, .{ iq, iw, x.s.mla[mi].pool, scores });
    e.setValue(ScoreArgs{ .p0 = p0, .q_stride = q_stride, .w_stride = c.i_heads, .s_stride = s_stride, .rows = n }, 4);
    e.dispatchGroups(size(std.math.divCeil(u32, most, if (k.m3_fast) 64 else 128) catch unreachable, n, 1), size(128, 1, 1));
    const sel = SelectArgs{ .p0 = p0, .top = c.i_topk / c.kpool, .width = c.keyWidth(), .s_stride = s_stride, .i_stride = c.keyWidth() };
    if (most > select_cap and most <= select_marks) { // between them glm_index_select's one group a row is quicker
        e.setPipeline(k.index_select);
        bind(e, 0, .{ scores, indices });
        e.setValue(sel, 2);
        return e.dispatchGroups(size(n, 1, 1), size(1024, 1, 1));
    }
    const words = st.selectWords(x.s.cap, c.kpool);
    if (most > select_cap) { // past `select_marks` blocks: each span's blocks at or above the row's sampled floor
        e.setPipeline(k.select_mark);
        bind(e, 0, .{ scores, x.sc.bits });
        e.setValue(sel, 2);
        e.setValue(words, 3);
        e.dispatchGroups(size((most + select_span - 1) / select_span, n, 1), size(256, 1, 1));
    }
    e.setPipeline(k.select_merge); // the selection among them, glm_index_select's bytes
    bind(e, 0, .{ scores, indices });
    e.setValue(sel, 2);
    e.setValue(words, 3);
    bind(e, 4, .{x.sc.bits});
    e.dispatchGroups(size(n, 1, 1), size(select_threads, 1, 1));
}

/// The sparse kernel for `n` rows' 64 heads over their listed keys (`key_length` keys written so far).
pub fn attendIndexed(x: anytype, e: mtl.ComputeEncoder, mi: usize, ql: Ref, indices: Ref, out: Ref, n: u32, key_length: u32) void {
    const c = x.c;
    e.setPipeline(if (c.tp > 1) x.k.sparse_attention_tp else x.k.sparse_attention);
    bind(e, 0, .{ ql, x.s.mla[mi].keys, indices });
    e.setValue(@as(f32, 1.0 / 16.0), 3);
    e.setValue(@as(i32, @intCast(key_length)), 4);
    bind(e, 5, .{out});
    e.dispatchThreads(size(1024, n * c.mla_heads, 1), size(1024, 1, 1));
}
