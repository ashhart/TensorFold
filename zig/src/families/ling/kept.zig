//! Ling kept prompt states: copy of sequence state (KDA part, then each MLA layer's rows below position).
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const fw = @import("forward.zig");
const weights = @import("weights.zig");
const dspark = @import("cuda_dspark.zig");

const Engine = engine.Engine;
const cache_row = @import("state.zig").cache_width * 2;
const csa_raw_layer = 32 * 128 * 2;

/// A kept state: its KDA part, MLA rows, optional CSA and DSpark KV ring in `buf`, plus host fields.
pub const Snap = struct {
    buf: cuda.DeviceBuffer,
    pos: usize,
    cur: []u1,
    mrope_delta: i32 = 0,
    ds_from: usize = 0,
    ds_end: usize = 0,
    ds_has: bool = false,
};

/// Bytes a State kept at `at` holds: conv windows, KDA states, MLA rows, CSA caches, and optional DSpark ring.
pub fn bytes(e: *const Engine, st: *const fw.State, at: usize) usize {
    const base = st.keptHead() + st.mla_layers * at * cache_row;
    const csa: usize = if (st.has_csa) st.mla_layers * ((at / st.csa_ratio) * 128 * 2 + 2 * csa_raw_layer) else 0;
    const ds: usize = if (e.dspark) |d| dspark.SeqState.snapBytes(&d.c) else 0;
    return base + csa + ds;
}

/// The State's KDA part into `kept` (out) or back from it: conv windows, the KDA copies `cur` names.
fn headCopy(e: *const Engine, st: *const fw.State, kept: u64, cur: []const u1, out: bool) !void {
    const conv = st.kda_layers * 3 * st.convWidth() * 2;
    if (conv > 0) try (if (out) e.copy(kept, st.conv, conv) else e.copy(st.conv, kept, conv));
    for (0..st.kda_layers) |li| {
        const k = kept + conv + li * st.rec_layer;
        try (if (out) e.copy(k, st.recAt(cur[li], li), st.rec_layer) else e.copy(st.recAt(cur[li], li), k, st.rec_layer));
    }
}

/// MLA rows below `at`, CSA caches, and optional DSpark KV ring between a Seq and a kept buffer.
fn rowsCopy(e: *const Engine, q: *const engine.Seq, kept: u64, at: usize, out: bool) !void {
    const st = &q.st;
    const rows = at * cache_row;
    if (rows > 0) {
        for (0..st.mla_layers) |mi| {
            const dst = kept + st.keptHead() + mi * rows;
            try (if (out) e.copy(dst, st.cacheAt(mi), rows) else e.copy(st.cacheAt(mi), dst, rows));
        }
    }
    var off = kept + st.keptHead() + st.mla_layers * rows;
    if (st.has_csa) {
        const blk_bytes = (at / st.csa_ratio) * 128 * 2;
        if (blk_bytes > 0) {
            for (0..st.mla_layers) |mi| {
                try (if (out) e.copy(off, st.idxCacheAt(mi), blk_bytes) else e.copy(st.idxCacheAt(mi), off, blk_bytes));
                off += blk_bytes;
            }
        }
        const raw_all = st.mla_layers * csa_raw_layer;
        if (raw_all > 0) {
            try (if (out) e.copy(off, st.idx_raw_k, raw_all) else e.copy(st.idx_raw_k, off, raw_all));
            off += raw_all;
            try (if (out) e.copy(off, st.idx_raw_g, raw_all) else e.copy(st.idx_raw_g, off, raw_all));
            off += raw_all;
        }
    }
    if (e.dspark) |ds| {
        if (q.ds) |*ds_st| {
            for (0..ds.c.layers) |li| {
                const len = ds_st.ring_layer_bytes;
                try (if (out) e.copy(off, ds_st.ring[li], len) else e.copy(ds_st.ring[li], off, len));
                off += len;
            }
        }
    }
}

/// A copy of the bound sequence's state under a new id (the pass standing at a mark).
pub fn keep(e: *Engine) !u64 {
    const q = e.cur;
    if (q.st.pending != 0) return error.NotCommitted;
    // rank 1 hears of the keep only once this rank's copy has landed, so a failure leaves neither rank holding it
    try e.snaps.ensureUnusedCapacity(e.gpa, 1);
    if (e.lead) try e.dropped.ensureTotalCapacity(e.gpa, e.dropped.items.len + e.snaps.count() + 1); // dropState's room
    const cur = try e.gpa.dupe(u1, q.st.cur);
    errdefer e.gpa.free(cur);
    var buf = try cuda.DeviceBuffer.alloc(e.d, bytes(e, &q.st, q.st.pos));
    errdefer if (weights.drains(e.stream)) buf.free(); // else leaked: the copy into it may be queued
    try headCopy(e, &q.st, buf.ptr, q.st.cur, true);
    try rowsCopy(e, q, buf.ptr, q.st.pos, true);
    try e.stream.synchronize();
    try e.sendOn(e.slot, .{ .kind = @backingInt(@import("tp.zig").Kind.keep_state), .a = e.next_snap }, &.{});
    const id = e.next_snap;
    e.snaps.putAssumeCapacityNoClobber(id, .{
        .buf = buf,
        .pos = q.st.pos,
        .cur = cur,
        .mrope_delta = q.st.mrope_delta,
        .ds_from = if (q.ds) |d| d.from else 0,
        .ds_end = if (q.ds) |d| d.end else 0,
        .ds_has = q.ds != null,
    });
    e.next_snap += 1;
    return id;
}

/// The bound sequence made kept state `id`'s: its KDA part and rows copied back.
pub fn restore(e: *Engine, id: u64) !void {
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    const q = e.cur;
    try headCopy(e, &q.st, s.buf.ptr, s.cur, false);
    try rowsCopy(e, q, s.buf.ptr, s.pos, false);
    @memcpy(q.st.cur, s.cur);
    q.st.pending = 0;
    q.st.prompt = false;
    q.st.mrope_delta = s.mrope_delta;
    if (q.ds) |*d| {
        d.from = if (s.ds_has) s.ds_from else 0;
        d.end = if (s.ds_has) s.ds_end else 0;
    }
    try q.st.setPos(e.stream, s.pos);
    try e.stream.synchronize();
}
