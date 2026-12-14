//! Ling's kept prompt states: a state copies its KDA part and held row; its cache rows stay in the slot it was kept in.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const fw = @import("forward.zig");
const weights = @import("weights.zig");

const Engine = engine.Engine;
const cache_row = @import("state.zig").cache_width * 2;

/// A kept state: its KDA part and held row in `buf`, the slot whose cache rows below `pos` it needs.
pub const Snap = struct {
    buf: cuda.DeviceBuffer,
    pos: usize,
    cur: []u1,
    slot: u32,
    stale: bool = false, // that slot's rows below `pos` were written since: never restored, dropped by the store
};

/// Bytes a sequence kept at `at` holds: its KDA part and held row. Its cache rows below `at` stay in the slot.
pub fn bytes(q: *const engine.Seq, at: usize) usize {
    _ = at; // the rows below it stay in the slot
    return q.st.keptHead() + if (q.hold) |h| h.len else 0;
}

/// The held row between the sequence and a kept buffer, after the KDA part.
fn holdCopy(e: *const Engine, q: *const engine.Seq, kept: u64, out: bool) !void {
    const hold = q.hold orelse return;
    const at = kept + q.st.keptHead();
    try (if (out) e.copy(at, hold.ptr, hold.len) else e.copy(hold.ptr, at, hold.len));
}

/// Cache rows below `at` from one slot's sequence to another's: each MLA layer's, then the MTP layer's.
fn slotRows(e: *const Engine, from: *const engine.Seq, to: *const engine.Seq, at: usize) !void {
    const rows = from.st.below(at) * cache_row;
    if (rows > 0) for (0..from.st.mla_layers) |mi| try e.copy(to.st.cacheAt(mi), from.st.cacheAt(mi), rows);
    const h = from.hd orelse return;
    const n = h.below(at) * cache_row;
    if (n > 0) try e.copy(to.hd.?.cacheAt(0), h.cacheAt(0), n);
}

/// The bound slot's rows are written from `at` on: states needing its rows past `at` are stale.
pub fn written(e: *Engine, at: usize) void {
    var it = e.snaps.valueIterator();
    while (it.next()) |s| if (s.slot == e.slot and s.pos > at) {
        s.stale = true;
    };
}

/// Slot `slot`'s sequence is freed: every state needing its rows is stale.
pub fn gone(e: *Engine, slot: u32) void {
    var it = e.snaps.valueIterator();
    while (it.next()) |s| if (s.slot == slot) {
        s.stale = true;
    };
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

/// A copy of the bound sequence's state under a new id (the pass standing at a mark).
pub fn keep(e: *Engine) !u64 {
    const q = e.cur;
    if (q.st.pending != 0) return error.NotCommitted;
    // rank 1 hears of the keep only once this rank's copy has landed, so a failure leaves neither rank holding it
    try e.snaps.ensureUnusedCapacity(e.gpa, 1);
    if (e.lead) try e.dropped.ensureTotalCapacity(e.gpa, e.dropped.items.len + e.snaps.count() + 1); // dropState's room
    const cur = try e.gpa.dupe(u1, q.st.cur);
    errdefer e.gpa.free(cur);
    var buf = try cuda.DeviceBuffer.alloc(e.d, bytes(q, q.st.pos));
    errdefer if (weights.drains(e.stream)) buf.free(); // else leaked: the copy into it may be queued
    try headCopy(e, &q.st, buf.ptr, q.st.cur, true);
    try holdCopy(e, q, buf.ptr, true);
    try e.stream.synchronize();
    try e.sendOn(e.slot, .{ .kind = @backingInt(@import("tp.zig").Kind.keep_state), .a = e.next_snap }, &.{});
    const id = e.next_snap;
    e.snaps.putAssumeCapacityNoClobber(id, .{ .buf = buf, .pos = q.st.pos, .cur = cur, .slot = e.slot });
    e.next_snap += 1;
    return id;
}

/// The bound sequence made kept state `id`'s: its KDA part copied back, its rows from their slot when another.
pub fn restore(e: *Engine, id: u64) !void {
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    if (s.stale) return error.NoKeptState;
    const q = e.cur;
    try headCopy(e, &q.st, s.buf.ptr, s.cur, false);
    if (s.slot != e.slot) {
        const src = (if (s.slot < e.seqs.items.len) e.seqs.items[s.slot] else null) orelse return error.NoKeptState;
        written(e, 0); // this slot's rows are replaced: every state needing them is stale
        try slotRows(e, src, q, s.pos);
    }
    try holdCopy(e, q, s.buf.ptr, false);
    if (q.hd) |*h| {
        try h.setPos(e.stream, s.pos - 1); // the held row's position: the next chunk reads it with its first token
        q.rows = q.hold.?.ptr;
    }
    @memcpy(q.st.cur, s.cur);
    q.st.pending = 0;
    q.st.prompt = false;
    try q.st.setPos(e.stream, s.pos);
    try e.stream.synchronize();
}
