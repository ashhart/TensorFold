//! Ling's kept prompt states: a copy of the sequence's state (KDA part, then each MLA layer's rows below its position).
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const fw = @import("forward.zig");
const weights = @import("weights.zig");

const Engine = engine.Engine;
const cache_row = @import("state.zig").cache_width * 2;

/// A kept state: its KDA part and cache rows in `buf`, and the host fields beside it.
pub const Snap = struct { buf: cuda.DeviceBuffer, pos: usize, cur: []u1 };

/// Bytes a sequence kept at `at` holds: its KDA part, its cache rows below `at`, and the MTP layer's rows and held row.
pub fn bytes(q: *const engine.Seq, at: usize) usize {
    const st = &q.st;
    const mtp = if (q.hd) |h| h.below(at) * cache_row + (q.hold.?.len) else 0;
    return st.keptHead() + st.mla_layers * st.below(at) * cache_row + mtp;
}

/// The MTP layer's rows below `at` and its held row between the sequence and a kept buffer, after the backbone's.
fn mtpCopy(e: *const Engine, q: *const engine.Seq, kept: u64, at: usize, out: bool) !void {
    const h = q.hd orelse return;
    const base = kept + q.st.keptHead() + q.st.mla_layers * q.st.below(at) * cache_row;
    const rows = h.below(at) * cache_row;
    const hold = q.hold.?;
    if (rows > 0) try (if (out) e.copy(base, h.cacheAt(0), rows) else e.copy(h.cacheAt(0), base, rows));
    try (if (out) e.copy(base + rows, hold.ptr, hold.len) else e.copy(hold.ptr, base + rows, hold.len));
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

/// MLA rows below `at` between a State's caches and a kept buffer, after its head.
fn rowsCopy(e: *const Engine, st: *const fw.State, kept: u64, at: usize, out: bool) !void {
    const rows = st.below(at) * cache_row; // a split cache's rows of these positions lead it as well
    if (rows == 0) return;
    for (0..st.mla_layers) |mi| {
        const dst = kept + st.keptHead() + mi * rows;
        try (if (out) e.copy(dst, st.cacheAt(mi), rows) else e.copy(st.cacheAt(mi), dst, rows));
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
    try rowsCopy(e, &q.st, buf.ptr, q.st.pos, true);
    try mtpCopy(e, q, buf.ptr, q.st.pos, true);
    try e.stream.synchronize();
    try e.sendOn(e.slot, .{ .kind = @backingInt(@import("tp.zig").Kind.keep_state), .a = e.next_snap }, &.{});
    const id = e.next_snap;
    e.snaps.putAssumeCapacityNoClobber(id, .{ .buf = buf, .pos = q.st.pos, .cur = cur });
    e.next_snap += 1;
    return id;
}

/// The bound sequence made kept state `id`'s: its KDA part and rows copied back.
pub fn restore(e: *Engine, id: u64) !void {
    const s = e.snaps.getPtr(id) orelse return error.NoKeptState;
    const q = e.cur;
    try headCopy(e, &q.st, s.buf.ptr, s.cur, false);
    try rowsCopy(e, &q.st, s.buf.ptr, s.pos, false);
    try mtpCopy(e, q, s.buf.ptr, s.pos, false);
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
