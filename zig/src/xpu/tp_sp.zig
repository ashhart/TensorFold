//! TP=2 sequence-parallel posted-write P2P collectives (`XPU_TP_SP_HC=1|2`) for Intel Xe2.
const std = @import("std");
const ze = @import("ze");

/// Row slice owned by a TP=2 rank in a sequence-parallel HC sublayer (rank 0 gets the extra odd row).
pub const SpSlice = struct { row0: usize, n: usize };

pub fn spSlice(rows: usize, rk: usize) SpSlice {
    const r0_rows = (rows + 1) / 2;
    return if (rk == 0) .{ .row0 = 0, .n = r0_rows } else .{ .row0 = r0_rows, .n = rows - r0_rows };
}

/// Element offsets for a TP=2 posted-write ReduceScatter of `rows` x `dims` (peer's slice pushed to peer's rs_buf).
pub const RsPlan = struct { src_at: [2]usize, push_n: [2]usize, mine_at: [2]usize };

pub fn rsPlan(rows: usize, dims: usize) RsPlan {
    const sl0 = spSlice(rows, 0);
    const sl1 = spSlice(rows, 1);
    return .{
        .src_at = .{ sl1.row0 * dims, 0 },
        .push_n = .{ sl1.n * dims, sl0.n * dims },
        .mine_at = .{ 0, sl1.row0 * dims },
    };
}

/// Local pointers returned by ReduceScatter: `mine` is the rank's own FP32 slice, `peer` is the peer's slice.
pub const RsSlices = struct { slot: usize, mine: [2]*anyopaque, peer: [2]*anyopaque };

fn offPtr(p: *anyopaque, bytes: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

pub fn spFits(c: anytype, rows: usize, dims: usize) bool {
    if (c.tp != 2 or !c.peer_uncompressed or rows < 2) return false;
    const big = spSlice(rows, 0).n;
    return big * dims * 4 <= c.rs_cap and rows * dims * 4 <= c.max_bytes and dims % 4 == 0;
}

fn crossWait(c: anytype, gpus: []ze.Gpu, lists: []const ze.H, s: usize) !void {
    for (0..2) |r| {
        var ev = [1]ze.H{c.readyEv(s, 1 - r)};
        try ze.check(gpus[r].api.zeCommandListAppendWaitOnEvents(lists[r], 1, &ev));
    }
}

fn rsSlices(c: anytype, slot: usize, pl: RsPlan) RsSlices {
    return .{
        .slot = slot,
        .mine = .{ offPtr(c.send_buf[0][slot], pl.mine_at[0] * 4), offPtr(c.send_buf[1][slot], pl.mine_at[1] * 4) },
        .peer = .{ c.rs_buf[0][slot], c.rs_buf[1][slot] },
    };
}

/// Two-event TP=2 barrier ensuring both lists reach this point before peer writes land.
pub fn barrierEvents(c: anytype, gpus: []ze.Gpu, lists: []const ze.H) !void {
    if (c.tp != 2) return error.InvalidTpDegree;
    const s = try c.nextStep(gpus, lists);
    for (0..2) |r| try ze.check(gpus[r].api.zeCommandListAppendSignalEvent(lists[r], c.readyEv(s, r)));
    try crossWait(c, gpus, lists, s);
}

/// TP=2 FP32 ReduceScatter by full-duplex posted P2P writes from `currentSendBuf` into peer's `rs_buf`.
pub fn reduceScatterPushF32(c: anytype, gpus: []ze.Gpu, lists: []const ze.H, rows: usize, dims: usize, ring_slots: usize) !RsSlices {
    if (!spFits(c, rows, dims)) return error.InvalidAllReduceSize;
    const s = try c.nextStep(gpus, lists);
    const slot = s % ring_slots;
    const pl = rsPlan(rows, dims);
    for (0..2) |r| {
        const src = offPtr(c.send_buf[r][slot], pl.src_at[r] * 4);
        try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], c.rs_buf[1 - r][slot], src, pl.push_n[r] * 4, c.readyEv(s, r), 0, null));
    }
    try crossWait(c, gpus, lists, s);
    return rsSlices(c, slot, pl);
}

/// TP=2 BF16 AllGather by posted P2P writes directly between peers' uncompressed, P2P-resident `bufs`.
pub fn allGatherBf16Direct(c: anytype, gpus: []ze.Gpu, lists: []const ze.H, bufs: []const *anyopaque, rows: usize, dims: usize) !void {
    if (c.tp != 2 or rows < 2) return error.InvalidAllReduceSize;
    const s = try c.nextStep(gpus, lists);
    for (0..2) |r| {
        const sl = spSlice(rows, r);
        const at = sl.row0 * dims * 2;
        try ze.check(gpus[r].api.zeCommandListAppendMemoryCopy(lists[r], offPtr(bufs[1 - r], at), offPtr(bufs[r], at), sl.n * dims * 2, c.readyEv(s, r), 0, null));
    }
    try crossWait(c, gpus, lists, s);
}

/// Copies `bytes` (<= rs_cap) from rank 1 into rank 0's `rs_buf` staging slot and signals rank 0.
pub fn pushToRank0(c: anytype, gpus: []ze.Gpu, lists: []const ze.H, src_rk1: *anyopaque, bytes: usize, ring_slots: usize) !*anyopaque {
    if (c.tp != 2 or bytes > c.rs_cap) return error.InvalidAllReduceSize;
    const s = try c.nextStep(gpus, lists);
    const stage = c.rs_buf[0][s % ring_slots];
    try ze.check(gpus[1].api.zeCommandListAppendMemoryCopy(lists[1], stage, src_rk1, bytes, c.readyEv(s, 1), 0, null));
    var ev = [1]ze.H{c.readyEv(s, 1)};
    try ze.check(gpus[0].api.zeCommandListAppendWaitOnEvents(lists[0], 1, &ev));
    return stage;
}

/// Copies one BF16 row from rank 1 into each destination on rank 0 via rank 0's uncompressed `rs_buf` staging slot.
pub fn broadcastRowBf16(c: anytype, gpus: []ze.Gpu, lists: []const ze.H, src_rk1: *anyopaque, dsts_rk0: []const *anyopaque, bytes: usize, ring_slots: usize) !void {
    const stage = try pushToRank0(c, gpus, lists, src_rk1, bytes, ring_slots);
    for (dsts_rk0) |dst| try ze.check(gpus[0].api.zeCommandListAppendMemoryCopy(lists[0], dst, stage, bytes, null, 0, null));
}
