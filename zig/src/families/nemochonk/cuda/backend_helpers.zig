// Slot metadata, calibrated verify window costs, and greedy/position helpers for NemoChonk CUDA.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const State = @import("state.zig").State;

pub const window: u32 = 16;

pub const Slot = struct {
    stream: ?*lanes.Stream = null,
    start: u32 = 0,
    first: usize = 0,
    verified: usize = 0,
    last_argmax: u32 = 0,
    mtp_pos: u32 = 0,
    held: [16]u32 = @splat(0),
    held_parents: [16]i32 = @splat(-1),
    held_count: u32 = 0,
    held_is_tree: bool = false,
};

// Calibrated verify window costs (ms) for bit-exact LBF11 BF16 + native MXFP4 with CUDA Graphs.
pub const mtp_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 26.61 },
    .{ .width = 2, .ms = 30.25 },
    .{ .width = 3, .ms = 32.66 },
    .{ .width = 4, .ms = 34.62 },
    .{ .width = 5, .ms = 37.84 },
    .{ .width = 6, .ms = 40.30 },
    .{ .width = 7, .ms = 42.50 },
    .{ .width = 8, .ms = 44.50 },
};
pub const mtp_prior = [_]f64{ 0.56, 0.36, 0.24, 0.16 };

pub const greedy = lanes.gpu_full.greedy;

pub fn drawToken(a: std.mem.Allocator, values: []f32, s: *lanes.Stream, logits_f32: ?[]const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
    if (lanes.gpu_full.activeSampling(s.sampling) == null and mask.len == 0) {
        if (gpu_argmax) |tok| return tok;
    }
    return lanes.gpu_full.sampleGreedyHost(f32, a, logits_f32.?, values, s.sampling, null, pos, mask);
}

pub fn windowPosition(state: *State, slot: u32, record: Slot, kept: u32) void {
    state.streams[slot].pos = record.start;
    state.advance(slot, @intCast(record.verified), false, kept);
}

pub fn copyVerifyRows(
    dst: *const cuda.DeviceBuffer,
    slot_verify_h: *const cuda.DeviceBuffer,
    slot: u32,
    rows: []const u32,
    H: usize,
    stream: cuda.Stream,
) !void {
    const slot_base_ptr = try slot_verify_h.at(@as(usize, slot) * window * H * 2);
    var contiguous = true;
    for (rows, 0..) |row_idx, j| {
        if (row_idx >= window) return error.NemochonkDraftArgs;
        if (row_idx != j) contiguous = false;
    }
    if (contiguous) {
        try dst.copyFrom(0, slot_base_ptr, rows.len * H * 2, stream.handle);
    } else {
        for (rows, 0..) |row_idx, j| {
            try dst.copyFrom(j * H * 2, slot_base_ptr + @as(usize, row_idx) * H * 2, H * 2, stream.handle);
        }
    }
}

pub fn copyHeldSlots(slots: []const Slot, slot: usize, out: []u32) !void {
    if (out.len > slots[slot].held_count) return error.TooFewDrafts;
    @memcpy(out, slots[slot].held[0..out.len]);
}

pub fn dupeHeldTree(rec: *const Slot, gpa: std.mem.Allocator) !?lanes.stream.Held {
    if (!rec.held_is_tree or rec.held_count == 0) return null;
    const toks = try gpa.dupe(u32, rec.held[0..rec.held_count]);
    errdefer gpa.free(toks);
    const pars = try gpa.dupe(i32, rec.held_parents[0..rec.held_count]);
    return .{ .count = rec.held_count, .tokens = toks, .parents = pars };
}

pub fn sharedBatchRows(logits_rows_max: u32, max_rows: usize) u32 {
    return @min(logits_rows_max, @as(u32, @intCast(max_rows)));
}

pub fn activeSlots(slots: []const Slot) u32 {
    var n: u32 = 0;
    for (slots) |slot| if (slot.stream != null) {
        n += 1;
    };
    return n;
}

pub fn modelFacts(streams: u32, logits_rows_max: u32, max_rows: usize, use_mtp: bool) lanes.Model {
    var f: lanes.Model = .{
        .exact_width = window,
        .hidden_rows = true,
        .batch_rows = sharedBatchRows(logits_rows_max, max_rows),
        .max_streams = streams,
        .streams_exact = true,
        .shared_trees = false,
        .copy_drafts = true,
    };
    if (use_mtp) {
        f.context_copies = true;
        f.copy_match = 8;
        f.mtp = true;
        f.speculate = true;
        f.speculate_early = false;
        f.plain_guard = true;
        f.drafts = 3;
        f.mtp_step_ms = 1.50;
        f.window_costs = &mtp_window_costs;
        f.draft_prior = &mtp_prior;
    }
    return f;
}

pub fn restoreSlotSnap(m: anytype, s: *lanes.Stream, slot: *Slot, idx: u32, snap_ptr: *anyopaque) void {
    const snap: *const @import("snapshot.zig").Snap = @ptrCast(@alignCast(snap_ptr));
    const tp_mod = @import("tp.zig");
    const df2_ok = if (m.on_restore) |cb| if (cb.func(cb.ctx, s, snap)) |_| true else |_| false else true;
    const synced = df2_ok and if (m.sync.notifySnapRestore(m.k, idx, snap)) |_| true else |_| false;
    if (synced) {
        if (@import("snapshot.zig").restore(&m.state, idx, snap, m.hLastBytes(idx), m.logits(idx))) {
            slot.last_argmax = snap.last_argmax;
            slot.mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
            slot.held_count = 0;
        } else |_| {
            if (m.on_release) |cb| cb.func(cb.ctx, s);
            m.sync.sendStep(m.k, .{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = idx }, &.{}) catch {};
            m.state.reset(idx, m.stream.handle) catch {};
            m.stream.synchronize() catch {};
            s.reuse_failed = true;
        }
    } else {
        if (df2_ok) if (m.on_release) |cb| cb.func(cb.ctx, s);
        s.reuse_failed = true;
    }
}

test "nemochonk cuda facts bound shared batch rows to logits_rows_max and disable shared trees" {
    const t = std.testing;
    const plain = modelFacts(8, 16, 2048, false);
    try t.expectEqual(@as(u32, 16), plain.batch_rows);
    try t.expectEqual(@as(u32, 8), plain.max_streams);
    try t.expect(!plain.shared_trees);
    const mtp = modelFacts(8, 16, 2048, true);
    try t.expectEqual(@as(u32, 16), mtp.batch_rows);
    try t.expect(!mtp.shared_trees);
    var slots: [4]Slot = @splat(.{});
    try t.expectEqual(@as(u32, 0), activeSlots(&slots));
    var s1: lanes.Stream = undefined;
    var s2: lanes.Stream = undefined;
    slots[0].stream = &s1;
    try t.expectEqual(@as(u32, 1), activeSlots(&slots));
    slots[2].stream = &s2;
    try t.expectEqual(@as(u32, 2), activeSlots(&slots));
}

test "snapshot contiguousRunLen coalesces contiguous runs and splits non-contiguous spans" {
    const t = std.testing;
    const snap = @import("snapshot.zig");
    var full: [32]u64 = undefined;
    for (&full, 0..) |*p, i| p.* = 0x100000 + @as(u64, i) * 4096;
    try t.expectEqual(@as(usize, 32), snap.contiguousRunLen(&full, 0, 4096));
    try t.expectEqual(@as(usize, 16), snap.contiguousRunLen(&full, 16, 4096));

    full[12] += 256;
    try t.expectEqual(@as(usize, 12), snap.contiguousRunLen(&full, 0, 4096));
    try t.expectEqual(@as(usize, 1), snap.contiguousRunLen(&full, 12, 4096));
    try t.expectEqual(@as(usize, 0), snap.contiguousRunLen(&full, 32, 4096));
    try t.expectEqual(@as(usize, 0), snap.contiguousRunLen(&full, 0, 0));

    const max_ptrs = [_]u64{ std.math.maxInt(u64) - 8, 8 };
    try t.expectEqual(@as(usize, 1), snap.contiguousRunLen(&max_ptrs, 0, 16));
}

test "tree_draft selectOptimalTree orders parents before children and skips empty input" {
    const t = std.testing;
    const td = @import("tree_draft.zig");
    const empty = td.selectOptimalTree(&.{}, 7, 1.12, 1.65, 1);
    try t.expectEqual(@as(u32, 0), empty.len);

    const cands = [_]td.TreeCand{
        .{ .token = 10, .parent_cand = -1, .depth = 0, .cum_p = 0.72, .h_slot = 0, .anc_mask = 0 },
        .{ .token = 20, .parent_cand = -1, .depth = 0, .cum_p = 0.20, .h_slot = 0, .anc_mask = 0 },
        .{ .token = 30, .parent_cand = 0, .depth = 1, .cum_p = 0.58, .h_slot = 1, .anc_mask = 1 },
        .{ .token = 40, .parent_cand = 2, .depth = 2, .cum_p = 0.44, .h_slot = 2, .anc_mask = 3 },
    };
    const plan = td.selectOptimalTree(&cands, 7, 1.12, 3.10, 3);
    try t.expect(plan.len >= 3);
    try t.expectEqual(@as(u32, 10), plan.tokens[0]);
    try t.expectEqual(@as(i32, -1), plan.parents[0]);
    for (0..plan.len) |i| {
        try t.expect(plan.parents[i] < @as(i32, @intCast(i)));
    }
}
