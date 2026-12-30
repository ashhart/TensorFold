//! draft/iface.zig's Target over row windows: a round's segments, their picks, keeps and prefill start.

const rowtab = @import("rowtab.zig");
const iface = @import("draft/iface.zig");
const samp = @import("sampling_gpu.zig");
const batch = @import("batch.zig");
const gg = @import("grammar_gpu.zig");
const Batch = batch.Batch;
const lp = @import("logprob_gpu.zig");
const batch_tree = @import("batch_tree.zig");

/// Run one chain segment (`more`: stash earlier pending windows instead of settling them).
pub fn runOneChain(b: *Batch, sg: iface.Segment, ch: []u32, sampler: ?*samp.GpuSampler, grammar: ?*gg.Masks, more: bool) !void {
    var masked: [gg.max_rows]gg.Row = undefined;
    const rows = sg.tokens.len;
    const seg_mix = [_]rowtab.Seg{.{ .slot = sg.slot, .start = sg.start, .rows = @intCast(rows) }};
    if (grammar) |g| try g.stage(try gg.segmentRows(&masked, &.{sg}));
    try b.window(&seg_mix, sg.tokens, more);
    if (sg.logprobs != null) try lp.capture(b.f, 0, rows);
    var picks: [64]u32 = undefined;
    if (samp.sampled(sg.sampling)) {
        if (sg.draft_q) |dq| if (rows >= 2 and dq.len >= rows - 1)
            try sampler.?.chooseBlockVerify(0, @intCast(rows), sg.sampling.?, sg.draws, sg.tokens[1..rows], dq, ch[0..rows])
        else
            try sampler.?.choose(0, @intCast(rows), sg.sampling.?, sg.draws, ch[0..rows]) else try sampler.?.choose(0, @intCast(rows), sg.sampling.?, sg.draws, ch[0..rows]);
    } else {
        try b.f.greedy(picks[0..rows]);
        @memcpy(ch[0..rows], picks[0..rows]);
    }
    if (sg.logprobs) |k| try lp.rows(b.f, 0, ch[0..rows], k, sg.logrows);
}

/// Caps multi-stream shared forwards at the 16-row decode tile boundary when batch-invariant.
pub fn packCap(cap: u32, batch_invariant: bool) u32 {
    return if (batch_invariant) @min(cap, 16) else cap;
}

/// Target.window: multi-stream rounds with branched trees reserve primary slots and run with `more = i > 0`.
pub fn targetWindow(b: *Batch, segments: []const iface.Segment, choices: [][]u32, sampler: ?*samp.GpuSampler, grammar: ?*gg.Masks) !void {
    if (segments.len == 0 or segments.len > 16) return error.Slots;
    var mix: [16]rowtab.Seg = undefined;
    var masked: [gg.max_rows]gg.Row = undefined;
    var reserved: u16 = 0;
    var any_branched = false;
    for (segments, mix[0..segments.len], 0..) |sg, *m, i| {
        if (sg.slot >= b.ss.n) return error.Slots;
        const bit = @as(u16, 1) << @intCast(sg.slot);
        if ((reserved & bit) != 0) return error.Slots;
        reserved |= bit;
        // structured output: each segment's bits checked before any forward goes out
        if ((try gg.segmentRows(&masked, &.{sg})).len > 0 and grammar == null) return error.StructuresUnsupported;
        if (sg.logrows.len != (if (sg.logprobs != null) sg.tokens.len else @as(usize, 0))) return error.LogprobRow;
        if (samp.sampled(sg.sampling) and sampler == null) return error.Sampling;
        if (sg.parents) |ps| if (!isLinearChain(ps, sg.tokens.len)) {
            _ = try batch_tree.parseSegment(sg, if (i < choices.len) choices[i] else &.{});
            any_branched = true;
        };
        if (b.pend[sg.slot]) |p| if (sg.start != p.start + p.n) return error.NotAChain;
        m.* = .{ .slot = sg.slot, .start = sg.start, .rows = @intCast(sg.tokens.len) };
    }
    try batch_tree.cleanupPendingShadows(b);
    b.tree.clearAllTaps();

    if (any_branched) {
        if (segments.len == 1) {
            return batch_tree.targetTreeWindow(b, segments[0], choices[0], sampler, grammar, false, reserved);
        }
        try b.settle();
        for (segments, choices, 0..) |sg, ch, i| {
            const branched = if (sg.parents) |ps| !isLinearChain(ps, sg.tokens.len) else false;
            if (branched) {
                try batch_tree.targetTreeWindow(b, sg, ch, sampler, grammar, i > 0, reserved);
            } else {
                try runOneChain(b, sg, ch, sampler, grammar, i > 0);
            }
        }
        return;
    }

    var ranges: [16][2]usize = undefined;
    const nf = try rowtab.pack(mix[0..segments.len], packCap(b.cap, batch.rowOptions(b.f).batch_invariant), &ranges);
    var ids: [64]u32 = undefined;
    var picks: [64]u32 = undefined;
    for (ranges[0..nf], 0..) |rg, j| {
        var n: usize = 0;
        for (segments[rg[0]..rg[1]]) |sg| {
            @memcpy(ids[n..][0..sg.tokens.len], sg.tokens);
            n += sg.tokens.len;
        }
        if (grammar) |g| try g.stage(try gg.segmentRows(&masked, segments[rg[0]..rg[1]]));
        try b.window(mix[rg[0]..rg[1]], ids[0..n], j > 0);
        var scored = false;
        for (segments[rg[0]..rg[1]]) |sg| scored = scored or sg.logprobs != null;
        if (scored) try lp.capture(b.f, 0, n);
        var greedy_rows = false;
        for (segments[rg[0]..rg[1]]) |sg| greedy_rows = greedy_rows or !samp.sampled(sg.sampling);
        if (greedy_rows) try b.f.greedy(picks[0..n]);
        // TF_DSV41_SAMP_BATCH: the forward's keyed segments in one sampler call (two or more), others one each
        var many: [16]samp.Seg = undefined;
        var nm: usize = 0;
        var batched: [16]bool = @splat(false);
        if (sampler) |x| if (x.batch) {
            var a: usize = 0;
            for (segments[rg[0]..rg[1]], choices[rg[0]..rg[1]], 0..) |sg, ch, i| {
                if (samp.sampled(sg.sampling) and sg.draft_q == null and x.batchable(sg.sampling.?)) {
                    many[nm] = .{ .row0 = @intCast(a), .n = @intCast(sg.tokens.len), .s = sg.sampling.?, .positions = sg.draws, .out = ch[0..sg.tokens.len] };
                    batched[i] = true;
                    nm += 1;
                }
                a += sg.tokens.len;
            }
            if (nm >= 2) try x.chooseSegments(many[0..nm]) else batched = @splat(false);
        };
        var a: usize = 0;
        for (segments[rg[0]..rg[1]], choices[rg[0]..rg[1]], 0..) |sg, ch, i| {
            const rows = ch[0..sg.tokens.len];
            if (batched[i]) {} else if (samp.sampled(sg.sampling)) {
                if (sg.draft_q) |dq| if (rows.len >= 2 and dq.len >= rows.len - 1)
                    try sampler.?.chooseBlockVerify(@intCast(a), @intCast(rows.len), sg.sampling.?, sg.draws, sg.tokens[1..rows.len], dq, rows)
                else
                    try sampler.?.choose(@intCast(a), @intCast(rows.len), sg.sampling.?, sg.draws, rows) else try sampler.?.choose(@intCast(a), @intCast(rows.len), sg.sampling.?, sg.draws, rows);
            } else @memcpy(rows, picks[a..][0..rows.len]);
            if (sg.logprobs) |k| try lp.rows(b.f, a, rows, k, sg.logrows);
            a += rows.len;
        }
    }
}

/// Target.keep: a chain's rows 0..k.
pub fn keepPath(b: *Batch, slot: u32, path: []const u32) !void {
    if (slot >= b.ss.n or path.len == 0) return error.NotAChain;
    if (slot < b.tree.slots.len and b.tree.slots[slot].active and b.tree.slots[slot].tree_n > 0) {
        return batch_tree.keepTreePath(b, slot, path);
    }
    for (path, 0..) |row, i| if (row != i) return error.NotAChain;
    try b.f.engramCheck(); // a gated window whose rows failed: its picks are not committed
    return b.keep(slot, @intCast(path.len - 1));
}

/// Target.prefill's start: pending windows kept, the slot active for the one-slot prefill.
pub fn beginPrefill(b: *Batch, slot: u32) !void {
    if (slot >= b.ss.n) return error.Slots;
    try batch_tree.cleanupPendingShadows(b);
    b.tree.clearAllTaps();
    try b.settle();
    try b.ss.activate(slot);
}

/// True when `ps` encodes a plain linear chain `[-1, 0, 1, ..., n-2]` of length `n`.
pub fn isLinearChain(ps: []const i32, n: usize) bool {
    if (ps.len != n or n == 0 or ps[0] != -1) return false;
    for (ps[1..], 1..) |q, r| {
        if (q != @as(i32, @intCast(r)) - 1) return false;
    }
    return true;
}

test "isLinearChain accepts plain chains and rejects branching trees" {
    const std = @import("std");
    try std.testing.expect(isLinearChain(&.{-1}, 1));
    try std.testing.expect(isLinearChain(&.{ -1, 0, 1 }, 3));
    try std.testing.expect(!isLinearChain(&.{ -1, 0, 0 }, 3));
    try std.testing.expect(!isLinearChain(&.{ -1, 0 }, 3));
}
