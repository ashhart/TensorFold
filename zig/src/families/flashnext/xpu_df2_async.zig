//! Pipelined DFlash2 commit and propose submission behind one host synchronization (`XPU_DF2_ASYNC=1`).
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const fwd = @import("xpu_forward.zig");
const dflash2 = @import("xpu_dflash2.zig");
const Runner = fwd.Runner;

/// Submits a non-blocking TP > 1 DFlash2 proposal into pinned host `slot` using device-reset ping-pong events.
pub fn proposeTpSubmit(r: *Runner, df: *dflash2.Drafter, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
    if (slot >= dflash2.max_async_slots) return 0;
    const d0 = &r.devs[0];
    const nd = try df.proposeHidden(d0, &r.cur.df, r.weights[0].embed, anchor, committed, want);
    if (nd == 0) return 0;
    const evs = &df.evs[df.ev_slot];
    if (df.tp_topk_enabled) {
        try dflash2.shortlist.proposeTpTopk(r, df, nd, df.isNarrow(&r.cur.df), evs);
    } else {
        try dflash2.shortlist.proposeTpGather(r, df, nd, evs);
    }
    for (0..r.tp) |rk| try ze.check(d0.g.api.zeCommandListAppendEventReset(d0.list, evs[rk]));
    df.ev_slot ^= 1;
    if (df.tp_topk_enabled) {
        try df.proposeWalkSubmit(d0, anchor, nd, slot);
    } else {
        try df.proposeFinishSubmit(d0, anchor, nd, slot);
    }
    return nd;
}

/// Non-blocking DFlash2 proposal submission into pinned host `slot` (`< max_async_slots`) without host sync.
pub fn proposeSubmit(r: *Runner, anchor: u32, committed: usize, want: usize, slot: usize) !usize {
    const df = r.df orelse return 0;
    try ops.checkIds(&.{anchor});
    r.cur.df.widen.observe(anchor);
    if (r.tp == 1) return df.proposeSubmit(&r.devs[0], &r.cur.df, r.weights[0].embed, r.weights[0].head, anchor, committed, want, slot);
    return proposeTpSubmit(r, df, anchor, committed, want, slot);
}

/// Completes all queued async DFlash2 proposals across all ranks with one synchronization.
pub fn proposeSync(r: *Runner) !void {
    try r.syncAll();
}

/// Pure host collection after `proposeSync()` for a proposal submitted into `slot`.
pub fn proposeCollect(r: *const Runner, slot: usize, nd: usize, out: []u32, probs: []f64) usize {
    const df = r.df orelse return 0;
    return df.proposeCollect(slot, nd, out, probs);
}

/// Waits for all ranks and host-resets both ping-pong draft event sets on error recovery.
pub fn resetAllEvents(r: *Runner) void {
    const df = r.df orelse return;
    r.syncAll() catch {
        for (0..r.tp) |rk| r.devs[rk].sync() catch {};
    };
    for (0..2) |slot_i| {
        for (df.evs[slot_i][0..r.tp]) |ev| if (ev != null) {
            ze.check(r.devs[0].g.api.zeEventHostReset(ev)) catch {};
        };
    }
    df.ev_slot = 0;
}

/// Synchronous single-stream DFlash2 proposal, honoring shortlist widening, TP top-16 merge, and `df.async_enabled`.
pub fn propose(r: *Runner, anchor: u32, committed: usize, want: usize, out: []u32, probs: []f64) !usize {
    const df = r.df orelse return 0;
    try ops.checkIds(&.{anchor});
    r.cur.df.widen.observe(anchor);
    const w = @min(want, @min(out.len, probs.len));
    if (r.tp == 1) return df.propose(&r.devs[0], &r.cur.df, r.weights[0].embed, r.weights[0].head, anchor, committed, w, out, probs);
    if (df.async_enabled) {
        errdefer resetAllEvents(r);
        const nd = try proposeTpSubmit(r, df, anchor, committed, w, 0);
        if (nd == 0) return 0;
        try proposeSync(r);
        return df.proposeCollect(0, nd, out, probs);
    }
    const nd = try df.proposeHidden(&r.devs[0], &r.cur.df, r.weights[0].embed, anchor, committed, w);
    if (nd == 0) return 0;
    return dflash2.shortlist.proposeTp(r, df, anchor, nd, out, probs);
}

const AsyncFakeZe = struct {
    var launches: usize = 0;
    var copies: usize = 0;
    var waits: usize = 0;
    var ev_resets: usize = 0;
    var dev_ev_resets: usize = 0;
    var ev_signals: usize = 0;
    var ev_waits: usize = 0;
    var walk_launches: usize = 0;
    var merge_launches: usize = 0;
    var topk1_launches: usize = 0;
    var reset_log: [16]ze.H = @splat(null);
    var reset_n: usize = 0;
    const k_walk: ze.H = @ptrFromInt(0x300);
    const k_merge: ze.H = @ptrFromInt(0x301);
    const k_topk1: ze.H = @ptrFromInt(0x302);
    const k_topk1_off: ze.H = @ptrFromInt(0x303);
    const k_topk2: ze.H = @ptrFromInt(0x304);
    const k_other: ze.H = @ptrFromInt(0x305);

    fn reset() void {
        launches = 0;
        copies = 0;
        waits = 0;
        ev_resets = 0;
        dev_ev_resets = 0;
        ev_signals = 0;
        ev_waits = 0;
        walk_launches = 0;
        merge_launches = 0;
        topk1_launches = 0;
        reset_log = @splat(null);
        reset_n = 0;
    }
    fn setArg(_: ze.H, _: u32, _: usize, _: ?*const anyopaque) callconv(.c) u32 {
        return 0;
    }
    fn launch(_: ze.H, k: ze.H, _: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        launches += 1;
        if (k == k_walk) walk_launches += 1;
        if (k == k_merge) merge_launches += 1;
        if (k == k_topk1) topk1_launches += 1;
        return 0;
    }
    fn copy(_: ze.H, _: ?*anyopaque, _: ?*const anyopaque, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
        copies += 1;
        return 0;
    }
    fn hostSync(_: ze.H, _: u64) callconv(.c) u32 {
        waits += 1;
        return 0;
    }
    fn hostEvReset(_: ze.H) callconv(.c) u32 {
        ev_resets += 1;
        return 0;
    }
    fn devEvSignal(_: ze.H, _: ze.H) callconv(.c) u32 {
        ev_signals += 1;
        return 0;
    }
    fn devEvWait(_: ze.H, _: u32, _: [*]ze.H) callconv(.c) u32 {
        ev_waits += 1;
        return 0;
    }
    fn devEvReset(_: ze.H, ev: ze.H) callconv(.c) u32 {
        if (reset_n < reset_log.len) reset_log[reset_n] = ev;
        reset_n += 1;
        dev_ev_resets += 1;
        return 0;
    }
    fn fakeGpu() ze.Gpu {
        var g: ze.Gpu = undefined;
        g.owned = .{};
        g.api.zeKernelSetArgumentValue = setArg;
        g.api.zeCommandListAppendLaunchKernel = launch;
        g.api.zeCommandListAppendMemoryCopy = copy;
        g.api.zeCommandListHostSynchronize = hostSync;
        g.api.zeEventHostReset = hostEvReset;
        g.api.zeCommandListAppendSignalEvent = devEvSignal;
        g.api.zeCommandListAppendWaitOnEvents = devEvWait;
        g.api.zeCommandListAppendEventReset = devEvReset;
        return g;
    }
    fn initMock(r: *Runner, df: *dflash2.Drafter, seq: *fwd.Seq, tp: usize, host_id: []i32, host_p: []f32) void {
        const g = fakeGpu();
        const dummy: *anyopaque = @ptrFromInt(0x10000);
        r.* = undefined;
        r.tp = tp;
        r.shp = ld.TpShape.forTp(tp) catch unreachable;
        r.comm = .{ .tp = tp, .max_bytes = 0 };
        var dk: ld.Kernels = std.mem.zeroes(ld.Kernels);
        dk.qmv1_bf16 = k_other;
        dk.qmv16_bf16 = k_other;
        dk.qmm_bf16 = k_other;
        for (0..tp) |rk| {
            const imm: ze.H = @ptrFromInt(0x100 * (rk + 1));
            r.gpus[rk] = g;
            r.lists[rk] = imm;
            r.devs[rk] = .{ .g = g, .list = imm, .model = ld.geometry.qwen4_q4g32, .k = dk };
            r.acts[rk] = undefined;
            r.acts[rk].mixed = dummy;
            r.acts[rk].shard_logits = dummy;
            r.weights[rk] = undefined;
            r.weights[rk].embed = .{ .w = dummy, .s = null, .b = null, .dense = true };
            r.weights[rk].head = .{ .w = dummy, .s = dummy, .b = dummy, .n = r.shp.vocab_per, .k = dflash2.hidden };
        }
        seq.* = .{ .cap = 1024, .pos = 10, .history = .{ 0, 0 } };
        seq.df.cur = .{ .from = 0, .end = 10 };
        r.cur = seq;

        df.* = undefined;
        df.cfg = std.mem.zeroes(dflash2.DConfig);
        df.cfg.layers = 0;
        df.cfg.block = 5;
        df.cfg.window = 64;
        df.cfg.causal = true;
        df.cfg.eps = 1e-6;
        df.cfg.out_mult = 1.0;
        df.cfg.softcap = 30.0;
        df.cfg.vocab = dflash2.shortlist.vocab_qwen4;
        df.ring = 64;
        df.vocab = dflash2.shortlist.vocab_qwen4;
        df.k = std.mem.zeroes(@TypeOf(df.k));
        df.k.embed_bf16 = k_other;
        df.k.rmsnorm = k_other;
        df.k.topk_1 = k_topk1;
        df.k.topk_1_off = k_topk1_off;
        df.k.topk_2 = k_topk2;
        df.k.topk_merge = k_merge;
        df.k.walk = k_walk;
        df.layers[0].in_ln = dummy;
        df.hp = .{ .w = dummy, .s = dummy, .b = dummy, .n = 256, .k = dflash2.hidden };
        df.x = dummy;
        df.h = dummy;
        df.logits = dummy;
        df.logits_tail = dummy;
        df.pv = dummy;
        df.pi = dummy;
        df.tv = dummy;
        df.ti = dummy;
        df.merge_v = dummy;
        df.merge_i = dummy;
        df.hid = dummy;
        df.pcb = dummy;
        df.scb = dummy;
        df.out_id = dummy;
        df.out_p = dummy;
        df.host_id = host_id;
        df.host_p = host_p;
        df.evs = .{
            .{ @ptrFromInt(0x400), @ptrFromInt(0x401), null, null },
            .{ @ptrFromInt(0x410), @ptrFromInt(0x411), null, null },
        };
        df.ev_slot = 0;
        df.rk_topk = @splat(null);
        for (1..tp) |rk| {
            df.rk_topk[rk] = .{
                .pv = dummy,
                .pi = dummy,
                .tv = dummy,
                .ti = dummy,
                .topk_1_off = k_topk1_off,
                .topk_2 = k_topk2,
            };
        }
        df.shortlist_enabled = false;
        df.tp_topk_enabled = false;
        df.async_enabled = false;
        r.df = df;
    }
};

test "dflash2 async: proposeWalkSubmit queues without sync, proposeSync syncs once per rank, and collect isolates slots" {
    const t = std.testing;
    AsyncFakeZe.reset();
    var host_id: [dflash2.max_async_slots * dflash2.max_block]i32 = @splat(0);
    var host_p: [dflash2.max_async_slots * dflash2.max_block]f32 = @splat(0);
    var r: Runner = undefined;
    var df: dflash2.Drafter = undefined;
    var seq: fwd.Seq = undefined;
    AsyncFakeZe.initMock(&r, &df, &seq, 2, &host_id, &host_p);
    df.async_enabled = true;

    try df.proposeWalkSubmit(&r.devs[0], 11, 4, 0);
    try df.proposeWalkSubmit(&r.devs[0], 22, 5, 1);
    try df.proposeWalkSubmit(&r.devs[0], 33, 3, 31);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);
    try t.expectEqual(@as(usize, 3), AsyncFakeZe.launches);
    try t.expectEqual(@as(usize, 6), AsyncFakeZe.copies);

    try proposeSync(&r);
    try t.expectEqual(@as(usize, 2), AsyncFakeZe.waits);

    for (0..4) |i| {
        host_id[0 * dflash2.max_block + i] = @intCast(100 + i);
        host_p[0 * dflash2.max_block + i] = 0.9 - @as(f32, @floatFromInt(i)) * 0.1;
    }
    for (0..3) |i| {
        host_id[31 * dflash2.max_block + i] = @intCast(900 + i);
        host_p[31 * dflash2.max_block + i] = 0.5 + @as(f32, @floatFromInt(i)) * 0.1;
    }
    var out0: [8]u32 = undefined;
    var p0: [8]f64 = undefined;
    var out31: [8]u32 = undefined;
    var p31: [8]f64 = undefined;
    try t.expectEqual(@as(usize, 4), proposeCollect(&r, 0, 4, &out0, &p0));
    try t.expectEqual(@as(usize, 3), proposeCollect(&r, 31, 3, &out31, &p31));
    try t.expectEqualSlices(u32, &.{ 100, 101, 102, 103 }, out0[0..4]);
    try t.expectEqualSlices(u32, &.{ 900, 901, 902 }, out31[0..3]);
    try t.expectApproxEqAbs(@as(f64, 0.9), p0[0], 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.7), p31[2], 1e-6);

    df.ev_slot = 1;
    resetAllEvents(&r);
    try t.expectEqual(@as(u1, 0), df.ev_slot);
    try t.expectEqual(@as(usize, 4), AsyncFakeZe.ev_resets);
}

test "dflash2 async: TP=1 shortlist proposeSubmit queues without inline sync and updates WidenTracker" {
    const t = std.testing;
    AsyncFakeZe.reset();
    var host_id: [dflash2.max_async_slots * dflash2.max_block]i32 = @splat(0);
    var host_p: [dflash2.max_async_slots * dflash2.max_block]f32 = @splat(0);
    var r: Runner = undefined;
    var df: dflash2.Drafter = undefined;
    var seq: fwd.Seq = undefined;
    AsyncFakeZe.initMock(&r, &df, &seq, 1, &host_id, &host_p);
    df.shortlist_enabled = true;
    df.async_enabled = true;

    // Narrow shortlist path: uses topk_merge + walkSubmit with zero host syncs.
    try t.expectEqual(@as(usize, 4), try proposeSubmit(&r, 42, 10, 4, 0));
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);
    try t.expectEqual(@as(usize, 1), AsyncFakeZe.merge_launches);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.topk1_launches);
    try t.expectEqual(@as(usize, 1), AsyncFakeZe.walk_launches);
    try t.expect(!seq.df.widen.widened);

    // Sustained outside anchors widen the tracker to full-vocab topk_1 while staying non-blocking.
    for (0..6) |i| _ = try proposeSubmit(&r, 150000 + @as(u32, @intCast(i)), 10, 4, i + 1);
    try t.expect(seq.df.widen.widened);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);
    try t.expect(AsyncFakeZe.topk1_launches >= 1);
    try t.expectEqual(@as(usize, 7), AsyncFakeZe.walk_launches);
}

test "dflash2 async: TP=2 composes shortlist/tp_topk with ping-pong device resets and preserves sync path" {
    const t = std.testing;
    var host_id: [dflash2.max_async_slots * dflash2.max_block]i32 = @splat(0);
    var host_p: [dflash2.max_async_slots * dflash2.max_block]f32 = @splat(0);
    var r: Runner = undefined;
    var df: dflash2.Drafter = undefined;
    var seq: fwd.Seq = undefined;
    AsyncFakeZe.initMock(&r, &df, &seq, 2, &host_id, &host_p);
    df.shortlist_enabled = true;
    df.tp_topk_enabled = true;

    // Sync path (async_enabled = false): observes anchor, runs proposeTpTopk, host-syncs & host-resets evs[0].
    AsyncFakeZe.reset();
    var out: [8]u32 = undefined;
    var probs: [8]f64 = undefined;
    try t.expectEqual(@as(usize, 4), try propose(&r, 150000, 10, 4, &out, &probs));
    try t.expectEqual(@as(u32, 1), seq.df.widen.total);
    try t.expectEqual(@as(usize, 1), AsyncFakeZe.merge_launches);
    try t.expectEqual(@as(usize, 2), AsyncFakeZe.ev_resets);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.dev_ev_resets);
    try t.expectEqual(@as(u1, 0), df.ev_slot);

    // Async path (tp_topk_enabled = true): 3 slots alternate evs[0] -> evs[1] -> evs[0] with zero host syncs.
    AsyncFakeZe.reset();
    df.async_enabled = true;
    for (0..3) |slot| try t.expectEqual(@as(usize, 4), try proposeSubmit(&r, 100 + @as(u32, @intCast(slot)), 10, 4, slot));
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.ev_resets);
    try t.expectEqual(@as(usize, 6), AsyncFakeZe.dev_ev_resets);
    try t.expectEqual(@as(usize, 3), AsyncFakeZe.merge_launches);
    try t.expectEqual(@as(usize, 3), AsyncFakeZe.walk_launches);
    try t.expectEqual(@as(u1, 1), df.ev_slot);
    try t.expectEqual(df.evs[0][0], AsyncFakeZe.reset_log[0]);
    try t.expectEqual(df.evs[0][1], AsyncFakeZe.reset_log[1]);
    try t.expectEqual(df.evs[1][0], AsyncFakeZe.reset_log[2]);
    try t.expectEqual(df.evs[1][1], AsyncFakeZe.reset_log[3]);
    try t.expectEqual(df.evs[0][0], AsyncFakeZe.reset_log[4]);
    try t.expectEqual(df.evs[0][1], AsyncFakeZe.reset_log[5]);

    // Async path (tp_topk_enabled = false): full-vocab gather + topk_1 + walkSubmit, zero host syncs.
    AsyncFakeZe.reset();
    df.tp_topk_enabled = false;
    try t.expectEqual(@as(usize, 4), try proposeSubmit(&r, 200, 10, 4, 3));
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.waits);
    try t.expectEqual(@as(usize, 0), AsyncFakeZe.merge_launches);
    try t.expectEqual(@as(usize, 1), AsyncFakeZe.topk1_launches);
    try t.expectEqual(@as(usize, 1), AsyncFakeZe.walk_launches);
    try t.expectEqual(@as(usize, 2), AsyncFakeZe.dev_ev_resets);
    try t.expectEqual(@as(u1, 0), df.ev_slot);
}
