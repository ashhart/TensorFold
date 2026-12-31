//! Persistent helper threads for parallel per-stream candidate widening and selector walking in DFlash2 frames.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const context = @import("context.zig");
const frame = @import("frame.zig");
const select = @import("select.zig");
const util = @import("util.zig");

const dr = lanes.drafter;
const Ctx = context.Ctx;

/// Whether this frame's greedy chain selection can run on device inside the drafter graph.
pub fn canGpuChain(tree_nodes: usize, act: hip.ops.Kind, pred_dev: u64, succ_dev: u64, topk: usize, rank: usize, items: []const dr.Hold) bool {
    if (!hip.launches.draft.is_wave32 or tree_nodes > 0 or act != .bf16 or pred_dev == 0 or succ_dev == 0 or topk == 0 or topk > 20 or rank == 0) return false;
    for (items) |it| if (it.sampling != null) return false;
    return true;
}

/// Applies GPU-selected greedy chains from the packed `ChainOutLayout` download into each stream's context.
pub fn applyGpuChain(bytes: []const u8, items: []const dr.Hold, contexts: []const *Ctx, per: usize) !void {
    const cl = frame.ChainOutLayout.of(items.len, per);
    const ids = std.mem.bytesAsSlice(u32, bytes[cl.ids..][0 .. 4 * items.len * per]);
    const probs = std.mem.bytesAsSlice(f64, bytes[cl.probs..][0 .. 8 * items.len * per]);
    const status = std.mem.bytesAsSlice(u32, bytes[cl.status..][0 .. 4 * items.len]);
    for (items, contexts, 0..) |it, ctx, i| {
        const held_n = @min(it.depth, per);
        if (status[i] != 0 and status[i] <= held_n) return error.ProposalNonfinite;
        ctx.held_n = held_n;
        @memcpy(ctx.held[0..held_n], ids[i * per ..][0..held_n]);
        @memcpy(ctx.probs[0..held_n], probs[i * per ..][0..held_n]);
        ctx.greedy = true;
    }
}

pub const Job = struct {
    act: hip.ops.Kind,
    topk: usize,
    rank: usize,
    tree_nodes: usize,
    predecessor: []const u16,
    successor: []const u16,
    logits: []f32,
    projected: []f32,
    items: []const dr.Hold,
    contexts: []const *Ctx,
    top_ids: []align(1) const u32,
    top_vals_raw: []align(1) const u16,
    hp_raw: []align(1) const u16,
    per: usize,

    pub fn runRange(j: Job, lo: usize, hi: usize) !void {
        if (lo >= hi) return;
        const per = j.per;
        for (lo..hi) |i| {
            const it = j.items[i];
            const ctx = j.contexts[i];
            const rows_need: usize = if (j.tree_nodes > 0) (if (it.depth == 0) 0 else per) else @min(it.depth, per);
            if (rows_need > 0) {
                const k_off = i * per * j.topk;
                const r_off = i * per * j.rank;
                util.widen(j.act, j.top_vals_raw[k_off..][0 .. rows_need * j.topk], j.logits[k_off..][0 .. rows_need * j.topk]);
                util.widen(j.act, j.hp_raw[r_off..][0 .. rows_need * j.rank], j.projected[r_off..][0 .. rows_need * j.rank]);
            }
            const cand: select.Candidates = .{
                .apart = .{
                    .ids = @alignCast(j.top_ids[i * per * j.topk ..][0 .. per * j.topk]),
                    .logits = j.logits[i * per * j.topk ..][0 .. per * j.topk],
                    .projected = j.projected[i * per * j.rank ..][0 .. per * j.rank],
                },
                .topk = j.topk,
                .rank = j.rank,
                .predecessor = j.predecessor,
                .successor = j.successor,
                .sampling = it.sampling,
                .position = it.position,
            };
            if (j.tree_nodes > 0) {
                const limit = if (it.depth == 0) 0 else j.tree_nodes;
                ctx.grown = if (limit > 0) try select.grow(context.most_held + 1, cand, it.pending, per, limit, &ctx.held, &ctx.parents, &ctx.own) else 0;
                ctx.held_n = ctx.grown;
            } else {
                ctx.held_n = @min(it.depth, per);
                try select.chainProbs(cand, it.pending, ctx.held[0..ctx.held_n], ctx.probs[0..ctx.held_n]);
                ctx.greedy = it.sampling == null;
            }
        }
    }
};

/// Persistent helper pool (up to 7 background threads + caller = 8 workers) lazily started for frames of >= 4 streams.
pub const Pool = struct {
    const max_helpers = 7;

    mutex: std.Io.Mutex = .init,
    start_cond: std.Io.Condition = .init,
    epoch: u64 = 0,
    closing: bool = false,
    remaining: std.atomic.Value(u32) = .init(0),
    active_helpers: usize = 0,
    threads: [max_helpers]?std.Thread = @splat(null),
    n_threads: usize = 0,
    started: bool = false,
    io: std.Io = undefined,
    job: Job = undefined,
    errs: [max_helpers + 1]?anyerror = @splat(null),

    pub fn deinit(p: *Pool, io: std.Io) void {
        if (p.n_threads == 0) return;
        p.mutex.lockUncancelable(io);
        p.closing = true;
        p.epoch += 1;
        p.start_cond.broadcast(io);
        p.mutex.unlock(io);
        for (p.threads[0..p.n_threads]) |*slot| {
            if (slot.*) |th| {
                th.join();
                slot.* = null;
            }
        }
        p.n_threads = 0;
    }

    pub fn run(p: *Pool, io: std.Io, job: Job) !void {
        if (job.items.len < 4) return job.runRange(0, job.items.len);
        p.ensureStarted(io);
        if (p.n_threads == 0) return job.runRange(0, job.items.len);

        const helpers = @min(p.n_threads, job.items.len - 1);
        const total = helpers + 1;
        p.job = job;
        @memset(p.errs[0..total], null);
        p.mutex.lockUncancelable(io);
        p.active_helpers = helpers;
        p.remaining.store(@intCast(helpers), .release);
        p.epoch += 1;
        p.start_cond.broadcast(io);
        p.mutex.unlock(io);

        const n = job.items.len;
        p.errs[0] = if (job.runRange(0, n / total)) null else |err| err;

        while (p.remaining.load(.acquire) != 0) std.atomic.spinLoopHint();
        for (p.errs[0..total]) |e| if (e) |err| return err;
    }

    fn ensureStarted(p: *Pool, io: std.Io) void {
        if (p.started) return;
        p.started = true;
        p.io = io;
        const cpus = std.Thread.getCpuCount() catch 1;
        if (cpus <= 1) return;
        const want = @min(max_helpers, cpus - 1);
        var n: usize = 0;
        for (0..want) |idx| {
            p.threads[idx] = std.Thread.spawn(.{}, workerMain, .{ p, idx }) catch break;
            n += 1;
        }
        p.n_threads = n;
    }

    fn workerMain(p: *Pool, idx: usize) void {
        const io = p.io;
        var seen: u64 = 0;
        while (true) {
            p.mutex.lockUncancelable(io);
            while (p.epoch == seen and !p.closing) p.start_cond.waitUncancelable(io, &p.mutex);
            if (p.closing) {
                p.mutex.unlock(io);
                return;
            }
            seen = p.epoch;
            const helpers = p.active_helpers;
            p.mutex.unlock(io);
            if (idx >= helpers) continue;

            const total = helpers + 1;
            const w = idx + 1;
            const n = p.job.items.len;
            const lo = (w * n) / total;
            const hi = ((w + 1) * n) / total;
            p.errs[w] = if (p.job.runRange(lo, hi)) null else |err| err;
            _ = p.remaining.fetchSub(1, .release);
        }
    }
};

test "applyGpuChain honors 1-based failing step against requested depth" {
    const t = std.testing;
    const per: usize = 5;
    const cl = frame.ChainOutLayout.of(1, per);
    var buf: [128]u8 align(8) = @splat(0);
    const ids = std.mem.bytesAsSlice(u32, buf[cl.ids..][0 .. 4 * per]);
    const probs = std.mem.bytesAsSlice(f64, buf[cl.probs..][0 .. 8 * per]);
    const status = std.mem.bytesAsSlice(u32, buf[cl.status..][0..4]);
    for (0..per) |k| {
        ids[k] = @intCast(100 + k);
        probs[k] = 0.5 + 0.05 * @as(f64, @floatFromInt(k));
    }

    var ctx: Ctx = .{ .ring = 0 };
    // Tail failure at 1-based step 4 (> requested depth 3) must not fail the 3-token prefix.
    status[0] = 4;
    const hold3: dr.Hold = .{ .stream = undefined, .pending = 1, .position = 2, .depth = 3 };
    try applyGpuChain(buf[0..cl.total], &.{hold3}, &.{&ctx}, per);
    try t.expectEqual(@as(usize, 3), ctx.held_n);
    try t.expect(ctx.greedy);
    try t.expectEqualSlices(u32, &.{ 100, 101, 102 }, ctx.held[0..3]);
    try t.expectEqualSlices(f64, &.{ 0.5, 0.55, 0.6 }, ctx.probs[0..3]);

    // Failure at 1-based step 3 (== requested depth 3) must fail.
    status[0] = 3;
    try t.expectError(error.ProposalNonfinite, applyGpuChain(buf[0..cl.total], &.{hold3}, &.{&ctx}, per));

    // Zero requested depth succeeds even when step 1 failed.
    status[0] = 1;
    const hold0: dr.Hold = .{ .stream = undefined, .pending = 1, .position = 2, .depth = 0 };
    try applyGpuChain(buf[0..cl.total], &.{hold0}, &.{&ctx}, per);
    try t.expectEqual(@as(usize, 0), ctx.held_n);

    // Zero status copies the full block.
    status[0] = 0;
    const hold5: dr.Hold = .{ .stream = undefined, .pending = 1, .position = 2, .depth = 5 };
    try applyGpuChain(buf[0..cl.total], &.{hold5}, &.{&ctx}, per);
    try t.expectEqual(@as(usize, 5), ctx.held_n);
    try t.expectEqualSlices(u32, &.{ 100, 101, 102, 103, 104 }, ctx.held[0..5]);
}
