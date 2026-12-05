//! DFlash2 direct driver hooks, test rig and block-cost measurement.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const ck = @import("../../../core/checkpoint_metal.zig");
const Model = @import("model.zig").Model;
const plan = @import("../dflash2_plan.zig");
const df2_q8 = @import("dflash2_q8.zig");
const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = @import("state.zig").Ref;
const base = @import("dflash2.zig");
const dfl = @import("dflash2_load.zig");
const Drafter = base.Drafter;
const Lane = base.Lane;
const Blk = Drafter.Blk;
const max_block = dfl.max_block;
const batch = dfl.batch;
const B = dfl.B;
const b = dfl.b;
const bo = dfl.bo;
const t = dfl.t;
const A = dfl.A;
const Kernel = base.Kernel;
const absorb_rows = dfl.absorb_rows;
const now = base.now;
const at = Drafter.at;
const glue = Drafter.glue;
const threads = Drafter.threads;
const openFn = Drafter.openFn;
const releaseFn = Drafter.releaseFn;

/// TF_INK_DF2_VOCAB's list: K sorted, distinct ids below the unpadded vocab.
pub fn loadShortlist(d: *Drafter, io: std.Io, device: mtl.Device, path: []const u8) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, d.gpa, .limited(1 << 22));
    defer d.gpa.free(bytes);
    if (bytes.len == 0 or bytes.len % 4 != 0) return error.BadDFlash2Vocab;
    const k: usize = bytes.len / 4;
    if (k % 128 != 0 or k > d.vocab) return error.BadDFlash2Vocab;
    const h: usize = d.config.hidden;
    const map = try device.buffer(k * 4, mtl.ResourceOptions.shared);
    errdefer map.deinit();
    const ids = @as([*]u32, @ptrCast(@alignCast(map.contents())))[0..k];
    for (ids, 0..) |*x, i| {
        x.* = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        if (x.* >= d.vocab or (i > 0 and x.* <= ids[i - 1])) return error.BadDFlash2Vocab;
    }
    const w = try device.buffer(k * h * 2, mtl.ResourceOptions.shared);
    errdefer w.deinit();
    const dst = @as([*]u16, @ptrCast(@alignCast(w.contents())))[0 .. k * h];
    try d.target.copyUnembedRows(d.gpa, ids, dst);
    try d.owned.append(d.gpa, w);
    var tw = ck.Tensor{ .buffer = w, .offset = 0, .bytes = k * h * 2, .dtype = .bf16, .rank = 2 };
    tw.shape[0] = k;
    tw.shape[1] = h;
    d.short = tw;
    d.short_map = map;
    std.log.info("inkling2 DFlash2: drafter head on a {d}-word shortlist (TF_INK_DF2_VOCAB={s})", .{ k, path });
}

/// The draft head over `rows` normed rows in x.
pub fn scratchBuf(d: *const Drafter, comptime f: []const u8) mtl.Buffer {
    return d.buf(f);
}

pub fn projectDense(d: *const Drafter, e: mtl.ComputeEncoder, w: ck.Tensor, in: Ref, out: Ref, rows: usize) void {
    d.project(e, w, in, out, rows);
}

pub fn projectSlotFallback(d: *const Drafter, e: mtl.ComputeEncoder, slot: usize, w: ck.Tensor, in: Ref, out: Ref, rows: usize) void {
    d.projectSlot(e, slot, w, in, out, rows);
}

pub fn headTop(d: *const Drafter, e: mtl.ComputeEncoder, rows: usize) void {
    d.finishHeadTop(e, rows, null, false);
}

pub fn finishHeadTop(d: *const Drafter, e: mtl.ComputeEncoder, rows: usize, pre_stride: ?u32, hproj_done: bool) void {
    finishHeadTopImpl(d, e, rows, pre_stride, hproj_done, false);
}

/// Concurrent-safe head/hproj completion + TopK with explicit RAW barriers (overlaps Q4Head || hproj).
pub fn finishHeadTopConcurrent(d: *const Drafter, e: mtl.ComputeEncoder, rows: usize, pre_stride: ?u32, hproj_done: bool) void {
    finishHeadTopImpl(d, e, rows, pre_stride, hproj_done, true);
}

fn finishHeadTopImpl(d: *const Drafter, e: mtl.ComputeEncoder, rows: usize, pre_stride: ?u32, hproj_done: bool, comptime concurrent: bool) void {
    const m = d.target;
    const n: u32 = if (d.short) |x| @intCast(x.shape[0]) else d.vocab;
    const stride: u32 = pre_stride orelse if (d.q8_head) |*qh| blk: {
        qh.project(e, at(d.buf("x"), 0), at(d.buf("logits"), 0), rows);
        break :blk qh.stride();
    } else if (d.short) |w| blk: {
        d.project(e, w, at(d.buf("x"), 0), at(d.buf("logits"), 0), rows);
        break :blk @intCast(w.shape[0]);
    } else if (m.weights.unembed_scale) |sc| blk: {
        m.fp8.?.projectStrided(e, at(d.buf("x"), 0), m.weights.unembed, sc, at(d.buf("logits"), 0), rows, d.vocab, m.config.text.hidden, d.vocab);
        break :blk d.vocab;
    } else blk: {
        d.project(e, m.weights.unembed, at(d.buf("x"), 0), at(d.buf("logits"), 0), rows);
        break :blk @intCast(m.weights.unembed.shape[0]);
    };
    if (!hproj_done) {
        if (concurrent and pre_stride == null) e.barrier();
        d.projectSlot(e, df2_q8.Slot.hproj, d.w.hproj, at(d.buf("x"), 0), at(d.buf("hid"), 0), rows);
    }
    if (concurrent) e.barrier();
    const chunks: u32 = (n + 2047) / 2048;
    if (d.fast_topk) {
        const shards = plan.topkShards(n, chunks);
        const fmap: B = if (d.short_map) |x| b(x) else b(d.buf("ids"));
        const sa = plan.TopkShardArgs{ .n = n, .stride = stride, .shards = shards, .from_map = @intFromBool(d.short_map != null) };
        if (shards == 1) {
            glue(e, d.pipe(.topk_shard), sa, &.{ b(d.buf("logits")), fmap, A, b(d.buf("uv")), b(d.buf("ui")) }, .{ 1, rows, 1 }, .{ 256, 1, 1 });
            if (concurrent) e.barrier();
            return;
        }
        glue(e, d.pipe(.topk_shard), sa, &.{ b(d.buf("logits")), fmap, A, b(d.buf("tv")), b(d.buf("ti")) }, .{ shards, rows, 1 }, .{ 256, 1, 1 });
        if (concurrent) e.barrier();
        glue(e, d.pipe(.topk_merge), plan.TopkMergeArgs{ .shards = shards }, &.{ b(d.buf("tv")), b(d.buf("ti")), A, b(d.buf("uv")), b(d.buf("ui")) }, .{ 1, rows, 1 }, .{ 32, 1, 1 });
        if (concurrent) e.barrier();
        return;
    }
    const TArgs = extern struct { n: u32, stride: u32, chunks: u32, from_ids: u32 };
    const map: B = if (d.short_map) |x| b(x) else b(d.buf("ti"));
    glue(e, d.pipe(.topk), TArgs{ .n = n, .stride = stride, .chunks = chunks, .from_ids = if (d.short_map != null) 2 else 0 }, &.{ b(d.buf("logits")), b(d.buf("tv")), map, A, b(d.buf("tv")), b(d.buf("ti")) }, .{ chunks, rows, 1 }, .{ 1024, 1, 1 });
    if (concurrent) e.barrier();
    const second: u32 = (chunks * 32 + 2047) / 2048;
    glue(e, d.pipe(.topk), TArgs{ .n = chunks * 32, .stride = chunks * 32, .chunks = second, .from_ids = 1 }, &.{ b(d.buf("logits")), b(d.buf("tv")), b(d.buf("ti")), A, b(d.buf("tv2")), b(d.buf("ti2")) }, .{ second, rows, 1 }, .{ 1024, 1, 1 });
    if (concurrent) e.barrier();
    glue(e, d.pipe(.topk), TArgs{ .n = second * 32, .stride = second * 32, .chunks = 1, .from_ids = 1 }, &.{ b(d.buf("logits")), b(d.buf("tv2")), b(d.buf("ti2")), A, b(d.buf("uv")), b(d.buf("ui")) }, .{ 1, rows, 1 }, .{ 1024, 1, 1 });
    if (concurrent) e.barrier();
}

/// The GPU tests' rig: a lane outside any stream, context rows fed to it, a pass of blocks run and waited for.
pub const rig = struct {
    pub const max_blocks = batch.max_blocks;
    pub const seqAt = batch.seqAt;

    pub fn lane(d: *Drafter) !*Lane {
        return d.newLane();
    }

    pub fn drop(d: *Drafter, l: *Lane) void {
        d.dropLane(l);
    }

    /// Context rows [0, rows) from `src` (taps x hidden bf16 a row), as absorb feeds them.
    pub fn feed(d: *Drafter, l: *Lane, src: Ref, rows: usize) !void {
        return feedAt(d, l, src, 0, rows);
    }

    /// Context rows [p0, p0 + rows) from `src`, as absorb feeds a resumed stream: the lane holds from p0 on.
    pub fn feedAt(d: *Drafter, l: *Lane, src: Ref, p0: u64, rows: usize) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        d.absorbRows(e, l, src, p0, rows);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
        l.from = p0;
        l.end = p0 + rows;
    }

    pub fn pass(d: *Drafter, blocks: []const Blk) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        d.encodeBlocks(e, blocks, 0);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
    }

    pub fn scratch(d: *const Drafter, comptime f: []const u8) mtl.Buffer {
        return d.buf(f);
    }
};

/// The pipelines' first launch, then a block timed (the depth rule prices a draft at a block's time over its rows).
pub fn measure(d: *Drafter) !void {
    const l = try d.newLane();
    defer d.dropLane(l);
    var ms: f64 = 0;
    for (0..3) |run| {
        const t0 = now();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        d.encodeBlocks(e, &.{.{ .lane = l, .pending = 2, .anchor = 0, .depth = d.config.block - 1 }}, 0);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
        if (run == 2) ms = now() - t0;
    }
    d.step_ms = ms / @as(f64, @floatFromInt(d.config.block - 1));
}

pub fn failed(msg: [*:0]const u8) anyerror {
    std.log.err("inkling2 DFlash2 drafter: command buffer failed: {s}", .{msg});
    return error.GpuFailed;
}
