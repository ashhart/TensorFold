//! Inkling 2 Mini DFlash 2 drafter on Metal: five Qwen3+conv layers, sliding 2048 context rings, top-16 path selector.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sys = @import("sys");
const Model = @import("model.zig").Model;
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const state = @import("dflash2_state.zig");
const batch_ops = @import("dflash2_batch.zig");
const st = @import("state.zig");
const df2_tree = @import("../dflash2_tree.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = k.Ref;
const tap_list = [_]u32{ 5, 23, 41, 48 };
const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };

pub const scratchBytes = state.scratchBytes;
pub const streamBytes = state.streamBytes;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn now() f64 {
    var ts: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

fn failed(cb: mtl.CommandBuffer, what: []const u8) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop DFlash2 {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    loaded: w.Loaded,
    pipelines: k.Pipelines,
    scratch: state.Scratch,
    contexts: std.AutoHashMapUnmanaged(*Stream, state.Lane) = .empty,
    pending: ?mtl.CommandBuffer = null,
    step_ms: f64 = 0,
    use_embed_norm: bool = true,
    gumbel_couple: bool = df2_tree.default_gumbel_couple,
    gumbel_alpha: f32 = df2_tree.default_gumbel_alpha,

    pub fn initForTarget(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, target_dir: ?[]const u8, drafter_dir: []const u8) !*Drafter {
        if (target.config.quant != .modelopt_nvfp4) return error.UnsupportedDFlash2TargetQuant;
        const gumbel_couple = try df2_tree.gumbelCouple();
        const gumbel_alpha = try df2_tree.gumbelAlpha();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .loaded = try w.loadForTarget(gpa, io, target, target_dir, drafter_dir),
            .pipelines = undefined,
            .scratch = undefined,
            .gumbel_couple = gumbel_couple,
            .gumbel_alpha = gumbel_alpha,
        };
        errdefer d.loaded.deinit();
        d.pipelines = try k.Pipelines.load(device);
        errdefer d.pipelines.deinit();
        d.scratch = try state.Scratch.init(device);
        errdefer d.scratch.deinit();
        try d.warm();
        std.log.info("inkling2_loop DFlash2: loaded {s} (block={d}, top_k={d}, block_ms={d:.2}, gumbel_couple={s}, alpha={d:.2})", .{
            drafter_dir, d.loaded.config.block, d.loaded.config.top_k, d.step_ms * 7.0, if (d.gumbel_couple) "on" else "off", d.gumbel_alpha,
        });
        return d;
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, drafter_dir: []const u8) !*Drafter {
        return initForTarget(gpa, io, device, target, null, drafter_dir);
    }

    pub fn deinit(d: *Drafter) void {
        d.settle() catch {};
        var it = d.contexts.valueIterator();
        while (it.next()) |lane| lane.deinit();
        d.contexts.deinit(d.gpa);
        d.scratch.deinit();
        d.pipelines.deinit();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        return d.loaded.fixedBytes() + scratchBytes();
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .marks_after_absorb = true, .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .clear_proposals = clearProposalsFn, .held = heldFn, .chances = chancesFn, .release = releaseFn } };
    }

    pub fn saveSnap(d: *Drafter, stream: *Stream, at_pos: u32, tap: st.Tap, tap_gen: u64) !?state.Snap {
        const lane = d.contexts.getPtr(stream) orelse return null;
        try d.settle();
        if (stream.max_new <= 1 and lane.end < at_pos) {
            // Single-token replies skip prompt-row absorption in Drafted; emit a valid empty sliding window at at_pos.
            return .{ .buf = null, .from = at_pos, .end = at_pos, .bytes_held = 0, .tail_off = null };
        }
        // At in-chunk prefill marks or decode end, trailing rows may still sit unabsorbed in `tap`.
        if (lane.end + 1 < at_pos) {
            if (at_pos > state.max_context) return error.SnapshotOutOfStep;
            const buf = tap.buf orelse return error.SnapshotOutOfStep;
            if (tap.gen) |g| if (g != tap_gen) return error.StaleInkling2Taps;
            if (lane.end < tap.start) return error.SnapshotOutOfStep;
            const rows_before = std.math.cast(usize, lane.end - tap.start) orelse return error.SnapshotOutOfStep;
            const need = std.math.cast(usize, @as(u64, at_pos) - lane.end) orelse return error.SnapshotOutOfStep;
            if (need == 0 or rows_before + need > tap.rows) return error.SnapshotOutOfStep;
            const delta = std.math.mul(usize, rows_before, state.tap_row_bytes) catch return error.SnapshotOutOfStep;
            const src_off = std.math.add(usize, tap.off, delta) catch return error.SnapshotOutOfStep;
            const src_bytes = std.math.mul(usize, need, state.tap_row_bytes) catch return error.SnapshotOutOfStep;
            const src_end = std.math.add(usize, src_off, src_bytes) catch return error.SnapshotOutOfStep;
            if (src_end > buf.length()) return error.SnapshotOutOfStep;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            var done: usize = 0;
            while (done < need) {
                const take = @min(state.absorb_rows, need - done);
                d.absorbRows(e, lane, at(buf, src_off + done * state.tap_row_bytes), lane.end + done, take);
                done += take;
            }
            e.end();
            cb.commit();
            try failed(cb, "saveSnap absorb");
            lane.end = at_pos;
            lane.held_len = 0;
            lane.verified_drafts = 0;
            lane.probs_valid = false;
            lane.sampled = false;
        }
        const tail = try state.resolveTailTap(tap, at_pos, lane.end, tap_gen);
        return try state.Snap.save(d.target.device, d.target.queue, lane, tail);
    }

    pub fn restoreSnap(d: *Drafter, stream: *Stream, snap: ?*const state.Snap, at_pos: usize) !void {
        const existing = d.contexts.getPtr(stream);
        if (existing == null and !stream.drafts) return;
        const s = snap orelse return error.DFlash2SnapshotMissing;
        const expected_end = std.math.add(u64, s.end, if (s.tail_off != null) @as(u64, 1) else 0) catch return error.DFlash2SnapshotGeometry;
        if (expected_end != at_pos or expected_end > state.max_context) return error.DFlash2SnapshotGeometry;
        try d.settle();
        var preopened = false;
        const lane = existing orelse blk: {
            var new_lane = try state.Lane.init(d.target.device);
            new_lane.preopened = true;
            errdefer new_lane.deinit();
            try d.contexts.put(d.gpa, stream, new_lane);
            preopened = true;
            break :blk d.contexts.getPtr(stream).?;
        };
        errdefer if (preopened) {
            if (d.contexts.fetchRemove(stream)) |entry| {
                var removed = entry.value;
                removed.deinit();
            }
        };
        try state.Snap.restore(lane, d.target.queue, s);
        lane.probs_valid = false;
        lane.sampled = false;
        lane.verified_drafts = 0;
        lane.calib = state.sampled_calib_init;
        if (s.tail_off) |tail_off| {
            errdefer if (!preopened) state.clearLane(lane);
            const buf = s.buf orelse return error.DFlash2SnapshotGeometry;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            d.absorbRows(e, lane, at(buf, tail_off), s.end, 1);
            e.end();
            cb.commit();
            try failed(cb, "restore tail");
            lane.end = s.end + 1;
            lane.held_len = 0;
        }
    }

    pub fn resetLane(d: *Drafter, stream: *Stream) void {
        d.settle() catch {};
        if (d.contexts.getPtr(stream)) |lane| {
            if (lane.preopened) {
                if (d.contexts.fetchRemove(stream)) |entry| {
                    var removed = entry.value;
                    removed.deinit();
                }
                return;
            }
            state.clearLane(lane);
        }
    }

    pub fn releasePreopened(d: *Drafter, stream: *Stream) void {
        if (d.contexts.getPtr(stream)) |lane| {
            if (!lane.preopened) return;
            d.settle() catch {};
            if (d.contexts.fetchRemove(stream)) |entry| {
                var removed = entry.value;
                removed.deinit();
            }
        }
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &tap_list;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        return .{
            .fixed_block = true,
            .depth = w.block_size - 1,
            .step_ms = d.step_ms,
            .prior = &draft_prior,
            .plain_guard = false,
            .batched = true,
            .chances = true,
            .slack = w.block_size - 1,
            .copy_first = true,
            .stream_bytes = @intCast(streamBytes()),
        };
    }

    fn clearProposalsFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        d.settle() catch {};
        if (d.contexts.getPtr(stream)) |lane| {
            lane.held_len = 0;
            lane.verified_drafts = 0;
            lane.probs_valid = false;
            lane.sampled = false;
        }
    }

    fn chancesFn(ptr: *anyopaque, stream: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const lane = d.contexts.getPtr(stream) orelse return false;
        if (lane.held_len == 0 or !lane.probs_valid or out.len > lane.held_len) return false;
        var reach: f64 = 1.0;
        for (out, lane.probs[0..out.len]) |*o, p| {
            reach *= @as(f64, p);
            o.* = reach;
        }
        return true;
    }

    pub fn settle(d: *Drafter) !void {
        const cb = d.pending orelse return;
        d.pending = null;
        defer cb.release();
        try failed(cb, "absorb");
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.contexts.getPtr(stream)) |existing| {
            if (!existing.preopened) return error.DraftStreamOpen;
            existing.preopened = false;
            return;
        }
        var lane = try state.Lane.init(d.target.device);
        errdefer lane.deinit();
        try d.contexts.put(d.gpa, stream, lane);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        d.settle() catch {};
        if (d.contexts.fetchRemove(stream)) |entry| {
            var lane = entry.value;
            lane.deinit();
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const lane = d.contexts.getPtr(stream) orelse return error.DraftStreamUnknown;
            if (tokens.len > lane.held_len) return error.DraftHeldFewer;
            lane.verified_drafts = @intCast(tokens.len);
            @memcpy(tokens, lane.held[0..tokens.len]);
        }
    }

    pub const BlockItem = batch_ops.BlockItem;

    fn batchCtx(d: *const Drafter) batch_ops.Context {
        return .{
            .target = d.target,
            .loaded = &d.loaded,
            .pipelines = &d.pipelines,
            .scratch = &d.scratch,
            .use_embed_norm = d.use_embed_norm,
            .gumbel_couple = d.gumbel_couple,
            .gumbel_alpha = d.gumbel_alpha,
        };
    }

    pub fn absorbRows(d: *Drafter, e: mtl.ComputeEncoder, lane: *const state.Lane, taps: Ref, start: u64, rows: usize) void {
        batch_ops.absorbRows(d.batchCtx(), e, lane, taps, start, rows);
    }

    fn promptHorizon(stream: *const Stream, start: u64) u64 {
        var horizon: u64 = stream.prompt_len;
        for (stream.reuse.marks) |m| {
            if (m > start and m < horizon) horizon = m;
        }
        return horizon;
    }

    /// Credits a sampled lane's calibration with the drafts the target kept; a grammar may replace the drafts it read.
    fn observeCalib(lane: *state.Lane, stream: *const Stream, rows: usize) void {
        if (stream.grammar != null or lane.verified_drafts == 0 or !lane.probs_valid or !lane.sampled) return;
        const accepted_drafts: usize = if (rows > 0) rows - 1 else 0;
        const offered: usize = @min(@as(usize, lane.verified_drafts), @as(usize, lane.held_len));
        const hits = @min(accepted_drafts, offered);
        for (0..hits) |e_idx| lane.calib.observe(e_idx, lane.raw_probs[e_idx], true);
        if (accepted_drafts < offered) lane.calib.observe(accepted_drafts, lane.raw_probs[accepted_drafts], false);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        try d.settle();
        if (items.len == 0) return;
        const row_bytes = w.taps_n * w.hidden * 2;
        const keep_window: u64 = w.window_size + w.block_size;
        var any_work = false;
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            const features = item.features;
            if (features.space != .device or features.dtype != .bf16 or features.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (features.rows == 0 or features.rows > state.max_context) return error.DraftFeaturesUnsupported;
            if (item.start > state.max_context or features.rows > state.max_context - item.start) return error.DraftContextGap;
            if (item.start < lane.end and !item.prompt) return error.DraftContextGap;
            if (item.start + features.rows > lane.end) any_work = true;
        }
        if (!any_work) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream).?;
            const features = item.features;
            const end = item.start + features.rows;
            if (end <= lane.end) continue; // already absorbed during an in-chunk prefill mark saveSnap
            const eff_start = @max(item.start, lane.end);
            if (eff_start > lane.end) lane.from = eff_start;
            const horizon = if (item.prompt) promptHorizon(item.stream, eff_start) else end;
            const keep_from = if (item.prompt) @max(eff_start, horizon -| keep_window) else eff_start;
            const next_from = @min(keep_from, end);
            if (next_from > lane.from and next_from > lane.end) lane.from = next_from;
            const source = mtl.Buffer{ .id = @ptrFromInt(features.buffer) };
            var position = keep_from;
            while (position < end) {
                const rows: usize = @intCast(@min(state.absorb_rows, end - position));
                const offset = features.offset + @as(usize, @intCast(position - item.start)) * row_bytes;
                d.absorbRows(e, lane, at(source, offset), position, rows);
                position += rows;
            }
            if (!item.prompt) observeCalib(lane, item.stream, features.rows);
            lane.end = end;
            lane.held_len = 0;
            lane.verified_drafts = 0;
            lane.probs_valid = false;
            lane.sampled = false;
        }
        e.end();
        cb.commit();
        d.pending = cb.retain();
    }

    pub fn encodeBlock(d: *Drafter, e: mtl.ComputeEncoder, lane: *const state.Lane, pending: u32, anchor: u64, sampling: ?lanes.Sampling) void {
        const item = BlockItem{
            .lane = @constCast(lane),
            .pending = pending,
            .anchor = anchor,
            .depth = w.block_size - 1,
            .sampling = sampling,
        };
        d.encodeBlocks(e, &.{item});
    }

    pub fn encodeBlocks(d: *Drafter, e: mtl.ComputeEncoder, batch: []const BlockItem) void {
        batch_ops.encodeBlocks(d.batchCtx(), e, batch);
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        const slots = w.block_size - 1;
        var gpu_items: [st.batch_rows]BlockItem = undefined;
        var gpu_count: usize = 0;
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            const anchor = item.position - 1;
            if (lane.end != anchor) return error.DraftContextGap;
            if (gpu_count >= gpu_items.len) return error.DraftStreamUnknown;
            gpu_items[gpu_count] = .{
                .lane = lane,
                .pending = item.pending,
                .anchor = anchor,
                .depth = @min(item.depth, slots),
                .sampling = item.sampling,
            };
            gpu_count += 1;
        }
        if (gpu_count == 0) {
            try d.settle();
            return;
        }
        const pred_raw = d.loaded.weights.pred_cb.buffer.contents();
        const succ_raw = d.loaded.weights.succ_cb.buffer.contents();
        const have_cb = @intFromPtr(pred_raw) != 0 and @intFromPtr(succ_raw) != 0;
        var off: usize = 0;
        while (off < gpu_count) {
            const take = @min(state.max_batch, gpu_count - off);
            const batch = gpu_items[off..][0..take];
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = d.target.queue.commandBuffer();
                const e = cb.compute(.serial);
                d.encodeBlocks(e, batch);
                e.end();
                cb.commit();
                try failed(cb, "hold");
            }
            // Absorb preceded hold on the same serial queue, so settling now catches errors with zero wait.
            if (off == 0) try d.settle();
            try batch_ops.finishBatch(&d.loaded, &d.scratch, batch, pred_raw, succ_raw, have_cb, d.gumbel_couple, d.gumbel_alpha);
            off += take;
        }
    }

    fn warm(d: *Drafter) !void {
        var lane = try state.Lane.init(d.target.device);
        defer lane.deinit();
        var best: f64 = std.math.inf(f64);
        const warm_samp: lanes.Sampling = .{ .seed = 1, .temperature = 1.0, .top_k = 0, .top_p = 1.0 };
        for (0..3) |run| {
            const t0 = now();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            d.encodeBlock(e, &lane, 2, 0, if (run == 0) warm_samp else null);
            e.end();
            cb.commit();
            try failed(cb, "warm");
            const elapsed = now() - t0;
            if (run > 0 and elapsed < best) best = elapsed;
        }
        d.step_ms = best / @as(f64, @floatFromInt(w.block_size - 1));
    }
};

test "DFlash2 facts and chancesFn expose fixed-block chances for greedy and sampled lanes and clear on reset" {
    const t = std.testing;
    var d: Drafter = .{ .gpa = t.allocator, .target = undefined, .loaded = undefined, .pipelines = undefined, .scratch = undefined, .step_ms = 0.75 };
    defer d.contexts.deinit(t.allocator);
    const iface = d.drafter();
    const f = iface.facts();
    try t.expect(f.fixed_block and f.chances and f.copy_first and f.batched and !f.plain_guard);
    try t.expect(state.max_batch >= 4);
    try t.expectEqual(@as(u32, w.block_size - 1), f.slack);
    try t.expect(iface.vtable.chances != null and iface.vtable.clear_proposals != null);
    var stream = try Stream.init(t.allocator, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 16 });
    defer stream.deinit(t.allocator);
    var lane: state.Lane = .{ .k = undefined, .v = undefined, .held_len = 3, .probs_valid = true, .sampled = false };
    lane.probs[0] = 0.8;
    lane.probs[1] = 0.5;
    lane.probs[2] = 0.5;
    try d.contexts.put(t.allocator, &stream, lane);
    var got: [3]f64 = undefined;
    try t.expect(try iface.chances(&stream, &got));
    try t.expectApproxEqAbs(@as(f64, 0.8), got[0], 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.4), got[1], 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.2), got[2], 1e-6);
    d.contexts.getPtr(&stream).?.sampled = true;
    try t.expect(try iface.chances(&stream, &got));
    try t.expectApproxEqAbs(@as(f64, 0.8), got[0], 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.4), got[1], 1e-6);
    try t.expectApproxEqAbs(@as(f64, 0.2), got[2], 1e-6);
    iface.vtable.clear_proposals.?(&d, &stream);
    try t.expect(!try iface.chances(&stream, &got));
}

test "DFlash2 sampled calibration skips grammar-constrained streams" {
    const t = std.testing;
    var stream = try Stream.init(t.allocator, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 16 });
    defer stream.deinit(t.allocator);
    var lane: state.Lane = .{ .k = undefined, .v = undefined, .held_len = 3, .verified_drafts = 3, .probs_valid = true, .sampled = true };
    lane.raw_probs[0..3].* = .{ 0.9, 0.6, 0.3 };
    var constraint: lanes.grammar.Constraint = undefined;
    stream.grammar = &constraint;
    Drafter.observeCalib(&lane, &stream, 2);
    try t.expectEqualDeep(state.sampled_calib_init, lane.calib);
    stream.grammar = null;
    Drafter.observeCalib(&lane, &stream, 2);
    try t.expect(!std.meta.eql(state.sampled_calib_init, lane.calib));
}
