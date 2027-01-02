//! Inkling 2 Mini DFlash 2 drafter on Metal: five Qwen3+conv layers, sliding 2048 context rings, top-16 path selector.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sys = @import("sys");
const ck = @import("../../../core/checkpoint_metal.zig");
const Model = @import("model.zig").Model;
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const bf16 = @import("dflash2_bf16.zig");
const prepared = @import("dflash2_prepared.zig");
const q4 = @import("draft_head_q4.zig");
const probs = @import("dflash2_probs.zig");
const enc = @import("dflash2_encode.zig");
const st = @import("dflash2_state.zig");
const mdl_st = @import("state.zig");
const df2_tree = @import("../dflash2_tree.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = k.Ref;
const tap_list = [_]u32{ 5, 23, 41, 48 };
const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };

pub const max_batch_streams = st.max_batch_streams;
pub const scratchBytes = st.scratchBytes;
pub const streamBytes = st.streamBytes;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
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
    fast: ?bf16.Pipelines = null,
    scratch: st.Scratch,
    max_batch: usize = max_batch_streams,
    contexts: std.AutoHashMapUnmanaged(*Stream, st.Lane) = .empty,
    pending: ?mtl.CommandBuffer = null,
    step_ms: f64 = 0,
    use_embed_norm: bool = true,
    gumbel_couple: bool = df2_tree.default_gumbel_couple,
    gumbel_alpha: f32 = df2_tree.default_gumbel_alpha,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, drafter_dir: []const u8, bits: u8) !*Drafter {
        return initForTarget(gpa, io, device, target, null, drafter_dir, bits, max_batch_streams);
    }

    pub fn initFor(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, drafter_dir: []const u8, bits: u8, max_streams: usize) !*Drafter {
        return initForTarget(gpa, io, device, target, null, drafter_dir, bits, max_streams);
    }

    pub fn initForTarget(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, target_dir: ?[]const u8, drafter_dir: []const u8, bits: u8, max_streams: usize) !*Drafter {
        if (bits != 0 and bits != 4) return error.UnsupportedDraftBits;
        if (max_streams == 0 or max_streams > max_batch_streams) return error.InvalidDraftBatch;
        if (target.config.quant != .modelopt_nvfp4) return error.UnsupportedDFlash2TargetQuant;
        const couple = try df2_tree.gumbelCouple();
        const alpha = try df2_tree.gumbelAlpha();
        var loaded = try w.loadForTarget(gpa, io, device, target, target_dir, drafter_dir, bits);
        errdefer loaded.deinit();
        const d = try initWithLoaded(gpa, target, loaded, max_streams, couple, alpha);
        std.log.info("inkling2_loop DFlash2: loaded {s} (bits={d}, fixed_mib={d:.1}, block={d}, top_k={d}, batch={d}, block_ms={d:.2})", .{
            drafter_dir,
            if (bits == 4) @as(u8, 4) else 16,
            @as(f64, @floatFromInt(d.fixedBytes())) / (1 << 20),
            d.loaded.config.block,
            d.loaded.config.top_k,
            d.max_batch,
            d.step_ms * 7.0,
        });
        return d;
    }

    fn initWithLoaded(gpa: std.mem.Allocator, target: *const Model, loaded: w.Loaded, max_streams: usize, couple: bool, alpha: f32) !*Drafter {
        if (max_streams == 0 or max_streams > max_batch_streams) return error.InvalidDraftBatch;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .target = target, .loaded = loaded, .pipelines = undefined, .scratch = undefined, .max_batch = max_streams, .gumbel_couple = couple, .gumbel_alpha = alpha };
        d.pipelines = try k.Pipelines.load(target.device);
        errdefer d.pipelines.deinit();
        d.scratch = try st.Scratch.init(target.device, max_streams);
        errdefer d.scratch.deinit();
        try d.warm();
        return d;
    }

    pub fn enableDraftHeadQ4(d: *Drafter, used_bytes: u64, limit_bytes: u64) !void {
        if (d.loaded.draft_head_q4 != null) return;
        try d.loaded.enableDraftHeadQ4(d.target, used_bytes, limit_bytes);
        if (d.loaded.draft_head_q4 == null) return;
        errdefer if (d.loaded.draft_head_q4) |*head| {
            head.deinit();
            d.loaded.draft_head_q4 = null;
        };
        const loaded_fast = d.fast == null;
        if (loaded_fast) d.fast = try bf16.Pipelines.load(d.target.device);
        errdefer if (loaded_fast) if (d.fast) |*fast| {
            fast.deinit();
            d.fast = null;
        };
        try d.warm();
    }

    pub fn deinit(d: *Drafter) void {
        d.settle() catch {};
        var it = d.contexts.valueIterator();
        while (it.next()) |lane| lane.deinit();
        d.contexts.deinit(d.gpa);
        d.scratch.deinit();
        if (d.fast) |*fast| fast.deinit();
        d.pipelines.deinit();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        return d.loaded.fixedBytes() + d.scratch.bytes();
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .marks_after_absorb = true, .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .clear_proposals = clearProposalsFn, .held = heldFn, .chances = chancesFn, .release = releaseFn } };
    }

    pub fn saveSnap(d: *Drafter, stream: *Stream, at_pos: u32, tap: mdl_st.Tap, tap_gen: u64) !?st.Snap {
        const lane = d.contexts.getPtr(stream) orelse return null;
        try d.settle();
        if (stream.max_new <= 1 and lane.end < at_pos) {
            // Single-token replies skip prompt-row absorption in Drafted; emit a valid empty sliding window at at_pos.
            return .{ .buf = null, .from = at_pos, .end = at_pos, .bytes_held = 0, .tail_off = null };
        }
        // At in-chunk prefill marks or decode end, trailing rows may still sit unabsorbed in `tap`.
        if (lane.end + 1 < at_pos) {
            if (at_pos > st.max_context) return error.SnapshotOutOfStep;
            const buf = tap.buf orelse return error.SnapshotOutOfStep;
            if (tap.gen) |g| if (g != tap_gen) return error.StaleInkling2Taps;
            if (lane.end < tap.start) return error.SnapshotOutOfStep;
            const rows_before = std.math.cast(usize, lane.end - tap.start) orelse return error.SnapshotOutOfStep;
            const need = std.math.cast(usize, @as(u64, at_pos) - lane.end) orelse return error.SnapshotOutOfStep;
            if (need == 0 or rows_before + need > tap.rows) return error.SnapshotOutOfStep;
            const delta = std.math.mul(usize, rows_before, st.tap_row_bytes) catch return error.SnapshotOutOfStep;
            const src_off = std.math.add(usize, tap.off, delta) catch return error.SnapshotOutOfStep;
            const src_bytes = std.math.mul(usize, need, st.tap_row_bytes) catch return error.SnapshotOutOfStep;
            const src_end = std.math.add(usize, src_off, src_bytes) catch return error.SnapshotOutOfStep;
            if (src_end > buf.length()) return error.SnapshotOutOfStep;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            var done: usize = 0;
            while (done < need) {
                const take = @min(st.absorb_rows, need - done);
                try d.absorbRows(e, lane, at(buf, src_off + done * st.tap_row_bytes), lane.end + done, take);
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
        const tail = try st.resolveTailTap(tap, at_pos, lane.end, tap_gen);
        return try st.Snap.save(d.target.device, d.target.queue, lane, tail);
    }

    pub fn restoreSnap(d: *Drafter, stream: *Stream, snap: ?*const st.Snap, at_pos: usize) !void {
        const existing = d.contexts.getPtr(stream);
        if (existing == null and !stream.drafts) return;
        const s = snap orelse return error.DFlash2SnapshotMissing;
        const expected_end = std.math.add(u64, s.end, if (s.tail_off != null) @as(u64, 1) else 0) catch return error.DFlash2SnapshotGeometry;
        if (expected_end != at_pos or expected_end > st.max_context) return error.DFlash2SnapshotGeometry;
        try d.settle();
        var preopened = false;
        const lane = existing orelse blk: {
            var new_lane = try st.Lane.init(d.target.device);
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
        try st.Snap.restore(lane, d.target.queue, s);
        lane.probs_valid = false;
        lane.sampled = false;
        lane.verified_drafts = 0;
        lane.calib = st.sampled_calib_init;
        if (s.tail_off) |tail_off| {
            errdefer if (!preopened) st.clearLane(lane);
            const buf = s.buf orelse return error.DFlash2SnapshotGeometry;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            try d.absorbRows(e, lane, at(buf, tail_off), s.end, 1);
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
            st.clearLane(lane);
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

    pub const testing = if (@import("builtin").is_test) struct {
        pub fn init(gpa: std.mem.Allocator, target: *const Model, loaded: w.Loaded, max_streams: usize) !*Drafter {
            return initWithLoaded(gpa, target, loaded, max_streams, df2_tree.default_gumbel_couple, df2_tree.default_gumbel_alpha);
        }
        pub fn hasFast(d: *const Drafter) bool {
            return d.fast != null;
        }
        pub fn dispatchMode(d: *const Drafter) mtl.DispatchType {
            return enc.encoderMode(d);
        }
        pub fn enableFast(d: *Drafter) !void {
            if (d.fast == null) d.fast = try bf16.Pipelines.load(d.target.device);
        }
        pub fn enableDraftHeadQ4Direct(d: *Drafter) !void {
            if (d.loaded.draft_head_q4 == null) {
                d.loaded.draft_head_q4 = try q4.init(d.target.device, d.target.weights.unembed.bf16.host(u16), d.target.config.text.unpadded_vocab, @intCast(w.hidden));
            }
            errdefer if (d.loaded.draft_head_q4) |*head| {
                head.deinit();
                d.loaded.draft_head_q4 = null;
            };
            try enableFast(d);
        }
        pub fn ring(d: *const Drafter, s: *Stream, layer: usize, is_v: bool) ?mtl.Buffer {
            const lane = d.contexts.getPtr(s) orelse return null;
            return if (is_v) lane.v[layer] else lane.k[layer];
        }
        pub fn benchmarkEncode(d: *Drafter, blocks_count: usize, reps: usize) !f64 {
            var stack_lanes: [max_batch_streams]st.Lane = undefined;
            var made: usize = 0;
            errdefer for (0..made) |i| stack_lanes[i].deinit();
            var blocks: [max_batch_streams]st.Block = undefined;
            for (0..blocks_count) |i| {
                stack_lanes[i] = try st.Lane.init(d.target.device);
                made += 1;
                blocks[i] = .{ .lane = &stack_lanes[i], .pending = 2, .anchor = 0 };
            }
            defer for (0..made) |i| stack_lanes[i].deinit();
            var best: f64 = std.math.inf(f64);
            for (0..3) |iter| {
                const t0 = now();
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = d.target.queue.commandBuffer();
                const e = cb.compute(enc.encoderMode(d));
                var ended = false;
                errdefer if (!ended) e.end();
                for (0..reps) |_| {
                    try enc.encodeBlocks(d, e, blocks[0..blocks_count]);
                    enc.sync(d, e);
                }
                e.end();
                ended = true;
                cb.commit();
                try failed(cb, "bench");
                const per = (now() - t0) / @as(f64, @floatFromInt(reps));
                if (iter > 0 and per < best) best = per;
            }
            return best;
        }
    } else struct {};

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
        var lane = try st.Lane.init(d.target.device);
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

    pub fn absorbRows(d: *Drafter, e: mtl.ComputeEncoder, lane: *const st.Lane, taps: Ref, start: u64, rows: usize) !void {
        const seg = st.AbsorbSeg{ .lane = lane, .src = taps.buf, .src_off = taps.off, .pos0 = start, .rows = rows };
        try enc.absorbBatch(d, e, taps, &.{seg}, rows);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        try @import("dflash2_batch.zig").absorb(cast(ptr), items);
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        try d.settle();
        if (items.len == 0) return;
        const pred_raw = d.loaded.weights.pred_cb.buffer.contents();
        const succ_raw = d.loaded.weights.succ_cb.buffer.contents();
        const have_cb = @intFromPtr(pred_raw) != 0 and @intFromPtr(succ_raw) != 0;
        const slots = w.block_size - 1;
        const c = &d.loaded.config;
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            if (lane.end != item.position - 1) return error.DraftContextGap;
        }
        var at_idx: usize = 0;
        while (at_idx < items.len) {
            const count = @min(items.len - at_idx, d.max_batch);
            const pass = items[at_idx..][0..count];
            var blocks: [max_batch_streams]st.Block = undefined;
            for (pass, blocks[0..count]) |item, *blk| {
                blk.* = .{ .lane = d.contexts.getPtr(item.stream).?, .pending = item.pending, .anchor = item.position - 1, .sampling = item.sampling };
            }
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(enc.encoderMode(d));
            var ended = false;
            errdefer if (!ended) e.end();
            try enc.encodeBlocks(d, e, blocks[0..count]);
            e.end();
            ended = true;
            cb.commit();
            try failed(cb, "hold");
            const total_rows = count * w.block_size;
            const seq = d.scratch.seq.slice(u32, total_rows);
            const tval = d.scratch.tval.slice(f32, total_rows * w.top_k);
            const tid = d.scratch.tid.slice(u32, total_rows * w.top_k);
            const hid = d.scratch.hid.slice(u16, total_rows * w.rank);
            for (pass, 0..) |item, bi| {
                const depth: usize = @min(item.depth, slots);
                const stream_seq = seq[bi * w.block_size ..][0..w.block_size];
                for (stream_seq[1..][0..depth]) |tok| if (tok >= w.valid_vocab) return error.DraftNonfinite;
                const lane = d.contexts.getPtr(item.stream).?;
                @memcpy(lane.held[0..depth], stream_seq[1..][0..depth]);
                const sampled = if (item.sampling) |sp| sp.temperature > 0 else false;
                lane.sampled = sampled;
                lane.verified_drafts = 0;
                lane.probs_valid = false;
                if (have_cb) {
                    const r0 = bi * w.block_size + 1;
                    const pred_cb: [*]align(1) const u16 = @ptrCast(pred_raw + d.loaded.weights.pred_cb.offset);
                    const succ_cb: [*]align(1) const u16 = @ptrCast(succ_raw + d.loaded.weights.succ_cb.offset);
                    if (sampled) {
                        const rule = lanes.gpu_rule.rule(item.sampling.?);
                        probs.computeCoupledSlotProbs(
                            tval[r0 * w.top_k ..][0 .. slots * w.top_k],
                            tid[r0 * w.top_k ..][0 .. slots * w.top_k],
                            hid[r0 * w.rank ..][0 .. slots * w.rank],
                            pred_cb,
                            succ_cb,
                            stream_seq,
                            depth,
                            c.rank,
                            c.top_k,
                            w.valid_vocab,
                            c.softcap,
                            .{ .seed = rule.seed, .pos0 = @intCast(item.position), .inv_t = rule.inv_t, .top_p = rule.top_p, .min_log = rule.min_log, .top_k = rule.top_k, .alpha = d.gumbel_alpha },
                            d.gumbel_couple,
                            lane.raw_probs[0..depth],
                        );
                        for (0..depth) |i| lane.probs[i] = lane.calib.estProb(lane.raw_probs[i], i);
                    } else {
                        probs.computeSlotProbs(
                            tval[r0 * w.top_k ..][0 .. slots * w.top_k],
                            tid[r0 * w.top_k ..][0 .. slots * w.top_k],
                            hid[r0 * w.rank ..][0 .. slots * w.rank],
                            pred_cb,
                            succ_cb,
                            stream_seq,
                            depth,
                            c.rank,
                            c.top_k,
                            w.valid_vocab,
                            c.softcap,
                            lane.probs[0..depth],
                        );
                    }
                    lane.probs_valid = true;
                }
                lane.held_len = @intCast(depth);
            }
            at_idx += count;
        }
    }

    fn warm(d: *Drafter) !void {
        var lane = try st.Lane.init(d.target.device);
        defer lane.deinit();
        var best: f64 = std.math.inf(f64);
        const warm_samp: lanes.Sampling = .{ .seed = 1, .temperature = 1.0, .top_k = 0, .top_p = 1.0 };
        for (0..3) |run| {
            const t0 = now();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(enc.encoderMode(d));
            var ended = false;
            errdefer if (!ended) e.end();
            try enc.encodeBlocks(d, e, &.{.{ .lane = &lane, .pending = 2, .anchor = 0, .sampling = if (run == 0) warm_samp else null }});
            e.end();
            ended = true;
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
    try t.expect(st.max_batch >= 4);
    try t.expectEqual(@as(u32, w.block_size - 1), f.slack);
    try t.expect(iface.vtable.chances != null and iface.vtable.clear_proposals != null);
    var stream = try Stream.init(t.allocator, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 16 });
    defer stream.deinit(t.allocator);
    var lane: st.Lane = .{ .k = undefined, .v = undefined, .held_len = 3, .probs_valid = true, .sampled = false };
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
