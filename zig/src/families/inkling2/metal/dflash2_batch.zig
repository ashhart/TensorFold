//! Batches context taps and updates lane metadata after encoding.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const Stream = lanes.Stream;
const dr = lanes.drafter;
const st = @import("dflash2_state.zig");
const w = @import("dflash2_weights.zig");
const enc = @import("dflash2_encode.zig");
const Drafter = @import("dflash2.zig").Drafter;
const max_batch_streams = st.max_batch_streams;

fn at(buf: mtl.Buffer, off: usize) @import("dflash2_kernels.zig").Ref {
    return .{ .buf = buf, .off = off };
}

fn promptHorizon(stream: *const Stream, start: u64) u64 {
    var horizon: u64 = stream.prompt_len;
    for (stream.reuse.marks) |m| {
        if (m > start and m < horizon) horizon = m;
    }
    return horizon;
}

/// Credits a sampled lane's calibration with the drafts the target kept; a grammar may replace the drafts it read.
fn observeCalib(lane: *st.Lane, stream: *const Stream, rows: usize) void {
    if (stream.grammar != null or lane.verified_drafts == 0 or !lane.probs_valid or !lane.sampled) return;
    const accepted_drafts: usize = if (rows > 0) rows - 1 else 0;
    const offered: usize = @min(@as(usize, lane.verified_drafts), @as(usize, lane.held_len));
    const hits = @min(accepted_drafts, offered);
    for (0..hits) |e_idx| lane.calib.observe(e_idx, lane.raw_probs[e_idx], true);
    if (accepted_drafts < offered) lane.calib.observe(accepted_drafts, lane.raw_probs[accepted_drafts], false);
}

pub fn absorb(d: *Drafter, items: []const dr.Absorb) !void {
    try d.settle();
    if (items.len == 0) return;
    const row_bytes = w.taps_n * w.hidden * 2;
    const keep_window: u64 = w.window_size + w.block_size;
    var stack_work: [max_batch_streams]st.AbsorbWork = undefined;
    const work = if (items.len <= stack_work.len) stack_work[0..items.len] else try d.gpa.alloc(st.AbsorbWork, items.len);
    defer if (items.len > stack_work.len) d.gpa.free(work);
    var has_rows = false;
    for (items, work, 0..) |item, *wi, ii| {
        const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
        const features = item.features;
        if (features.space != .device or features.dtype != .bf16 or features.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
        if (item.rows != null) return error.TreesNotBuilt;
        if (features.rows == 0 or features.rows > st.max_context) return error.DraftFeaturesUnsupported;
        var prev_end = lane.end;
        for (items[0..ii], work[0..ii]) |prev_it, prev_w| if (prev_it.stream == item.stream) {
            prev_end = prev_w.end;
        };
        if (item.start > st.max_context or features.rows > st.max_context - item.start) return error.DraftContextGap;
        if (item.start < prev_end and !item.prompt) return error.DraftContextGap;
        const end = item.start + features.rows;
        if (end <= prev_end) {
            wi.* = .{ .lane = lane, .prev_end = prev_end, .start = item.start, .keep_from = prev_end, .end = prev_end, .src = .{ .id = @ptrFromInt(features.buffer) }, .offset = features.offset };
            continue;
        }
        const eff_start = @max(item.start, prev_end);
        const horizon = if (item.prompt) promptHorizon(item.stream, eff_start) else end;
        const keep_from = if (item.prompt) @max(eff_start, horizon -| keep_window) else eff_start;
        if (keep_from < end) has_rows = true;
        wi.* = .{ .lane = lane, .prev_end = prev_end, .start = item.start, .keep_from = keep_from, .end = end, .src = .{ .id = @ptrFromInt(features.buffer) }, .offset = features.offset };
    }
    if (has_rows) {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        var active_blit: ?mtl.BlitEncoder = null;
        var active_compute: ?mtl.ComputeEncoder = null;
        errdefer {
            if (active_blit) |b| b.end();
            if (active_compute) |e| e.end();
        }
        const seg_limit = @min(d.max_batch, max_batch_streams);
        var idx: usize = 0;
        var pos: u64 = work[0].keep_from;
        while (idx < work.len) {
            var segs: [max_batch_streams]st.AbsorbSeg = undefined;
            var seg_count: usize = 0;
            var total_rows: usize = 0;
            var contiguous = true;
            while (idx < work.len and seg_count < seg_limit and total_rows < st.absorb_rows) {
                const wi = work[idx];
                if (pos >= wi.end) {
                    idx += 1;
                    if (idx < work.len) pos = work[idx].keep_from;
                    continue;
                }
                var same_lane = false;
                for (segs[0..seg_count]) |prev_s| if (prev_s.lane == wi.lane) {
                    same_lane = true;
                    break;
                };
                if (same_lane) break;
                const take: usize = @intCast(@min(st.absorb_rows - total_rows, wi.end - pos));
                const off = wi.offset + @as(usize, @intCast(pos - wi.start)) * row_bytes;
                if (seg_count > 0) {
                    const prev = segs[seg_count - 1];
                    if (wi.src.id != prev.src.id or off != prev.src_off + prev.rows * row_bytes) contiguous = false;
                }
                segs[seg_count] = .{ .lane = wi.lane, .src = wi.src, .src_off = off, .pos0 = pos, .rows = take };
                seg_count += 1;
                total_rows += take;
                pos += take;
                if (pos >= wi.end) {
                    idx += 1;
                    if (idx < work.len) pos = work[idx].keep_from;
                }
            }
            if (seg_count == 0) break;
            const taps_ref = if (contiguous) at(segs[0].src, segs[0].src_off) else blk: {
                const b = cb.blit();
                active_blit = b;
                var dst_row: usize = 0;
                for (segs[0..seg_count]) |seg| {
                    std.debug.assert(d.max_batch > 1 and (dst_row + seg.rows) * row_bytes <= d.scratch.taps.length());
                    b.copy(seg.src, seg.src_off, d.scratch.taps, dst_row * row_bytes, seg.rows * row_bytes);
                    dst_row += seg.rows;
                }
                b.end();
                active_blit = null;
                break :blk at(d.scratch.taps, 0);
            };
            const e = cb.compute(enc.encoderMode(d));
            active_compute = e;
            try enc.absorbBatch(d, e, taps_ref, segs[0..seg_count], total_rows);
            e.end();
            active_compute = null;
        }
        cb.commit();
        d.pending = cb.retain();
    }
    for (work, items) |wi, item| {
        if (wi.end <= wi.prev_end) continue;
        const eff_start = @max(wi.start, wi.prev_end);
        if (eff_start > wi.prev_end) wi.lane.from = eff_start;
        const next_from = @min(wi.keep_from, wi.end);
        if (next_from > wi.lane.from and next_from > wi.prev_end) wi.lane.from = next_from;
        if (!item.prompt) observeCalib(wi.lane, item.stream, item.features.rows);
        wi.lane.verified_drafts = 0;
        wi.lane.end = wi.end;
        wi.lane.held_len = 0;
        wi.lane.probs_valid = false;
        wi.lane.sampled = false;
    }
}

test "DFlash2 sampled calibration skips grammar-constrained streams" {
    const t = std.testing;
    var stream = try Stream.init(t.allocator, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 16 });
    defer stream.deinit(t.allocator);
    var lane: st.Lane = .{ .k = undefined, .v = undefined, .held_len = 3, .verified_drafts = 3, .probs_valid = true, .sampled = true };
    lane.raw_probs[0..3].* = .{ 0.9, 0.6, 0.3 };
    var constraint: lanes.grammar.Constraint = undefined;
    stream.grammar = &constraint;
    observeCalib(&lane, &stream, 2);
    try t.expectEqualDeep(st.sampled_calib_init, lane.calib);
    stream.grammar = null;
    observeCalib(&lane, &stream, 2);
    try t.expect(!std.meta.eql(st.sampled_calib_init, lane.calib));
}
