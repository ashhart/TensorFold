//! Tap capture, stream acquisition, and GPU round execution for Ling's native Metal backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const round = @import("native_round.zig");
const nb = @import("native_backend.zig");

const Metal = nb.Metal;
const max_gpu_rows = nb.max_gpu_rows;
const self = nb.self;

pub fn enableTaps(m: *Metal, taps: []const u32, pipe: mtl.Pipeline) !void {
    return m.enableTapsWithReach(taps, pipe, 0, 0);
}

pub fn enableTapsWithReach(m: *Metal, taps: []const u32, pipe: mtl.Pipeline, reach: u32, snap_rows: u32) !void {
    if (taps.len == 0 or taps.len > m.tap_layers.len) return error.LingFeatureTaps;
    for (taps, 0..) |layer, i| {
        if (layer >= m.graph.c.layers) return error.LingFeatureTaps;
        for (taps[0..i]) |prev| if (prev == layer) return error.LingFeatureTaps;
    }
    const row_bytes: usize = taps.len * m.graph.c.hidden * 2;
    const min_ring: u32 = @max(@max(reach, snap_rows) + 128, 2048);
    const ring_rows: u32 = @max(m.batch_rows, min_ring);
    const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const scratch_buf = try m.device.buffer(@as(usize, m.batch_rows) * row_bytes, buf_opts);
    errdefer scratch_buf.deinit();
    var made: usize = 0;
    errdefer for (m.slots[0..made]) |*sl| {
        if (sl.taps) |b| b.deinit();
        sl.taps = null;
    };
    for (m.slots) |*sl| {
        sl.taps = try m.device.buffer(@as(usize, ring_rows) * row_bytes, buf_opts);
        sl.taps_start = 0;
        sl.taps_end = 0;
        made += 1;
    }
    const res = try m.device.residencySet(1 + m.slots.len);
    errdefer res.deinit();
    res.add(scratch_buf);
    for (m.slots) |sl| res.add(sl.taps.?);
    res.commit();
    res.requestResidency();
    m.queue.addResidencySet(res);
    m.tap_scratch = scratch_buf;
    m.tap_ring_rows = ring_rows;
    m.tap_reach = reach;
    m.tap_snap_rows = snap_rows;
    m.tap_pipe = pipe;
    m.tap_resident = res;
    m.addKeepaliveSet(res);
    @memcpy(m.tap_layers[0..taps.len], taps);
    m.tap_count = taps.len;
}

pub fn tapRow(m: *const Metal, slot: u32, pos: u64) !usize {
    const sl = &m.slots[slot];
    if (m.tap_count == 0 or pos < sl.taps_start or pos >= sl.taps_end or sl.taps_end - pos > m.tap_ring_rows) return error.LingFeatureRows;
    return @intCast(pos % m.tap_ring_rows);
}

/// Copy captured tap rows on host after cb.wait() (untracked Metal 3 buffers) and update [taps_start, taps_end).
pub fn copyCapturedTaps(m: *Metal, segments: []const round.Segment, total_rows: usize, tap_from_row: usize) void {
    const src_buf = m.tap_scratch orelse return;
    if (m.tap_count == 0) return;
    const skipped = tap_from_row >= total_rows;
    const ring: usize = m.tap_ring_rows;
    const ring_u64: u64 = m.tap_ring_rows;
    const row_bytes: usize = m.tap_count * m.graph.c.hidden * 2;
    const src = if (skipped) &[_]u8{} else src_buf.slice(u8, total_rows * row_bytes);
    var off: usize = 0;
    for (segments) |seg| {
        const n: usize = seg.rows;
        defer off += n;
        const sl = &m.slots[seg.slot];
        const base0: u64 = m.state.streams[seg.slot].pos;
        const end: u64 = base0 + n;
        if (skipped) {
            sl.taps_start = end;
            sl.taps_end = end;
            continue;
        }
        const trim: usize = if (segments.len == 1) @min(tap_from_row, n) else 0;
        const keep_n: usize = n - trim;
        if (keep_n == 0) {
            sl.taps_start = end;
            sl.taps_end = end;
            continue;
        }
        const drop: usize = if (keep_n > ring) keep_n - ring else 0;
        const copy_n: usize = keep_n - drop;
        const dst_buf = sl.taps orelse {
            sl.taps_start = end;
            sl.taps_end = end;
            continue;
        };
        const dst = dst_buf.slice(u8, ring * row_bytes);
        const base: usize = @as(usize, @intCast(base0)) + trim + drop;
        const src_row: usize = off + trim + drop;
        const first_n = @min(copy_n, ring - (base % ring));
        @memcpy(dst[(base % ring) * row_bytes ..][0 .. first_n * row_bytes], src[src_row * row_bytes ..][0 .. first_n * row_bytes]);
        if (copy_n > first_n) {
            @memcpy(dst[0 .. (copy_n - first_n) * row_bytes], src[(src_row + first_n) * row_bytes ..][0 .. (copy_n - first_n) * row_bytes]);
        }
        const valid_from: u64 = @max(base0 + trim, end -| ring_u64);
        if (valid_from > sl.taps_end or sl.taps_end == sl.taps_start or valid_from < sl.taps_start) {
            sl.taps_start = valid_from;
        } else if (end -| sl.taps_start > ring_u64) {
            sl.taps_start = end - ring_u64;
        }
        sl.taps_end = end;
    }
}

pub fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
    const m = self(ptr);
    if (m.tap_count != taps.len or !std.mem.eql(u32, m.tap_layers[0..m.tap_count], taps)) {
        return error.LingFeatureTaps;
    }
}

pub fn features(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    const m = self(ptr);
    if (count == 0 or m.tap_count != taps.len or !std.mem.eql(u32, m.tap_layers[0..m.tap_count], taps)) {
        return error.LingFeatureRows;
    }
    const slot = try m.find(s);
    _ = try m.tapRow(slot, start);
    _ = try m.tapRow(slot, start + count - 1);
    return .{
        .buffer = 0,
        .rows = count,
        .row_bytes = @intCast(m.tap_count * m.graph.c.hidden * 2),
        .space = .device,
        .dtype = .bf16,
    };
}

pub fn runMtpPrefillAbsorb(m: *Metal, slot: u32, start_pos: u32, tokens: []const u32) !void {
    if (tokens.len == 0) return;
    const n: u32 = @intCast(tokens.len);
    @memcpy(m.scratch.ids.slice(u32, n), tokens);
    var sl_arr: [max_gpu_rows]u32 = undefined;
    var pos_arr: [max_gpu_rows]u32 = undefined;
    for (0..tokens.len) |r| {
        sl_arr[r] = slot;
        pos_arr[r] = start_pos + @as(u32, @intCast(r));
    }
    var vis_arr: [8]round.SlotVision = undefined;
    try m.scratch.writeMlaRowsWithVision(&m.state, 0, sl_arr[0..tokens.len], pos_arr[0..tokens.len], m.slotVisions(&vis_arr));
    const vis_copy: ?round.VisionCopy = if (m.slots[slot].vision.rows) |rb|
        .{ .rows = rb, .spans = m.slots[slot].vision.spans, .chunk_pos = start_pos + 1 }
    else
        null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    round.encodeMtpPrefillAbsorb(
        m.k,
        m.graph,
        &m.scratch,
        &m.state,
        cb,
        m.scratch.ref("ids"),
        .{ .buf = m.mtp_hbuf },
        m.scratch.ref("mrows"),
        m.scratch.ref("angles"),
        n,
        vis_copy,
    );
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.LingGpuFailed;
    }
    if (nb.logSteps()) {
        const gpu_ms = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
        std.log.info("ling-mtp-absorb: pos={d} rows={d} gpu_ms={d:.1}", .{ start_pos, n, gpu_ms });
    }
}

pub fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
    if (!m.healthy.load(.acquire)) return error.LingEngineFailed;
    const cap = m.state.limits.max_ctx;
    if (s.prompt_len == 0 or s.prompt_len > cap or s.max_new > cap - s.prompt_len) return error.LingContextLimit;
    if (s.embedding != null) return error.LingTextOnly;
    if (s.images.len > 0 and m.vision_hook == null) return error.LingTextOnly;
    if (s.logprobs != null or s.prompt_logprobs != null) return error.LingLogprobsUnsupported;
    for (s.prompt()) |id| if (id >= m.graph.c.vocab) return error.LingTokenOutOfRange;
    for (m.slots, 0..) |*slot, i| if (slot.stream == null) {
        m.state.reset(@intCast(i));
        const saved_taps = slot.taps;
        slot.* = .{ .stream = s, .taps = saved_taps, .taps_start = 0, .taps_end = 0 };
        errdefer {
            if (m.vision_hook) |vh| vh.release(vh.ctx, i);
            slot.* = .{ .taps = saved_taps };
        }
        if (s.reuse.saved) |ptr| {
            const snap: *const @import("native_snapshot.zig").Snap = @ptrCast(@alignCast(ptr));
            try @import("native_snapshot.zig").restore(m, @intCast(i), snap, s.prompt(), @intCast(s.reuse.at));
        }
        if (s.images.len > 0) {
            var need_vis = false;
            for (s.images) |img| {
                if (@as(u32, img.at) + img.tokens > m.state.streams[i].pos) {
                    need_vis = true;
                    break;
                }
            }
            if (need_vis) {
                const vh = m.vision_hook.?;
                const sv = try vh.encode(vh.ctx, s, i);
                slot.vision = sv;
                m.state.streams[i].mrope_delta = sv.delta;
            }
        }
        s.cached = m.state.streams[i].pos;
        s.fill_at.store(m.state.streams[i].pos, .release);
        return @intCast(i);
    };
    return error.LingNoStreamSlot;
}

pub fn runMode(m: *Metal, segments: []const round.Segment, ids: []const u32, mode: round.LogitsMode) !void {
    return m.runModeSampled(segments, ids, mode, &.{}, 0);
}

pub fn runModeSampled(
    m: *Metal,
    segments: []const round.Segment,
    ids: []const u32,
    mode: round.LogitsMode,
    sample_spans: []const round.SampleSpan,
    tap_from_row: usize,
) !void {
    if (!m.healthy.load(.acquire)) return error.LingEngineFailed;
    for (ids) |id| if (id >= m.graph.c.vocab) return error.LingTokenOutOfRange;
    var vis_arr: [8]round.SlotVision = undefined;
    try m.scratch.loadWithVision(&m.state, segments, ids, m.slotVisions(&vis_arr));
    const vis_copy: ?round.VisionCopy = if (segments.len == 1) blk: {
        const sl = segments[0].slot;
        if (m.slots[sl].vision.rows) |rb| {
            break :blk .{ .rows = rb, .spans = m.slots[sl].vision.spans, .chunk_pos = m.state.streams[sl].pos };
        }
        break :blk null;
    } else null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const total_layers = m.graph.layers.len;
    // Split long prefill rounds into pipelined 8-layer CBs (<400ms/CB) to avoid macOS IOGPU preemption.
    const cb_group: usize = @import("sys").environment.read(usize, "TF_LING_CB_LAYERS", 8) catch 8;
    const tap_cap: ?round.TapCapture = if (tap_from_row < ids.len)
        if (m.tap_scratch) |dst|
            if (m.tap_pipe) |pipe|
                if (m.tap_count > 0) .{ .layers = m.tap_layers[0..m.tap_count], .dst = dst, .pipe = pipe } else null
            else
                null
        else
            null
    else
        null;
    if (ids.len >= 32 and total_layers > cb_group) {
        const group: usize = cb_group;
        var cbs: [72]mtl.CommandBuffer = undefined;
        var n_cb: usize = 0;
        var s_l: usize = 0;
        while (s_l < total_layers) : (s_l += group) {
            const e_l = @min(s_l + group, total_layers);
            const cb = m.queue.commandBuffer();
            if (n_cb > 0) cb.waitForEvent(m.step_ev, m.step_tick);
            round.encodeRangeFull(m.k, m.graph, &m.scratch, &m.state, cb, s_l, e_l, mode, if (s_l == 0) vis_copy else null, tap_cap, sample_spans);
            if (e_l < total_layers) {
                m.step_tick += 1;
                cb.signalEvent(m.step_ev, m.step_tick);
            }
            cb.commit();
            cbs[n_cb] = cb;
            n_cb += 1;
        }
        cbs[n_cb - 1].wait();
        var gpu_ms: f64 = 0;
        for (cbs[0..n_cb]) |cb| {
            if (cb.failure() != null) {
                m.healthy.store(false, .release);
                return error.LingGpuFailed;
            }
            gpu_ms += (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
        }
        m.copyCapturedTaps(segments, ids.len, tap_from_row);
        if (nb.logSteps()) {
            const pos0 = m.state.streams[segments[0].slot].pos;
            std.log.info("ling-gpu: pos={d} rows={d} cbs={d} mla_nax={} kda_fast={} gpu_ms={d:.1} ({d:.1} tok/s)", .{
                pos0, ids.len, n_cb, m.k.mla_nax != null, m.scratch.kda_fast_prefill, gpu_ms, @as(f64, @floatFromInt(ids.len)) * 1000.0 / @max(gpu_ms, 0.001),
            });
        }
        return;
    }
    const cb = m.queue.commandBuffer();
    round.encodeRangeFull(m.k, m.graph, &m.scratch, &m.state, cb, 0, total_layers, mode, vis_copy, tap_cap, sample_spans);
    cb.commit();
    cb.wait();
    if (cb.failure() != null) {
        m.healthy.store(false, .release);
        return error.LingGpuFailed;
    }
    m.copyCapturedTaps(segments, ids.len, tap_from_row);
    if (nb.logSteps() and ids.len >= 16) {
        const gpu_ms = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
        const pos0 = m.state.streams[segments[0].slot].pos;
        std.log.info("ling-gpu: pos={d} rows={d} nseg={d} gpu_ms={d:.1} ({d:.1} tok/s)", .{
            pos0, ids.len, segments.len, gpu_ms, @as(f64, @floatFromInt(ids.len)) * 1000.0 / @max(gpu_ms, 0.001),
        });
    }
}

pub fn run(m: *Metal, segments: []const round.Segment, ids: []const u32) !void {
    return m.runMode(segments, ids, .all);
}
