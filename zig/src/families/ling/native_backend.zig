//! Lossless Ling-3.1/3.2/3.3 resident Metal backend for TensorFold's lane core (`lanes.backend.Backend`).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const Graph = @import("native_graph.zig").Graph;
const RoutedFormat = @import("native_graph.zig").RoutedFormat;
const State = @import("native_state.zig").State;
const round = @import("native_round.zig");
const scratch_mod = @import("native_scratch.zig");
const Kernels = @import("native_kernels.zig").Kernels;
const lane_ops = @import("native_backend_lanes.zig");
const llada3_spec = @import("native_llada3_spec.zig");

pub const gpu_rows: u32 = 2048;
pub const max_gpu_rows: u32 = 16384;
pub const window: u32 = 16;
pub const default_mtp_drafts: u32 = 5;

pub const VisionHook = struct {
    ctx: *anyopaque,
    encode: *const fn (*anyopaque, *lanes.Stream, usize) anyerror!round.SlotVision,
    release: *const fn (*anyopaque, usize) void,
};

pub const Slot = struct {
    stream: ?*lanes.Stream = null,
    first: usize = 0,
    verified: usize = 0,
    start: u32 = 0,
    held: [window]u32 = @splat(0),
    held_count: u32 = 0,
    vision: round.SlotVision = .{},
    taps: ?mtl.Buffer = null,
    taps_start: u64 = 0,
    taps_end: u64 = 0,
};

pub const DraftSnap = struct {
    ptr: *anyopaque,
    bound: *const fn (ptr: *anyopaque, at: u32) u64,
    save: *const fn (ptr: *anyopaque, slot: u32, at: u32) anyerror!?@import("native_snapshot.zig").DraftKvSnap,
    restore: *const fn (ptr: *anyopaque, slot: u32, stream: *lanes.Stream, snap: @import("native_snapshot.zig").DraftKvSnap) anyerror!void,
};

const bf16_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 60.0 },
    .{ .width = 2, .ms = 62.0 },
    .{ .width = 4, .ms = 66.0 },
    .{ .width = 8, .ms = 76.0 },
    .{ .width = 16, .ms = 102.0 },
};

const llada3_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 20.0 },
    .{ .width = 2, .ms = 22.0 },
    .{ .width = 4, .ms = 26.0 },
    .{ .width = 8, .ms = 33.0 },
    .{ .width = 16, .ms = 46.0 },
};

pub fn configuredPrefillRows() u32 {
    return gpu_rows;
}

/// Prompt rows a round for a TFQ6 pack.
pub const tfq6_rows: u32 = @import("tfq6_pack.zig").prefill_rows;

/// Cap GPU batch rows so routed EXL3/FITQ2 pairs never exceed the 65,535-pair kernel bound.
pub fn maxBatchRows(routed: RoutedFormat, topk: u32) u32 {
    if ((routed == .exl3 or routed == .fitq2) and topk > 0) {
        return @min(max_gpu_rows, scratch_mod.max_routed_pairs / topk);
    }
    return max_gpu_rows;
}

pub const Metal = struct {
    a: std.mem.Allocator,
    graph: *Graph,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const Kernels,
    batch_rows: u32,
    mtp_drafts: u32 = 0,
    vision_hook: ?VisionHook = null,
    state: State,
    scratch: round.Scratch,
    slots: []Slot,
    last: mtl.Buffer,
    last_hidden: mtl.Buffer,
    verify_hidden: mtl.Buffer,
    mtp_hbuf: mtl.Buffer,
    mtp_hping: mtl.Buffer,
    self_spec: ?*llada3_spec.SelfSpec = null,
    tap_layers: [8]u32 = @splat(0),
    tap_count: usize = 0,
    tap_pipe: ?mtl.Pipeline = null,
    tap_scratch: ?mtl.Buffer = null,
    tap_ring_rows: u32 = 0,
    tap_reach: u32 = 0,
    tap_snap_rows: u32 = 0,
    tap_resident: ?mtl.ResidencySet = null,
    draft_snap: ?DraftSnap = null,
    keepalive_queue: mtl.Queue,
    keepalive_buf: mtl.Buffer,
    resident: mtl.ResidencySet,
    keepalive_sets: [3 + mtl.resident.Parts(mtl.ResidencySet, mtl.Buffer).max]mtl.ResidencySet = undefined,
    keepalive_count: usize = 0,
    step_ev: mtl.Event,
    step_tick: u64 = 0,
    values: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),

    pub fn init(a: std.mem.Allocator, graph: *Graph, device: mtl.Device, queue: mtl.Queue, k: *const Kernels, streams: u32, capacity: u32) !*Metal {
        return initOpts(a, graph, device, queue, k, streams, capacity, gpu_rows, false, 1.0, 0);
    }

    pub fn initOpts(a: std.mem.Allocator, graph: *Graph, device: mtl.Device, queue: mtl.Queue, k: *const Kernels, streams: u32, capacity: u32, batch_rows: u32, full_logits: bool, yarn_factor: f64, mtp_drafts_req: u32) !*Metal {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidLingCapacity;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const c = graph.c;
        const eff_mtp: u32 = if (graph.mtp != null and mtp_drafts_req > 0) @min(mtp_drafts_req, window - 1) else 0;
        const use_mtp = eff_mtp > 0;
        const use_ss = !use_mtp and graph.hasLlada3SelfSpec() and mtp_drafts_req > 0;
        const eff_drafts: u32 = if (use_mtp) eff_mtp else if (use_ss) @min(mtp_drafts_req, @min(c.llada3_block_size - 1, window - 1)) else 0;
        var state = try State.init(a, device, c, .{ .slots = streams, .log_rows = window, .max_ctx = capacity, .has_mtp = use_mtp });
        errdefer state.deinit();
        // a TFQ6 pack's routed scratch grows with rows x topk: its rounds are capped at tfq6_rows
        const cap_rows = if (graph.hasTfq6()) @min(maxBatchRows(graph.routed_format, c.topk), tfq6_rows) else maxBatchRows(graph.routed_format, c.topk);
        const eff_batch: u32 = std.math.clamp(batch_rows, 32, cap_rows);
        const logits_rows: u32 = if (full_logits) eff_batch else @max(streams * window, 32);
        const partial_rows: u32 = eff_batch;
        const need_part: bool = false;
        var scratch = try round.Scratch.initOpts(device, &c, graph.routed_format, eff_batch, logits_rows, partial_rows, need_part, .{ .widest = round.widestStep(graph), .routed = graph.tfq6.experts.items.len > 0 });
        errdefer scratch.deinit();
        scratch.yarn_factor = yarn_factor;
        scratch.trained_ctx = c.max_position_embeddings;
        const slots = try a.alloc(Slot, streams);
        errdefer a.free(slots);
        @memset(slots, .{});
        const last = try device.buffer(@as(usize, streams) * c.vocab * 2, mtl.ResourceOptions.shared);
        errdefer last.deinit();
        const mtp_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const last_hidden = try device.buffer(if (use_mtp) @as(usize, streams) * c.hidden * 2 else 16, mtp_opts);
        errdefer last_hidden.deinit();
        const verify_hidden = try device.buffer(if (use_mtp) @as(usize, streams) * window * c.hidden * 2 else 16, mtp_opts);
        errdefer verify_hidden.deinit();
        const mtp_hbuf = try device.buffer(if (use_mtp) @as(usize, eff_batch) * c.hidden * 2 else 16, mtp_opts);
        errdefer mtp_hbuf.deinit();
        const mtp_hping = try device.buffer(if (use_mtp) 2 * @as(usize, streams) * c.hidden * 2 else 16, mtp_opts);
        errdefer mtp_hping.deinit();
        const keepalive_queue = try device.queue();
        errdefer keepalive_queue.deinit();
        const keepalive_buf = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer keepalive_buf.deinit();
        const values = try a.alloc(f32, c.vocab);
        errdefer a.free(values);
        const self_spec: ?*llada3_spec.SelfSpec = if (use_ss) try llada3_spec.SelfSpec.init(a, device, &c) else null;
        errdefer if (self_spec) |ss| ss.deinit();

        var buffers: std.ArrayList(mtl.Buffer) = .empty;
        defer buffers.deinit(a);
        try graph.buffers(&buffers, a);
        try state.buffers(&buffers, a);
        try scratch.buffers(&buffers, a);
        if (self_spec) |ss| try ss.buffers(&buffers, a);
        try buffers.appendSlice(a, &.{ last, last_hidden, verify_hidden, mtp_hbuf, mtp_hping, keepalive_buf });
        const resident = try device.residencySet(buffers.items.len);
        errdefer resident.deinit();
        for (buffers.items) |b| resident.add(b);
        resident.commit();
        resident.requestResidency();
        queue.addResidencySet(resident);
        errdefer queue.removeResidencySet(resident);
        const step_ev = try device.event();
        errdefer step_ev.deinit();

        m.* = .{
            .a = a,
            .graph = graph,
            .device = device,
            .queue = queue,
            .k = k,
            .batch_rows = eff_batch,
            .mtp_drafts = eff_drafts,
            .state = state,
            .scratch = scratch,
            .slots = slots,
            .last = last,
            .last_hidden = last_hidden,
            .verify_hidden = verify_hidden,
            .mtp_hbuf = mtp_hbuf,
            .mtp_hping = mtp_hping,
            .self_spec = self_spec,
            .keepalive_queue = keepalive_queue,
            .keepalive_buf = keepalive_buf,
            .values = values,
            .resident = resident,
            .step_ev = step_ev,
        };
        m.keepalive_sets[0] = resident;
        m.keepalive_count = 1;
        return m;
    }

    pub fn addKeepaliveSet(m: *Metal, set: mtl.ResidencySet) void {
        if (m.keepalive_count < m.keepalive_sets.len) {
            m.keepalive_sets[m.keepalive_count] = set;
            m.keepalive_count += 1;
        }
    }

    pub fn hasMtp(m: *const Metal) bool {
        return m.graph.mtp != null and m.mtp_drafts > 0;
    }

    pub fn hasLlada3SelfSpec(m: *const Metal) bool {
        return m.self_spec != null and m.mtp_drafts > 0 and m.graph.hasLlada3SelfSpec();
    }

    pub fn keepaliveTarget(m: *const Metal) mtl.keepalive.Target {
        // Dedicated plain queue so keepalive probes never serialize behind compute rounds.
        return .{ .queue = m.keepalive_queue, .sets = m.keepalive_sets[0..m.keepalive_count], .scratch = m.keepalive_buf };
    }

    pub fn deinit(m: *Metal) void {
        if (m.tap_resident) |res| {
            m.queue.removeResidencySet(res);
            res.deinit();
            m.tap_resident = null;
        }
        for (m.slots) |*sl| if (sl.taps) |b| {
            b.deinit();
            sl.taps = null;
        };
        if (m.tap_scratch) |b| {
            b.deinit();
            m.tap_scratch = null;
        }
        m.step_ev.deinit();
        m.queue.removeResidencySet(m.resident);
        m.keepalive_queue.deinit();
        m.resident.deinit();
        m.keepalive_buf.deinit();
        m.mtp_hping.deinit();
        m.mtp_hbuf.deinit();
        if (m.self_spec) |ss| ss.deinit();
        m.verify_hidden.deinit();
        m.last_hidden.deinit();
        m.last.deinit();
        m.state.deinit();
        m.scratch.deinit();
        m.a.free(m.values);
        m.a.free(m.slots);
        m.a.destroy(m);
    }

    pub fn facts(m: *const Metal) lanes.Model {
        const use_mtp = m.hasMtp();
        if (m.hasLlada3SelfSpec()) {
            return .{
                .exact_width = window,
                .hidden_rows = true,
                .batch_rows = m.batch_rows,
                .max_streams = @intCast(m.slots.len),
                .streams_exact = !m.graph.hasTfq6(),
                .copy_drafts = true,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .fixed_draft_block = true,
                .drafts = m.mtp_drafts,
                .draft_prior = llada3_spec.prior[0..@min(m.mtp_drafts, llada3_spec.prior.len)],
                .mtp_step_ms = 2.8,
                .draft_step_ms = 2.8,
                .plain_guard = false,
                .draft_streams = false,
                .window_costs = &llada3_window_costs,
                .lone_verify_costs = true,
            };
        }
        const step_ms: f64 = 1.6;
        return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = m.batch_rows,
            .max_streams = @intCast(m.slots.len),
            // #11921 declares this for BF16 and FP8; nothing shows it on a device for a TFQ6 pack yet
            .streams_exact = !m.graph.hasTfq6(),
            .copy_drafts = true,
            .mtp = use_mtp,
            .speculate = use_mtp,
            .speculate_early = false,
            .drafts = if (use_mtp) m.mtp_drafts else 1,
            .mtp_step_ms = if (use_mtp) step_ms else 0.0,
            .draft_step_ms = if (use_mtp) step_ms else 0.0,
            .plain_guard = use_mtp,
            .draft_streams = use_mtp,
            .window_costs = if (use_mtp) &bf16_window_costs else &.{},
        };
    }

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

    /// Copy captured tap rows on host after cb.wait() and update fail-closed [taps_start, taps_end).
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

    pub fn backend(m: *Metal) be.Backend {
        return lane_ops.backend(m);
    }

    pub fn find(m: *Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownLingStream;
    }

    pub fn logits(m: *Metal, slot: u32) []u16 {
        const v = m.graph.c.vocab;
        return m.last.slice(u16, m.slots.len * v)[@as(usize, slot) * v ..][0..v];
    }

    pub fn lastHidden(m: *Metal, slot: u32) []u16 {
        const h = m.graph.c.hidden;
        return m.last_hidden.slice(u16, m.slots.len * h)[@as(usize, slot) * h ..][0..h];
    }

    pub fn verifyHidden(m: *Metal, slot: u32) []u16 {
        const h = m.graph.c.hidden;
        const per = @as(usize, window) * h;
        return m.verify_hidden.slice(u16, m.slots.len * per)[@as(usize, slot) * per ..][0..per];
    }

    pub fn slotVisions(m: *const Metal, out: *[8]round.SlotVision) []const round.SlotVision {
        for (m.slots, 0..) |sl, i| out[i] = sl.vision;
        return out[0..m.slots.len];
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

    pub fn runModeSampled(m: *Metal, segments: []const round.Segment, ids: []const u32, mode: round.LogitsMode, sample_spans: []const round.SampleSpan, tap_from_row: usize) !void {
        if (!m.healthy.load(.acquire)) return error.LingEngineFailed;
        for (ids) |id| if (id >= m.graph.c.vocab) return error.LingTokenOutOfRange;
        var vis_arr: [8]round.SlotVision = undefined;
        try m.scratch.loadWithVision(&m.state, segments, ids, m.slotVisions(&vis_arr));
        const vis_copy: ?round.VisionCopy = if (segments.len == 1) blk: {
            const sl = segments[0].slot;
            if (m.slots[sl].vision.rows) |rb| break :blk .{ .rows = rb, .spans = m.slots[sl].vision.spans, .chunk_pos = m.state.streams[sl].pos };
            break :blk null;
        } else null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const total_layers = m.graph.layers.len;
        const cb_group: usize = 8;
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
        if (m.graph.remote_moe != null) {
            round.runWithRemoteMoe(m.k, m.graph, &m.scratch, &m.state, m.queue, mode, vis_copy, tap_cap, sample_spans) catch |err| {
                m.healthy.store(false, .release);
                return err;
            };
            m.copyCapturedTaps(segments, ids.len, tap_from_row);
            return;
        }
        if (ids.len >= 32 and total_layers > cb_group) {
            var cbs: [72]mtl.CommandBuffer = undefined;
            var n_cb: usize = 0;
            var s_l: usize = 0;
            while (s_l < total_layers) : (s_l += cb_group) {
                const e_l = @min(s_l + cb_group, total_layers);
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
            for (cbs[0..n_cb]) |cb| {
                if (cb.failure() != null) {
                    m.healthy.store(false, .release);
                    return error.LingGpuFailed;
                }
            }
            m.copyCapturedTaps(segments, ids.len, tap_from_row);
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
    }

    pub fn run(m: *Metal, segments: []const round.Segment, ids: []const u32) !void {
        return m.runMode(segments, ids, .all);
    }
};

test "maxBatchRows caps EXL3 and FITQ2 batches to the 65535-pair kernel bound" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 8191), maxBatchRows(.exl3, 8));
    try t.expectEqual(@as(u32, 8191), maxBatchRows(.fitq2, 8));
    try t.expectEqual(max_gpu_rows, maxBatchRows(.fp8, 8));
    try t.expectEqual(max_gpu_rows, maxBatchRows(.bf16, 8));
    try t.expectEqual(@as(u32, 16383), maxBatchRows(.exl3, 4));
    try t.expectEqual(max_gpu_rows, maxBatchRows(.exl3, 2));
}
