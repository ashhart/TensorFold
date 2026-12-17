//! Ling-3.1/3.2 resident Metal backend for TensorFold's lane core (`lanes.backend.Backend`).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const Graph = @import("native_graph.zig").Graph;
const State = @import("native_state.zig").State;
const round = @import("native_round.zig");
const Kernels = @import("native_kernels.zig").Kernels;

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

const q8_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 38.0 },
    .{ .width = 2, .ms = 40.0 },
    .{ .width = 4, .ms = 44.0 },
    .{ .width = 8, .ms = 53.0 },
    .{ .width = 16, .ms = 84.0 },
};

const q4_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 27.0 },
    .{ .width = 2, .ms = 29.0 },
    .{ .width = 4, .ms = 33.0 },
    .{ .width = 8, .ms = 43.0 },
    .{ .width = 16, .ms = 78.0 },
};

pub fn configuredPrefillRows() u32 {
    if (std.c.getenv("TF_LING_PREFILL_ROWS")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            const aligned = (v + 31) / 32 * 32;
            return std.math.clamp(aligned, 64, max_gpu_rows);
        } else |_| {}
    }
    return gpu_rows;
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
    keepalive_sets: [3]mtl.ResidencySet = undefined,
    keepalive_count: usize = 0,
    step_ev: mtl.Event,
    step_tick: u64 = 0,
    values: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),

    pub fn init(a: std.mem.Allocator, graph: *Graph, device: mtl.Device, queue: mtl.Queue, k: *const Kernels, streams: u32, capacity: u32) !*Metal {
        return initOpts(a, graph, device, queue, k, streams, capacity, configuredPrefillRows(), false, 1.0, 0);
    }

    pub fn initOpts(
        a: std.mem.Allocator,
        graph: *Graph,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const Kernels,
        streams: u32,
        capacity: u32,
        batch_rows: u32,
        full_logits: bool,
        yarn_factor: f64,
        mtp_drafts_req: u32,
    ) !*Metal {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidLingCapacity;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const c = graph.c;
        const eff_mtp: u32 = if (graph.mtp != null and mtp_drafts_req > 0) @min(mtp_drafts_req, window - 1) else 0;
        const use_mtp = eff_mtp > 0;
        var state = try State.init(a, device, c, .{ .slots = streams, .log_rows = window, .max_ctx = capacity, .has_mtp = use_mtp });
        errdefer state.deinit();
        const eff_batch: u32 = std.math.clamp(batch_rows, 32, max_gpu_rows);
        const logits_rows: u32 = if (full_logits) eff_batch else @max(streams * window, 32);
        const partial_rows: u32 = if (k.mla_nax_v2 != null or k.mla_nax != null) logits_rows else eff_batch;
        const need_part: bool = !(graph.row_major_bf16 and k.bf16_nax != null);
        var scratch = try round.Scratch.initOpts(device, &c, eff_batch, logits_rows, partial_rows, need_part);
        errdefer scratch.deinit();
        scratch.yarn_factor = yarn_factor;
        scratch.trained_ctx = 262144;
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

        var buffers: std.ArrayList(mtl.Buffer) = .empty;
        defer buffers.deinit(a);
        try graph.buffers(&buffers, a);
        try state.buffers(&buffers, a);
        try scratch.buffers(&buffers, a);
        try buffers.append(a, last);
        try buffers.append(a, last_hidden);
        try buffers.append(a, verify_hidden);
        try buffers.append(a, mtp_hbuf);
        try buffers.append(a, mtp_hping);
        try buffers.append(a, keepalive_buf);
        const resident = try device.residencySet(buffers.items.len);
        errdefer resident.deinit();
        for (buffers.items) |b| resident.add(b);
        resident.commit();
        resident.requestResidency();
        queue.addResidencySet(resident);
        const step_ev = try device.event();
        errdefer step_ev.deinit();

        m.* = .{
            .a = a,
            .graph = graph,
            .device = device,
            .queue = queue,
            .k = k,
            .batch_rows = eff_batch,
            .mtp_drafts = eff_mtp,
            .state = state,
            .scratch = scratch,
            .slots = slots,
            .last = last,
            .last_hidden = last_hidden,
            .verify_hidden = verify_hidden,
            .mtp_hbuf = mtp_hbuf,
            .mtp_hping = mtp_hping,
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

    pub fn keepaliveTarget(m: *const Metal) mtl.keepalive.Target {
        // Dedicated plain queue (without queue-level addResidencySet) so keepalive probes
        // neither serialize behind active compute rounds nor double-count residency sets in IOGPU.
        return .{
            .queue = m.keepalive_queue,
            .sets = m.keepalive_sets[0..m.keepalive_count],
            .scratch = m.keepalive_buf,
        };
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
        const costs: []const lanes.config.Cost = switch (m.graph.backbone_kind) {
            .none => &bf16_window_costs,
            .q8 => &q8_window_costs,
            .q4, .q4_g64 => &q4_window_costs,
        };
        const step_ms: f64 = switch (m.graph.backbone_kind) {
            .none => 1.6,
            .q8 => 1.2,
            .q4, .q4_g64 => 1.0,
        };
        return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = m.batch_rows,
            .max_streams = @intCast(m.slots.len),
            .streams_exact = true,
            .copy_drafts = true,
            .mtp = use_mtp,
            .speculate = use_mtp,
            .speculate_early = false,
            .drafts = if (use_mtp) m.mtp_drafts else 1,
            .mtp_step_ms = if (use_mtp) step_ms else 0.0,
            .draft_step_ms = if (use_mtp) step_ms else 0.0,
            .plain_guard = use_mtp,
            .draft_streams = use_mtp,
            .window_costs = if (use_mtp) costs else &.{},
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

    /// Copies captured tap rows after cb.wait(), trimming rows before tap_from_row and dead ring-overflow
    /// prefixes, and updates fail-closed [taps_start, taps_end). Runs on host rather than a Metal 3 blit
    /// encoder because tap_scratch/sl.taps are untracked buffers and Metal 3 does not order compute -> blit.
    fn copyCapturedTaps(m: *Metal, segments: []const round.Segment, total_rows: usize, tap_from_row: usize) void {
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

    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
        const m = self(ptr);
        if (m.tap_count != taps.len or !std.mem.eql(u32, m.tap_layers[0..m.tap_count], taps)) {
            return error.LingFeatureTaps;
        }
    }

    fn features(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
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

    pub fn backend(m: *Metal) be.Backend {
        return .{
            .ptr = m,
            .chunk_invariant = true,
            .vtable = &.{
                .prefill = prefill,
                .prefill_step = step,
                .reports_fill = true,
                .prepare_features = prepareFeatures,
                .features = features,
                .first = first,
                .first_masked = firstMasked,
                .queue = queueOne,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draft,
                .held = held,
                .release = release,
            },
        };
    }

    fn self(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn find(m: *Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownLingStream;
    }

    pub fn logits(m: *Metal, slot: u32) []u16 {
        const v = m.graph.c.vocab;
        return m.last.slice(u16, m.slots.len * v)[@as(usize, slot) * v ..][0..v];
    }

    fn lastHidden(m: *Metal, slot: u32) []u16 {
        const h = m.graph.c.hidden;
        return m.last_hidden.slice(u16, m.slots.len * h)[@as(usize, slot) * h ..][0..h];
    }

    fn verifyHidden(m: *Metal, slot: u32) []u16 {
        const h = m.graph.c.hidden;
        const per = @as(usize, window) * h;
        return m.verify_hidden.slice(u16, m.slots.len * per)[@as(usize, slot) * per ..][0..per];
    }

    fn slotVisions(m: *const Metal, out: *[8]round.SlotVision) []const round.SlotVision {
        for (m.slots, 0..) |sl, i| out[i] = sl.vision;
        return out[0..m.slots.len];
    }

    fn runMtpPrefillAbsorb(m: *Metal, slot: u32, start_pos: u32, tokens: []const u32) !void {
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
        if (std.c.getenv("TF_LING_LOG_STEPS") != null) {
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
        // Split long prefill rounds into pipelined 8-layer command buffers (1 KDA+MLA group each, <400ms/CB)
        // so macOS IOGPU never hits its ~1.5s single-command-buffer preemption/rewire penalty.
        const cb_group: usize = blk: {
            if (std.c.getenv("TF_LING_CB_LAYERS")) |raw| {
                if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
                    if (v >= 1) break :blk v;
                } else |_| {}
            }
            break :blk 8;
        };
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
            if (std.c.getenv("TF_LING_LOG_STEPS") != null) {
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
        if (std.c.getenv("TF_LING_LOG_STEPS") != null and ids.len >= 16) {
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

    fn storeLast(m: *Metal, slot: u32, row: usize) void {
        const v = m.graph.c.vocab;
        @memcpy(m.logits(slot), m.scratch.logits.slice(u16, (row + 1) * v)[row * v ..]);
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = self(ptr);
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.state.streams[slot].pos;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(pos);
            return error.Cancelled;
        }
        if (pos == s.prompt_len) return true;
        var end = @min(s.prompt_len, pos + @min(m.batch_rows, if (max_rows == 0) m.batch_rows else max_rows));
        for (s.chunks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        for (s.reuse.marks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        const rows_n: u32 = @intCast(end - pos);
        const need_logits = (end == s.prompt_len);
        if (std.c.getenv("TF_LING_LOG_STEPS") != null) {
            std.log.info("ling-step: pos={d} rows={d} end={d}/{d} max_rows={d} chunks={d} marks={d}", .{
                pos, rows_n, end, s.prompt_len, max_rows, s.chunks.len, s.reuse.marks.len,
            });
        }
        const mode: round.LogitsMode = if (m.hasMtp())
            (if (need_logits) .last_and_hidden else .hidden_only)
        else
            (if (need_logits) .last else .none);
        const is_mark = std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null;
        const reach_from: usize = if (m.tap_reach > 0) @as(usize, s.prompt_len) -| m.tap_reach else 0;
        const mark_from: usize = if (is_mark and m.tap_snap_rows > 0) @as(usize, end) -| m.tap_snap_rows else std.math.maxInt(usize);
        const want_from: usize = @min(reach_from, mark_from);
        const tap_from_row: usize = if (m.tap_count == 0 or end <= want_from) rows_n else if (pos < want_from) want_from - pos else 0;
        try m.runModeSampled(&.{.{ .slot = slot, .rows = rows_n, .commit = true }}, s.prompt()[pos..end], mode, &.{}, tap_from_row);
        lanes.prefill_widths.completed(m.a, s, rows_n);
        if (need_logits) m.storeLast(slot, 0);
        if (m.hasMtp()) {
            const H = m.graph.c.hidden;
            const xin = m.scratch.xin.slice(u16, @as(usize, rows_n) * H);
            const lh = m.lastHidden(slot);
            if (pos == 0) {
                if (rows_n > 1) {
                    const n_abs = rows_n - 1;
                    @memcpy(m.mtp_hbuf.slice(u16, @as(usize, n_abs) * H), xin[0 .. @as(usize, n_abs) * H]);
                    try m.runMtpPrefillAbsorb(slot, 0, s.prompt()[1..end]);
                }
                @memcpy(lh, xin[@as(usize, rows_n - 1) * H ..][0..H]);
                m.state.streams[slot].mtp_pos = rows_n - 1;
            } else {
                const hbuf = m.mtp_hbuf.slice(u16, @as(usize, rows_n) * H);
                @memcpy(hbuf[0..H], lh);
                if (rows_n > 1) {
                    @memcpy(hbuf[H..], xin[0 .. @as(usize, rows_n - 1) * H]);
                }
                @memcpy(lh, xin[@as(usize, rows_n - 1) * H ..][0..H]);
                try m.runMtpPrefillAbsorb(slot, pos - 1, s.prompt()[pos..end]);
                m.state.streams[slot].mtp_pos = @intCast(end - 1);
            }
        }
        m.state.advance(slot, rows_n, true, rows_n);
        s.fill_at.store(@intCast(end), .release);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        return end == s.prompt_len;
    }

    fn draw(m: *Metal, s: *lanes.Stream, logits_: []const u16, pos: u64, mask: []const u32) !u32 {
        for (logits_, m.values, 0..) |bits, *out, i| {
            out.* = @bitCast(@as(u32, bits) << 16);
            if (mask.len > 0 and !lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
        }
        if (s.sampling) |sample| if (sample.temperature > 0)
            return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
        return greedy(m.values);
    }

    fn answer(m: *Metal, token: u32) !u64 {
        m.next = try std.math.add(u64, m.next, 1);
        m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
        return m.next;
    }

    fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
        return firstMasked(ptr, s, pos, &.{});
    }

    fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
        const m = self(ptr);
        const slot = try m.find(s);
        if (pos != m.state.streams[slot].pos) return error.LingPosition;
        return m.answer(try m.draw(s, m.logits(slot), pos, mask));
    }

    fn writeSampleRow(m: *Metal, row: usize, sample: lanes.Sampling, pos: u64) void {
        const ru = lanes.gpu_rule.rule(sample);
        const seeds = m.scratch.sample_seeds.slice(u32, (row + 1) * 2);
        const positions = m.scratch.sample_pos.slice(u32, row + 1);
        const cfgs = m.scratch.sample_cfg.slice(f32, (row + 1) * 4);
        const caps = m.scratch.sample_kcap.slice(u32, row + 1);
        seeds[2 * row ..][0..2].* = ru.seedHalves();
        positions[row] = @intCast(pos);
        cfgs[4 * row ..][0..4].* = ru.cfg();
        caps[row] = ru.top_k;
    }

    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = self(ptr);
        const slot = try m.find(s);
        if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.LingPosition;
        const token = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        const is_greedy = if (s.sampling) |sample| sample.temperature <= 0 else true;
        if (!is_greedy and m.k.sample_full != null) {
            m.writeSampleRow(0, s.sampling.?, pos);
            try m.runModeSampled(&.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token}, .all, &.{.{ .first = 0, .count = 1 }}, 0);
            m.state.advance(slot, 1, true, 1);
            return m.answer(m.scratch.tokens.slice(u32, 1)[0]);
        }
        try m.run(&.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token});
        m.state.advance(slot, 1, true, 1);
        if (is_greedy) return m.answer(m.scratch.tokens.slice(u32, 1)[0]);
        m.storeLast(slot, 0);
        return m.answer(try m.draw(s, m.logits(slot), pos, &.{}));
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        const m = self(ptr);
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.LingStaleDraw;
        return value.token;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = self(ptr);
        if (windows.len != out.len or windows.len > m.slots.len) return error.LingWindow;
        var segments: [8]round.Segment = undefined;
        var ids: [max_gpu_rows]u32 = undefined;
        var total: usize = 0;
        for (windows, out, 0..) |w, o, i| {
            const n = w.rows();
            if (n > window or total + n > m.batch_rows or w.parents != null or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n) return error.LingWindow;
            const slot = try m.find(w.stream);
            if (w.held > m.slots[slot].held_count) return error.LingWindow;
            for (segments[0..i]) |s| if (s.slot == slot) return error.LingWindow;
            for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.LingPosition;
            segments[i] = .{ .slot = slot, .rows = @intCast(n), .commit = false };
            ids[total] = w.pending;
            if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            m.slots[slot].start = m.state.streams[slot].pos;
            m.slots[slot].first = total;
            m.slots[slot].verified = n;
            total += n;
        }
        var spans: [8]round.SampleSpan = undefined;
        var n_spans: usize = 0;
        if (m.k.sample_full != null) {
            for (windows, segments[0..windows.len]) |w, seg| {
                const is_sampled = if (w.stream.sampling) |sample| sample.temperature > 0 else false;
                if (is_sampled and w.masks.len == 0) {
                    const first_r = m.slots[seg.slot].first;
                    const n = w.rows();
                    for (0..n) |r| m.writeSampleRow(first_r + r, w.stream.sampling.?, w.positions[r]);
                    spans[n_spans] = .{ .first = @intCast(first_r), .count = @intCast(n) };
                    n_spans += 1;
                }
            }
        }
        try m.runModeSampled(segments[0..windows.len], ids[0..total], .all, spans[0..n_spans], 0);
        if (m.hasMtp()) {
            const H = m.graph.c.hidden;
            const xin_all = m.scratch.xin.slice(u16, total * H);
            for (segments[0..windows.len]) |seg| {
                const first_r = m.slots[seg.slot].first;
                const vn = m.slots[seg.slot].verified;
                @memcpy(m.verifyHidden(seg.slot)[0 .. vn * H], xin_all[first_r * H ..][0 .. vn * H]);
            }
        }
        const vocab = m.graph.c.vocab;
        const all = m.scratch.logits.slice(u16, total * vocab);
        const gpu_toks = m.scratch.tokens.slice(u32, total);
        const words = (vocab + 31) / 32;
        for (windows, out, segments[0..windows.len]) |w, o, segment| {
            if (w.held > 0) @memcpy(o.drafts[0..w.held], m.slots[segment.slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            const is_greedy = if (w.stream.sampling) |sample| sample.temperature <= 0 else true;
            const gpu_ok = (w.masks.len == 0) and (is_greedy or m.k.sample_full != null);
            for (o.sampled, 0..) |*sampled, r| {
                const row = m.slots[segment.slot].first + r;
                if (gpu_ok) {
                    sampled.* = gpu_toks[row];
                } else {
                    const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                    sampled.* = try m.draw(w.stream, all[row * vocab ..][0..vocab], w.positions[r], mask);
                    if (r < o.drafts.len and sampled.* != o.drafts[r]) {
                        @memset(o.sampled[r + 1 ..], 0);
                        break;
                    }
                }
            }
            windowPosition(&m.state, segment.slot, m.slots[segment.slot], @intCast(o.sampled.len));
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const m = self(ptr);
        if (windows.len != paths.len) return error.LingWindow;
        for (windows, paths) |w, path| {
            const slot = try m.find(w.stream);
            if (path.len == 0 or path.len > w.rows() or m.slots[slot].verified != w.rows()) return error.LingWindow;
            for (path, 0..) |p, i| if (p != i) return error.LingTreeUnsupported;
        }
        for (windows, paths) |w, path| {
            const slot = try m.find(w.stream);
            windowPosition(&m.state, slot, m.slots[slot], @intCast(path.len));
            m.slots[slot].verified = 0;
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const m = self(ptr);
        if (!m.hasMtp()) {
            for (requests) |r| if (r.depth != 0) return error.LingNoDraftHead;
            return;
        }
        if (requests.len == 0) return;
        if (!m.healthy.load(.acquire)) return error.LingEngineFailed;

        const H = m.graph.c.hidden;
        const hbuf = m.mtp_hbuf.slice(u16, @as(usize, m.batch_rows) * H);
        var absorb_ids: [max_gpu_rows]u32 = undefined;
        var absorb_slots: [max_gpu_rows]u32 = undefined;
        var absorb_pos: [max_gpu_rows]u32 = undefined;
        var out_rows: [8]u32 = undefined;
        var out_slots: [8]u32 = undefined;
        var out_depths: [8]u32 = undefined;
        var out_next_pos: [8]u32 = undefined;
        var total_absorb: usize = 0;
        var out_n: usize = 0;
        var max_depth: u32 = 0;

        for (requests) |req| {
            const slot = try m.find(req.stream);
            if (req.lanes != null or req.early) return error.LingTreeUnsupported;
            const req_depth: u32 = @min(req.depth, window - 1);
            if (req.rows == null) {
                const tok0: u32 = if (req.first) |fd| switch (fd) {
                    .value => |v| v,
                    .handle => |h| try read(ptr, h),
                } else if (req.follow.len > 0) req.follow[0] else return error.LingWindow;
                if (req.start == 0 or total_absorb + 1 > m.batch_rows) return error.LingPosition;
                const p0: u32 = @intCast(req.start - 1);
                absorb_ids[total_absorb] = tok0;
                absorb_slots[total_absorb] = slot;
                absorb_pos[total_absorb] = p0;
                @memcpy(hbuf[total_absorb * H ..][0..H], m.lastHidden(slot));
                const last_idx: u32 = @intCast(total_absorb);
                total_absorb += 1;
                m.state.streams[slot].mtp_pos = p0 + 1;
                if (req_depth > 0) {
                    out_rows[out_n] = last_idx;
                    out_slots[out_n] = slot;
                    out_depths[out_n] = req_depth;
                    out_next_pos[out_n] = p0 + 1;
                    out_n += 1;
                    if (req_depth > max_depth) max_depth = req_depth;
                } else {
                    m.slots[slot].held_count = 0;
                }
            } else {
                const rows = req.rows.?;
                if (rows.len == 0 or rows.len != req.follow.len or total_absorb + rows.len > m.batch_rows) return error.LingWindow;
                const vh = m.verifyHidden(slot);
                for (rows, req.follow, 0..) |r, tok, i| {
                    if (r >= window) return error.LingWindow;
                    const p: u32 = @intCast(req.start + i);
                    absorb_ids[total_absorb] = tok;
                    absorb_slots[total_absorb] = slot;
                    absorb_pos[total_absorb] = p;
                    @memcpy(hbuf[total_absorb * H ..][0..H], vh[@as(usize, r) * H ..][0..H]);
                    total_absorb += 1;
                }
                const last_idx: u32 = @intCast(total_absorb - 1);
                const next_p: u32 = @intCast(req.start + rows.len);
                m.state.streams[slot].mtp_pos = next_p;
                if (req_depth > 0) {
                    out_rows[out_n] = last_idx;
                    out_slots[out_n] = slot;
                    out_depths[out_n] = req_depth;
                    out_next_pos[out_n] = next_p;
                    out_n += 1;
                    if (req_depth > max_depth) max_depth = req_depth;
                } else {
                    m.slots[slot].held_count = 0;
                }
            }
        }

        if (total_absorb == 0) return;

        @memcpy(m.scratch.ids.slice(u32, total_absorb), absorb_ids[0..total_absorb]);
        var vis_arr: [8]round.SlotVision = undefined;
        const visions = m.slotVisions(&vis_arr);
        var row_cursor: u32 = 0;
        const absorb_off = row_cursor;
        try m.scratch.writeMlaRowsWithVision(&m.state, row_cursor, absorb_slots[0..total_absorb], absorb_pos[0..total_absorb], visions);
        row_cursor += @intCast(total_absorb);

        var step_offs: [window]u32 = undefined;
        var j_prep: u32 = 1;
        while (j_prep < max_depth) : (j_prep += 1) {
            var step_pos: [8]u32 = undefined;
            for (0..out_n) |oi| {
                if (j_prep < out_depths[oi]) {
                    step_pos[oi] = out_next_pos[oi] + (j_prep - 1);
                } else {
                    step_pos[oi] = @min(out_next_pos[oi], m.state.limits.max_ctx - 1);
                }
            }
            step_offs[j_prep] = row_cursor;
            try m.scratch.writeMlaRowsWithVision(&m.state, row_cursor, out_slots[0..out_n], step_pos[0..out_n], visions);
            row_cursor += @intCast(out_n);
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const mrow_sz = @sizeOf(@import("native_kernels.zig").MlaRow);
        const ang_sz = @as(usize, m.graph.c.rope_dim) * 4;
        const ping_stride = @as(usize, m.slots.len) * H * 2;

        round.encodeMtpStep(
            m.k,
            m.graph,
            &m.scratch,
            &m.state,
            e,
            m.scratch.ref("ids"),
            .{ .buf = m.mtp_hbuf },
            m.scratch.ref("mrows").at(@as(usize, absorb_off) * mrow_sz),
            m.scratch.ref("angles").at(@as(usize, absorb_off) * ang_sz),
            @intCast(total_absorb),
            @intCast(requests.len),
            out_rows[0..out_n],
            .{ .buf = m.mtp_hping, .off = 0 },
            m.scratch.ref("tokens"),
        );

        const all_out = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var j: u32 = 1;
        while (j < max_depth) : (j += 1) {
            const in_ping = ((j - 1) & 1) * ping_stride;
            const out_ping = (j & 1) * ping_stride;
            round.encodeMtpStep(
                m.k,
                m.graph,
                &m.scratch,
                &m.state,
                e,
                m.scratch.ref("tokens").at(@as(usize, j - 1) * out_n * 4),
                .{ .buf = m.mtp_hping, .off = in_ping },
                m.scratch.ref("mrows").at(@as(usize, step_offs[j]) * mrow_sz),
                m.scratch.ref("angles").at(@as(usize, step_offs[j]) * ang_sz),
                @intCast(out_n),
                @intCast(out_n),
                all_out[0..out_n],
                .{ .buf = m.mtp_hping, .off = out_ping },
                m.scratch.ref("tokens").at(@as(usize, j) * out_n * 4),
            );
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.LingGpuFailed;
        }
        if (max_depth > 0) {
            const toks = m.scratch.tokens.slice(u32, @as(usize, max_depth) * out_n);
            for (0..out_n) |oi| {
                const sl = &m.slots[out_slots[oi]];
                const d = out_depths[oi];
                for (0..d) |step_i| sl.held[step_i] = toks[step_i * out_n + oi];
                sl.held_count = d;
            }
        }
    }

    fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const m = self(ptr);
        if (out.len == 0) return;
        const slot = try m.find(s);
        if (out.len > m.slots[slot].held_count) return error.LingWindow;
        @memcpy(out, m.slots[slot].held[0..out.len]);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = self(ptr);
        const slot = m.find(s) catch return;
        if (m.vision_hook) |vh| vh.release(vh.ctx, slot);
        m.state.reset(slot);
        const saved_taps = m.slots[slot].taps;
        m.slots[slot] = .{ .taps = saved_taps, .taps_end = 0 };
    }
};

fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

fn windowPosition(state: *State, slot: u32, record: Slot, kept: u32) void {
    state.streams[slot].pos = record.start;
    state.advance(slot, @intCast(record.verified), false, kept);
}
