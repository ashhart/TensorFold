//! Ling-3.1/3.2 resident Metal backend for TensorFold's lane core (`lanes.backend.Backend`).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const Graph = @import("native_graph.zig").Graph;
const State = @import("native_state.zig").State;
const round = @import("native_round.zig");
const Kernels = @import("native_kernels.zig").Kernels;
const run_ops = @import("native_backend_run.zig");
const lane_ops = @import("native_backend_ops.zig");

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
    if (@import("sys").environment.read(?u32, "TF_LING_PREFILL_ROWS", null) catch null) |v| {
        const aligned = (v +| 31) / 32 * 32;
        return std.math.clamp(aligned, 64, max_gpu_rows);
    }
    return gpu_rows;
}

pub fn logSteps() bool {
    return @import("sys").environment.read(bool, "TF_LING_LOG_STEPS", false) catch false;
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
        // Dedicated plain queue so keepalive probes neither block compute nor double-count residency sets.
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

    pub const enableTaps = run_ops.enableTaps;
    pub const enableTapsWithReach = run_ops.enableTapsWithReach;
    pub const tapRow = run_ops.tapRow;
    pub const copyCapturedTaps = run_ops.copyCapturedTaps;
    pub const runMtpPrefillAbsorb = run_ops.runMtpPrefillAbsorb;
    pub const acquire = run_ops.acquire;
    pub const runMode = run_ops.runMode;
    pub const runModeSampled = run_ops.runModeSampled;
    pub const run = run_ops.run;
    pub const draw = lane_ops.draw;
    pub const answer = lane_ops.answer;
    pub const writeSampleRow = lane_ops.writeSampleRow;

    pub fn backend(m: *Metal) be.Backend {
        return .{
            .ptr = m,
            .chunk_invariant = true,
            .vtable = &.{
                .prefill = lane_ops.prefill,
                .prefill_step = lane_ops.step,
                .reports_fill = true,
                .prepare_features = run_ops.prepareFeatures,
                .features = run_ops.features,
                .first = lane_ops.first,
                .first_masked = lane_ops.firstMasked,
                .queue = lane_ops.queueOne,
                .read = lane_ops.read,
                .verify = lane_ops.verify,
                .keep = lane_ops.keep,
                .draft = lane_ops.draft,
                .held = lane_ops.held,
                .release = lane_ops.release,
            },
        };
    }

    pub fn self(ptr: *anyopaque) *Metal {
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

    pub fn storeLast(m: *Metal, slot: u32, row: usize) void {
        const v = m.graph.c.vocab;
        @memcpy(m.logits(slot), m.scratch.logits.slice(u16, (row + 1) * v)[row * v ..]);
    }
};

pub const self = Metal.self;
