//! NemoChonk resident Metal backend implementing `lanes.backend.Backend` with concurrent Metal 4 compute encoding
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const Graph = @import("graph.zig").Graph;
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const Kernels = @import("kernels.zig").Kernels;
const kernels = @import("kernels.zig");
const prefill_mod = @import("backend_prefill.zig");
const tree_mod = @import("backend_tree.zig");
const costs = @import("backend_costs.zig");
const taps_mod = @import("taps.zig");
const backend_taps = @import("backend_taps.zig");
const vision = @import("vision.zig");
const draw32 = @import("draw32.zig");

pub const gpu_rows: usize = 6144;
pub fn prefillRows(c: *const @import("config.zig").Config) u32 {
    return prefillRowsEx(c, false);
}

pub fn prefillRowsEx(c: *const @import("config.zig").Config, has_exl3: bool) u32 {
    if (comptime builtin.os.tag == .macos) {
        if (has_exl3 and c.hidden >= 4096) {
            var ram: u64 = 0;
            var rlen: usize = @sizeOf(u64);
            if (std.c.sysctlbyname("hw.memsize", &ram, &rlen, null, 0) == 0 and ram >= 384 * 1024 * 1024 * 1024) {
                return 6144;
            }
        }
    }
    return 2048;
}
pub const window: u32 = 16;

const PendingDraft = struct {
    cb: mtl.CommandBuffer,
    slot: u32,
    depth: u32,
    alt_count: u32 = 0,
    seq: u64,
    retained: bool,
};

pub const Slot = struct {
    stream: ?*lanes.Stream = null,
    first: usize = 0,
    verified: usize = 0,
    start: u32 = 0,
    mtp_pos: u32 = 0,
    held_count: u32 = 0,
    held: [16]u32 = @splat(0),
    held_parents: [16]i32 = @splat(-1),
    held_is_tree: bool = false,
    tree_verified: bool = false,
    /// GPU argmax of last target row (valid when no grammar mask & greedy).
    last_argmax: u32 = 0,
    vis: vision.SlotState = .{},
};

pub const Metal = struct {
    a: std.mem.Allocator,
    graph: *Graph,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const Kernels,
    state: State,
    scratch: round.Scratch,
    slots: []Slot,
    use_mtp: bool,
    sioq_tree_mtp: bool = false,
    /// Per-slot last FP32 logits [slots, vocab] f32.
    last: mtl.Buffer,
    /// Per-slot saved prompt-end target h_final [slots, H] bf16 (for initial MTP sync).
    slot_h_last: mtl.Buffer,
    /// Per-slot saved verify target h_final [slots, window, H] bf16 (for MTP sync after verify/keep).
    slot_verify_h: mtl.Buffer,
    vis_scratch: ?vision.VisScratch = null,
    vis_image_tokens: u32 = 0,
    resident: ?mtl.ResidencySet,
    draft_ev: mtl.Event,
    draft_seq: u64 = 0,
    pending_draft: ?PendingDraft = null,
    pending_commit: ?tree_mod.PendingCommit = null,
    taps: ?backend_taps.TapStore = null,
    raw_tap_readout: bool = false,
    on_release: ?struct { ctx: *anyopaque, func: *const fn (*anyopaque, *lanes.Stream) void } = null,
    on_restore: ?struct { ctx: *anyopaque, func: *const fn (*anyopaque, *lanes.Stream, *const @import("snapshot.zig").Snap) anyerror!void } = null,
    values: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),

    pub fn init(
        a: std.mem.Allocator,
        graph: *Graph,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const Kernels,
        streams: u32,
        capacity: u32,
        use_mtp: bool,
        source_buffers: []const mtl.Buffer,
    ) !*Metal {
        return initWith(a, graph, device, queue, k, streams, capacity, use_mtp, source_buffers, 0);
    }

    pub fn initWith(
        a: std.mem.Allocator,
        graph: *Graph,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const Kernels,
        streams: u32,
        capacity: u32,
        use_mtp: bool,
        source_buffers: []const mtl.Buffer,
        vis_image_tokens: u32,
    ) !*Metal {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidNemochonkCapacity;
        if (graph.model.has_exl3 and !k.exl3.hasNax()) return error.Exl3RequiresMetal4Nax;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const c = graph.c;
        const mtp_on = use_mtp and graph.model.mtp != null;
        var state = try State.init(a, device, c, .{
            .slots = streams,
            .log_rows = window,
            .max_ctx = capacity,
        }, mtp_on);
        errdefer state.deinit();
        var scratch = try round.Scratch.initEx(device, &c, prefillRowsEx(&c, graph.model.has_exl3), capacity, graph.model.has_exl3);
        errdefer scratch.deinit();
        if (graph.model.has_sioq) {
            try scratch.initSioq(device, &c, graph.model.sioq_max_k, graph.model.sioq_max_n);
        }
        const slots = try a.alloc(Slot, streams);
        errdefer a.free(slots);
        @memset(slots, .{});

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const last = try device.buffer(@as(usize, streams) * c.vocab * 4, opts);
        errdefer last.deinit();
        const slot_h_last = try device.buffer(@as(usize, streams) * c.hidden * 2, opts);
        errdefer slot_h_last.deinit();
        const slot_verify_h = try device.buffer(@as(usize, streams) * window * c.hidden * 2, opts);
        errdefer slot_verify_h.deinit();
        const values = try a.alloc(f32, c.vocab);
        errdefer a.free(values);

        var vis_scratch = try prefill_mod.initVisionSlots(device, &c, graph.model.vision != null, vis_image_tokens, slots);
        errdefer prefill_mod.deinitVisionSlots(a, &vis_scratch, slots);

        var buffers: std.ArrayList(mtl.Buffer) = .empty;
        defer buffers.deinit(a);
        try buffers.appendSlice(a, source_buffers);
        try graph.buffers(&buffers, a);
        try state.buffers(&buffers, a);
        try scratch.buffers(&buffers, a);
        try buffers.append(a, last);
        try buffers.append(a, slot_h_last);
        try buffers.append(a, slot_verify_h);
        try prefill_mod.appendVisionBuffers(a, &buffers, if (vis_scratch) |*vs| vs else null, slots);

        const draft_ev = try device.event();
        errdefer draft_ev.deinit();
        const resident = device.residencySet(buffers.items.len) catch null;
        errdefer if (resident) |r| r.deinit();
        if (resident) |r| {
            for (buffers.items) |b| r.add(b);
            r.commit();
            r.requestResidency();
            queue.addResidencySet(r);
        }

        m.* = .{
            .a = a,
            .graph = graph,
            .device = device,
            .queue = queue,
            .k = k,
            .state = state,
            .scratch = scratch,
            .slots = slots,
            .use_mtp = mtp_on,
            .last = last,
            .slot_h_last = slot_h_last,
            .slot_verify_h = slot_verify_h,
            .vis_scratch = vis_scratch,
            .vis_image_tokens = if (vis_scratch != null) vis_image_tokens else 0,
            .resident = resident,
            .draft_ev = draft_ev,
            .values = values,
        };
        return m;
    }

    pub fn flushLinearCommit(m: *Metal, slot: u32) !void {
        try prefill_mod.flushKept(m, slot);
    }

    pub fn flushPendingCommit(m: *Metal) !void {
        const pc = m.pending_commit orelse return;
        m.pending_commit = null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        forward.encodeTreeCommit(&m.graph.model, m.k, &m.state, &m.scratch, enc, pc.slot, pc.prefix_len, pc.accepted_node, pc.n_accept);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
    }

    pub fn finishPendingDraft(m: *Metal) !void {
        const pd = m.pending_draft orelse return;
        m.pending_draft = null;
        defer if (pd.retained) mtl.objc.release(pd.cb.id);
        pd.cb.wait();
        if (pd.cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
        if (pd.depth > 0) {
            const drafted = m.scratch.ids.slice(u32, pd.depth + 1)[1 .. pd.depth + 1];
            @memcpy(m.slots[pd.slot].held[0..pd.depth], drafted);
        }
    }

    pub fn deinit(m: *Metal) void {
        m.finishPendingDraft() catch {};
        m.flushPendingCommit() catch {};
        if (m.taps) |*ts| ts.deinit(m.queue);
        m.draft_ev.deinit();
        if (m.resident) |r| {
            m.queue.removeResidencySet(r);
            r.deinit();
        }
        prefill_mod.deinitVisionSlots(m.a, &m.vis_scratch, m.slots);
        m.slot_verify_h.deinit();
        m.slot_h_last.deinit();
        m.last.deinit();
        m.state.deinit();
        m.scratch.deinit();
        m.a.free(m.values);
        m.a.free(m.slots);
        m.a.destroy(m);
    }

    pub fn sharedBatchRows(logits_rows_max: u32) u32 {
        return @min(logits_rows_max, @as(u32, @intCast(window)));
    }

    pub fn activeSlots(slots: []const Slot) u32 {
        var n: u32 = 0;
        for (slots) |slot| if (slot.stream != null) {
            n += 1;
        };
        return n;
    }

    const bsioq = @import("backend_sioq.zig");

    pub fn modelFactsFull(hidden: u32, streams: u32, logits_rows_max: u32, use_mtp: bool, is_sioq: bool, sioq_tree_mtp: bool) lanes.Model {
        return bsioq.modelFactsFull(window, sharedBatchRows(logits_rows_max), hidden, streams, use_mtp, is_sioq, sioq_tree_mtp, &costs.flash_window_costs, &costs.flash_lane_costs, &costs.mtp_window_costs, &costs.mtp_lane_costs, &costs.mtp_prior);
    }

    pub fn modelFacts(hidden: u32, streams: u32, logits_rows_max: u32, use_mtp: bool) lanes.Model {
        return modelFactsEx(hidden, streams, logits_rows_max, use_mtp, false);
    }

    pub fn modelFactsEx(hidden: u32, streams: u32, logits_rows_max: u32, use_mtp: bool, has_exl3: bool) lanes.Model {
        const is_large = (hidden >= 4096);
        const is_flash_exl3 = is_large and has_exl3;
        const batch_rows = sharedBatchRows(logits_rows_max);
        if (use_mtp) {
            return .{
                .exact_width = window,
                .hidden_rows = true,
                .batch_rows = batch_rows,
                .max_streams = streams,
                .streams_exact = true,
                .copy_drafts = true,
                .root_copies = true,
                .context_copies = true,
                .copy_match = 6,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .plain_guard = false,
                .head_trees = false,
                .shared_trees = false,
                .drafts = 15,
                .mtp_step_ms = if (is_flash_exl3) 1.28 else if (is_large) 1.05 else 0.58,
                .window_costs = if (is_flash_exl3) &costs.flash_exl3_window_costs else if (is_large) &costs.flash_window_costs else &costs.mtp_window_costs,
                .lane_costs = if (is_flash_exl3) &costs.flash_exl3_lane_costs else if (is_large) &costs.flash_lane_costs else &costs.mtp_lane_costs,
                .draft_prior = &costs.mtp_prior,
            };
        }
        return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = batch_rows,
            .max_streams = streams,
            .streams_exact = true,
            .shared_trees = false,
            .copy_drafts = true,
            .root_copies = true,
        };
    }

    pub fn facts(m: *const Metal) lanes.Model {
        if (m.graph.model.has_sioq) return modelFactsFull(m.graph.c.hidden, @intCast(m.slots.len), m.scratch.logits_rows_max, m.use_mtp, true, m.sioq_tree_mtp);
        return modelFactsEx(m.graph.c.hidden, @intCast(m.slots.len), m.scratch.logits_rows_max, m.use_mtp, m.graph.model.has_exl3);
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill_mod.prefill,
        .prefill_step = prefill_mod.step,
        .cancel_prefill = prefill_mod.cancelPrefill,
        .prepare_features = backend_taps.prepareFeatures,
        .features = backend_taps.features,
        .prefill_features = backend_taps.prefillFeatures,
        .prompt_held = backend_taps.promptHeld,
        .reports_fill = true,
        .first = prefill_mod.first,
        .first_masked = prefill_mod.firstMasked,
        .queue = prefill_mod.queueOne,
        .read = prefill_mod.read,
        .verify = verify,
        .keep = prefill_mod.keep,
        .draft = tree_mod.draft,
        .tree = tree_mod.treeFn,
        .held = prefill_mod.held,
        .release = prefill_mod.release,
    };

    pub fn backend(m: *Metal) be.Backend {
        return .{
            .ptr = m,
            .chunk_invariant = true,
            .keep_full_lone = true,
            .vtable = &vtable,
        };
    }

    pub fn tapCtx(m: *const Metal) ?taps_mod.TapCtx {
        return if (m.taps) |*ts| ts.encodeCtx(m.k.lbf11.tap, m.k.lbf11.tap_readout, m.raw_tap_readout) else null;
    }

    pub fn fromPtr(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn find(m: *Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownNemochonkStream;
    }

    pub fn logits(m: *Metal, slot: u32) []f32 {
        const v = m.graph.c.vocab;
        return m.last.slice(f32, m.slots.len * v)[@as(usize, slot) * v ..][0..v];
    }

    pub fn hLastBytes(m: *Metal, slot: u32) []u8 {
        const row_bytes: usize = @as(usize, m.graph.c.hidden) * 2;
        return m.slot_h_last.slice(u8, m.slots.len * row_bytes)[@as(usize, slot) * row_bytes ..][0..row_bytes];
    }

    pub fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
        if (!m.healthy.load(.acquire)) return error.NemochonkEngineFailed;
        if (s.prompt_len > m.state.limits.max_ctx) return error.ContextFull;
        for (m.slots, 0..) |*slot, i| {
            if (slot.stream == null) {
                const idx: u32 = @intCast(i);
                m.state.reset(idx);
                if (m.taps) |*ts| ts.clearSlot(idx);
                prefill_mod.resetSlot(slot, s);
                errdefer prefill_mod.resetSlot(slot, null);
                if (s.reuse.saved) |ptr| {
                    const snap: *const @import("snapshot.zig").Snap = @ptrCast(@alignCast(ptr));
                    const df2_ok = if (m.on_restore) |cb| blk: {
                        if (cb.func(cb.ctx, s, snap)) |_| break :blk true else |_| break :blk false;
                    } else true;
                    if (df2_ok) {
                        if (@import("snapshot.zig").restore(&m.state, idx, snap, m.hLastBytes(idx), m.logits(idx))) {
                            slot.last_argmax = snap.last_argmax;
                            slot.mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
                            slot.held_count = 0;
                        } else |_| {
                            if (m.on_release) |cb| cb.func(cb.ctx, s);
                            m.state.reset(idx);
                            s.reuse_failed = true;
                        }
                    } else {
                        s.reuse_failed = true;
                    }
                }
                s.cached = m.state.streams[idx].pos;
                s.fill_at.store(m.state.streams[idx].pos, .release);
                return idx;
            }
        }
        return error.NoFreeNemochonkSlot;
    }

    pub fn runTargetDraw(
        m: *Metal,
        segments: []const round.Segment,
        ids: []const u32,
        logits_rows: u32,
        logits_only_argmax: bool,
        sample_args: kernels.Lbf11SampleArgs,
        draw_plan: ?*const draw32.Plan,
    ) !void {
        try m.finishPendingDraft();
        try m.flushPendingCommit();
        for (ids) |id| if (id >= m.graph.c.vocab) return error.NemochonkTokenOutOfRange;
        try m.scratch.load(&m.state, segments, ids);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{
            .logits_rows = logits_rows,
            .logits_only_argmax = logits_only_argmax,
            .sample_args = sample_args,
            .skip_argmax = (draw_plan != null),
            .taps = m.tapCtx(),
        });
        if (draw_plan) |plan| {
            draw32.encodeMaskAndDraw(
                m.k,
                enc,
                m.scratch.ref("logits"),
                m.scratch.ref("grammar_bits"),
                m.scratch.ref("argmax_part"),
                m.scratch.ref("tokens"),
                plan,
                m.graph.c.vocab,
            );
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
    }

    pub fn runTarget(m: *Metal, segments: []const round.Segment, ids: []const u32, logits_rows: u32) !void {
        return m.runTargetDraw(segments, ids, logits_rows, false, .{}, null);
    }

    pub fn storeLast(m: *Metal, slot: u32, row: usize) void {
        const v = m.graph.c.vocab;
        @memcpy(m.logits(slot), m.scratch.logits.slice(f32, (row + 1) * v)[row * v ..][0..v]);
        m.slots[slot].last_argmax = m.scratch.tokens.slice(u32, row + 1)[row];
    }

    pub fn answer(m: *Metal, token: u32) !u64 {
        m.next = try std.math.add(u64, m.next, 1);
        m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
        return m.next;
    }

    pub fn readHandle(m: *Metal, handle: u64) !u32 {
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.NemochonkStaleDraw;
        return value.token;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = fromPtr(ptr);
        if (windows.len != out.len or windows.len > m.slots.len) return error.NemochonkWindow;
        if (windows.len == 1 and windows[0].rows() <= window) return tree_mod.verifyTree(m, windows[0], out[0]);
        const tree_idx = try prefill_mod.findTreeWindow(windows);
        var segments: [8]round.Segment = undefined;
        var lin_wins: [8]be.Window = undefined;
        var lin_out: [8]be.Verified = undefined;
        var seen: [8]u32 = undefined;
        var n_lin: usize = 0;
        var ids: [gpu_rows]u32 = undefined;
        var total: usize = 0;
        const pipelined = blk: {
            const pd = m.pending_draft orelse break :blk false;
            if (windows.len != 1 or windows[0].tokens.len != 0 or windows[0].held != pd.depth or pd.depth == 0) break :blk false;
            const sl = m.find(windows[0].stream) catch break :blk false;
            break :blk sl == pd.slot;
        };
        if (!pipelined) try m.finishPendingDraft();
        for (windows, out, 0..) |w, o, idx| {
            const slot = try m.find(w.stream);
            for (seen[0..idx]) |s| if (s == slot) return error.NemochonkWindow;
            seen[idx] = slot;
            const n = w.rows();
            if (tree_idx != null and idx == tree_idx.?) {
                if (n == 0 or n > window or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n) return error.NemochonkWindow;
                continue;
            }
            if (n > window or total + n > gpu_rows or total + n > m.scratch.logits_rows_max or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n)
                return error.NemochonkWindow;
            if (w.held > m.slots[slot].held_count) return error.NemochonkWindow;
            for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.NemochonkPosition;
            segments[n_lin] = .{ .slot = slot, .rows = @intCast(n), .commit = false };
            lin_wins[n_lin] = w;
            lin_out[n_lin] = o;
            n_lin += 1;
            ids[total] = w.pending;
            if (!pipelined and w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            m.slots[slot].start = m.state.streams[slot].pos;
            m.slots[slot].first = total;
            m.slots[slot].verified = n;
            m.slots[slot].tree_verified = false;
            m.slots[slot].held_is_tree = false;
            total += n;
        }
        if (n_lin > 0) {
            const vocab = m.graph.c.vocab;
            const words = draw32.maskWords(vocab);
            const lw = lin_wins[0..n_lin];
            const lo = lin_out[0..n_lin];
            var gpu_done = false;
            if (pipelined) {
                const pd = m.pending_draft.?;
                m.pending_draft = null;
                defer if (pd.retained) mtl.objc.release(pd.cb.id);
                if (ids[0] >= vocab) return error.NemochonkTokenOutOfRange;
                m.scratch.ids.slice(u32, 1)[0] = ids[0];
                _ = try m.scratch.loadMeta(&m.state, segments[0..1]);
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = m.queue.commandBufferUnretained();
                cb.waitForEvent(m.draft_ev, pd.seq);
                const enc = cb.compute(.concurrent);
                const argmax_only = draw32.isGreedy(lw[0].stream.sampling) and lw[0].masks.len == 0 and lo[0].rows.len == 0;
                forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{ .logits_rows = @intCast(total), .logits_only_argmax = argmax_only });
                enc.end();
                cb.commit();
                cb.wait();
                if (pd.cb.failure() != null or cb.failure() != null) {
                    m.healthy.store(false, .release);
                    return error.NemochonkGpuFailed;
                }
                @memcpy(m.slots[pd.slot].held[0..pd.depth], m.scratch.ids.slice(u32, pd.depth + 1)[1 .. pd.depth + 1]);
                gpu_done = argmax_only;
            } else if (draw32.allGreedyUnmasked(lw, lo, vocab)) {
                try m.runTargetDraw(segments[0..n_lin], ids[0..total], @intCast(total), true, .{}, null);
                gpu_done = true;
            } else if (draw32.canGpuDrawWindows(lw, lo)) {
                const plan = draw32.Plan.initWindows(lw, vocab, m.scratch.grammar_bits.slice(u32, total * words));
                try m.runTargetDraw(segments[0..n_lin], ids[0..total], @intCast(total), false, .{}, &plan);
                gpu_done = true;
            } else try m.runTarget(segments[0..n_lin], ids[0..total], @intCast(total));

            const H: usize = m.graph.c.hidden;
            const all_logits = if (gpu_done) &[_]f32{} else m.scratch.logits.slice(f32, total * vocab);
            const all_toks = m.scratch.tokens.slice(u32, total);
            const all_hf = m.scratch.h_final.slice(u8, total * H * 2);

            for (lw, lo, segments[0..n_lin]) |w, o, segment| {
                const sl = segment.slot;
                const rec = &m.slots[sl];
                if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
                if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
                if (gpu_done) {
                    @memcpy(o.sampled, all_toks[rec.first..][0..o.sampled.len]);
                } else {
                    for (o.sampled, 0..) |*sampled, r| {
                        const row = rec.first + r;
                        const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                        sampled.* = try prefill_mod.draw(m, w.stream, all_logits[row * vocab ..][0..vocab], all_toks[row], w.positions[r], mask);
                    }
                }
                if (m.taps) |*ts| ts.recordVerify(sl, rec.first, rec.start, @intCast(o.sampled.len));
                if (m.use_mtp) {
                    const n = o.sampled.len;
                    const dst_base = @as(usize, sl) * window * H * 2;
                    @memcpy(m.slot_verify_h.slice(u8, m.slots.len * window * H * 2)[dst_base .. dst_base + n * H * 2], all_hf[rec.first * H * 2 .. (rec.first + n) * H * 2]);
                }
                prefill_mod.windowPosition(&m.state, sl, rec.*, @intCast(o.sampled.len));
            }
        }
        if (tree_idx) |ti| try tree_mod.verifyTree(m, windows[ti], out[ti]);
    }
};
