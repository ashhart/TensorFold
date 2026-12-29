//! Resident Metal backend for Muse Glimmer 1.5 implementing `lanes.backend.Backend` with optional DFlash-2 drafting.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
const dflash2 = @import("dflash2.zig");
const dflash2_tree = @import("dflash2_tree.zig");
const backend_tree = @import("backend_tree.zig");
const vision = @import("vision.zig");
pub const snapshot = @import("snapshot.zig").WithKvCopy(mtl.kv_copy);
const exl3 = @import("exl3.zig");
const exl3_dflash = @import("exl3_dflash.zig");

pub const gpu_rows: u32 = 2048;
pub const window: u32 = 16;

pub const Slot = struct {
    stream: ?*lanes.Stream = null,
    first: usize = 0,
    verified: usize = 0,
    start: u32 = 0,
    last_argmax: u32 = 0,
    held_count: u32 = 0,
    held: [dflash2_tree.max_tree_drafts]u32 = @splat(0),
    held_parents: [dflash2_tree.max_tree_drafts]i32 = @splat(-1),
    held_depths: [dflash2_tree.max_tree_drafts]u8 = @splat(0),
    held_q: [dflash2_tree.max_tree_drafts]f32 = @splat(0),
    held_probs: [dflash2_tree.max_tree_drafts]f64 = @splat(0),
    has_tree_probs: bool = false,
    verified_parents: [dflash2_tree.max_width]i32 = @splat(-1),
    tree_verified: bool = false,
    logits_state: backend_tree.LogitsState = .{},
    calib: dflash2_tree.Calib = .{},
    vis_rows: ?mtl.Buffer = null,
    vis_spans: []forward.VisSpan = &.{},
    vis_encoded: bool = false,
};

pub const Metal = struct {
    a: std.mem.Allocator,
    model: *weights.Model,
    drafter: ?*dflash2.Drafter = null,
    vision: ?*vision.VisionTower = null,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    exl3_gpu: ?exl3.Gpu = null,
    state: State,
    scratch: round.Scratch,
    slots: []Slot,
    last: mtl.Buffer,
    resident: ?mtl.ResidencySet,
    values: []f32,
    pending_commit: ?backend_tree.PendingCommit = null,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),
    /// IORegistry GPU core count (0 when unknown) that sizes each target pass's command buffers.
    gpu_cores: u32 = 0,

    pub fn init(
        a: std.mem.Allocator,
        model: *weights.Model,
        drafter: ?*dflash2.Drafter,
        vision_tower: ?*vision.VisionTower,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        streams: u32,
        capacity: u32,
        source_buffers: []const mtl.Buffer,
    ) !*Metal {
        return initWithExl3(a, model, drafter, vision_tower, null, device, queue, k, streams, capacity, source_buffers);
    }

    pub fn initWithExl3(
        a: std.mem.Allocator,
        model: *weights.Model,
        drafter: ?*dflash2.Drafter,
        vision_tower: ?*vision.VisionTower,
        pre_exl3: ?exl3.Gpu,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        streams: u32,
        capacity: u32,
        source_buffers: []const mtl.Buffer,
    ) !*Metal {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidMuseGlimmerCapacity;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const c = model.c;
        const ring_size = State.ringSizeFor(c, gpu_rows);
        var state = try State.init(a, device, c, .{
            .slots = streams,
            .max_ctx = capacity,
            .ring_size = ring_size,
        });
        errdefer state.deinit();
        var scratch = try round.Scratch.initWithStride(device, &c, gpu_rows, model.lmHeadStride());
        errdefer scratch.deinit();
        var exl3_gpu: ?exl3.Gpu = pre_exl3;
        errdefer if (exl3_gpu) |*ex| ex.deinit();
        if (exl3_gpu == null and model.has_exl3) {
            const mats = try model.collectExl3(a);
            defer a.free(mats);
            exl3_gpu = try exl3.Gpu.initForModel(a, device, queue, mats);
        }
        const slots = try a.alloc(Slot, streams);
        errdefer a.free(slots);
        @memset(slots, .{});

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const last = try device.buffer(@as(usize, streams) * c.vocab * 4, opts);
        errdefer last.deinit();
        const values = try a.alloc(f32, c.vocab);
        errdefer a.free(values);

        var buffers: std.ArrayList(mtl.Buffer) = .empty;
        defer buffers.deinit(a);
        try buffers.appendSlice(a, source_buffers);
        try state.buffers(&buffers, a);
        try scratch.buffers(&buffers, a);
        try buffers.append(a, last);
        if (exl3_gpu) |*ex| try ex.appendBuffers(a, &buffers);
        if (drafter) |dr| try dr.buffers(&buffers, a);
        if (vision_tower) |vt| try vt.buffers(&buffers, a);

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
            .model = model,
            .drafter = drafter,
            .vision = vision_tower,
            .device = device,
            .queue = queue,
            .k = k,
            .exl3_gpu = exl3_gpu,
            .state = state,
            .scratch = scratch,
            .slots = slots,
            .last = last,
            .resident = resident,
            .values = values,
            .gpu_cores = device.gpuCores(),
        };
        return m;
    }

    fn clearSlotVision(m: *Metal, slot: u32) void {
        const sl = &m.slots[slot];
        if (sl.vis_rows) |b| {
            b.deinit();
            sl.vis_rows = null;
        }
        if (sl.vis_spans.len > 0) {
            m.a.free(sl.vis_spans);
            sl.vis_spans = &.{};
        }
        sl.vis_encoded = false;
    }

    pub fn deinit(m: *Metal) void {
        for (0..m.slots.len) |i| m.clearSlotVision(@intCast(i));
        if (m.resident) |r| {
            m.queue.removeResidencySet(r);
            r.deinit();
        }
        if (m.exl3_gpu) |*ex| ex.deinit();
        m.last.deinit();
        m.state.deinit();
        m.scratch.deinit();
        m.a.free(m.values);
        m.a.free(m.slots);
        m.a.destroy(m);
    }

    pub fn facts(m: *const Metal) lanes.Model {
        const block: ?u32 = if (m.drafter) |dr| dr.c.block_size else null;
        return dflash2.modelFacts(block, m.model.has_exl3, @intCast(m.slots.len), window, round.logits_rows_max);
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .cancel_prefill = cancelPrefill,
        .reports_fill = true,
        .first = first,
        .first_masked = firstMasked,
        .queue = queueOne,
        .read = read,
        .verify = verify,
        .keep = backend_tree.keepFn,
        .draft = backend_tree.draftFn,
        .probabilities = backend_tree.probabilitiesFn,
        .tree = backend_tree.treeFn,
        .held = heldFn,
        .release = release,
    };

    pub fn backend(m: *Metal) be.Backend {
        return .{
            .ptr = m,
            .chunk_invariant = true,
            .keep_full_lone = true,
            .vtable = &vtable,
        };
    }

    pub fn fromPtr(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn find(m: *Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownMuseGlimmerStream;
    }
    pub fn logits(m: *Metal, slot: u32) []f32 {
        const v = m.model.c.vocab;
        return m.last.slice(f32, m.slots.len * v)[@as(usize, slot) * v ..][0..v];
    }
    pub fn flushPendingCommit(m: *Metal) !void {
        try backend_tree.flushPendingCommit(m);
    }
    pub fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
        if (!m.healthy.load(.acquire)) return error.MuseGlimmerEngineFailed;
        if (s.prompt_len > m.state.limits.max_ctx) return error.ContextFull;
        for (m.slots, 0..) |*slot, i| {
            if (slot.stream == null) {
                const idx: u32 = @intCast(i);
                const df_grow = if (m.drafter) |dr| idx >= dr.allocated_slots else false;
                if (idx >= m.state.allocated_slots or df_grow) try backend_tree.flushPendingCommit(m);
                try m.state.ensureSlot(m.device, idx, m.resident);
                if (m.drafter) |dr| try dr.ensureSlot(m.device, idx, m.state.streams, m.resident);
                m.state.reset(idx);
                slot.* = .{ .stream = s };
                errdefer slot.* = .{};
                if (s.reuse.saved) |ptr| {
                    const snap: *const snapshot.Snap = @ptrCast(@alignCast(ptr));
                    try snapshot.restore(&m.state, m.drafter, idx, snap, m.logits(idx));
                    slot.last_argmax = snap.last_argmax;
                    slot.logits_state = .{ .pos = snap.at };
                    slot.held_count = 0;
                }
                s.cached = m.state.streams[idx].pos;
                s.fill_at.store(m.state.streams[idx].pos, .release);
                return idx;
            }
        }
        return error.NoFreeMuseGlimmerSlot;
    }

    pub fn runTarget(m: *Metal, segments: []const round.Segment, ids: []const u32, logits_rows: u32, vis: ?forward.VisOverride) !void {
        return m.runTargetOpts(segments, ids, logits_rows, vis, true);
    }

    pub fn runTargetOpts(m: *Metal, segments: []const round.Segment, ids: []const u32, logits_rows: u32, vis: ?forward.VisOverride, update_drafter: bool) !void {
        for (ids) |id| if (id >= m.model.c.vocab) return error.MuseGlimmerTokenOutOfRange;
        try m.scratch.load(&m.state, segments, ids);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const rname: []const u8 = if (m.scratch.rows == 1) "decode1" else if (m.scratch.rows <= 16) "verify16" else "prefill";
        m.queue.roundBegin(rname);
        defer m.queue.roundEnd();
        var seam = forward.Seam.open(m.queue, &m.model.c, m.scratch.rows, m.state.streams, segments, m.gpu_cores);
        backend_tree.encodePendingCommit(m, seam.enc);
        forward.encode(m.model, m.k, &m.state, &m.scratch, seam.enc, .{
            .logits_rows = logits_rows,
            .drafter = if (update_drafter) m.drafter else null,
            .vis = vis,
            .exl3_gpu = if (m.exl3_gpu) |*ex| ex else null,
            .seam = &seam,
        });
        if (!seam.finish()) {
            m.healthy.store(false, .release);
            return error.MuseGlimmerGpuFailed;
        }
    }

    fn encodeSlotVision(m: *Metal, slot: u32, s: *lanes.Stream, from_pos: u32) !void {
        const sl = &m.slots[slot];
        if (sl.vis_encoded or s.images.len == 0) return;
        const vt = m.vision orelse return error.VisionNotLoaded;

        var total_tokens: u32 = 0;
        var uncached_count: usize = 0;
        for (s.images) |img| {
            if (@as(usize, img.at) + img.tokens > s.prompt_len) return error.InvalidVisionGrid;
            if (img.at + img.tokens <= from_pos) continue;
            total_tokens += img.tokens;
            uncached_count += 1;
        }
        if (total_tokens == 0) {
            sl.vis_encoded = true;
            return;
        }
        const H: usize = m.model.c.hidden;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const rows_buf = try m.device.buffer(@as(usize, total_tokens) * H * 2, opts);
        errdefer rows_buf.deinit();
        const spans = try m.a.alloc(forward.VisSpan, uncached_count);
        errdefer m.a.free(spans);
        var row_cursor: u32 = 0;
        var sp_i: usize = 0;
        for (s.images) |img| {
            if (img.at + img.tokens <= from_pos) continue;
            const n_patches = img.gh * img.gw;
            const pool_factor: u32 = if (img.tokens * 4 == n_patches)
                1
            else if (img.tokens * 16 == n_patches)
                2
            else
                return error.InvalidVisionGrid;

            const got = try vt.encode(
                m.queue,
                m.k,
                img.pixels,
                img.gh,
                img.gw,
                pool_factor,
                .{ .buf = rows_buf, .off = @as(usize, row_cursor) * H * 2 },
            );
            if (got != img.tokens) return error.InvalidVisionGrid;
            spans[sp_i] = .{ .pos = img.at, .count = img.tokens, .src_row = row_cursor };
            sp_i += 1;
            row_cursor += img.tokens;
        }

        sl.vis_rows = rows_buf;
        sl.vis_spans = spans;
        sl.vis_encoded = true;
    }

    pub fn runDraft(m: *Metal, slot: u32, anchor_tok: u32, pos0: u32, out: []u32) !void {
        const dr = m.drafter orelse return error.NoDrafter;
        if (anchor_tok >= m.model.c.vocab) return error.MuseGlimmerTokenOutOfRange;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        m.queue.roundBegin("draft15");
        defer m.queue.roundEnd();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        backend_tree.encodePendingCommit(m, enc);
        dr.encodeDraft(
            m.k,
            if (m.exl3_gpu) |*ex| ex else null,
            enc,
            m.model.embed,
            m.model.lm_head,
            dr.c.out_mult, // the assistant's own scale, never the target's 0.196 and softcap 20
            dr.c.softcap,
            slot,
            anchor_tok,
            pos0,
        );
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.MuseGlimmerGpuFailed;
        }
        const n = @min(out.len, dr.c.block_size - 1);
        @memcpy(out[0..n], dr.sc.out_drafts.slice(u32, dr.c.block_size - 1)[0..n]);
    }

    pub fn storeLast(m: *Metal, slot: u32, row: usize) void {
        const v = m.model.c.vocab;
        const stride = m.scratch.logits_stride;
        @memcpy(m.logits(slot), m.scratch.logits.slice(f32, (row + 1) * stride)[row * stride ..][0..v]);
        m.slots[slot].last_argmax = m.scratch.tokens.slice(u32, row + 1)[row];
        m.slots[slot].logits_state = .{ .pos = m.state.streams[slot].pos };
    }

    fn answer(m: *Metal, token: u32) !u64 {
        m.next = try std.math.add(u64, m.next, 1);
        m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
        return m.next;
    }

    fn greedy(values: []const f32) u32 {
        var best: f32 = -std.math.inf(f32);
        var id: u32 = 0;
        for (values, 0..) |v, i| if (v > best) {
            best = v;
            id = @intCast(i);
        };
        return id;
    }

    pub fn draw(m: *Metal, s: *lanes.Stream, logits_f32: []const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
        if (backend_tree.isGreedySampling(s.sampling)) {
            if (mask.len == 0) return gpu_argmax orelse greedy(logits_f32);
            if (backend_tree.canSingleGpuDraw(m.model.c.vocab, s.sampling, true))
                return backend_tree.drawSingleGpu(m, logits_f32, mask);
        }
        const values = if (mask.len == 0) logits_f32 else masked: {
            for (m.values, logits_f32, 0..) |*out, logit, i|
                out.* = if (lanes.grammar.allows(mask, i)) logit else -std.math.inf(f32);
            break :masked m.values;
        };
        if (s.sampling) |sample| if (sample.temperature > 0)
            return lanes.gpu_full.sample(m.a, values, sample, @intCast(pos), null);
        return greedy(values);
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try prefillStep(ptr, s, 0)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = fromPtr(ptr);
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.state.streams[slot].pos;
        const cancelled = s.isCancelled();
        if (cancelled or s.yields()) {
            s.keepInterruptedPrefill(pos);
            return if (cancelled) error.Cancelled else error.Yielded;
        }
        if (pos == s.prompt_len) return true;
        var end = @min(s.prompt_len, pos + @min(gpu_rows, if (max_rows == 0) gpu_rows else max_rows));
        for (s.chunks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        for (s.reuse.marks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        const rows: u32 = @intCast(end - pos);
        const is_final = (end == s.prompt_len);
        if (s.images.len > 0 and !m.slots[slot].vis_encoded) {
            try m.encodeSlotVision(slot, s, pos);
        }
        const vis_opt: ?forward.VisOverride = if (m.slots[slot].vis_spans.len > 0) .{
            .pipes = &m.vision.?.pipes,
            .rows_buf = m.slots[slot].vis_rows.?,
            .spans = m.slots[slot].vis_spans,
            .chunk_pos = pos,
        } else null;
        const prompt = s.prompt();
        // Skip DFlash-2 updates on prefill chunks outside the sliding window of prompt end and cache marks.
        var update_drafter = (m.drafter != null);
        if (m.drafter) |dr| if (end + dr.c.sliding_window <= s.prompt_len) {
            update_drafter = for (s.reuse.marks) |cut| {
                if (cut >= end and cut < end + dr.c.sliding_window) break true;
            } else false;
        };
        try m.runTargetOpts(&.{.{ .slot = slot, .rows = rows }}, prompt[pos..end], if (is_final) 1 else 0, vis_opt, update_drafter);
        lanes.prefill_widths.completed(m.a, s, rows);
        m.state.advance(slot, rows);
        if (is_final) {
            m.storeLast(slot, 0);
            m.clearSlotVision(slot);
        }
        s.fill_at.store(@intCast(end), .release);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        return is_final;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        const m = fromPtr(ptr);
        const slot = try m.find(s);
        s.keepInterruptedPrefill(m.state.streams[slot].pos);
    }

    fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
        return firstMasked(ptr, s, pos, &.{});
    }

    fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
        const m = fromPtr(ptr);
        const slot = try m.find(s);
        if (pos != m.state.streams[slot].pos) return error.MuseGlimmerPosition;
        return m.answer(try m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, mask));
    }

    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = fromPtr(ptr);
        const slot = try m.find(s);
        if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.MuseGlimmerPosition;
        const token = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        try m.runTarget(&.{.{ .slot = slot, .rows = 1 }}, &.{token}, 1, null);
        m.state.advance(slot, 1);
        m.storeLast(slot, 0);
        return m.answer(try m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, &.{}));
    }

    pub fn readHandle(m: *Metal, handle: u64) !u32 {
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.MuseGlimmerStaleDraw;
        return value.token;
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        return fromPtr(ptr).readHandle(handle);
    }
    pub fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const m = fromPtr(ptr);
        if (windows.len != out.len or windows.len > m.slots.len) return error.MuseGlimmerWindow;
        if (try backend_tree.tryVerifyBranching(m, ptr, windows, out)) return;
        var segments: [8]round.Segment = undefined;
        var ids: [round.logits_rows_max]u32 = undefined;
        var total: usize = 0;

        for (windows, out, 0..) |w, o, i| {
            const n = w.rows();
            if (n > dflash2_tree.max_width or total + n > round.logits_rows_max or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n)
                return error.MuseGlimmerWindow;
            const slot = try m.find(w.stream);
            if (w.held > m.slots[slot].held_count) return error.MuseGlimmerWindow;
            if (w.parents) |parents| {
                if (parents.len != n) return error.MuseGlimmerWindow;
                for (parents, 0..) |p, row_i| if (p != @as(i32, @intCast(row_i)) - 1) return error.MuseGlimmerWindow;
            }
            for (segments[0..i]) |s| if (s.slot == slot) return error.MuseGlimmerWindow;
            for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.MuseGlimmerPosition;
            segments[i] = .{ .slot = slot, .rows = @intCast(n) };
            ids[total] = w.pending;
            if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            backend_tree.markVerified(&m.slots[slot], m.state.streams[slot].pos, total, n, false, 0);
            total += n;
        }

        try m.runTarget(segments[0..windows.len], ids[0..total], @intCast(total), null);

        const vocab = m.model.c.vocab;
        const stride = m.scratch.logits_stride;
        const all_logits = m.scratch.logits.slice(f32, total * stride);
        const all_toks = m.scratch.tokens.slice(u32, total);
        const words = (vocab + 31) / 32;

        for (windows, out, segments[0..windows.len]) |w, o, segment| {
            const sl = segment.slot;
            const rec = &m.slots[sl];
            if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
            if (is_greedy and w.masks.len == 0) {
                @memcpy(o.sampled, all_toks[rec.first..][0..o.sampled.len]);
            } else {
                // Lazy prefix sampling (+ last row for forced windows): skips unreached linear tail rows on CPU.
                @memset(o.sampled, 0);
                var last_drawn: usize = 0;
                for (0..o.sampled.len) |r| {
                    const row = rec.first + r;
                    const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                    const picked = try m.draw(w.stream, all_logits[row * stride ..][0..vocab], all_toks[row], w.positions[r], mask);
                    o.sampled[r] = picked;
                    last_drawn = r;
                    if (r + 1 >= o.sampled.len or o.drafts[r] != picked) break;
                }
                const tail = o.sampled.len - 1;
                if (last_drawn < tail and w.held == 0 and w.tokens.len > 0) {
                    const row = rec.first + tail;
                    const mask = if (w.masks.len >= (tail + 1) * words) w.masks[tail * words ..][0..words] else &.{};
                    o.sampled[tail] = try m.draw(w.stream, all_logits[row * stride ..][0..vocab], all_toks[row], w.positions[tail], mask);
                }
            }
            m.state.streams[sl].pos = rec.start + @as(u32, @intCast(o.sampled.len));
        }
    }

    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const m = fromPtr(ptr);
        if (out.len == 0) return;
        const slot = try m.find(s);
        if (out.len > m.slots[slot].held_count) return error.TooFewDrafts;
        @memcpy(out, m.slots[slot].held[0..out.len]);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = fromPtr(ptr);
        const slot = m.find(s) catch return;
        if (m.pending_commit) |pc| if (pc.slot == slot) {
            m.pending_commit = null;
        };
        m.clearSlotVision(slot);
        m.state.reset(slot);
        m.slots[slot] = .{};
    }
};
