// NemoChonk resident CUDA SM12.1 backend implementing `lanes.backend.Backend` with CUDA Graphs, native 4-token MTP +
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const be = lanes.backend;
const config = @import("../config.zig");
const weights = @import("weights.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
const tree_draft = @import("tree_draft.zig");
const taps_mod = @import("taps.zig");
const backend_taps = @import("backend_taps.zig");
const tp_mod = @import("tp.zig");
const backend_tp = @import("backend_tp.zig");
const Kernels = @import("kernels.zig").Kernels;
const kernels = @import("kernels.zig");
const vision_mod = @import("vision.zig");

const gpu_rows: usize = 2048;
const helpers = @import("backend_helpers.zig");
pub const window = helpers.window;
pub const Slot = helpers.Slot;
const windowPosition = helpers.windowPosition;
threadlocal var bound_ctx: cuda.abi.Context = null;

pub const CudaBackend = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    model: *weights.Model,
    k: *const Kernels,
    state: State,
    scratch: round.Scratch,
    graphs: forward.GraphCache,
    slots: []Slot,
    use_mtp: bool,
    use_tree: bool = false,
    sync: backend_tp.Sync = .{},
    taps: ?backend_taps.TapStore = null,
    on_release: ?struct { ctx: *anyopaque, func: *const fn (*anyopaque, *lanes.Stream) void } = null,
    on_restore: ?struct { ctx: *anyopaque, func: *const fn (*anyopaque, *lanes.Stream, *const @import("snapshot.zig").Snap) anyerror!void } = null,
    adaptive_topk: bool,
    vis: ?vision_mod.VisionRuntime = null,
    last: []f32,
    slot_h_last: []u8,
    slot_verify_h: cuda.DeviceBuffer,
    values: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),

    pub fn ensureCtx(m: *const CudaBackend) !void {
        if (bound_ctx != m.ctx.handle) {
            try m.d.check(m.d.api.cuCtxSetCurrent(m.ctx.handle), "cuCtxSetCurrent");
            cuda.launch.setCurrentContext(m.ctx.handle);
            cuda.copy_source.setCurrent(m.ctx.handle);
            bound_ctx = m.ctx.handle;
        }
    }

    pub fn init(a: std.mem.Allocator, d: *const cuda.Driver, ctx: cuda.Context, stream: cuda.Stream, model: *weights.Model, k: *const Kernels, streams: u32, capacity: u32, use_mtp: bool, use_graphs: bool, adaptive_topk: bool) !*CudaBackend {
        return initFull(a, d, ctx, stream, model, k, streams, capacity, use_mtp, use_graphs, adaptive_topk, .{}, null, 0);
    }

    pub fn initWith(a: std.mem.Allocator, d: *const cuda.Driver, ctx: cuda.Context, stream: cuda.Stream, model: *weights.Model, k: *const Kernels, streams: u32, capacity: u32, use_mtp: bool, use_graphs: bool, adaptive_topk: bool, vis_image_tokens: u32) !*CudaBackend {
        return initFull(a, d, ctx, stream, model, k, streams, capacity, use_mtp, use_graphs, adaptive_topk, .{}, null, vis_image_tokens);
    }

    pub fn initEx(a: std.mem.Allocator, d: *const cuda.Driver, ctx: cuda.Context, stream: cuda.Stream, model: *weights.Model, k: *const Kernels, streams: u32, capacity: u32, use_mtp: bool, use_graphs: bool, adaptive_topk: bool, tp: tp_mod.TpGroup, link: ?*tp_mod.Link) !*CudaBackend {
        return initFull(a, d, ctx, stream, model, k, streams, capacity, use_mtp, use_graphs, adaptive_topk, tp, link, 0);
    }

    pub fn initFull(a: std.mem.Allocator, d: *const cuda.Driver, ctx: cuda.Context, stream: cuda.Stream, model: *weights.Model, k: *const Kernels, streams: u32, capacity: u32, use_mtp: bool, use_graphs: bool, adaptive_topk: bool, tp: tp_mod.TpGroup, link: ?*tp_mod.Link, vis_image_tokens: u32) !*CudaBackend {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidNemochonkCapacity;
        const m = try a.create(CudaBackend);
        errdefer a.destroy(m);
        const c = model.c;
        const mtp_on = use_mtp and model.mtp != null;

        var state = try State.initEx(a, d, c, .{ .slots = streams, .log_rows = window, .max_ctx = capacity }, mtp_on, tp.world);
        errdefer state.deinit();
        var scratch = try round.Scratch.initEx(d, &c, gpu_rows, capacity, tp.world, model.has_exl3);
        errdefer scratch.deinit();
        const slots = try a.alloc(Slot, streams);
        errdefer a.free(slots);
        @memset(slots, .{});
        const last = try a.alloc(f32, @as(usize, streams) * c.vocab);
        errdefer a.free(last);
        @memset(last, 0);
        const slot_h_last = try a.alloc(u8, @as(usize, streams) * c.hidden * 2);
        errdefer a.free(slot_h_last);
        @memset(slot_h_last, 0);
        var slot_verify_h = try cuda.DeviceBuffer.alloc(d, @as(usize, streams) * window * c.hidden * 2);
        errdefer slot_verify_h.free();
        const values = try a.alloc(f32, c.vocab);
        errdefer a.free(values);
        var vis: ?vision_mod.VisionRuntime = if (vis_image_tokens > 0 and model.vision != null)
            try vision_mod.VisionRuntime.init(a, d, streams, c.hidden, vis_image_tokens)
        else
            null;
        errdefer if (vis) |*vr| vr.deinit();

        m.* = .{
            .a = a,
            .d = d,
            .ctx = ctx,
            .stream = stream,
            .model = model,
            .k = k,
            .state = state,
            .scratch = scratch,
            .graphs = .{ .enabled = use_graphs, .adaptive_topk = adaptive_topk },
            .slots = slots,
            .use_mtp = mtp_on,
            .sync = .{ .tp = tp, .link = link },
            .adaptive_topk = adaptive_topk,
            .vis = vis,
            .last = last,
            .slot_h_last = slot_h_last,
            .slot_verify_h = slot_verify_h,
            .values = values,
        };
        return m;
    }

    pub fn deinit(m: *CudaBackend) void {
        m.ensureCtx() catch {};
        m.sync.deinit(m.a);
        if (m.vis) |*vr| vr.deinit();
        if (m.taps) |*ts| ts.deinit();
        m.graphs.deinit();
        m.slot_verify_h.free();
        m.a.free(m.slot_h_last);
        m.a.free(m.last);
        m.a.free(m.values);
        m.state.deinit();
        m.scratch.deinit();
        m.a.free(m.slots);
        m.a.destroy(m);
    }

    pub fn tapCtx(m: *const CudaBackend) ?taps_mod.TapCtx {
        return if (m.taps) |*ts| ts.encodeCtx(m.k.df2.tap) else null;
    }
    pub fn facts(m: *const CudaBackend) lanes.Model {
        return helpers.modelFacts(@intCast(m.slots.len), m.scratch.logits_rows_max, gpu_rows, m.use_mtp);
    }

    pub fn backend(m: *CudaBackend) be.Backend {
        return .{
            .ptr = m,
            .chunk_invariant = false,
            .vtable = &.{
                .prefill = prefill,
                .prefill_step = step,
                .cancel_prefill = cancelPrefill,
                .reports_fill = true,
                .first = first,
                .first_masked = firstMasked,
                .queue = queueOne,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draft,
                .held = held,
                .tree = heldTree,
                .prepare_features = prepareFeatures,
                .features = featuresFn,
                .prompt_held = promptHeld,
                .prefill_features = prefillFeatures,
                .release = release,
            },
        };
    }

    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (m.taps) |*ts| {
            if (ts.plan.matches(taps)) return;
            ts.deinit();
            m.taps = null;
        }
        m.taps = try backend_taps.TapStore.init(m.d, m.model.c.num_blocks, m.model.c.hidden, gpu_rows, m.slots.len, taps);
    }

    fn featuresFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const m = self(ptr);
        const ts = &(m.taps orelse return error.UnpreparedNemochonkTaps);
        return ts.view(try m.find(s), taps, start, count);
    }

    fn promptHeld(ptr: *anyopaque, s: *lanes.Stream) ?u64 {
        const m = self(ptr);
        const ts = &(m.taps orelse return null);
        const slot = m.find(s) catch return null;
        const st_t = ts.slots[slot];
        if (st_t.ptr != 0 and st_t.rows > 0) return st_t.start;
        return if (st_t.last_valid) st_t.last_pos else null;
    }

    fn prefillFeatures(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const m = self(ptr);
        try prepareFeatures(ptr, taps);
        m.taps.?.sink = sink;
        defer m.taps.?.sink = null;
        try prefill(ptr, s);
    }

    fn self(ptr: *anyopaque) *CudaBackend {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn find(m: *CudaBackend, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownNemochonkStream;
    }

    pub fn logits(m: *CudaBackend, slot: u32) []f32 {
        const v = m.model.c.vocab;
        return m.last[@as(usize, slot) * v ..][0..v];
    }

    pub fn hLastBytes(m: *CudaBackend, slot: u32) []u8 {
        const row_bytes: usize = @as(usize, m.model.c.hidden) * 2;
        return m.slot_h_last[@as(usize, slot) * row_bytes ..][0..row_bytes];
    }

    pub fn acquire(m: *CudaBackend, s: *lanes.Stream) !u32 {
        try m.ensureCtx();
        if (!m.healthy.load(.acquire)) return error.NemochonkEngineFailed;
        if (s.prompt_len > m.state.limits.max_ctx) return error.ContextFull;
        for (m.slots, 0..) |*slot, i| {
            if (slot.stream == null) {
                const idx: u32 = @intCast(i);
                try m.sync.sendStep(m.k, .{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = idx }, &.{});
                if (m.vis) |*vr| vr.resetSlot(idx);
                try m.state.reset(idx, m.stream.handle);
                try m.stream.synchronize();
                slot.* = .{ .stream = s };
                errdefer slot.* = .{};
                if (s.reuse.saved) |ptr| {
                    const snap: *const @import("snapshot.zig").Snap = @ptrCast(@alignCast(ptr));
                    const df2_ok = if (m.on_restore) |cb| if (cb.func(cb.ctx, s, snap)) |_| true else |_| false else true;
                    const synced = df2_ok and if (m.sync.notifySnapRestore(m.k, idx, snap)) |_| true else |_| false;
                    if (synced) {
                        if (@import("snapshot.zig").restore(&m.state, idx, snap, m.hLastBytes(idx), m.logits(idx))) {
                            slot.last_argmax = snap.last_argmax;
                            slot.mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
                            slot.held_count = 0;
                        } else |_| {
                            if (m.on_release) |cb| cb.func(cb.ctx, s);
                            m.sync.sendStep(m.k, .{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = idx }, &.{}) catch {};
                            m.state.reset(idx, m.stream.handle) catch {};
                            m.stream.synchronize() catch {};
                            s.reuse_failed = true;
                        }
                    } else {
                        if (df2_ok) if (m.on_release) |cb| cb.func(cb.ctx, s);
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

    fn syncTokens(m: *CudaBackend, n: usize) ![]const u32 {
        const dst = m.scratch.h_tokens.slice(u32)[0..n];
        try m.d.check(m.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, m.scratch.tokens.ptr, n * 4, m.stream.handle), "cuMemcpyDtoHAsync");
        try m.stream.synchronize();
        return dst;
    }

    fn storeLast(m: *CudaBackend, slot: u32, row: usize, need_logits: bool) !void {
        const v = m.model.c.vocab;
        var tok: u32 = 0;
        try m.scratch.tokens.download(row * 4, std.mem.asBytes(&tok));
        m.slots[slot].last_argmax = tok;
        if (need_logits) {
            try m.scratch.logits.download(row * v * 4, std.mem.sliceAsBytes(m.logits(slot)));
        }
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = self(ptr);
        try m.ensureCtx();
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.state.streams[slot].pos;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(pos);
            return error.Cancelled;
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
        const prompt = s.prompt();
        const plan = backend_tp.PrefillPlan.init(slot, pos, rows, is_final, m.use_mtp);
        const relay_end = pos + plan.relayWords();
        if (relay_end > prompt.len) return error.NemochonkPrefillBounds;
        for (prompt[pos..relay_end]) |id| if (id >= m.model.c.vocab) return error.NemochonkTokenOutOfRange;

        const H: usize = m.model.c.hidden;
        const need_bridge = m.use_mtp and pos > 0 and m.slots[slot].mtp_pos < pos;
        if (need_bridge) {
            const bid = [_]u32{prompt[pos]};
            try m.sync.sendStep(m.k, .{ .kind = @backingInt(tp_mod.StepKind.mtp_bridge), .slot = slot, .p0 = pos }, &bid);
            const bmr = [_]kernels.DsaRow{.{ .slot = slot, .pos = pos - 1 }};
            try m.scratch.uploadMtpMeta(&bid, &bmr, m.stream);
            try m.scratch.h_final.upload(0, m.hLastBytes(slot));
            try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, 1, pos - 1, m.sync.tp);
            try m.stream.synchronize();
            try m.sync.tp.check();
            m.slots[slot].mtp_pos = pos;
        }

        const mtp_rows = plan.mtp_rows;
        try m.sync.sendStep(m.k, plan.header(), prompt[pos..relay_end]);
        try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = rows, .commit = true }}, prompt[pos..end], m.stream);

        if (mtp_rows > 0) {
            const pmr = m.scratch.h_mtp_mrows.slice(kernels.DsaRow)[0..mtp_rows];
            for (0..mtp_rows) |i| pmr[i] = .{ .slot = slot, .pos = pos + @as(u32, @intCast(i)) };
            try m.scratch.uploadMtpMeta(prompt[pos + 1 .. pos + 1 + mtp_rows], pmr, m.stream);
        }

        if (s.images.len > 0) {
            const vr = &(m.vis orelse return error.NemochonkTextOnly);
            const vw = &(m.model.vision orelse return error.NemochonkTextOnly);
            try vr.prepareSlot(m.stream, m.k, &m.model.c, vw, slot, s.images, s.prompt_len, pos);
        }
        try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{ .logits_rows = if (is_final) 1 else 0, .adaptive_topk = m.adaptive_topk, .taps = m.tapCtx(), .tp = m.sync.tp, .vis = if (m.vis) |*vr| vr.scatterOpts(slot, pos) else .{} });
        if (mtp_rows > 0) {
            try forward.encodeMtpEx(m.model, m.k, &m.state, &m.scratch, m.stream, m.scratch.ref("mtp_sync_ids"), m.scratch.ref("h_final"), m.scratch.ref("mtp_mrows"), m.scratch.ref("mtp_h_out"), null, mtp_rows, pos + mtp_rows - 1, m.sync.tp);
        }
        try m.stream.synchronize();
        try m.sync.tp.check();
        if (m.taps) |*ts| try ts.recordChunk(m.stream, s, slot, pos, rows, is_final);

        lanes.prefill_widths.completed(m.a, s, rows);
        if (is_final) try m.storeLast(slot, 0, true);
        if (m.use_mtp) {
            m.slots[slot].mtp_pos = pos + mtp_rows;
            try m.scratch.h_final.download(@as(usize, rows - 1) * H * 2, m.hLastBytes(slot));
        }
        m.state.advance(slot, rows, true, rows);
        s.fill_at.store(@intCast(end), .release);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        return is_final;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        const m = self(ptr);
        const slot = try m.find(s);
        s.keepInterruptedPrefill(m.state.streams[slot].pos);
    }

    fn draw(m: *CudaBackend, s: *lanes.Stream, logits_f32: ?[]const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
        return helpers.drawToken(m.a, m.values, s, logits_f32, gpu_argmax, pos, mask);
    }

    fn answer(m: *CudaBackend, token: u32) !u64 {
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
        if (pos != m.state.streams[slot].pos) return error.NemochonkPosition;
        return m.answer(try m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, mask));
    }

    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = self(ptr);
        try m.ensureCtx();
        const slot = try m.find(s);
        if (pos != @as(u64, m.state.streams[slot].pos) + 1) return error.NemochonkPosition;
        const token = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        if (token >= m.model.c.vocab) return error.NemochonkTokenOutOfRange;

        const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
        try m.sync.sendStep(m.k, .{ .kind = @backingInt(tp_mod.StepKind.decode1), .slot = slot, .p0 = token, .p1 = @intFromBool(is_greedy) }, &.{});
        try m.scratch.load(&m.state, &.{.{ .slot = slot, .rows = 1, .commit = true }}, &.{token}, m.stream);
        try m.graphs.runTargetDecode1(m.model, m.k, &m.state, &m.scratch, m.stream, is_greedy, m.tapCtx(), m.sync.tp);
        const toks = try m.syncTokens(1);
        try m.sync.tp.check();
        if (m.taps) |*ts| try ts.recordOne(m.stream, slot, m.state.streams[slot].pos);
        m.slots[slot].last_argmax = toks[0];
        if (!is_greedy) {
            try m.scratch.logits.download(0, std.mem.sliceAsBytes(m.logits(slot)));
        }
        if (m.use_mtp) {
            try m.scratch.h_final.download(0, m.hLastBytes(slot));
        }
        m.state.advance(slot, 1, true, 1);
        return m.answer(try m.draw(s, if (!is_greedy) m.logits(slot) else null, toks[0], pos, &.{}));
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        const m = self(ptr);
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.NemochonkStaleDraw;
        return value.token;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (windows.len != out.len or windows.len > m.slots.len) return error.NemochonkWindow;
        var segments: [8]round.Segment = undefined;
        var ids: [gpu_rows]u32 = undefined;
        var total: usize = 0;
        var any_needs_logits = false;
        const vocab = m.model.c.vocab;
        const words = (vocab + 31) / 32;

        const is_tree = (windows.len == 1 and windows[0].parents != null);
        for (windows, out, 0..) |w, o, i| {
            const n = w.rows();
            if (n > window or total + n > gpu_rows or total + n > m.scratch.logits_rows_max or (w.parents != null and !is_tree) or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n)
                return error.NemochonkWindow;
            const slot = try m.find(w.stream);
            if (w.held > m.slots[slot].held_count) return error.NemochonkWindow;
            for (segments[0..i]) |seg| if (seg.slot == slot) return error.NemochonkWindow;
            if (!is_tree) {
                for (w.positions, 0..) |p, row| if (p != @as(u64, m.state.streams[slot].pos) + row + 1) return error.NemochonkPosition;
            }
            segments[i] = .{ .slot = slot, .rows = @intCast(n), .commit = false };
            ids[total] = w.pending;
            if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            m.slots[slot].start = m.state.streams[slot].pos;
            m.slots[slot].first = total;
            m.slots[slot].verified = n;
            total += n;

            const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
            if (!is_greedy or w.masks.len > 0) any_needs_logits = true;
        }
        for (ids[0..total]) |id| if (id >= vocab) return error.NemochonkTokenOutOfRange;
        try m.sync.relayVerify(m.k, segments[0..windows.len], ids[0..total], any_needs_logits, if (is_tree) windows[0].parents else null);

        if (is_tree) {
            try m.scratch.loadTree(&m.state, segments[0].slot, ids[0..total], windows[0].parents.?, m.stream);
        } else {
            try m.scratch.load(&m.state, segments[0..windows.len], ids[0..total], m.stream);
        }
        if (windows.len == 1) {
            try m.graphs.runVerifySingle(m.model, m.k, &m.state, &m.scratch, m.stream, @intCast(total), !any_needs_logits, m.tapCtx(), m.sync.tp);
        } else {
            try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
                .logits_rows = @intCast(total),
                .argmax_only = !any_needs_logits,
                .adaptive_topk = m.adaptive_topk,
                .taps = m.tapCtx(),
                .tp = m.sync.tp,
            });
        }

        // Keep verify h_final rows ON DEVICE (zero H2D/D2H roundtrip!) for MTP sync in `draft()`!
        const H: usize = m.model.c.hidden;
        if (m.use_mtp) {
            for (windows, out, segments[0..windows.len]) |_, o, segment| {
                const sl = segment.slot;
                const rec = m.slots[sl];
                const dst_off = @as(usize, sl) * window * H * 2;
                const src_ptr = try m.scratch.h_final.at(rec.first * H * 2);
                try m.slot_verify_h.copyFrom(dst_off, src_ptr, o.sampled.len * H * 2, m.stream.handle);
            }
        }

        const all_toks = try m.syncTokens(total);

        for (windows, out, segments[0..windows.len]) |w, o, segment| {
            const sl = segment.slot;
            const rec = &m.slots[sl];
            if (m.taps) |*ts| ts.recordVerify(sl, rec.first, rec.start, @intCast(o.sampled.len));
            if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);

            const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
            for (o.sampled, 0..) |*sampled, r| {
                const row = rec.first + r;
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                if (is_greedy and mask.len == 0) {
                    sampled.* = all_toks[row];
                } else {
                    std.debug.assert(any_needs_logits);
                    try m.scratch.logits.download(row * vocab * 4, std.mem.sliceAsBytes(m.logits(sl)));
                    sampled.* = try m.draw(w.stream, m.logits(sl), all_toks[row], w.positions[r], mask);
                }
            }
            windowPosition(&m.state, sl, rec.*, @intCast(o.sampled.len));
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (windows.len != paths.len) return error.NemochonkWindow;
        var slot_ids: [8]u32 = undefined;
        for (windows, paths, 0..) |w, path, i| {
            const slot = try m.find(w.stream);
            if (path.len == 0 or path.len > w.rows() or m.slots[slot].verified != w.rows()) return error.NemochonkWindow;
            for (path) |p| if (p >= w.rows()) return error.NemochonkWindow;
            slot_ids[i] = slot;
        }
        try m.sync.relayKeep(m.k, slot_ids[0..windows.len], paths);
        var any_compacted = false;
        for (windows, paths) |w, path| {
            const slot = try m.find(w.stream);
            const rec = m.slots[slot];
            m.state.streams[slot].pos = rec.start;
            const packed_path = m.state.advancePath(slot, path);
            try tree_draft.compactDsaPath(m.model, m.k, &m.state, m.stream, slot, rec.start, path, packed_path);
            for (path, 0..) |p, idx| if (p != idx) {
                any_compacted = true;
            };
            m.slots[slot].verified = 0;
        }
        if (any_compacted) try m.stream.synchronize();
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const m = self(ptr);
        try m.ensureCtx();
        if (!m.use_mtp) {
            for (requests) |r| {
                if (r.depth != 0) return error.NemochonkNoDraftHead;
            }
            return;
        }
        const H: usize = m.model.c.hidden;

        for (requests) |r| {
            const slot = try m.find(r.stream);
            const rec = &m.slots[slot];
            const depth: u32 = @min(r.depth, 8);
            var sync_rows: u32 = 0;
            var mtp_start: u32 = rec.mtp_pos;
            var sync_ids_buf: [window]u32 = undefined;

            if (r.rows == null) {
                const tok0: u32 = if (r.first) |f| switch (f) {
                    .value => |v| v,
                    .handle => |h| try read(ptr, h),
                } else if (r.follow.len > 0) r.follow[0] else return error.NemochonkDraftArgs;
                sync_ids_buf[0] = tok0;
                try m.scratch.h_final.upload(0, m.hLastBytes(slot));
                sync_rows = 1;
                mtp_start = if (r.start > 0) @as(u32, @intCast(r.start)) - 1 else 0;
            } else {
                const rows = r.rows.?;
                if (rows.len == 0 or rows.len != r.follow.len or rows.len > window) return error.NemochonkDraftArgs;
                sync_rows = @intCast(rows.len);
                @memcpy(sync_ids_buf[0..sync_rows], r.follow);
                try helpers.copyVerifyRows(&m.scratch.h_final, &m.slot_verify_h, slot, rows, H, m.stream);
                mtp_start = @intCast(r.start);
            }

            const lone = requests.len == 1 and helpers.activeSlots(m.slots) <= 1;
            const do_tree = m.use_tree and lone;
            try m.sync.relayDraft(m.k, slot, depth, do_tree, r.rows == null, mtp_start, sync_ids_buf[0..sync_rows], r.rows);
            try tree_draft.runDraftSlot(m.model, m.k, &m.state, &m.scratch, m.stream, slot, rec, sync_ids_buf[0..sync_rows], mtp_start, depth, do_tree, &m.graphs, m.sync.tp);
            try m.sync.tp.check();
        }
    }

    fn heldTree(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) !?lanes.stream.Held {
        const m = self(ptr);
        return helpers.dupeHeldTree(&m.slots[try m.find(s)], gpa);
    }

    fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        const m = self(ptr);
        try helpers.copyHeldSlots(m.slots, try m.find(s), out);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = self(ptr);
        defer if (m.on_release) |cb| cb.func(cb.ctx, s);
        m.ensureCtx() catch {};
        const slot = m.find(s) catch return;
        if (m.vis) |*vr| vr.resetSlot(slot);
        if (m.taps) |*ts| ts.clearSlot(slot);
        m.sync.sendStep(m.k, .{ .kind = @backingInt(tp_mod.StepKind.reset), .slot = slot }, &.{}) catch {};
        m.state.reset(slot, m.stream.handle) catch {};
        m.stream.synchronize() catch {};
        m.slots[slot] = .{};
        if (helpers.activeSlots(m.slots) == 0) m.sync.sendIdle(m.k, m.stream);
    }

    pub fn follow(m: *CudaBackend, io: std.Io, link: *tp_mod.Link) !void {
        return backend_tp.Sync.follow(m, io, link);
    }
};
