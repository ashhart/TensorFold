//! Native Metal backend for GLM-5.4 (glm_loop) implementing `lanes.backend.Backend`.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const cfg = @import("config.zig");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const st = @import("state.zig");
const rd = @import("round.zig");
const fwd = @import("forward.zig");
const mtp = @import("mtp.zig");
const vis = @import("vision.zig");
const df2_taps = @import("dflash2_taps.zig");
pub const gpu_rows: u32 = 512;
pub const window: u32 = 16;
pub const max_mtp_drafts: u32 = 5;
pub const Slot = struct {
    stream: ?*lanes.Stream = null,
    first: usize = 0,
    verified: usize = 0,
    start: u32 = 0,
    last_argmax: u32 = 0,
    held: [max_mtp_drafts]u32 = @splat(0),
    held_count: u32 = 0,
    vis_rows: ?mtl.Buffer = null,
    vis_spans: []fwd.VisSpan = &.{},
    vis_encoded: bool = false,
};
pub const Metal = struct {
    a: std.mem.Allocator,
    model: *wt.Model,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kn.Kernels,
    state: st.State,
    scratch: rd.Scratch,
    slots: []Slot,
    last: mtl.Buffer,
    last_h: mtl.Buffer,
    values: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),
    external_drafter: bool = false,
    taps: ?df2_taps.TapStore = null,

    pub fn init(a: std.mem.Allocator, model: *wt.Model, device: mtl.Device, queue: mtl.Queue, k: *const kn.Kernels, streams: u32, capacity: u32) !*Metal {
        if (streams == 0 or streams > 8 or capacity == 0) return error.InvalidGlmLoopCapacity;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const c = model.c;
        var state = try st.State.init(a, device, c, .{ .slots = streams, .max_ctx = capacity, .max_rows = gpu_rows });
        errdefer state.deinit();
        var scratch = try rd.Scratch.init(a, device, &c, gpu_rows, capacity);
        errdefer scratch.deinit();
        const last = try device.buffer(@as(usize, streams) * c.vocab * 4, mtl.ResourceOptions.shared);
        errdefer last.deinit();
        const last_h = try device.buffer(@as(usize, streams) * c.hidden * 2, mtl.ResourceOptions.shared);
        errdefer last_h.deinit();
        const values = try a.alloc(f32, c.vocab);
        errdefer a.free(values);
        const slots = try a.alloc(Slot, streams);
        errdefer a.free(slots);
        @memset(slots, .{});
        m.* = .{ .a = a, .model = model, .device = device, .queue = queue, .k = k, .state = state, .scratch = scratch, .slots = slots, .last = last, .last_h = last_h, .values = values };
        return m;
    }
    pub fn deinit(m: *Metal) void {
        for (0..m.slots.len) |i| m.clearSlotVision(@intCast(i));
        if (m.taps) |*ts| ts.deinit();
        m.last_h.deinit();
        m.last.deinit();
        m.state.deinit();
        m.scratch.deinit();
        m.a.free(m.values);
        m.a.free(m.slots);
        m.a.destroy(m);
    }
    pub fn facts(m: *const Metal) lanes.Model {
        if (m.external_drafter) return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = window * 4,
            .max_streams = @intCast(m.slots.len),
            .streams_exact = true,
            .copy_drafts = true,
            .mtp = false,
            .speculate = false,
        };
        if (m.model.mtp != null) {
            return .{
                .exact_width = window,
                .hidden_rows = true,
                .batch_rows = window * 4,
                .max_streams = @intCast(m.slots.len),
                .streams_exact = true,
                .copy_drafts = false,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .plain_guard = false,
                .draft_streams = true,
                .drafts = max_mtp_drafts,
                .mtp_step_ms = 5.5,
                .window_costs = &mtp.window_costs,
                .draft_prior = &mtp.prior,
            };
        }
        return .{
            .exact_width = window,
            .copy_drafts = false,
            .mtp = false,
            .speculate = false,
        };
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
        .keep = keep,
        .draft = draftFn,
        .held = heldFn,
        .prepare_features = prepareFeatures,
        .features = features,
        .prefill_features = prefillFeatures,
        .prompt_held = promptHeld,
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
    fn fromPtr(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn find(m: *Metal, s: *lanes.Stream) !u32 {
        for (m.slots, 0..) |slot, i| if (slot.stream == s) return @intCast(i);
        return error.UnknownGlmLoopStream;
    }
    pub fn logits(m: *Metal, slot: u32) []f32 {
        const v: usize = m.model.c.vocab;
        return m.last.slice(f32, m.slots.len * v)[@as(usize, slot) * v ..][0..v];
    }
    fn tapCap(m: *const Metal) ?fwd.TapCapture {
        return if (m.taps) |*ts| ts.capture(m.k.df2_tap) else null;
    }
    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
        const m = fromPtr(ptr);
        try df2_taps.TapStore.prepare(&m.taps, m.device, m.model.c.effectiveLayers(), m.model.c.hidden, gpu_rows, m.slots.len, taps);
    }
    fn features(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const m = fromPtr(ptr);
        const ts = if (m.taps) |*x| x else return error.UnpreparedGlmLoopTaps;
        return ts.view(try m.find(s), taps, start, count);
    }
    fn prefillFeatures(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const m = fromPtr(ptr);
        const ts = if (m.taps) |*x| x else return error.UnpreparedGlmLoopTaps;
        if (!ts.matches(taps)) return error.UnpreparedGlmLoopTaps;
        ts.sink = sink;
        defer ts.sink = null;
        return prefill(ptr, s);
    }
    fn promptHeld(ptr: *anyopaque, s: *lanes.Stream) ?u64 {
        const m = fromPtr(ptr);
        const ts = if (m.taps) |*x| x else return null;
        return ts.promptHeldPos(m.find(s) catch return null);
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
    fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
        if (!m.healthy.load(.acquire)) return error.GlmLoopEngineFailed;
        if (s.prompt_len > m.state.limits.max_ctx) return error.ContextFull;
        for (m.slots, 0..) |*slot, i| {
            if (slot.stream == null) {
                const idx: u32 = @intCast(i);
                m.state.reset(idx);
                slot.* = .{ .stream = s };
                s.cached = 0;
                s.fill_at.store(0, .release);
                return idx;
            }
        }
        return error.NoFreeGlmLoopSlot;
    }
    fn encodeSlotVision(m: *Metal, slot: u32, s: *lanes.Stream, from_pos: u32) !void {
        const sl = &m.slots[slot];
        if (sl.vis_encoded or s.images.len == 0) return;
        const vw = if (m.model.vision) |*v| v else return error.VisionNotLoaded;
        var total_tokens: u32 = 0;
        var count: usize = 0;
        for (s.images) |img| {
            if (@as(usize, img.at) + img.tokens > s.prompt_len) return error.InvalidVisionGrid;
            if (img.at + img.tokens <= from_pos) continue;
            total_tokens += img.tokens;
            count += 1;
        }
        if (total_tokens == 0) {
            sl.vis_encoded = true;
            return;
        }
        const H: usize = m.model.c.hidden;
        const rows_buf = try m.device.buffer(@as(usize, total_tokens) * H * 2, mtl.ResourceOptions.shared);
        errdefer rows_buf.deinit();
        const spans = try m.a.alloc(fwd.VisSpan, count);
        errdefer m.a.free(spans);

        var row_cursor: u32 = 0;
        var sp_i: usize = 0;
        for (s.images) |img| {
            if (img.at + img.tokens <= from_pos) continue;
            const got = try vis.encodeImage(
                m.device,
                m.queue,
                m.k,
                vw,
                img.pixels,
                img.gh,
                img.gw,
                rows_buf,
                @as(usize, row_cursor) * H * 2,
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
    /// Compute 3D MRoPE positions for a prompt chunk [pos .. pos + rows) matching Glm4v/GlmLoop get_rope_index.
    fn buildPromptMetas(m: *Metal, slot: u32, s: *const lanes.Stream, pos: u32, rows: u32, out: []kn.RowMeta) void {
        if (s.images.len == 0) {
            for (0..rows) |i| {
                const p = pos + @as(u32, @intCast(i));
                out[i] = .{ .slot = slot, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
            }
            m.state.streams[slot].rope_delta = 0;
            return;
        }
        const merge: u32 = if (m.model.c.vision) |vc| vc.spatial_merge_size else 2;
        var cur_rope: u32 = 0;
        var p: u32 = 0;
        var img_i: usize = 0;
        while (p < s.prompt_len) {
            if (img_i < s.images.len and s.images[img_i].at == p) {
                const img = s.images[img_i];
                const mh = img.gh / merge;
                const mw = img.gw / merge;
                const t_base = cur_rope;
                for (0..mh) |hr| {
                    for (0..mw) |wr| {
                        const seq_p = p + @as(u32, @intCast(hr * mw + wr));
                        if (seq_p >= pos and seq_p < pos + rows) {
                            out[seq_p - pos] = .{
                                .slot = slot,
                                .seq_pos = seq_p,
                                .pos_t = t_base,
                                .pos_h = t_base + @as(u32, @intCast(hr)),
                                .pos_w = t_base + @as(u32, @intCast(wr)),
                            };
                        }
                    }
                }
                cur_rope = t_base + @max(mh, mw);
                p += img.tokens;
                img_i += 1;
            } else {
                if (p >= pos and p < pos + rows) {
                    out[p - pos] = .{ .slot = slot, .seq_pos = p, .pos_t = cur_rope, .pos_h = cur_rope, .pos_w = cur_rope };
                }
                cur_rope += 1;
                p += 1;
            }
        }
        m.state.streams[slot].rope_delta = @as(i32, @intCast(cur_rope)) - @as(i32, @intCast(s.prompt_len));
    }
    fn storeLast(m: *Metal, slot: u32, logit_row: usize) void {
        const v: usize = m.model.c.vocab;
        const src = m.scratch.logits.slice(f32, (logit_row + 1) * v)[logit_row * v ..][0..v];
        @memcpy(m.logits(slot), src);
        m.slots[slot].last_argmax = m.scratch.tokens.slice(u32, logit_row + 1)[logit_row];
    }
    fn answer(m: *Metal, token: u32) u64 {
        m.next += 1;
        m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
        return m.next;
    }
    fn greedy(logits_f32: []const f32) u32 {
        var best_i: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits_f32, 0..) |v, i| {
            if (!std.math.isNan(v) and v > best_v) {
                best_v = v;
                best_i = @intCast(i);
            }
        }
        return best_i;
    }
    fn draw(m: *Metal, s: *lanes.Stream, logits_f32: []const f32, gpu_argmax: ?u32, pos: u64, mask: []const u32) !u32 {
        const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
        if (is_greedy and mask.len == 0) {
            if (gpu_argmax) |tok| return tok;
            return greedy(logits_f32);
        }
        @memcpy(m.values, logits_f32);
        if (mask.len > 0) {
            for (m.values, 0..) |*out, i| {
                if (!lanes.grammar.allows(mask, i)) out.* = -std.math.inf(f32);
            }
        }
        if (s.sampling) |sample| if (sample.temperature > 0)
            return lanes.gpu_full.sample(m.a, m.values, sample, @intCast(pos), null);
        return greedy(m.values);
    }
    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try prefillStep(ptr, s, 0)) {}
    }
    fn prefillStep(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = fromPtr(ptr);
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.state.streams[slot].pos;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(pos);
            return error.Cancelled;
        }
        if (pos == s.prompt_len) return true;
        const step_cap = @min(gpu_rows, if (max_rows == 0) gpu_rows else max_rows);
        var end = @min(s.prompt_len, pos + step_cap);
        for (s.chunks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        const rows: u32 = @intCast(end - pos);
        const is_final = (end == s.prompt_len);
        if (s.images.len > 0 and !m.slots[slot].vis_encoded) {
            try m.encodeSlotVision(slot, s, pos);
        }
        var metas: [gpu_rows]kn.RowMeta = undefined;
        m.buildPromptMetas(slot, s, pos, rows, metas[0..rows]);
        const vis_opt: ?fwd.VisOverride = if (m.slots[slot].vis_spans.len > 0) .{
            .rows_buf = m.slots[slot].vis_rows.?,
            .spans = m.slots[slot].vis_spans,
            .chunk_pos = pos,
        } else null;
        const prompt = s.prompt();
        fwd.runWithTaps(m.model, m.k, m.queue, &m.state, &m.scratch, metas[0..rows], prompt[pos..end], if (is_final) .last_row else .none, vis_opt, .prefill, m.tapCap()) catch |err| {
            m.healthy.store(false, .release);
            return err;
        };
        lanes.prefill_widths.completed(m.a, s, rows);
        if (m.taps) |*ts| try ts.recordChunk(s, slot, pos, rows, is_final);
        if (!m.external_drafter and m.model.mtp != null and s.drafts) {
            const rb: usize = @as(usize, m.model.c.hidden) * 2;
            const absorb_n: u32 = if (is_final) rows - 1 else rows;
            if (absorb_n > 0) {
                const mtp_vis: ?fwd.VisOverride = if (vis_opt) |vo| .{
                    .rows_buf = vo.rows_buf,
                    .spans = vo.spans,
                    .chunk_pos = pos + 1,
                } else null;
                mtp.absorb(m.model, m.k, m.queue, &m.state, &m.scratch, m.scratch.x_norm, 0, metas[0..absorb_n], prompt[pos + 1 .. pos + 1 + absorb_n], mtp_vis) catch |err| {
                    m.healthy.store(false, .release);
                    return err;
                };
                m.state.streams[slot].mtp_pos = pos + absorb_n;
            }
            if (is_final) {
                const src_off = @as(usize, rows - 1) * rb;
                @memcpy(m.last_h.contents()[@as(usize, slot) * rb ..][0..rb], m.scratch.x_norm.contents()[src_off .. src_off + rb]);
            }
        }
        if (is_final) {
            m.storeLast(slot, 0);
            m.clearSlotVision(slot);
        }
        m.state.streams[slot].pos = end;
        s.fill_at.store(@intCast(end), .release);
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
        if (pos != m.state.streams[slot].pos) return error.GlmLoopPosition;
        return m.answer(try m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, mask));
    }
    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = fromPtr(ptr);
        const slot = try m.find(s);
        const cur = m.state.streams[slot].pos;
        if (pos != @as(u64, cur) + 1) return error.GlmLoopPosition;
        const tok = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        const rp: u32 = @intCast(@as(i64, cur) + m.state.streams[slot].rope_delta);
        const meta = [1]kn.RowMeta{.{ .slot = slot, .seq_pos = cur, .pos_t = rp, .pos_h = rp, .pos_w = rp }};
        fwd.runWithTaps(m.model, m.k, m.queue, &m.state, &m.scratch, &meta, &.{tok}, .last_row, null, .decode, m.tapCap()) catch |err| {
            m.healthy.store(false, .release);
            return err;
        };
        if (m.taps) |*ts| ts.recordOne(slot, cur);
        m.storeLast(slot, 0);
        m.state.streams[slot].pos = cur + 1;
        return m.answer(try m.draw(s, m.logits(slot), m.slots[slot].last_argmax, pos, &.{}));
    }
    fn read(ptr: *anyopaque, handle: u64) !u32 {
        const m = fromPtr(ptr);
        const value = m.answers[handle % m.answers.len];
        if (handle == 0 or value.handle != handle) return error.GlmLoopStaleDraw;
        return value.token;
    }
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = fromPtr(ptr);
        if (windows.len != out.len or windows.len > m.slots.len) return error.GlmLoopWindow;
        var metas: [gpu_rows]kn.RowMeta = undefined;
        var ids: [gpu_rows]u32 = undefined;
        var total: usize = 0;

        for (windows, out) |w, o| {
            const n = w.rows();
            if (n > window or total + n > gpu_rows or o.sampled.len != n or o.drafts.len != n - 1 or w.positions.len != n)
                return error.GlmLoopWindow;
            const slot = try m.find(w.stream);
            if (w.held > m.slots[slot].held_count) return error.GlmLoopWindow;
            if (w.parents) |parents| {
                if (parents.len != n) return error.GlmLoopWindow;
                for (parents, 0..) |pr, row_i| if (pr != @as(i32, @intCast(row_i)) - 1) return error.GlmLoopWindow;
            }
            const start = m.state.streams[slot].pos;
            const delta = m.state.streams[slot].rope_delta;
            for (w.positions, 0..) |p, r| {
                if (p != @as(u64, start) + r + 1) return error.GlmLoopPosition;
                const sp = start + @as(u32, @intCast(r));
                const rp: u32 = @intCast(@as(i64, sp) + delta);
                metas[total + r] = .{ .slot = slot, .seq_pos = sp, .pos_t = rp, .pos_h = rp, .pos_w = rp };
            }
            ids[total] = w.pending;
            if (w.held > 0) @memcpy(ids[total + 1 ..][0..w.held], m.slots[slot].held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            m.slots[slot].start = start;
            m.slots[slot].first = total;
            m.slots[slot].verified = n;
            total += n;
        }
        fwd.runWithTaps(m.model, m.k, m.queue, &m.state, &m.scratch, metas[0..total], ids[0..total], .all_rows, null, .decode, m.tapCap()) catch |err| {
            m.healthy.store(false, .release);
            return err;
        };
        if (!m.external_drafter and m.model.mtp != null) {
            const hb = total * @as(usize, m.model.c.hidden) * 2;
            @memcpy(m.scratch.verify_h.contents()[0..hb], m.scratch.x_norm.contents()[0..hb]);
        }
        const v: usize = m.model.c.vocab;
        const all_logits = m.scratch.logits.slice(f32, total * v);
        const all_toks = m.scratch.tokens.slice(u32, total);
        const words = (v + 31) / 32;
        for (windows, out) |w, o| {
            const slot = try m.find(w.stream);
            const rec = &m.slots[slot];
            if (m.taps) |*ts| ts.recordVerify(slot, rec.first, rec.start, @intCast(rec.verified));
            if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
            if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
            for (o.sampled, 0..) |*sampled, r| {
                const row = rec.first + r;
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                sampled.* = try m.draw(w.stream, all_logits[row * v ..][0..v], all_toks[row], w.positions[r], mask);
            }
            m.state.streams[slot].pos = rec.start + @as(u32, @intCast(o.sampled.len));
        }
    }
    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const m = fromPtr(ptr);
        if (windows.len != paths.len) return error.GlmLoopWindow;
        for (windows, paths) |w, path| {
            const slot = try m.find(w.stream);
            if (path.len == 0 or path.len > w.rows() or m.slots[slot].verified != w.rows()) return error.GlmLoopWindow;
            m.state.streams[slot].pos = m.slots[slot].start + @as(u32, @intCast(path.len));
            m.slots[slot].verified = 0;
        }
    }
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const m = fromPtr(ptr);
        if (m.external_drafter or m.model.mtp == null) {
            for (requests) |req| if (req.depth != 0) return error.NoDrafter;
            return;
        }
        const rb: usize = @as(usize, m.model.c.hidden) * 2;
        for (requests) |req| {
            const slot = try m.find(req.stream);
            m.slots[slot].held_count = 0;
            const want_d: u32 = @min(req.depth, max_mtp_drafts);
            if (req.rows) |kept_rows| {
                if (kept_rows.len == 0 or kept_rows.len > gpu_rows or req.follow.len != kept_rows.len) return error.GlmLoopWindow;
                for (kept_rows, 0..) |kr, idx| if (kr != idx) return error.GlmLoopWindow;
                m.slots[slot].held_count = mtp.draftFromVerify(m.model, m.k, m.queue, &m.state, &m.scratch, slot, m.slots[slot].first * rb, req.follow, want_d, &m.slots[slot].held) catch |err| {
                    m.healthy.store(false, .release);
                    return err;
                };
            } else {
                const tok0: u32 = if (req.follow.len > 0)
                    req.follow[req.follow.len - 1]
                else switch (req.first orelse return error.NoFirstToken) {
                    .value => |id| id,
                    .handle => |h| try read(ptr, h),
                };
                m.slots[slot].held_count = mtp.draftFromPrompt(m.model, m.k, m.queue, &m.state, &m.scratch, slot, m.last_h, @as(usize, slot) * rb, tok0, want_d, &m.slots[slot].held) catch |err| {
                    m.healthy.store(false, .release);
                    return err;
                };
            }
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
        if (m.taps) |*ts| ts.clearSlot(slot);
        m.clearSlotVision(slot);
        m.state.reset(slot);
        m.slots[slot] = .{};
    }
};
