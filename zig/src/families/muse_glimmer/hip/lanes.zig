//! Muse Glimmer 1.5 on HIP over the shared lane core: prompt chunks, shared verify rounds and the GPU drawer.
const std = @import("std");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const eng = @import("engine.zig");
const vision = @import("muse_glimmer_hip_vision");
const hip = @import("hip");
const pc = @import("engine_api").prompt_cache;
const snap = @import("snap.zig");
const disk = @import("disk.zig");
const mdraft = @import("draft.zig");

const Engine = eng.Engine;
const api = @import("engine_api");

/// Why a request that fits the context can never run: its pages exceed the whole shared pool.
pub const past_pool = "the prompt and max_tokens need more KV pages than this GPU's shared pool holds; shorten the prompt or lower max_tokens";
const glue = serve.backend;
const be = lanes.backend;

/// A lane's encoded image rows [*, hidden] bf16; intrusive-linked while retained awaiting stream quiescence.
pub const VisBuf = struct {
    buf: hip.DeviceBuffer,
    next_retained: ?*VisBuf = null,
};

/// Lane image buffers whose queued splices could not be proven drained yet; freed once the stream quiesces.
pub const RetainedVis = struct {
    head: ?*VisBuf = null,
    count: usize = 0,

    pub fn keep(self: *RetainedVis, vb: *VisBuf) void {
        vb.next_retained = self.head;
        self.head = vb;
        self.count += 1;
    }

    /// Frees every retained image buffer if `stream` drains cleanly; returns whether the stream is quiesced.
    pub fn drain(self: *RetainedVis, gpa: std.mem.Allocator, stream: hip.Stream) bool {
        if (self.head == null) return true;
        stream.synchronize() catch return false;
        self.freeAll(gpa);
        return true;
    }

    /// Frees every retained image buffer after the caller has already proven the stream is quiesced.
    pub fn freeAll(self: *RetainedVis, gpa: std.mem.Allocator) void {
        var cur = self.head;
        self.head = null;
        self.count = 0;
        while (cur) |vb| {
            cur = vb.next_retained;
            vb.next_retained = null;
            vb.buf.free();
            gpa.destroy(vb);
        }
    }
};

pub const Lane = struct {
    slot: usize,
    stream: *lanes.Stream,
    len: usize = 0,
    id: u32 = 0,
    fill: ?glue.Fill = null,
    pending: ?glue.Pending = null,
    first_handle: ?u64 = null,
    first_row: ?[]f32 = null,
    held: [0]u32 = .{},
    held_n: usize = 0,
    /// The prompt's image rows from the tower [*, hidden] bf16 and each image's span; freed once drained.
    vis: ?*VisBuf = null,
    spans: []vision.splice.Span = &.{},
};

/// The images a request may carry (the chunk copies' bound); the offer caps --vision's max_images to it.
pub const max_images = 8;

/// A raw prompt sent again keeps its state this near its end, so a third send resumes (CUDA's snap_repeat_min).
pub const repeat_min: u32 = 16;

/// The prompt cache's rules: cuts at any row of the family's own chunks, the head reading no token past its row.
pub fn cacheRules(chunk: usize) pc.Rules {
    return .{ .lookahead = 0, .min_prompt = 0, .chunk = @intCast(chunk), .chunk_starts = false, .repeat_min = repeat_min };
}

pub const Hip = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    streams: glue.Streams(Lane),
    tp: serve.protocol.Sender,
    /// Which page table rows (slots) a stream holds.
    taken: []bool,
    max_shared: usize = 0,
    /// The image tower when served with --vision; a request with images is refused without it.
    tower: ?*vision.Tower = null,
    /// Kept prompt states (snap.zig); the host reads it only when the budget is above 0.
    store: pc.Store,
    /// Snapshots awaiting a proven stream drain before pinned host memory can be freed.
    retained: snap.Retained = .{},
    /// Lane image buffers awaiting a proven stream drain before device memory can be freed.
    retained_vis: RetainedVis = .{},
    /// The drafter's tap rings, when --drafter loaded one.
    taps: ?*mdraft.Taps = null,
    /// Disk prompt-cache identity facts, set when `kept` offers the states.
    disk_facts: [7]u64 = @splat(0),
    const Shared = glue.Backend(Hip);
    pub const backend = Shared.backend;
    /// Prompt products and attention give a row the same bits wherever its chunk was cut.
    pub const chunk_invariant = true;
    /// Short fresh or resumed text prompts packed into one prompt pass (prefill_many).
    pub const many_streams: u32 = 16;
    pub const many_rows: u32 = 512;
    pub const many_resumed = true;

    pub fn init(a: std.mem.Allocator, e: *Engine) !*Hip {
        const h = try a.create(Hip);
        errdefer a.destroy(h);
        const taken = try a.alloc(bool, e.streams());
        @memset(taken, false);
        h.* = .{ .gpa = a, .e = e, .streams = .init(a), .tp = .{ .gpa = a }, .taken = taken, .store = pc.Store.init(a, .{ .ptr = h, .vtable = &snapshots }, cacheRules(e.chunk), e.cache_bytes) };
        if (e.cache_slots > 0) h.store.most = e.cache_slots;
        return h;
    }

    pub fn deinit(h: *Hip) void {
        var it = h.streams.map.valueIterator();
        while (it.next()) |lane| h.release(lane.*);
        const rows = h.store.disk;
        h.store.deinit();
        if (rows) |r| r.deinit();
        if (glue.bindStatus(&h.e.ctx) == 0) {
            _ = h.retained.drain(h.gpa, h.e.stream);
            _ = h.retained_vis.drain(h.gpa, h.e.stream);
        }
        if (h.retained.count > 0 and !@import("builtin").is_test) {
            std.log.warn("muse_glimmer hip: retaining {d} snapshot(s) at teardown; stream not quiesced", .{h.retained.count});
        }
        if (h.retained_vis.count > 0 and !@import("builtin").is_test) {
            std.log.warn("muse_glimmer hip: retaining {d} image buffer(s) at teardown; stream not quiesced", .{h.retained_vis.count});
        }
        h.streams.deinit();
        h.tp.deinit();
        h.gpa.free(h.taken);
        h.gpa.destroy(h);
    }

    pub fn facts(h: *const Hip) lanes.Model {
        return .{ .exact_width = eng.round_rows, .hidden_rows = true, .batch_rows = eng.round_rows, .max_streams = @intCast(h.e.streams()), .mtp = false, .speculate = false, .drafts = 0 };
    }

    pub fn drawer(h: *Hip) *serve.draw.Drawer {
        return &h.e.drawer;
    }

    pub fn release(h: *Hip, lane: *Lane) void {
        h.clearImages(lane);
        h.e.kv.close(lane.slot);
        h.taken[lane.slot] = false;
        if (lane.first_row) |row| h.gpa.free(row);
        h.gpa.destroy(lane);
    }

    pub fn begin(h: *Hip, s: *lanes.Stream) !*Lane {
        const ids = s.prompt();
        if (ids.len == 0 or ids.len > h.e.window or s.max_new > h.e.window - ids.len) return error.PromptTooLong;
        if (s.images.len > 0 and h.tower == null) return error.MuseGlimmerTextOnly;
        const slot = std.mem.indexOfScalar(bool, h.taken, false) orelse return error.NoFreeLane;
        try h.e.kv.open(slot, h.reserved(ids.len, s.max_new));
        errdefer h.e.kv.close(slot);
        const lane = try h.gpa.create(Lane);
        errdefer h.gpa.destroy(lane);
        s.cached = 0;
        s.rebuilt = null;
        const from = h.resumeAt(s, slot, ids.len);
        lane.* = .{ .slot = slot, .stream = s, .len = from, .fill = glue.Fill.init(from, s.reuse.marks) };
        lane.id = try h.streams.idOf(s);
        errdefer _ = h.streams.ids.remove(s);
        try h.streams.map.put(h.gpa, s, lane);
        h.taken[slot] = true;
        h.encodeImages(s, lane) catch |err| {
            _ = h.streams.map.remove(s);
            h.taken[slot] = false;
            h.clearImages(lane);
            return err;
        };
        return lane;
    }

    /// Positions a request leases global pages for: its prompt, its reply and one last verify forward's rows.
    fn reserved(h: *const Hip, prompt: usize, max_new: usize) usize {
        return @min(h.e.window, prompt + max_new + eng.round_rows);
    }

    /// The lane host's test before it admits a request beside running ones: a free slot and its pages.
    pub fn admit(h: *Hip) api.Admit {
        return .{ .ctx = h, .fits = admitFits, .refuse = admitRefuse };
    }

    fn admitFits(ctx: *anyopaque, prompt: u32, max_tokens: u32) bool {
        const h = of(ctx);
        if (prompt == 0 or @as(usize, prompt) + max_tokens > h.e.window) return true; // begin refuses it by name
        if (std.mem.indexOfScalar(bool, h.taken, false) == null) return false;
        return h.e.kv.fits(h.reserved(prompt, max_tokens));
    }

    fn admitRefuse(ctx: *anyopaque, prompt: u32, max_tokens: u32) ?[]const u8 {
        const h = of(ctx);
        if (prompt == 0 or @as(usize, prompt) + max_tokens > h.e.window) return null;
        if (@import("kv.zig").pagesFor(h.reserved(prompt, max_tokens)) <= h.e.kv.total()) return null;
        return past_pool;
    }

    /// The kept state into `slot`, where the pass starts (0: none or refused); the drafter reads its taps.
    fn resumeAt(h: *Hip, s: *lanes.Stream, slot: usize, len: usize) usize {
        const saved = s.reuse.saved orelse return 0;
        const k: *snap.Saved = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len) {
            s.reuse_failed = true;
            return 0;
        }
        if (h.e.kv.wide_slot == slot) {
            h.e.kv.wide_slot = null;
            h.e.kv.wide_dirty = false;
        }
        const stage = if (h.e.sized) h.e.scratch.h else 0;
        const stage_bytes: usize = if (h.e.sized and h.e.scratch.logits > h.e.scratch.h) @intCast(h.e.scratch.logits - h.e.scratch.h) else 0;
        snap.restoreStaged(&h.e.ops, stage, stage_bytes, h.e.stream, &h.e.kv, slot, h.tapRing(slot), k) catch |err| {
            s.reuse_failed = true;
            s.reuse_error = err;
            return 0;
        };
        s.cached = k.at;
        // the drafter absorbs its window's rows from the state's tapped ones: the target re-runs none
        const from = (len - 1) -| serve.draft_config.tap_window;
        if (h.taps != null and s.drafts and from < k.at) s.rebuilt = @intCast(from);
        return k.at;
    }

    /// Slot `slot`'s tap ring for its kept states (no rows without a drafter).
    fn tapRing(h: *const Hip, slot: usize) snap.TapRing {
        return if (h.taps) |t| t.ring(slot) else .{};
    }

    /// Bytes of a tapped row in a kept state (0 without a drafter).
    pub fn tapRow(h: *const Hip) usize {
        return if (h.taps) |t| mdraft.rowBytes(t.spec.n) else 0;
    }

    /// The prompt's images through the tower into the lane's rows, on the engine's stream; restored ones are skipped.
    fn encodeImages(h: *Hip, s: *lanes.Stream, lane: *Lane) !void {
        if (s.images.len == 0) return;
        const t = h.tower orelse return error.MuseGlimmerTextOnly;
        if (s.images.len > max_images) return error.TooManyImages;
        const placed = try h.gpa.alloc(vision.splice.Placed, s.images.len);
        defer h.gpa.free(placed);
        for (s.images, placed) |im, *pl| pl.* = .{ .at = im.at, .tokens = im.tokens };
        const spans = try h.gpa.alloc(vision.splice.Span, s.images.len);
        lane.spans = spans;
        _ = try vision.splice.plan(spans, placed, s.prompt(), t.c.image_token_id, std.math.maxInt(u32));
        if (h.retained_vis.head != null) _ = h.retained_vis.drain(h.gpa, h.e.stream);
        const last = spans[spans.len - 1];
        const row_bytes: u64 = @as(u64, t.c.text_hidden_size) * 2;
        const vb = blk: {
            var buf = try hip.DeviceBuffer.alloc(&h.e.driver, (@as(u64, last.src_row) + last.count) * row_bytes);
            errdefer buf.free();
            const created = try h.gpa.create(VisBuf);
            created.* = .{ .buf = buf };
            break :blk created;
        };
        lane.vis = vb;
        for (s.images, spans) |im, sp| {
            if (sp.pos + sp.count <= lane.len) continue;
            if (try t.tokensOf(im.gh, im.gw) != sp.count) return error.ImageRowsMismatch;
            const got = try t.encode(im.pixels, im.gh, im.gw, vb.buf.base() + sp.src_row * row_bytes);
            if (got != sp.count) return error.ImageRowsMismatch;
        }
    }

    /// The lane's image rows go once the stream is proven drained; otherwise the buffer is retained until quiesced.
    pub fn clearImages(h: *Hip, lane: *Lane) void {
        h.gpa.free(lane.spans);
        lane.spans = &.{};
        const vb = lane.vis orelse return;
        lane.vis = null;
        if (glue.bindStatus(&h.e.ctx) != 0) {
            h.retained_vis.keep(vb);
            return;
        }
        if (h.e.stream.synchronize()) |_| {
            vb.buf.free();
            h.gpa.destroy(vb);
            h.retained_vis.freeAll(h.gpa);
            if (h.tower) |t| if (t.retained_upload != null) {
                _ = t.drainRetainedUploads();
            };
            _ = h.retained.drain(h.gpa, h.e.stream);
        } else |_| {
            h.retained_vis.keep(vb);
        }
    }

    /// The segment of prompt rows [from, to), with the copies of the image rows it holds.
    pub fn segment(_: *Hip, lane: *Lane, prompt: []const u32, from: usize, to: usize, buf: []eng.Splice.Span) eng.Segment {
        var seg: eng.Segment = .{ .slot = lane.slot, .tokens = prompt[from..to], .p0 = from };
        const vb = lane.vis orelse return seg;
        var copies: [max_images]vision.splice.Copy = undefined;
        const got = vision.splice.chunkCopies(&copies, lane.spans, @intCast(from), @intCast(to - from));
        if (got.len == 0) return seg;
        for (got, buf[0..got.len]) |cp, *span| span.* = .{ .at = cp.dst_row, .from = cp.src_row, .n = cp.count };
        seg.splice = .{ .rows = vb.buf.base(), .spans = buf[0..got.len] };
        return seg;
    }

    /// A chunk reaches at most the engine's chunk rows past `at`.
    pub fn reach(h: *Hip, _: *Lane, at: usize, limit: usize) !usize {
        return @min(limit, at + h.e.chunk);
    }

    pub fn cancelOf(_: *Hip, s: *lanes.Stream) *lanes.Stream {
        return s;
    }

    /// A prompt chunk short of the end: its K/V written, no logits.
    pub fn advance(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, to: usize, cancel: *lanes.Stream) !void {
        if (cancel.isCancelled()) return error.Cancelled;
        if (from != lane.len or to <= from) return error.UnplannedPromptCut;
        var spans: [max_images]eng.Splice.Span = undefined;
        _ = try h.e.forward(&.{h.segment(lane, prompt, from, to, &spans)}, true, 0);
        lane.len = to;
    }

    /// The pass stands on a cut: the cache keeps the stream's state there.
    pub fn keepCut(_: *Hip, lane: *Lane, _: []const u32, at: usize) !void {
        if (lane.len != at) return error.UnplannedPromptCut;
        const s = lane.stream;
        if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(at));
    }

    /// The prompt's last chunk, then the first token drawn from its last row.
    pub fn finish(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, request: serve.draw.Request, cancel: *lanes.Stream) !u32 {
        if (cancel.isCancelled()) return error.Cancelled;
        if (from != lane.len or from >= prompt.len) return error.UnplannedPromptCut;
        var at = from;
        var spans: [max_images]eng.Splice.Span = undefined;
        while (prompt.len - at > h.e.chunk) : (at += h.e.chunk) {
            _ = try h.e.forward(&.{h.segment(lane, prompt, at, at + h.e.chunk, &spans)}, true, 0);
        }
        const argmaxed = request.isGreedy();
        const logits = (try h.e.forwardWithArgmax(&.{h.segment(lane, prompt, at, prompt.len, &spans)}, true, 1, argmaxed)).?;
        lane.len = prompt.len;
        h.clearImages(lane);
        if (std.mem.indexOfScalar(u32, lane.stream.reuse.marks, @intCast(prompt.len)) != null) try h.keepCut(lane, prompt, prompt.len);
        var token: [1]u32 = undefined;
        h.e.arena.reset();
        try h.e.drawer.draw(h.e.drawOps(), h.e.stream, .{ .ptr = logits, .kind = .f32 }, &.{request}, &token, argmaxed);
        return token[0];
    }

    /// Fresh or resumed text prompts packed into prompt passes of up to `e.chunk` uncached rows.
    pub fn prefillMany(h: *Hip, ss: []const *lanes.Stream) !bool {
        if (ss.len == 0 or ss.len > many_streams or ss.len > h.e.streams()) return false;
        const win = @as(usize, @import("muse_glimmer_config").sliding_window);
        const max_prompt = @min(h.e.chunk, win);
        for (ss) |s| {
            const prompt = s.prompt();
            const n = prompt.len;
            if (n == 0 or n > h.e.window or s.max_new > h.e.window - n) return false;
            if (s.images.len != 0 or h.streams.map.contains(s)) return false;
            const from: usize = if (s.reuse.saved != null) s.reuse.at else 0;
            if (s.reuse.saved != null and (from == 0 or from >= n)) return false;
            const uncached = n - from;
            if (uncached == 0 or uncached > max_prompt) return false;
            if (!h.e.fitsRing(.{ .slot = 0, .tokens = prompt[from..], .p0 = from })) return false;
            if (s.reuse.hook != null and n > win) {
                for (s.reuse.marks) |mk| if (mk > from and mk < n) return false;
            }
        }
        var opened: usize = 0;
        errdefer for (ss[0..opened]) |s| {
            if (h.streams.forget(s)) |lane| h.release(lane);
            s.fill_at.store(0, .monotonic);
        };
        var lane_ptrs: [many_streams]*Lane = undefined;
        for (ss, 0..) |s, i| {
            lane_ptrs[i] = try h.begin(s);
            opened = i + 1;
            const prompt = s.prompt();
            const from = lane_ptrs[i].len;
            if (from >= prompt.len or prompt.len - from > max_prompt or !h.e.fitsRing(.{ .slot = lane_ptrs[i].slot, .tokens = prompt[from..], .p0 = from })) {
                for (ss[0..opened]) |prev| {
                    if (h.streams.forget(prev)) |lane| h.release(lane);
                    prev.fill_at.store(0, .monotonic);
                }
                return false;
            }
        }
        var at: usize = 0;
        while (at < ss.len) {
            var rows: usize = 0;
            var n: usize = 0;
            while (at + n < ss.len and rows + (ss[at + n].prompt().len - lane_ptrs[at + n].len) <= h.e.chunk) : (n += 1) {
                rows += ss[at + n].prompt().len - lane_ptrs[at + n].len;
            }
            try h.prefillBatch(ss[at..][0..n], lane_ptrs[at..][0..n]);
            at += n;
        }
        return true;
    }

    fn prefillBatch(h: *Hip, ss: []const *lanes.Stream, lane_ptrs: []*Lane) !void {
        var segments: [many_streams]eng.Segment = undefined;
        var reqs: [many_streams]serve.draw.Request = undefined;
        var drawn: [many_streams]u32 = undefined;
        for (ss, lane_ptrs, 0..) |s, lane, i| {
            if (s.isCancelled()) return error.Cancelled;
            const prompt = s.prompt();
            segments[i] = .{ .slot = lane.slot, .tokens = prompt[lane.len..], .p0 = lane.len };
            if (s.grammar != null and lane.first_row == null) lane.first_row = try h.gpa.alloc(f32, h.drawer().vocab);
            reqs[i] = .{ .sampling = glue.sampling(s), .position = prompt.len, .keep_f32 = if (s.grammar != null) lane.first_row else null };
        }
        const argmaxed = serve.draw.needsArgmax(reqs[0..ss.len]);
        const logits = (try h.e.forwardWithArgmax(segments[0..ss.len], true, ss.len, argmaxed)).?;
        h.e.arena.reset();
        try h.e.drawer.draw(h.e.drawOps(), h.e.stream, .{ .ptr = logits, .kind = .f32 }, reqs[0..ss.len], drawn[0..ss.len], argmaxed);
        for (ss, lane_ptrs, 0..) |s, lane, i| {
            const prompt = s.prompt();
            const from = lane.len;
            lane.first_handle = h.streams.drawn.take(drawn[i]);
            if (s.reuse.hook != null) for (s.reuse.marks) |mk| if (mk > from and mk <= prompt.len) {
                lane.len = mk;
                h.keepCut(lane, prompt, mk) catch |err| std.log.warn("prefix not kept: {s}", .{@errorName(err)});
            };
            lane.len = prompt.len;
            lane.fill = null;
            s.fill_at.store(@intCast(prompt.len), .monotonic);
        }
    }

    fn of(ptr: *anyopaque) *Hip {
        return @ptrCast(@alignCast(ptr));
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        return snap.bytes(at, of(ptr).tapRow());
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        const h = of(ptr);
        const lane = try h.streams.get(@ptrCast(@alignCast(owner orelse return error.UnknownStream)));
        if (lane.len != at) return error.NotAtMark;
        if (h.e.kv.wide_dirty and h.e.kv.wide_slot == lane.slot) try h.e.kv.flushWide(h.e.stream);
        const stage = if (h.e.sized) h.e.scratch.h else 0;
        const stage_bytes: usize = if (h.e.sized and h.e.scratch.logits > h.e.scratch.h) @intCast(h.e.scratch.logits - h.e.scratch.h) else 0;
        return @ptrCast(try snap.saveStaged(h.gpa, &h.e.driver, &h.e.ops, stage, stage_bytes, h.e.stream, &h.e.kv, lane.slot, h.tapRing(lane.slot), at, &h.retained));
    }

    fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.BackendRestores;
    }

    fn snapDrop(ptr: *anyopaque, saved: pc.Saved) void {
        const h = of(ptr);
        const s: *snap.Saved = @ptrCast(@alignCast(saved));
        if (glue.bindStatus(&h.e.ctx) != 0) {
            h.retained.keep(s);
            return;
        }
        snap.drop(h.gpa, h.e.stream, &h.retained, s);
    }

    const snapshots: pc.Snapshots.VTable = .{ .bytes = snapBytes, .save = snapSave, .restore = snapRestore, .drop = snapDrop, .rows = &image };

    /// The states' disk image (disk.zig), copied on the engine's stream.
    pub const image: pc.rows.Image = .{ .parts = imageParts, .gather = imageGather, .blank = imageBlank, .scatter = imageScatter };

    fn imageParts(ptr: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
        try disk.parts(at, of(ptr).tapRow(), out, a);
    }

    fn imageCopy(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, host: []u8, out: bool) !void {
        const h = of(ptr);
        if (glue.bindStatus(&h.e.ctx) != 0) return error.HipFailed;
        try disk.copy(h.e.stream, @ptrCast(@alignCast(saved)), ranges, host, out);
        _ = h.retained.drain(h.gpa, h.e.stream);
        _ = h.retained_vis.drain(h.gpa, h.e.stream);
    }

    fn imageGather(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) anyerror!void {
        try imageCopy(ptr, saved, ranges, out, true);
    }

    fn imageScatter(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) anyerror!void {
        try imageCopy(ptr, saved, ranges, @constCast(in), false);
    }

    fn imageBlank(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const h = of(ptr);
        glue.bind(&h.e.ctx);
        return @ptrCast(try snap.blank(h.gpa, &h.e.driver, at, h.tapRow()));
    }

    /// The disk tier's view of the cache (--prompt-cache-disk).
    pub fn kept(h: *Hip) serve.Kept {
        h.disk_facts = disk.facts(h.tapRow());
        return .{ .ctx = h, .image = &image, .facts = &h.disk_facts, .longest = @intCast(h.e.window), .save = keptSave, .drop = snapDrop };
    }

    fn keptSave(ptr: *anyopaque, s: *lanes.Stream, at: u32) anyerror!pc.Saved {
        return snapSave(ptr, s, at);
    }

    pub fn keepRows(_: *Hip, lane: *Lane, rows: usize) !void {
        const pending = lane.pending orelse return error.NoPendingRows;
        if (rows > pending.rows) return error.Invalid;
        lane.len += rows;
        lane.pending = null;
    }

    pub fn flush(_: *Hip) !void {}

    /// The drafter's taps were set at load, before the streams were sized: only those are served.
    pub fn prepareFeatures(h: *Hip, layers: []const u32) !void {
        const t = h.taps orelse return error.NoTaps;
        if (!std.mem.eql(u32, layers, t.spec.layers[0..t.spec.n])) return error.TapsMismatch;
    }

    /// Rows of `lane`'s tap ring: every position a forward wrote, its pending verify rows included.
    pub fn features(h: *Hip, lane: *Lane, layers: []const u32, start: u64, count: u32) !be.Features {
        const t = h.taps orelse return error.NoTaps;
        const written = lane.len + if (lane.pending) |p| p.rows else 0;
        return t.features(lane.slot, layers, start, count, written);
    }

    pub fn draft(h: *Hip, requests: []const be.DraftRequest) !void {
        for (requests) |r| {
            if (r.depth != 0) return error.NoDraftHead;
            try glue.keepFor(h, try h.streams.get(r.stream), r);
        }
    }

    pub fn verify(h: *Hip, windows: []const be.Window, out: []be.Verified) !void {
        const most = eng.round_rows;
        if (windows.len == 0 or windows.len > h.e.streams() or windows.len != out.len) return error.WindowTooWide;
        var segments: [most]eng.Segment = undefined;
        var tokens: [most]u32 = undefined;
        var reqs: [most]serve.draw.Request = undefined;
        var drawn: [most]u32 = undefined;
        var total: usize = 0;
        for (windows, out, 0..) |w, result, i| {
            const lane = try h.streams.get(w.stream);
            try glue.settle(h, lane);
            const n = try glue.windowTokens(w, &.{}, lane.len, tokens[total..]);
            if (n > most - total or result.sampled.len != n or result.drafts.len != n - 1 or lane.len + n > h.e.window) return error.WindowTooWide;
            if (w.masks.len != 0 and w.masks.len != n * ((h.e.drawer.vocab + 31) / 32)) return error.Invalid;
            segments[i] = .{ .slot = lane.slot, .tokens = tokens[total..][0..n], .p0 = lane.len };
            glue.requests(w, reqs[total..]);
            total += n;
        }
        const argmaxed = serve.draw.needsArgmax(reqs[0..total]);
        const logits = (try h.e.forwardWithArgmax(segments[0..windows.len], false, total, argmaxed)).?;
        h.e.arena.reset();
        try h.e.drawer.draw(h.e.drawOps(), h.e.stream, .{ .ptr = logits, .kind = .f32 }, reqs[0..total], drawn[0..total], argmaxed);
        if (windows.len > 1 and windows.len > h.max_shared) {
            h.max_shared = windows.len;
            std.log.info("muse_glimmer HIP shared verify: {d} streams, {d} rows", .{ windows.len, total });
        }
        var at: usize = 0;
        for (windows, out) |w, *result| {
            @memcpy(result.sampled, drawn[at..][0..w.rows()]);
            @memcpy(result.drafts, w.tokens);
            (try h.streams.get(w.stream)).pending = .{ .rows = w.rows() };
            at += w.rows();
        }
    }
};
