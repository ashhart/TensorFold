//! Qwen3-VL CUDA lane backend: paged KV pool, DeepStack multimodal prefill, mRoPE delta tracking, prefix reuse.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kv = @import("core").kv_pool;
const dense = @import("cuda_dense");
const vision = @import("qwen_vision");
const kern = @import("cuda_kernels.zig");
const mdl = @import("cuda_model.zig");
const wt = @import("cuda_weights.zig");
const pass = @import("cuda_pass.zig");
const media = @import("cuda_media.zig");
const snapshot = @import("cuda_snapshot.zig");

const Draws = dense.draws.Draws;
const pages = dense.pages;
const be = lanes.backend;
const Stream = lanes.Stream;

pub const prompt_rows = mdl.prompt_rows;
pub const round_rows = mdl.round_rows;
pub const max_window = pages.window;

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    rows: std.ArrayList(u32) = .empty,
    last: u64,
    rule: u64,
    sampled: bool = false,
    fill: ?usize = null,
    lease: kv.Lease = .{},
    draw_at: usize = dense.draws.ring,
    delta: i32 = 0,
    med: ?media.Media = null,
    local_injects: []dense.pass.Inject = &.{},
    held_spans: []dense.images.Span = &.{},
    held_base: u64 = 0,
    held_hidden: usize = 0,
};

pub const Backend = struct {
    const D = @This();
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    e: pass.Engine,
    m: *mdl.Model,
    lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free: []bool,
    draws: Draws,
    slot_bufs: []cuda.DeviceBuffer,
    pool: ?kv.Pool = null,
    tower: ?*vision.Vision,
    feats: std.ArrayList(media.SlotFeats) = .empty,
    graphs: dense.pass.GraphCache = .{},

    pub fn openBytes(vocab: usize) usize {
        return Draws.openBytes() + round_rows * (vocab * 2 + @sizeOf(cuda.sample.Rule));
    }

    pub fn featureBytes(v: ?*vision.Vision, hidden: usize) usize {
        return media.slotFeatureBytes(v, hidden);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *mdl.Model, k: *const dense.kernels.Kernels, own: *const kern.Kernels, w: *const wt.Weights, s: cuda.Stream, v: ?*vision.Vision) !D {
        const free = try gpa.alloc(bool, round_rows);
        errdefer gpa.free(free);
        @memset(free, true);
        var draws = try Draws.init(gpa, d, k, s, m.base.g.vocab);
        errdefer draws.deinit(gpa);
        const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * round_rows);
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (bufs, 0..) |*b, i| {
            b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) m.base.g.vocab * 2 else @sizeOf(cuda.sample.Rule));
            made += 1;
        }
        var x: D = .{
            .gpa = gpa,
            .d = d,
            .e = .{ .m = m, .k = k, .own = own, .w = w, .s = s },
            .m = m,
            .free = free,
            .draws = draws,
            .slot_bufs = bufs,
            .tower = v,
        };
        errdefer x.feats.deinit(gpa);
        try x.addFeatures(1);
        return x;
    }

    fn addFeatures(x: *D, n: usize) !void {
        const t = x.tower orelse return;
        const mark = x.feats.items.len;
        errdefer x.dropFeatures(mark);
        try x.feats.ensureUnusedCapacity(x.gpa, n);
        for (0..n) |_| {
            x.feats.appendAssumeCapacity(try media.SlotFeats.alloc(x.d, t.limits.image_tokens, x.m.base.g.hidden, t.tower.c.deepstack_len));
        }
    }

    fn dropFeatures(x: *D, left: usize) void {
        while (x.feats.items.len > left) {
            var sf = x.feats.pop().?;
            sf.free();
        }
    }

    pub fn deinit(x: *D) void {
        cuda.completion.drain(x.d, x.e.s, "qwen3_vl backend did not drain before freeing graphs and buffers");
        x.graphs.clear();
        x.dropFeatures(0);
        x.feats.deinit(x.gpa);
        var it = x.lanes.valueIterator();
        while (it.next()) |l| x.freeLaneState(l);
        if (x.pool) |*p| p.deinit();
        x.lanes.deinit(x.gpa);
        for (x.slot_bufs) |*b| b.free();
        x.gpa.free(x.slot_bufs);
        x.gpa.free(x.free);
        x.draws.deinit(x.gpa);
    }

    fn freeLaneState(x: *D, l: *Lane) void {
        if (x.pool) |*p| p.finish(&l.lease);
        l.rows.deinit(x.gpa);
        if (l.med) |*md| md.deinit();
        if (l.local_injects.len > 0) x.gpa.free(l.local_injects);
        if (l.held_spans.len > 0) x.gpa.free(l.held_spans);
        l.med = null;
        l.local_injects = &.{};
        l.held_spans = &.{};
    }

    pub fn attach(x: *D, extra: usize, n: usize) !void {
        if (x.pool != null) return error.BadAttach;
        x.graphs.clear();
        const mark = x.feats.items.len;
        try x.addFeatures(extra);
        errdefer x.dropFeatures(mark);
        try x.m.attach(x.e.s, extra, n);
        x.pool = try kv.Pool.init(x.gpa, n, x.m.base.pageBytes());
    }

    pub fn backend(x: *D) be.Backend {
        return .{ .ptr = x, .vtable = &vtable, .first_before_draft = true };
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .cancel_prefill = cancelPrefill,
        .first = first,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .release = release,
        .reports_fill = true,
    };

    pub fn facts(_: *const D) lanes.Model {
        return .{
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = false,
            .speculate = false,
            .hidden_rows = true,
            .batch_rows = round_rows,
            .max_streams = round_rows,
        };
    }

    fn self(ptr: *anyopaque) *D {
        return @ptrCast(@alignCast(ptr));
    }

    fn freeSlot(x: *const D) ?usize {
        return std.mem.indexOfScalar(bool, x.free[0..x.m.base.slots], true);
    }

    pub fn admits(x: *const D, prompt_len: usize, max_new: usize) bool {
        if (prompt_len + max_new > x.m.base.context) return true;
        const p = x.pool orelse return false;
        return x.freeSlot() != null and p.fits(pages.pagesFor(prompt_len, max_new));
    }

    const Map = struct {
        x: *D,
        slot: usize,
        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const m: *const Map = @ptrCast(@alignCast(ctx));
            try m.x.m.base.mapPages(m.x.e.s, m.slot, ids[from..], from);
        }
    };

    fn reach(x: *D, l: *Lane, end: usize) !void {
        const p = if (x.pool) |*p| p else return error.NoPages;
        const n = pages.pagesOf(end);
        if (n <= l.lease.ids.items.len) return;
        var map: Map = .{ .x = x, .slot = l.slot };
        try p.cover(&l.lease, n, .{ .ctx = &map, .write = Map.write });
    }

    fn takeSlot(x: *D, lease: *kv.Lease, prompt_len: usize, max_new: usize) !usize {
        const p = if (x.pool) |*p| p else return error.NoPages;
        const slot = x.freeSlot() orelse return error.NoFreeSlot;
        try p.promise(lease, pages.pagesFor(prompt_len, max_new));
        return slot;
    }

    fn runForward(x: *D, chains: []const pass.Chain, prompt: bool, head0: usize, heads: usize) !void {
        var e = x.e;
        e.graphs = &x.graphs;
        try pass.forward(e, chains, prompt, head0, heads);
    }

    pub const Snapshots = snapshot.Hooks(D);

    fn resumeAt(x: *D, l: *Lane, s: *Stream, prompt_len: usize) !usize {
        const raw = s.reuse.saved orelse return 0;
        const state: *const snapshot.Saved = @ptrCast(@alignCast(raw));
        if (state.at == s.reuse.at and state.at > 0 and state.at < prompt_len) {
            try snapshot.restore(&x.m.base, x.e.s, l.slot, state);
            l.delta = state.delta;
            s.cached = state.at;
            return state.at;
        }
        s.reuse_failed = true;
        return 0;
    }

    fn setupMedia(x: *D, l: *Lane, s: *Stream, from: usize) !void {
        if (s.images.len == 0) return;
        const t = x.tower orelse return error.DenseServedWithoutVision;
        const sf = &x.feats.items[l.slot];
        const cancel = struct {
            fn f(ctx: *anyopaque) bool {
                const st: *const Stream = @ptrCast(@alignCast(ctx));
                return st.isCancelled();
            }
        }.f;
        var med = try media.prepare(x.gpa, t, sf, s.prompt(), s.images, from, cancel, s);
        errdefer med.deinit();

        var uncached_count: usize = 0;
        for (s.images) |im| {
            if (@as(usize, im.at) + im.tokens > from) uncached_count += 1;
        }
        const spans = try x.gpa.alloc(dense.images.Span, uncached_count);
        errdefer x.gpa.free(spans);
        const locs = try x.gpa.alloc(dense.pass.Inject, @max(uncached_count, 1));
        errdefer x.gpa.free(locs);

        var row_off: usize = 0;
        var idx: usize = 0;
        for (s.images) |im| {
            if (@as(usize, im.at) + im.tokens > from) {
                spans[idx] = .{ .first = im.at, .rows = im.tokens, .at = row_off };
                row_off += im.tokens;
                idx += 1;
            }
        }
        l.med = med;
        l.delta = med.delta;
        l.held_spans = spans;
        l.local_injects = locs;
        l.held_base = sf.main.ptr;
        l.held_hidden = x.m.base.g.hidden;
    }

    fn chunkInjects(l: *const Lane, at: usize, end: usize) []const dense.pass.Inject {
        var n: usize = 0;
        for (l.held_spans) |sp| {
            const sp_first = @max(at, sp.first);
            const sp_last = @min(end, sp.first + sp.rows);
            if (sp_last <= sp_first) continue;
            l.local_injects[n] = .{
                .row = sp_first - at,
                .rows = sp_last - sp_first,
                .src = l.held_base + (sp.at + (sp_first - sp.first)) * l.held_hidden * 2,
            };
            n += 1;
        }
        return l.local_injects[0..n];
    }

    fn opening(x: *D, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (p.len + @as(usize, s.max_new) > x.m.base.context) return error.PastContext;
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            var lease: kv.Lease = .{};
            const slot = x.takeSlot(&lease, p.len, s.max_new) catch |e| {
                x.lanes.removeByPtr(got.key_ptr);
                return e;
            };
            x.free[slot] = false;
            got.value_ptr.* = .{
                .slot = slot,
                .last = x.slot_bufs[2 * slot].ptr,
                .rule = x.slot_bufs[2 * slot + 1].ptr,
                .lease = lease,
            };
        }
        const l = got.value_ptr;
        errdefer x.dropLane(s);
        try x.reach(l, p.len);
        l.sampled = false;
        if (s.sampling) |sp| if (sp.temperature > 0) {
            const r = cuda.sample.Rule.from(lanes.gpu_rule.rule(sp));
            try dense.model.put(x.d, x.e.s, l.rule, std.mem.asBytes(&r));
            l.sampled = true;
        };
        s.cached = 0;
        l.delta = 0;
        const from = try x.resumeAt(l, s, p.len);
        try x.setupMedia(l, s, from);
        l.fill = from;
        s.fill_at.store(@intCast(from), .monotonic);
        return l;
    }

    fn chunk(x: *D, s: *Stream, l: *Lane, max_step: usize) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(@intCast(at));
            return error.Cancelled;
        }
        var end = @min(p.len, @min(at + max_step, (at / prompt_rows + 1) * prompt_rows));
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        const len = end - at;

        var ch: pass.Chain = .{
            .slot = l.slot,
            .p0 = at,
            .delta = l.delta,
            .tokens = p[at..end],
            .images = chunkInjects(l, at, end),
        };
        if (l.med) |*med| {
            const n = p.len;
            ch.pos3 = .{
                med.pos[0..n][at..end],
                med.pos[n .. 2 * n][at..end],
                med.pos[2 * n .. 3 * n][at..end],
            };
            ch.src = med.src[at..end];
            const sf = &x.feats.items[l.slot];
            for (0..med.deep_len) |di| ch.deep[di] = sf.deep[di].ptr;
        }

        try x.runForward(&.{ch}, true, len - 1, @intFromBool(done));
        if (done) {
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last, x.m.base.s.logits, x.m.base.g.vocab * 2, x.e.s.handle), "cuMemcpyDtoDAsync");
            if (l.med) |*md| {
                md.deinit();
                l.med = null;
            }
            if (l.local_injects.len > 0) x.gpa.free(l.local_injects);
            if (l.held_spans.len > 0) x.gpa.free(l.held_spans);
            l.local_injects = &.{};
            l.held_spans = &.{};
        }
        s.fill_at.store(@intCast(end), .monotonic);
        l.fill = if (done) null else end;
        if (done) l.len = p.len;
        if (s.reuse.hook) |hk| {
            if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) hk.at(hk.ptr, s, @intCast(end));
        }
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l, prompt_rows)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, budget: u32) anyerror!bool {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l, if (budget > 0) @min(prompt_rows, @as(usize, budget)) else prompt_rows);
    }

    fn cancelPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        self(ptr).dropLane(s);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.draws.handle();
        try x.draws.rows(l.sampled, l.rule, l.last, 0, 1, position, h.at, 0);
        return h.h;
    }

    fn value(x: *D, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| x.draws.read(h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const t = try x.value(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        try x.reach(l, l.len + 1);
        try x.runForward(&.{.{ .slot = l.slot, .p0 = l.len, .delta = l.delta, .tokens = &.{t} }}, false, 0, 1);
        l.len += 1;
        const h = x.draws.handle();
        try x.draws.rows(l.sampled, l.rule, x.m.base.s.logits, 0, 1, position, h.at, 0);
        return h.h;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        return self(ptr).draws.read(h);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        if (windows.len > round_rows) return error.RoundTooWide;
        const chains = try x.gpa.alloc(pass.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        for (windows, chains) |w, *c| {
            if (w.held != 0) return error.NoHeldDrafts;
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
            try x.reach(l, l.base + l.rows.items.len);
            c.* = .{ .slot = l.slot, .p0 = l.base, .delta = l.delta, .tokens = l.rows.items };
            total += l.rows.items.len;
        }
        if (total > round_rows) return error.RoundTooWide;
        try x.runForward(chains, false, 0, total);
        var at: usize = 0;
        var sampled = false;
        for (windows) |w| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            @memset(x.draws.greedy[dense.draws.ring + at ..][0..n], !l.sampled);
            sampled = sampled or l.sampled;
            at += n;
        }
        if (total > 0) try x.draws.pickRange(x.m.base.s.logits, 0, total, dense.draws.ring);
        if (sampled) try x.draws.finite(dense.draws.ring, total);
        at = 0;
        for (windows, 0..) |w, i| {
            const l = x.lanes.getPtr(w.stream).?;
            if (l.sampled) try x.draws.draw(l.rule, x.m.base.s.logits, at, l.rows.items.len, w.positions[0], dense.draws.ring + at, i);
            at += l.rows.items.len;
        }
        var got: [round_rows]u32 = undefined;
        try x.draws.tokens(dense.draws.ring, got[0..total]);
        at = 0;
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            @memcpy(o.sampled[0..n], got[at..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |r, j| if (r != j) return error.ChainsOnly;
            l.len = l.base + path.len;
        }
    }

    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }

    fn dropLane(x: *D, s: *const Stream) void {
        if (x.lanes.fetchRemove(s)) |kv_entry| {
            var l = kv_entry.value;
            x.m.base.unmapPages(l.slot);
            x.free[l.slot] = true;
            x.freeLaneState(&l);
        }
    }
};
