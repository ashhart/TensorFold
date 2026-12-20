//! Muse-Glimmer-1.5-30B CUDA `lanes.backend.Backend` adapter for verbatim BF16/FP16, fractional_q4, and DFlash-2.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const fwd = @import("cuda_forward.zig");
const snap = @import("cuda_snapshot.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

pub const max_window: usize = 16;
pub const prompt_rows: usize = 512;
pub const round_rows: usize = 64;
const handle_ring: usize = 2048;

const df_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 9.5 },   .{ .width = 2, .ms = 9.6 },   .{ .width = 3, .ms = 9.7 },   .{ .width = 4, .ms = 9.8 },
    .{ .width = 5, .ms = 9.9 },   .{ .width = 6, .ms = 10.0 },  .{ .width = 7, .ms = 10.1 },  .{ .width = 8, .ms = 10.2 },
    .{ .width = 9, .ms = 10.3 },  .{ .width = 10, .ms = 10.4 }, .{ .width = 11, .ms = 10.5 }, .{ .width = 12, .ms = 10.6 },
    .{ .width = 13, .ms = 10.7 }, .{ .width = 14, .ms = 10.8 }, .{ .width = 15, .ms = 10.9 }, .{ .width = 16, .ms = 11.0 },
};

const df_prior = [_]f64{
    0.92, 0.86, 0.80, 0.74, 0.68, 0.62, 0.56, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.16,
};

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    fill: ?usize = null,
    rows: std.ArrayList(u32) = .empty,
    held: [max_window]u32 = @splat(0),
    held_count: usize = 0,
    last_logits: u64,
    last_pick: fwd.Pick = .{ .token = 0, .nonfinite = false },
    has_last_logits: bool = false,
};

pub const MuseGlimmer = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    engine: *fwd.Engine,
    lanes_map: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free_slots: []bool,
    slot_logits: []cuda.DeviceBuffer,
    host_logits: []f32,
    drawn: [handle_ring]u32 = @splat(0),
    next_handle: u64 = 0,

    pub fn openBytes(vocab: usize, streams: usize) u64 {
        return @as(u64, streams) * @as(u64, vocab) * @sizeOf(f32);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, engine: *fwd.Engine) !MuseGlimmer {
        const streams = engine.kv.streams;
        const vocab = engine.w.config.vocab;
        const free_slots = try gpa.alloc(bool, streams);
        errdefer gpa.free(free_slots);
        @memset(free_slots, true);
        const slot_logits = try gpa.alloc(cuda.DeviceBuffer, streams);
        errdefer gpa.free(slot_logits);
        var built: usize = 0;
        errdefer for (slot_logits[0..built]) |*b| b.free();
        for (slot_logits) |*b| {
            b.* = try cuda.DeviceBuffer.alloc(d, vocab * @sizeOf(f32));
            built += 1;
        }
        const host_logits = try gpa.alloc(f32, vocab);
        errdefer gpa.free(host_logits);
        return .{
            .gpa = gpa,
            .d = d,
            .engine = engine,
            .free_slots = free_slots,
            .slot_logits = slot_logits,
            .host_logits = host_logits,
        };
    }

    pub fn deinit(x: *MuseGlimmer) void {
        var it = x.lanes_map.valueIterator();
        while (it.next()) |l| l.rows.deinit(x.gpa);
        x.lanes_map.deinit(x.gpa);
        for (x.slot_logits) |*b| b.free();
        x.gpa.free(x.slot_logits);
        x.gpa.free(x.free_slots);
        x.gpa.free(x.host_logits);
        x.* = undefined;
    }

    pub fn backend(x: *MuseGlimmer) be.Backend {
        return .{
            .ptr = x,
            .vtable = &vtable,
            .chunk_invariant = true,
            .keep_full_lone = x.engine.drafter != null,
        };
    }

    pub fn facts(x: *const MuseGlimmer) lanes.Model {
        if (x.engine.drafter) |dr| {
            const B = dr.c.block_size;
            return .{
                .root_copies = false,
                .context_copies = false,
                .exact_width = max_window,
                .gpu_tokens = false,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .plain_guard = false,
                .draft_streams = true,
                .drafts = B - 1,
                .mtp_step_ms = 0.14,
                .window_costs = df_window_costs[0..B],
                .draft_prior = df_prior[0..@min(B - 1, df_prior.len)],
                .hidden_rows = true,
                .batch_rows = round_rows,
                .max_streams = @intCast(@min(x.engine.kv.streams, round_rows)),
            };
        }
        return .{
            .root_copies = false,
            .context_copies = false,
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = false,
            .speculate = false,
            .hidden_rows = true,
            .batch_rows = round_rows,
            .max_streams = @intCast(@min(x.engine.kv.streams, round_rows)),
        };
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
        .held = heldFn,
        .release = release,
        .reports_fill = true,
    };

    fn self(ptr: *anyopaque) *MuseGlimmer {
        return @ptrCast(@alignCast(ptr));
    }

    fn takeSlot(x: *MuseGlimmer) !usize {
        for (x.free_slots, 0..) |*avail, i| {
            if (avail.*) {
                avail.* = false;
                return i;
            }
        }
        return error.NoFreeSlot;
    }

    fn openLane(x: *MuseGlimmer, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0) return error.VisionNotEnabled;
        const total_need = std.math.add(u64, @intCast(p.len), @intCast(s.max_new)) catch return error.PastContext;
        const with_win = std.math.add(u64, total_need, max_window) catch return error.PastContext;
        if (with_win > @as(u64, x.engine.kv.plan.context)) return error.PastContext;
        const gop = try x.lanes_map.getOrPut(x.gpa, s);
        if (!gop.found_existing) {
            const slot = x.takeSlot() catch |err| {
                x.lanes_map.removeByPtr(gop.key_ptr);
                return err;
            };
            gop.value_ptr.* = .{ .slot = slot, .last_logits = x.slot_logits[slot].ptr };
        }
        const l = gop.value_ptr;
        l.fill = 0;
        l.len = 0;
        l.held_count = 0;
        l.has_last_logits = false;
        s.cached = 0;
        if (s.reuse.saved) |saved| {
            const k: *const snap.Snap = @ptrCast(@alignCast(saved));
            const exact_end = (k.at == p.len);
            const can_resume = k.at == s.reuse.at and k.at > 0 and k.at <= p.len and
                (x.engine.drafter == null or k.has_drafter) and (!exact_end or k.last_logits != null);
            if (can_resume) {
                const dst_logits: u64 = if (exact_end) l.last_logits else 0;
                if (snap.restore(x.engine.kv, x.engine.drafter, x.engine.s, l.slot, k, dst_logits)) {
                    l.len = k.at;
                    l.fill = if (exact_end) null else k.at;
                    l.last_pick = k.last_pick;
                    l.has_last_logits = exact_end;
                    s.cached = k.at;
                } else |_| {
                    s.reuse_failed = true;
                }
            } else {
                s.reuse_failed = true;
            }
        }
        s.fill_at.store(@intCast(s.cached), .monotonic);
        return l;
    }

    fn runChunk(x: *MuseGlimmer, s: *Stream, l: *Lane, cap: u32) !bool {
        const p = s.prompt();
        const at = l.fill orelse return true;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(@intCast(at));
            return error.Cancelled;
        }
        const max_rows = if (x.engine.drafter) |dr| @min(x.engine.max_batch_rows, dr.max_ctx_rows) else x.engine.max_batch_rows;
        const limit = if (cap > 0) @min(@as(usize, cap), max_rows) else max_rows;
        var end = @min(p.len, at + limit);
        for (s.chunks) |cut| if (cut > at and cut < end) {
            end = cut;
        };
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk;
        };
        const done = end == p.len;
        const take = end - at;
        try x.engine.forwardChains(
            &.{.{ .slot = l.slot, .p0 = @intCast(at), .tokens = p[at..end] }},
            if (done) take - 1 else 0,
            @intFromBool(done),
        );
        if (x.engine.drafter) |dr| {
            try dr.encodeContextUpdate(x.engine.s, @intCast(l.slot), @intCast(take), x.engine.sc.positions);
        }
        if (done) {
            const bytes = x.engine.w.config.vocab * @sizeOf(f32);
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last_logits, x.engine.sc.logits, bytes, x.engine.s.handle), "cuMemcpyDtoDAsync");
            var pick: [1]fwd.Pick = undefined;
            try x.engine.readPicks(&pick);
            l.last_pick = pick[0];
            l.len = @intCast(p.len);
            l.fill = null;
            l.has_last_logits = true;
        } else {
            l.fill = end;
        }
        s.fill_at.store(@intCast(end), .monotonic);
        if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
            hk.at(hk.ptr, s, @intCast(end));
        };
        return done;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const l = self(ptr).lanes_map.getPtr(s) orelse return;
        if (l.fill) |at| s.keepInterruptedPrefill(@intCast(at));
    }

    pub fn saveState(x: *MuseGlimmer, owner: ?*anyopaque, at: u32) !*snap.Snap {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if ((l.fill orelse l.len) != at) return error.NotAtMark;
        return snap.save(
            x.gpa,
            x.engine.kv,
            x.engine.drafter,
            x.engine.s,
            l.slot,
            at,
            l.last_logits,
            l.last_pick,
            l.has_last_logits and l.fill == null,
        );
    }

    pub fn restoreState(x: *MuseGlimmer, owner: ?*anyopaque, k: *const snap.Snap) !void {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        try snap.restore(x.engine.kv, x.engine.drafter, x.engine.s, l.slot, k, if (k.last_logits != null) l.last_logits else 0);
        l.len = k.at;
        l.fill = k.at;
        l.last_pick = k.last_pick;
        l.has_last_logits = k.last_logits != null;
    }

    pub fn dropState(x: *MuseGlimmer, k: *snap.Snap) void {
        k.deinit(x.gpa);
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.openLane(s);
        errdefer x.dropLane(s);
        while (!try x.runChunk(s, l, 0)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes_map.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes_map.getPtr(s).? else try x.openLane(s);
        errdefer x.dropLane(s);
        return x.runChunk(s, l, max_rows);
    }

    fn drawToken(x: *MuseGlimmer, s: *const Stream, logits_ptr: u64, pick: fwd.Pick, position: u64) !u32 {
        if (pick.nonfinite) return error.NonFiniteLogits;
        const smp = s.sampling orelse return pick.token;
        if (smp.temperature <= 0.0) return pick.token;
        try x.engine.s.synchronize();
        try cuda.memory.download(x.d, logits_ptr, std.mem.sliceAsBytes(x.host_logits));
        return lanes.gpu_full.draw(x.gpa, x.host_logits, smp, @intCast(position - 1), null);
    }

    fn storeHandle(x: *MuseGlimmer, tok: u32) u64 {
        const h = x.next_handle;
        x.next_handle += 1;
        x.drawn[@intCast(h % handle_ring)] = tok;
        return h;
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const tok = try x.drawToken(s, l.last_logits, l.last_pick, position);
        return x.storeHandle(tok);
    }

    fn feedValue(x: *MuseGlimmer, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        const tok_in = try x.feedValue(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        const pick = try x.engine.decodeStep(l.slot, l.len, tok_in);
        if (x.engine.drafter) |dr| {
            try dr.encodeContextUpdate(x.engine.s, @intCast(l.slot), 1, x.engine.sc.positions);
        }
        l.len += 1;
        l.has_last_logits = false;
        const tok = try x.drawToken(s, x.engine.sc.logits, pick, position);
        return x.storeHandle(tok);
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next_handle or x.next_handle - h > handle_ring) return error.NoSuchToken;
        return x.drawn[@intCast(h % handle_ring)];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const chains = try x.gpa.alloc(fwd.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        if (windows.len != out.len) return error.BadWindow;
        for (windows, chains, out) |w, *c, o| {
            if (w.held != 0 and x.engine.drafter == null) return error.NoHeldDrafts;
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.held > l.held_count) return error.BadWindow;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.has_last_logits = false;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            if (w.held > 0) try l.rows.appendSlice(x.gpa, l.held[0..w.held]);
            if (w.tokens.len > 0) try l.rows.appendSlice(x.gpa, w.tokens);
            const n = l.rows.items.len;
            if (w.positions.len != n or o.sampled.len < n or o.drafts.len < n - 1) return error.BadWindow;
            for (w.positions, 0..) |pos, r| if (pos != l.base + @as(u64, r) + 1) return error.PositionMismatch;
            c.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            total += l.rows.items.len;
        }
        if (total > round_rows) return error.RoundTooWide;
        try x.engine.forwardChains(chains, 0, total);
        var picks: [round_rows]fwd.Pick = undefined;
        try x.engine.readPicks(picks[0..total]);
        const row_bytes: u64 = @as(u64, x.engine.w.config.vocab) * @sizeOf(f32);
        var at: usize = 0;
        for (windows, out) |w, o| {
            const l = x.lanes_map.getPtr(w.stream).?;
            const n = l.rows.items.len;
            for (0..n) |r| {
                const lp = x.engine.sc.logits + @as(u64, at + r) * row_bytes;
                o.sampled[r] = try x.drawToken(w.stream, lp, picks[at + r], w.positions[r]);
            }
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + @as(u64, n);
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.ChainsOnly;
            l.len = l.base + @as(u64, path.len);
        }
        if (x.engine.drafter) |dr| {
            var row_off: u32 = 0;
            for (windows, paths) |w, path| {
                const l = x.lanes_map.getPtr(w.stream).?;
                try dr.encodeContextUpdateAt(x.engine.s, @intCast(l.slot), row_off, @intCast(path.len), x.engine.sc.positions);
                row_off += @intCast(l.rows.items.len);
            }
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        const dr = x.engine.drafter orelse {
            for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
            return;
        };
        const max_d: usize = dr.c.block_size - 1;
        for (requests) |req| {
            if (req.lanes != null) return error.ChainsOnly;
            const l = x.lanes_map.getPtr(req.stream) orelse return error.UnknownStream;
            l.held_count = 0;
            if (req.depth == 0) continue;
            const d: usize = @min(@as(usize, req.depth), max_d);
            const anchor_tok: u32 = if (req.follow.len > 0)
                req.follow[req.follow.len - 1]
            else switch (req.first orelse return error.NoSuchToken) {
                .value => |id| id,
                .handle => |h| try read(ptr, h),
            };
            const pos0: u64 = req.position - 1;
            try dr.runDraft(x.engine.s, x.engine.w, @intCast(l.slot), anchor_tok, pos0, 0, 0, x.engine.use_graphs);
            try dr.readDrafts(x.engine.s, l.held[0..d]);
            l.held_count = d;
        }
    }

    fn heldFn(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const x = self(ptr);
        if (out.len == 0) return;
        const l = x.lanes_map.getPtr(s) orelse return error.UnknownStream;
        if (out.len > l.held_count) return error.NoHeldDrafts;
        @memcpy(out, l.held[0..out.len]);
    }

    fn dropLane(x: *MuseGlimmer, s: *const Stream) void {
        if (x.lanes_map.fetchRemove(s)) |entry| {
            var l = entry.value;
            x.free_slots[l.slot] = true;
            l.rows.deinit(x.gpa);
        }
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
