//! Muse-Glimmer-1.5-30B CUDA serving backend implementing `lanes.backend.Backend`.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const layout = @import("cuda_layout.zig");
const fwd = @import("cuda_forward.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

pub const prompt_rows: usize = 512;
pub const round_rows: usize = layout.max_logit_rows;
pub const max_window: usize = 16;
const handle_ring: usize = 1024;

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    fill: ?usize = null,
    rows: std.ArrayList(u32) = .empty,
    last_logits: u64,
    last_pick: fwd.Pick = .{ .token = 0, .nonfinite = false },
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
        return .{ .ptr = x, .vtable = &vtable, .chunk_invariant = true };
    }

    pub fn facts(x: *const MuseGlimmer) lanes.Model {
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
        .first = first,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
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
        s.cached = 0;
        s.fill_at.store(0, .monotonic);
        return l;
    }

    fn runChunk(x: *MuseGlimmer, s: *Stream, l: *Lane, cap: u32) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        const limit = if (cap > 0) @min(@as(usize, cap), x.engine.max_batch_rows) else x.engine.max_batch_rows;
        const end = @min(p.len, at + limit);
        const done = end == p.len;
        const take = end - at;
        try x.engine.forwardChains(
            &.{.{ .slot = l.slot, .p0 = @intCast(at), .tokens = p[at..end] }},
            if (done) take - 1 else 0,
            @intFromBool(done),
        );
        if (done) {
            const bytes = x.engine.w.config.vocab * @sizeOf(f32);
            try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(l.last_logits, x.engine.sc.logits, bytes, x.engine.s.handle), "cuMemcpyDtoDAsync");
            var pick: [1]fwd.Pick = undefined;
            try x.engine.readPicks(&pick);
            l.last_pick = pick[0];
            l.len = @intCast(p.len);
            l.fill = null;
        } else {
            l.fill = end;
        }
        s.fill_at.store(@intCast(end), .monotonic);
        return done;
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
        l.len += 1;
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
            if (w.held != 0) return error.NoHeldDrafts;
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes_map.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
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
    }

    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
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
