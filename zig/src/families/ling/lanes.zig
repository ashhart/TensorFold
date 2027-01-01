//! Ling-3.1-flash's CUDA lane backend (as GLM's cuda_lanes.zig, one process): a slot per stream, shared verify.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("engine.zig");
const dc = @import("native_dspark_config.zig");
const llada3_spec = @import("cuda_llada3_spec.zig");

const be = lanes.backend;
const Engine = engine.Engine;

/// First tokens a handle names.
const ring = 1024;

/// The widest verify window: the pending token and 15 drafts (copies from the prompt's own text).
pub const max_rows = engine.window_rows;

const dspark_prior = [_]f64{ 0.90, 0.82, 0.74, 0.65, 0.56, 0.48, 0.40, 0.32 };
const dspark_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 35.0 },
    .{ .width = 2, .ms = 36.0 },
    .{ .width = 3, .ms = 37.0 },
    .{ .width = 4, .ms = 38.0 },
    .{ .width = 5, .ms = 39.0 },
};
const llada3_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 20.0 },
    .{ .width = 2, .ms = 22.0 },
    .{ .width = 4, .ms = 26.0 },
    .{ .width = 8, .ms = 33.0 },
    .{ .width = 16, .ms = 46.0 },
};

/// A stream's place: its sequence's slot, the rows its last verify left uncommitted, held drafts, fill pos.
const Lane = struct {
    slot: u32,
    pending_rows: ?usize = null,
    held: [max_rows]u32 = undefined,
    chances: [max_rows]f64 = undefined,
    held_n: usize = 0,
    first: ?u64 = null,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
};

pub const Lanes = struct {
    e: *Engine,
    whole: bool = false, // prompt passes run whole: no other stream's round between chunks (checks compare)
    mtp_confidence: ?f64 = null,
    shared: u64 = 0, // forwards that held several streams' windows (checks read it)
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    bits: ?cuda.HostBuffer = null, // grammar mask words (shared_rows rows), device-read on first use
    bits_dev: u64 = 0,

    pub fn deinit(self: *Lanes) void {
        if (self.bits) |*b| b.free();
        self.lanes.deinit(self.e.gpa);
    }

    /// A window's grammar rows (rows of the vocabulary's words) at row `row` of the bits, device-read; 0 for none.
    pub fn putBits(self: *Lanes, row: usize, rows: usize, masks: []const u32) !u64 {
        if (masks.len == 0) return 0;
        const words = (self.e.c.vocab + 31) / 32;
        if (masks.len != rows * words or row + rows > engine.shared_rows) return error.InvalidGrammarMasks;
        if (self.bits == null) {
            var buf = try cuda.HostBuffer.allocMapped(self.e.d, engine.shared_rows * words * 4);
            errdefer buf.free();
            self.bits_dev = try buf.device();
            self.bits = buf;
        }
        @memcpy(self.bits.?.slice(u32)[row * words ..][0..masks.len], masks);
        return self.bits_dev + row * words * 4;
    }

    pub fn backend(self: *Lanes) be.Backend {
        return .{ .ptr = self, .vtable = if (self.whole) &whole_vt else &steps_vt };
    }

    const whole_vt: be.Backend.VTable = .{
        .prefill = prefillFn,
        .first = firstFn,
        .first_masked = firstMaskedFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .held = heldFn,
        .probabilities = chancesFn,
        .release = releaseFn,
    };
    const steps_vt: be.Backend.VTable = vt: {
        var v = whole_vt;
        v.prefill_step = prefillStepFn;
        break :vt v;
    };

    /// Round loop facts: exact windows of max_rows, optional DSpark or native LLaDA3 self-spec drafter.
    pub fn facts(self: *const Lanes) lanes.Model {
        if (self.e.dspark) |ds| return modelFacts(true, ds.c.depth(), ds.w.has_conf, self.mtp_confidence);
        if (self.e.hasLlada3SelfSpec()) {
            const depth: u32 = @min(self.e.c.llada3_block_size - 1, max_rows - 1);
            return .{
                .exact_width = max_rows,
                .gpu_tokens = false,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .fixed_draft_block = true,
                .drafts = depth,
                .draft_prior = llada3_spec.prior[0..@min(depth, llada3_spec.prior.len)],
                .mtp_step_ms = 2.8,
                .draft_step_ms = 2.8,
                .plain_guard = false,
                .draft_streams = false,
                .window_costs = &llada3_window_costs,
                .lone_verify_costs = true,
                .hidden_rows = true,
                .batch_rows = engine.shared_rows,
                .max_streams = engine.max_shared,
            };
        }
        return modelFacts(false, 0, false, self.mtp_confidence);
    }

    pub fn modelFacts(head: bool, depth: u32, has_conf: bool, mtp_confidence: ?f64) lanes.Model {
        return .{
            .exact_width = max_rows,
            .gpu_tokens = false,
            .mtp = head,
            .speculate = head,
            .speculate_early = false,
            .fixed_draft_block = head,
            .shared_heads = false,
            .copy_first = head,
            .drafts = depth,
            .draft_prior = if (head) dspark_prior[0..@min(depth, dspark_prior.len)] else &.{},
            .draft_streams = head,
            .mtp_step_ms = if (head) 0.5 else 0,
            .draft_probabilities = head and has_conf,
            .draft_confidence = if (head and has_conf) mtp_confidence else null,
            .draft_slack = depth,
            .window_costs = if (head) &dspark_window_costs else &.{},
            .window_costs_lone = head,
            .lone_verify_costs = head,
            .hidden_rows = true,
            .batch_rows = engine.shared_rows,
            .max_streams = engine.max_shared,
        };
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    /// The lowest slot no stream holds.
    fn freeSlot(self: *const Lanes) u32 {
        var slot: u32 = 0;
        while (true) : (slot += 1) {
            var it = self.lanes.valueIterator();
            const taken = while (it.next()) |l| {
                if (l.slot == slot) break true;
            } else false;
            if (!taken) return slot;
        }
    }

    /// The stream's lane; a new one takes the lowest free slot, chosen before the map holds its (unset) entry.
    pub fn claim(self: *Lanes, gpa: std.mem.Allocator, s: *const lanes.Stream) !*Lane {
        if (self.lanes.getPtr(s)) |l| return l;
        const slot = self.freeSlot();
        try self.lanes.put(gpa, s, .{ .slot = slot });
        return self.lanes.getPtr(s).?;
    }

    /// The stream's lane claimed and its sequence bound; a new lane is dropped if its sequence cannot be made.
    pub fn seat(self: *Lanes, s: *const lanes.Stream) !*Lane {
        const known = self.lanes.contains(s);
        const l = try self.claim(self.e.gpa, s);
        self.e.bind(l.slot) catch |err| {
            if (!known) _ = self.lanes.remove(s); // so the release after a failed admission names no unmade slot
            return err;
        };
        return l;
    }

    /// The stream's sequence bound, its last verify committed (`kept` rows, else all of them).
    fn bind(self: *Lanes, s: *const lanes.Stream, kept: ?usize) !*Lane {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        try self.e.bind(l.slot);
        if (l.pending_rows) |rows| try self.e.keep(kept orelse rows);
        l.pending_rows = null;
        return l;
    }

    fn cancelled(ptr: ?*anyopaque) bool {
        return @as(*lanes.Stream, @ptrCast(@alignCast(ptr.?))).isCancelled();
    }

    fn cancelOf(s: *lanes.Stream) engine.Cancel {
        return .{ .ptr = s, .check = cancelled };
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const self = of(ptr);
        const from = try self.opening(s);
        const first = try self.e.prefill(s.prompt(), from, cancelOf(s), marksOf(s));
        self.lanes.getPtr(s).?.first = self.take(first);
    }

    /// One prompt chunk (fillOne runs other rounds between); returns true once the first token is drawn.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, cap: u32) anyerror!bool {
        _ = cap; // chunks follow the engine's own prompt plan (chunk_invariant stays false)
        const self = of(ptr);
        const going: ?usize = if (self.lanes.getPtr(s)) |l| l.fill else null;
        const at = going orelse try self.e.prefillStart(s.prompt().len, try self.opening(s));
        const l = self.lanes.getPtr(s).?;
        try self.e.bind(l.slot);
        errdefer l.fill = null;
        const step = try self.e.prefillChunk(s.prompt(), at, cancelOf(s), marksOf(s));
        if (step.first) |first| {
            l.first = self.take(first);
            l.fill = null;
            return true;
        }
        l.fill = step.at;
        return false;
    }

    /// Start prompt pass: bind slot with fresh sequence, encode any images, and optional kept-state resume.
    fn opening(self: *Lanes, s: *lanes.Stream) !?engine.Resume {
        const ids = s.prompt();
        if (ids.len + s.max_new + max_rows >= self.e.capacity) return error.PromptTooLong;
        if (s.images.len > 0 and self.e.images == null) return error.NoVision;
        const l = try self.seat(s);
        l.pending_rows = null;
        l.held_n = 0;
        l.first = null;
        l.fill = null;
        try self.e.begin(s.sampling);
        s.cached = 0;
        const from = self.resumeFrom(s, ids.len);
        if (s.images.len > 0) try self.e.encodeImages(s.images, ids.len, if (from) |r| r.at else 0);
        return from;
    }

    fn marksOf(s: *lanes.Stream) ?engine.Marks {
        return if (s.reuse.marks.len == 0) null else .{ .at = s.reuse.marks, .ctx = s, .call = keptAt };
    }

    /// The stream's kept state, where its prompt pass starts (null: none, or no longer held).
    fn resumeFrom(self: *Lanes, s: *lanes.Stream, len: usize) ?engine.Resume {
        const saved = s.reuse.saved orelse return null;
        const k: *const engine.Kept = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len or !self.e.holds(k.id)) {
            s.reuse_failed = true;
            return null;
        }
        s.cached = k.at;
        return .{ .id = k.id, .at = k.at };
    }

    /// The prompt pass stands at a mark: the lane host keeps the state there (native.snap_save).
    fn keptAt(ctx: *anyopaque, at: u32) void {
        const s: *lanes.Stream = @ptrCast(@alignCast(ctx));
        if (s.reuse.hook) |k| k.at(k.ptr, s, at);
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        return l.first orelse error.NoFirstToken;
    }

    /// The first token drawn again among `mask`'s allowed tokens (prefill drew it unmasked); a fresh handle to it.
    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        const bits = try self.putBits(0, 1, mask);
        if (bits == 0) return error.InvalidGrammarMasks;
        try self.e.bind(l.slot);
        return self.take(try self.e.redrawFirst(@intCast(position), bits));
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        _ = ptr;
        _ = s;
        _ = feed;
        _ = position;
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = of(ptr);
        if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
        return self.drawn[handle % ring];
    }

    /// A window's ids (pending token, then held or copied drafts) checked against the bound sequence's position.
    fn windowIds(self: *Lanes, l: *const Lane, w: be.Window, ids: *[max_rows]u32) ![]const u32 {
        if (w.parents != null) return error.TreesNotBuilt;
        const rows = w.rows();
        if (rows > max_rows) return error.WindowTooWide;
        if (w.held > l.held_n) return error.NoHeldDrafts;
        const pos = self.e.pos();
        for (w.positions, 0..) |p, r| if (p != pos + 1 + r) return error.PositionMismatch;
        const drafts = if (w.held > 0) l.held[0..w.held] else w.tokens;
        ids[0] = w.pending;
        @memcpy(ids[1..][0..drafts.len], drafts);
        return ids[0..rows];
    }

    /// Each window in its own forward on its stream's sequence (the core sends one when no forward is shared).
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        if (windows.len > 1) return self.verifyShared(windows, out);
        for (windows, out) |w, *o| {
            const l = try self.bind(w.stream, null);
            var ids: [max_rows]u32 = undefined;
            const got = try self.windowIds(l, w, &ids);
            const bits = try self.putBits(0, got.len, w.masks);
            try self.e.verifyMasked(got, bits, o.sampled[0..got.len]);
            @memcpy(o.drafts[0 .. got.len - 1], got[1..]);
            l.pending_rows = got.len;
        }
    }

    /// A round's windows in one forward (Engine.verifyShared), each stream's rows on its own sequence.
    fn verifyShared(self: *Lanes, windows: []const be.Window, out: []be.Verified) !void {
        if (windows.len > engine.max_shared) return error.WindowTooWide;
        var parts: [engine.max_shared]engine.Part = undefined;
        var ids: [engine.max_shared][max_rows]u32 = undefined;
        var lane: [engine.max_shared]*Lane = undefined;
        var row: usize = 0;
        for (windows, out[0..windows.len], 0..) |w, o, k| {
            lane[k] = try self.bind(w.stream, null);
            const got = try self.windowIds(lane[k], w, &ids[k]);
            const bits = try self.putBits(row, got.len, w.masks);
            parts[k] = .{ .slot = lane[k].slot, .ids = got, .out = o.sampled[0..got.len], .bits = bits };
            row += got.len;
        }
        try self.e.verifyShared(parts[0..windows.len]);
        self.shared += 1;
        for (out[0..windows.len], parts[0..windows.len], lane[0..windows.len]) |*o, p, l| {
            @memcpy(o.drafts[0 .. p.ids.len - 1], p.ids[1..]);
            l.pending_rows = p.ids.len;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = of(ptr);
        for (windows, paths) |w, path| {
            if (path.len == 0) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.TreesNotBuilt;
            _ = try self.bind(w.stream, path.len);
        }
    }

    fn value(self: *const Lanes, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| self.drawn[h % ring],
            .value => |v| v,
        };
    }

    /// DSpark or native LLaDA3 self-spec drafting: commit kept rows on each stream, then propose drafts.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        const use_ds = self.e.dspark != null;
        const use_ss = !use_ds and self.e.hasLlada3SelfSpec();
        if (!use_ds and !use_ss) return error.NoDraftHead;
        const max_depth: usize = if (use_ds) self.e.dspark.?.c.depth() else @min(@as(usize, self.e.c.llada3_block_size - 1), max_rows - 1);
        for (requests) |r| {
            const l = try self.bind(r.stream, if (r.rows) |rows| rows.len else null);
            const anchor = self.e.pos();
            if (r.position != anchor + 1) return error.PositionMismatch;
            if (r.lanes != null) return error.TreesNotBuilt;
            const pending = if (r.rows) |rows| blk: {
                for (rows, 0..) |row, j| if (row != j) return error.TreesNotBuilt;
                break :blk r.follow[rows.len - 1];
            } else self.value(r.first orelse return error.NoFirstToken);
            const depth = @min(r.depth, max_depth);
            if (depth == 0) {
                l.held_n = 0;
                continue;
            }
            if (use_ds) {
                var confs: [dc.max_block]f32 = undefined;
                try self.e.draft(pending, anchor, depth, l.held[0..depth], confs[0..depth], null);
                for (0..depth) |i| l.chances[i] = confs[i];
            } else {
                try self.e.draftLlada3(pending, depth, l.held[0..depth]);
            }
            l.held_n = depth;
        }
    }

    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const l = of(ptr).lanes.getPtr(s) orelse return error.UnknownStream;
        if (out.len > l.held_n) return error.NoHeldDrafts;
        @memcpy(out, l.held[0..out.len]);
    }

    fn chancesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        const self = of(ptr);
        const ds = self.e.dspark orelse return false;
        if (!ds.w.has_conf) return false;
        const l = self.lanes.getPtr(s) orelse return false;
        if (l.held_n == 0) return false;
        const n = @min(out.len, l.held_n);
        var reach: f64 = 1.0;
        for (out[0..n], l.chances[0..n]) |*o, p| {
            reach *= p;
            o.* = reach;
        }
        for (out[n..]) |*o| o.* = 0;
        return true;
    }

    /// The stream left the rounds: its sequence freed (slot 0 stays for the next stream).
    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        const kv = self.lanes.fetchRemove(s) orelse return;
        self.e.release(kv.value.slot);
        if (self.lanes.count() == 0) self.e.idle() catch |err| std.log.err("the other ranks' idle step: {s}", .{@errorName(err)});
    }
};

/// A stand-in stream key: claim hashes the address and never reads through it.
fn key(i: usize) *const lanes.Stream {
    return @ptrFromInt(i * 4096);
}

/// Claim slots over cleared buckets holding slot 0 (release builds leave newly inserted values intact).
pub fn slotCheck(gpa: std.mem.Allocator) !void {
    var ll: Lanes = .{ .e = undefined };
    defer ll.lanes.deinit(gpa);
    for (1..9) |i| try ll.lanes.put(gpa, key(i), .{ .slot = 0 });
    ll.lanes.clearRetainingCapacity();
    const want = [_]struct { k: usize, slot: u32 }{ .{ .k = 1, .slot = 0 }, .{ .k = 2, .slot = 1 }, .{ .k = 1, .slot = 0 }, .{ .k = 3, .slot = 2 } };
    for (want) |w| if ((try ll.claim(gpa, key(w.k))).slot != w.slot) return error.SlotTaken;
    if (!ll.lanes.remove(key(1))) return error.SlotTaken;
    if ((try ll.claim(gpa, key(4))).slot != 0 or (try ll.claim(gpa, key(5))).slot != 3) return error.SlotTaken;
}

test "a new stream takes the lowest free slot, a known one keeps its own, a released one's goes to the next" {
    try slotCheck(std.testing.allocator);
}

test "DSpark lane facts keep shared_heads off without shared prices and expose lone window costs" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |head| {
        const depth: u32 = if (head) 4 else 0;
        var cfg = try lanes.Config.init(gpa, Lanes.modelFacts(head, depth, head, null), max_rows, max_rows - 1);
        defer cfg.deinit(gpa);
        try cfg.checkSharedPrices();
        try std.testing.expect(!cfg.shared_heads);
        try std.testing.expect(cfg.shared_costs.empty());
        try std.testing.expectEqual(head, cfg.family_mtp);
        try std.testing.expectEqual(head, cfg.k.fixed_draft_block);
        try std.testing.expectEqual(depth, cfg.most_drafts);
        if (head) {
            try std.testing.expect(cfg.verifyCosts(1).get(5) != null);
            try std.testing.expect(cfg.node_probabilities);
        }
    }
}

test "structured grammar hooks expose first_masked and reject malformed mask slices fail-closed" {
    var e: Engine = undefined;
    e.c.vocab = 64;
    var ll: Lanes = .{ .e = &e };
    try std.testing.expect(ll.backend().vtable.first_masked != null);
    try std.testing.expectEqual(@as(u64, 0), try ll.putBits(0, 1, &.{}));
    const short = [_]u32{1};
    try std.testing.expectError(error.InvalidGrammarMasks, ll.putBits(0, 1, &short));
    const ok = [_]u32{ 1, 2 };
    try std.testing.expectError(error.InvalidGrammarMasks, ll.putBits(engine.shared_rows, 1, &ok));
}
