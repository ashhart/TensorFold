//! Paged hybrid fake backend for preemption tests: KV pages, recurrent state, SHA-256 swap, and grammar helper.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const fake = @import("fake.zig");
const grammar = @import("grammar.zig");
const keyBits = @import("sampling.zig").keyBits;
const Stream = @import("stream.zig").Stream;

pub const vocab: u32 = 64;
pub const page_size: u32 = 4;
const init_rec: u64 = 0x243f6a8885a308d3;

pub fn pagesFor(n: usize) u32 {
    return if (n == 0) 0 else @intCast((n + page_size - 1) / page_size);
}

pub fn stepRec(st: u64, pos: usize, tok: u32) u64 {
    const w = [_]u64{ st, @intCast(pos), tok };
    return std.hash.Wyhash.hash(0x51a7, std.mem.sliceAsBytes(&w));
}

pub fn freshRec(tokens: []const u32) u64 {
    var r = init_rec;
    for (tokens, 0..) |tok, i| r = stepRec(r, i, tok);
    return r;
}

fn nextTok(rec: u64, s: *const Stream, pos: u64, seen_a: []const u32, seen_b: []const u32, mask: []const u32) !u32 {
    var h = std.hash.Wyhash.hash(pos, std.mem.asBytes(&rec));
    if (s.sampling) |smp| h ^= keyBits(smp.seed, pos, 0);
    var pick: u32 = @intCast(h % vocab);
    if (s.penalties.active() and (std.mem.indexOfScalar(u32, seen_a, pick) != null or std.mem.indexOfScalar(u32, seen_b, pick) != null))
        pick = (pick + 7) % vocab;
    if (mask.len == 0) return pick;
    for (0..vocab) |off| {
        const c: u32 = @intCast((pick + off) % vocab);
        if (c / 32 < mask.len and (mask[c / 32] & (@as(u32, 1) << @intCast(c % 32))) != 0) return c;
    }
    return error.EmptyMask;
}

/// Deterministic grammar matcher whose allowed token residue advances with every committed token.
pub const ModGrammar = struct {
    salt: usize,
    step: usize = 0,
    pub fn constraint(g: *ModGrammar) grammar.Constraint {
        return grammar.Constraint.init(.{ .ptr = g, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = noDrafts, .free = noop } }, 2, null);
    }
    fn accept(p: *anyopaque, tok: u32) anyerror!bool {
        const g: *ModGrammar = @ptrCast(@alignCast(p));
        if ((tok + g.salt + g.step) % 3 != 0) return false;
        g.step += 1;
        return true;
    }
    fn rollback(p: *anyopaque, n: usize) anyerror!void {
        @as(*ModGrammar, @ptrCast(@alignCast(p))).step -= n;
    }
    fn terminated(_: *anyopaque) bool {
        return false;
    }
    fn fill(p: *anyopaque, words: []u32) anyerror!void {
        const g: *ModGrammar = @ptrCast(@alignCast(p));
        for (words, 0..) |*w, wi| {
            var bits: u32 = 0;
            for (0..32) |b| if ((wi * 32 + b + g.salt + g.step) % 3 == 0) {
                bits |= @as(u32, 1) << @intCast(b);
            };
            w.* = bits;
        }
    }
    fn noDrafts(_: *anyopaque, _: []u32) anyerror!usize {
        return 0;
    }
    fn noop(_: *anyopaque) void {}
};

const SwapBuf = struct { bytes: []u8 };
const Lane = struct {
    history: std.ArrayList(u32) = .empty,
    rec: u64 = init_rec,
    held: std.ArrayList(u32) = .empty,
    base: usize = 0,
    rows: std.ArrayList(u32) = .empty,
    row_recs: std.ArrayList(u64) = .empty,
    pages: u32 = 0,
    fn deinit(l: *Lane, a: Allocator) void {
        l.history.deinit(a);
        l.held.deinit(a);
        l.rows.deinit(a);
        l.row_recs.deinit(a);
    }
};

/// Paged hybrid backend with KV + recurrent state, SHA-256 swap export/restore, and leak counters.
pub const PagedFake = struct {
    a: Allocator,
    total_pages: u32,
    used_pages: u32 = 0,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    drawn: std.ArrayList(u32) = .empty,
    final_rec: std.AutoHashMapUnmanaged(*Stream, u64) = .empty,
    live_swaps: usize = 0,
    corrupt_next_swap: bool = false,
    restore_order: std.ArrayList([]const u8) = .empty,

    pub fn deinit(x: *PagedFake) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| l.deinit(x.a);
        x.lanes.deinit(x.a);
        x.drawn.deinit(x.a);
        x.final_rec.deinit(x.a);
        x.restore_order.deinit(x.a);
    }
    pub fn backend(x: *PagedFake) be.Backend {
        return .{ .ptr = x, .penalties = true, .chunk_invariant = true, .vtable = &.{ .prefill = prefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .grow = grow, .keep = keep, .draft = draft, .held = heldDrafts, .unspeculate = unspeculate, .release = release, .pool_stats = poolStats, .stream_pages = streamPages, .evict_lane = evictLane, .restore_lane = restoreLane, .drop_swap = dropSwap } };
    }
    fn self(p: *anyopaque) *PagedFake {
        return @ptrCast(@alignCast(p));
    }
    fn poolStats(p: *anyopaque) be.PoolStats {
        const x = self(p);
        return .{ .free_pages = x.total_pages - x.used_pages, .total_pages = x.total_pages };
    }
    fn streamPages(p: *anyopaque, s: *Stream) u32 {
        return if (self(p).lanes.getPtr(s)) |l| l.pages else 0;
    }
    fn read(p: *anyopaque, h: u64) anyerror!u32 {
        return self(p).drawn.items[@intCast(h)];
    }
    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.Unsupported;
    }
    fn heldDrafts(p: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        @memcpy(out, self(p).lanes.getPtr(s).?.held.items[0..out.len]);
    }
    fn unspeculate(p: *anyopaque, s: *Stream) anyerror!void {
        if (self(p).lanes.getPtr(s)) |l| l.held.clearRetainingCapacity();
    }
    fn first(p: *anyopaque, s: *Stream, pos: u64) anyerror!u64 {
        return firstMasked(p, s, pos, &.{});
    }
    fn firstMasked(p: *anyopaque, s: *Stream, pos: u64, mask: []const u32) anyerror!u64 {
        const x = self(p);
        try x.drawn.append(x.a, try nextTok(x.lanes.getPtr(s).?.rec, s, pos, &.{}, &.{}, mask));
        return x.drawn.items.len - 1;
    }
    fn prefill(p: *anyopaque, s: *Stream) anyerror!void {
        const x = self(p);
        const need = pagesFor(s.prompt().len);
        if (x.used_pages + need > x.total_pages) return error.LaneMemory;
        var l: Lane = .{ .pages = need, .rec = freshRec(s.prompt()) };
        errdefer l.deinit(x.a);
        try l.history.appendSlice(x.a, s.prompt());
        try x.lanes.put(x.a, s, l);
        x.used_pages += need;
    }
    fn grow(p: *anyopaque, w: be.Window) bool {
        const x = self(p);
        const l = x.lanes.getPtr(w.stream) orelse return false;
        const need = pagesFor(l.history.items.len + w.rows());
        if (need <= l.pages) return true;
        if (x.used_pages + (need - l.pages) > x.total_pages) return false;
        x.used_pages += need - l.pages;
        l.pages = need;
        return true;
    }
    fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(p);
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            l.base = l.history.items.len;
            l.rows.clearRetainingCapacity();
            l.row_recs.clearRetainingCapacity();
            try l.rows.append(x.a, w.pending);
            try l.rows.appendSlice(x.a, l.held.items[0..w.held]);
            try l.rows.appendSlice(x.a, w.tokens);
            @memcpy(o.drafts, l.rows.items[1..]);
            const words = if (w.masks.len > 0) w.masks.len / l.rows.items.len else 0;
            const prev_emitted = l.history.items[w.stream.prompt_len..l.base];
            var cur = l.rec;
            for (l.rows.items, 0..) |tok, r| {
                cur = stepRec(cur, l.base + r, tok);
                try l.row_recs.append(x.a, cur);
                o.sampled[r] = try nextTok(cur, w.stream, w.positions[r], prev_emitted, l.rows.items[0 .. r + 1], if (words > 0) w.masks[r * words ..][0..words] else &.{});
            }
            try l.history.appendSlice(x.a, l.rows.items);
            l.rec = cur;
        }
    }
    fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(p);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse continue;
            l.history.shrinkRetainingCapacity(l.base);
            for (path) |r| try l.history.append(x.a, l.rows.items[r]);
            l.rec = l.row_recs.items[path[path.len - 1]];
            const need = pagesFor(l.history.items.len);
            if (l.pages > need) {
                x.used_pages -= l.pages - need;
                l.pages = need;
            }
        }
    }
    fn draft(p: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(p);
        for (requests) |r| {
            const l = x.lanes.getPtr(r.stream).?;
            l.held.clearRetainingCapacity();
            var cur = if (r.rows) |path| l.row_recs.items[path[path.len - 1]] else l.rec;
            var len: usize = if (r.rows) |path| l.base + path.len else l.history.items.len;
            const pending = if (r.first) |f| switch (f) {
                .handle => |h| x.drawn.items[@intCast(h)],
                .value => |v| v,
            } else r.follow[r.follow.len - 1];
            cur = stepRec(cur, len, pending);
            len += 1;
            for (0..r.depth) |j| {
                var tok = try nextTok(cur, r.stream, r.position + j, r.stream.emitted(), l.held.items, &.{});
                if ((r.position + j) % 4 == 0) tok = (tok + 1) % vocab;
                try l.held.append(x.a, tok);
                cur = stepRec(cur, len, tok);
                len += 1;
            }
        }
    }
    fn evictLane(p: *anyopaque, s: *Stream) anyerror!be.SwapHandle {
        const x = self(p);
        const l = x.lanes.getPtr(s) orelse return error.MissingLane;
        const count: usize = @intCast(s.cache_len);
        const raw = try x.a.alloc(u8, 8 + count * 4);
        errdefer x.a.free(raw);
        @memcpy(raw[0..8], std.mem.asBytes(&l.rec));
        @memcpy(raw[8..], std.mem.sliceAsBytes(l.history.items[0..count]));
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});
        const buf = try x.a.create(SwapBuf);
        // Every allocation is made: only now does the lane leave the map and give back its pages.
        if (x.corrupt_next_swap) {
            x.corrupt_next_swap = false;
            raw[0] ^= 0x01;
        }
        buf.* = .{ .bytes = raw };
        var kv = x.lanes.fetchRemove(s).?;
        x.used_pages -= kv.value.pages;
        kv.value.deinit(x.a);
        x.live_swaps += 1;
        return .{ .ptr = buf, .digest = digest, .pages = pagesFor(count) };
    }
    fn restoreLane(p: *anyopaque, s: *Stream, swap: be.SwapHandle) anyerror!void {
        const x = self(p);
        const buf: *SwapBuf = @ptrCast(@alignCast(swap.ptr));
        var actual: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(buf.bytes, &actual, .{});
        if (!std.mem.eql(u8, &actual, &swap.digest)) return error.SwapDigestMismatch;
        if (x.used_pages + swap.pages > x.total_pages) return error.LaneMemory;
        var l: Lane = .{ .pages = swap.pages };
        errdefer l.deinit(x.a);
        @memcpy(std.mem.asBytes(&l.rec), buf.bytes[0..8]);
        try l.history.resize(x.a, (buf.bytes.len - 8) / 4);
        @memcpy(std.mem.sliceAsBytes(l.history.items), buf.bytes[8..]);
        try x.lanes.ensureUnusedCapacity(x.a, 1);
        try x.restore_order.ensureUnusedCapacity(x.a, 1);
        // Nothing below can fail: on any error above the swap is still the caller's and no lane was published.
        x.lanes.putAssumeCapacityNoClobber(s, l);
        x.used_pages += swap.pages;
        x.restore_order.appendAssumeCapacity(s.id);
        dropSwap(p, swap);
    }
    fn dropSwap(p: *anyopaque, swap: be.SwapHandle) void {
        const x = self(p);
        const buf: *SwapBuf = @ptrCast(@alignCast(swap.ptr));
        x.a.free(buf.bytes);
        x.a.destroy(buf);
        x.live_swaps -= 1;
    }
    fn release(p: *anyopaque, s: *Stream) void {
        const x = self(p);
        if (x.lanes.fetchRemove(s)) |kv| {
            var l = kv.value;
            x.final_rec.put(x.a, s, l.rec) catch {};
            x.used_pages -= l.pages;
            l.deinit(x.a);
        }
    }
};

pub fn makeCfg(a: Allocator, drafts: u32, batch_streams: u32) !Config {
    var costs: [16]Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.5 * @as(f64, @floatFromInt(w)) };
    var cfg = try Config.init(a, .{ .exact_width = 16, .gpu_tokens = true, .mtp = drafts > 0, .speculate = drafts > 0, .drafts = drafts, .window_costs = &costs, .mtp_step_ms = 0.2, .plain_guard = false, .batch_rows = 64, .max_streams = batch_streams, .draft_streams = true }, 16, drafts);
    cfg.timed = false;
    cfg.pipelined = false;
    return cfg;
}

/// Self-contained test rig pairing Config, PagedFake, FixedClock, and Engine.
pub const Rig = struct {
    a: Allocator,
    cfg: Config,
    target: PagedFake,
    clock: fake.FixedClock = .{},
    e: Engine = undefined,
    pub fn create(a: Allocator, drafts: u32, batch: u32, pages: u32) !*Rig {
        const r = try a.create(Rig);
        errdefer a.destroy(r);
        r.* = .{ .a = a, .cfg = try makeCfg(a, drafts, batch), .target = .{ .a = a, .total_pages = pages } };
        r.e = Engine.init(a, &r.cfg, r.target.backend(), r.clock.clock());
        return r;
    }
    pub fn destroy(r: *Rig) void {
        r.e.deinit();
        r.target.deinit();
        r.cfg.deinit(r.a);
        r.a.destroy(r);
    }
};
