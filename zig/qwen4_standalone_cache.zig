//! Memory-bounded LRU prefix cache for standalone Qwen4 sessions (Metal and Vulkan) over `qwen4/snapshot.zig`.
const std = @import("std");
const snap_mod = @import("src/families/qwen4/snapshot.zig");

pub const max_slots: usize = 8;
pub const default_margin: u64 = 512 << 20;
pub const default_max_bytes: u64 = 4 << 30;

/// Safe automatic prefix-cache budget from remaining GPU memory past the opened engine (0 when opted out or tight).
pub fn budgetFor(remaining: u64, enabled: bool) u64 {
    if (!enabled or remaining <= default_margin) return 0;
    return @min((remaining - default_margin) / 2, default_max_bytes);
}

pub const Restore = struct {
    matched: usize = 0,
    has_logits: bool = false,
};

/// Generic LRU prefix-state cache over any `qwen4/engine.zig.Engine(G)` storage backend.
pub fn Cache(comptime E: type) type {
    const B = E.Storage;
    const Snap = snap_mod.Snapshot(B);

    return struct {
        const Self = @This();
        const Entry = struct {
            snap: Snap,
            tick: u64 = 0,
            retired: bool = false,
        };

        a: std.mem.Allocator,
        budget: u64,
        used: u64 = 0,
        clock: u64 = 0,
        key: [32]u8 = @splat(0x51),
        entries: [max_slots]?Entry = @splat(null),

        pub fn init(a: std.mem.Allocator, budget: u64) Self {
            return .{ .a = a, .budget = budget };
        }

        pub fn on(c: *const Self) bool {
            return c.budget > 0;
        }

        pub fn deinit(c: *Self) void {
            for (&c.entries) |*slot| {
                if (slot.*) |*e| {
                    const charged = e.snap.charged;
                    e.snap.close() catch continue;
                    c.used -|= charged;
                    slot.* = null;
                }
            }
        }

        fn lastTensor(engine: *const E, slot: *const E.Slot) E.Tensor {
            return .{
                .buffer = slot.last,
                .offset = 0,
                .rows = 1,
                .width = engine.c.vocab,
                .kind = .bf16,
            };
        }

        fn reclaimRetired(c: *Self) void {
            for (&c.entries) |*slot| {
                if (slot.*) |*e| {
                    if (!e.retired) continue;
                    const charged = e.snap.charged;
                    e.snap.close() catch continue;
                    c.used -|= charged;
                    slot.* = null;
                }
            }
        }

        fn retainFailed(c: *Self, dst_idx: usize, snap_in: Snap) void {
            var snap = snap_in;
            snap.ready = false;
            snap.last_valid = false;
            snap.close() catch {
                c.used += snap.charged;
                c.entries[dst_idx] = .{ .snap = snap, .tick = 0, .retired = true };
                return;
            };
        }

        /// Restores the longest matching prefix state into `slot`, including exact logits when `matched == tokens.len`.
        pub fn restore(c: *Self, engine: *E, slot: *E.Slot, tokens: []const u32) !Restore {
            if (c.budget == 0 or tokens.len == 0) return .{};
            var best_idx: ?usize = null;
            var best_len: usize = 0;
            for (c.entries, 0..) |entry_opt, i| {
                const e = entry_opt orelse continue;
                if (e.retired or !e.snap.ready or e.snap.at == 0 or e.snap.at > tokens.len) continue;
                if (e.snap.at == tokens.len and !e.snap.last_valid) continue;
                if (!std.mem.eql(u32, e.snap.tokens, tokens[0..e.snap.at])) continue;
                if (best_idx == null or e.snap.at > best_len) {
                    best_idx = i;
                    best_len = e.snap.at;
                }
            }
            const idx = best_idx orelse return .{};
            const e = &c.entries[idx].?;
            c.clock += 1;
            e.tick = c.clock;
            const exact = e.snap.at == tokens.len and e.snap.last_valid;
            try engine.gpu.begin();
            errdefer {
                engine.fail();
                engine.gpu.discard();
            }
            if (exact) {
                try e.snap.restoreWithLogits(&slot.state, c.key, lastTensor(engine, slot));
                slot.has_logits = true;
            } else {
                try e.snap.restore(&slot.state, c.key);
                slot.has_logits = false;
            }
            try engine.gpu.submit();
            try engine.backend.drain();
            return .{ .matched = e.snap.at, .has_logits = exact };
        }

        /// Best-effort snapshot save of `slot.state` (with final logits when available); never fails a served reply.
        pub fn save(c: *Self, engine: *E, slot: *E.Slot, with_logits: bool) void {
            if (c.budget == 0) return;
            c.reclaimRetired();
            if (!engine.healthy() or slot.state.phase != .ready or slot.state.pos == 0) return;
            const cost = Snap.charge(&slot.state) catch return;
            if (cost > c.budget) return;

            const hist = slot.state.history();
            const want_logits = with_logits and slot.has_logits;
            for (&c.entries) |*slot_opt| {
                if (slot_opt.*) |*e| {
                    if (e.retired) continue;
                    if (e.snap.at == hist.len and std.mem.eql(u32, e.snap.tokens, hist)) {
                        c.clock += 1;
                        e.tick = c.clock;
                        if (e.snap.last_valid or !want_logits) return;
                        const charged = e.snap.charged;
                        e.snap.close() catch return;
                        c.used -|= charged;
                        slot_opt.* = null;
                        break;
                    }
                }
            }

            while (c.freeSlot() == null or c.used + cost > c.budget) {
                if (!c.evictOldest()) return;
            }
            const dst_idx = c.freeSlot() orelse return;
            var snap = Snap.open(c.a, &slot.state, c.key, c.budget - c.used) catch return;
            engine.gpu.begin() catch {
                c.retainFailed(dst_idx, snap);
                return;
            };
            const ok = blk: {
                if (want_logits) {
                    snap.captureWithLogits(&slot.state, c.key, lastTensor(engine, slot)) catch break :blk false;
                } else {
                    snap.capture(&slot.state, c.key) catch break :blk false;
                }
                engine.gpu.submit() catch break :blk false;
                engine.backend.drain() catch break :blk false;
                break :blk true;
            };
            if (!ok) {
                engine.gpu.discard();
                c.retainFailed(dst_idx, snap);
                return;
            }
            c.clock += 1;
            c.used += snap.charged;
            c.entries[dst_idx] = .{ .snap = snap, .tick = c.clock };
        }

        fn freeSlot(c: *const Self) ?usize {
            for (c.entries, 0..) |e, i| {
                if (e == null) return i;
            }
            return null;
        }

        fn evictOldest(c: *Self) bool {
            var victim: ?usize = null;
            var oldest: u64 = std.math.maxInt(u64);
            for (c.entries, 0..) |entry_opt, i| {
                const e = entry_opt orelse continue;
                if (e.retired) continue;
                if (victim == null or e.tick < oldest) {
                    victim = i;
                    oldest = e.tick;
                }
            }
            const idx = victim orelse return false;
            const e = &c.entries[idx].?;
            const charged = e.snap.charged;
            e.snap.close() catch return false;
            c.used -|= charged;
            c.entries[idx] = null;
            return true;
        }
    };
}

/// Pure host LRU + matching policy testable without any GPU device or Qwen4 weight buffers.
pub const PolicyIndex = struct {
    pub const Slot = struct {
        valid: bool = false,
        has_logits: bool = false,
        tick: u64 = 0,
        bytes: u64 = 0,
        tokens: std.ArrayList(u32) = .empty,
    };

    a: std.mem.Allocator,
    budget: u64,
    used: u64 = 0,
    clock: u64 = 0,
    slots: [max_slots]Slot = @splat(.{}),

    pub fn init(a: std.mem.Allocator, budget: u64) PolicyIndex {
        return .{ .a = a, .budget = budget };
    }

    pub fn deinit(self: *PolicyIndex) void {
        for (&self.slots) |*s| s.tokens.deinit(self.a);
    }

    pub fn bestMatch(self: *PolicyIndex, tokens: []const u32) Restore {
        if (self.budget == 0 or tokens.len == 0) return .{};
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.slots, 0..) |s, i| {
            if (!s.valid or s.tokens.items.len == 0 or s.tokens.items.len > tokens.len) continue;
            if (s.tokens.items.len == tokens.len and !s.has_logits) continue;
            if (!std.mem.eql(u32, s.tokens.items, tokens[0..s.tokens.items.len])) continue;
            if (best_idx == null or s.tokens.items.len > best_len) {
                best_idx = i;
                best_len = s.tokens.items.len;
            }
        }
        const idx = best_idx orelse return .{};
        self.clock += 1;
        self.slots[idx].tick = self.clock;
        return .{ .matched = best_len, .has_logits = best_len == tokens.len and self.slots[idx].has_logits };
    }

    pub fn record(self: *PolicyIndex, tokens: []const u32, bytes: u64, has_logits: bool) !bool {
        if (self.budget == 0 or tokens.len == 0 or bytes > self.budget) return false;
        for (&self.slots) |*s| {
            if (s.valid and std.mem.eql(u32, s.tokens.items, tokens)) {
                self.clock += 1;
                s.tick = self.clock;
                if (has_logits) s.has_logits = true;
                return true;
            }
        }
        while (self.freeSlot() == null or self.used + bytes > self.budget) {
            var victim: ?usize = null;
            var oldest: u64 = std.math.maxInt(u64);
            for (self.slots, 0..) |s, i| {
                if (s.valid and (victim == null or s.tick < oldest)) {
                    victim = i;
                    oldest = s.tick;
                }
            }
            const idx = victim orelse return false;
            self.used -|= self.slots[idx].bytes;
            self.slots[idx].valid = false;
            self.slots[idx].tokens.clearRetainingCapacity();
        }
        const dst = self.freeSlot() orelse return false;
        self.slots[dst].tokens.clearRetainingCapacity();
        try self.slots[dst].tokens.appendSlice(self.a, tokens);
        self.clock += 1;
        self.slots[dst].valid = true;
        self.slots[dst].has_logits = has_logits;
        self.slots[dst].tick = self.clock;
        self.slots[dst].bytes = bytes;
        self.used += bytes;
        return true;
    }

    fn freeSlot(self: *const PolicyIndex) ?usize {
        for (self.slots, 0..) |s, i| if (!s.valid) return i;
        return null;
    }
};

test "qwen4 standalone prefix cache: budget auto-sizes safely and respects opt-out" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 0), budgetFor(16 * gib, false));
    try std.testing.expectEqual(@as(u64, 0), budgetFor(default_margin, true));
    try std.testing.expectEqual(4 * gib, budgetFor(20 * gib, true));
    try std.testing.expectEqual((2 * gib - default_margin) / 2, budgetFor(2 * gib, true));
}

test "qwen4 standalone prefix cache: exact match requires saved logits, prefix match and LRU eviction stay bounded" {
    var idx = PolicyIndex.init(std.testing.allocator, 200);
    defer idx.deinit();
    // Save prompt without logits: usable as prefix of a longer prompt, not as exact match.
    try std.testing.expect(try idx.record(&.{ 1, 2, 3 }, 100, false));
    try std.testing.expectEqual(Restore{ .matched = 0, .has_logits = false }, idx.bestMatch(&.{ 1, 2, 3 }));
    try std.testing.expectEqual(Restore{ .matched = 3, .has_logits = false }, idx.bestMatch(&.{ 1, 2, 3, 4 }));
    // Upgrade with logits: exact match now succeeds with has_logits = true.
    try std.testing.expect(try idx.record(&.{ 1, 2, 3 }, 100, true));
    try std.testing.expectEqual(Restore{ .matched = 3, .has_logits = true }, idx.bestMatch(&.{ 1, 2, 3 }));
    // Second entry fits inside 200-byte cap; third evicts oldest.
    try std.testing.expect(try idx.record(&.{ 1, 2, 3, 4, 5 }, 100, true));
    try std.testing.expectEqual(Restore{ .matched = 5, .has_logits = true }, idx.bestMatch(&.{ 1, 2, 3, 4, 5 }));
    try std.testing.expect(try idx.record(&.{ 9, 8, 7 }, 120, true));
    try std.testing.expect(idx.used <= 200);
    // Entry larger than budget is safely skipped without error.
    try std.testing.expect(!(try idx.record(&.{ 4, 5 }, 201, true)));
}

test "qwen4 standalone prefix cache: real Snapshot eviction and logits-upgrade accounting stay exact" {
    const a = std.testing.allocator;
    const cfg = @import("src/families/qwen4/config.zig");
    const state_mod = @import("src/families/qwen4/state.zig");
    const arena_mod = @import("src/families/qwen4/arena.zig");
    const support = @import("src/families/qwen4/state_test.zig");

    const FakeEngine = struct {
        pub const Storage = support.Backend;
        pub const Tensor = arena_mod.Arena(Storage).Tensor;
        pub const Slot = struct {
            state: state_mod.State(Storage),
            last: Storage.Buffer,
            has_logits: bool = false,
        };
        const Gpu = struct {
            pub fn begin(_: *@This()) !void {}
            pub fn submit(_: *@This()) !void {}
            pub fn discard(_: *@This()) void {}
        };
        c: *const cfg.Config,
        backend: *Storage,
        gpu: Gpu = .{},
        failed: bool = false,
        pub fn healthy(e: *const @This()) bool {
            return !e.failed;
        }
        pub fn fail(e: *@This()) void {
            e.failed = true;
        }
    };
    const RealCache = Cache(FakeEngine);
    const Snap = snap_mod.Snapshot(support.Backend);

    const Helper = struct {
        fn prep(slot: *FakeEngine.Slot, tokens: []const u32, logit_byte: u8, has_logits: bool) !void {
            try slot.state.reset();
            try slot.state.begin(tokens.len);
            try support.complete(&slot.state, tokens);
            try slot.state.keep(tokens.len);
            @memset(slot.last, logit_byte);
            slot.has_logits = has_logits;
        }
        fn retained(cache: *const RealCache) struct { count: usize, bytes: u64 } {
            var count: usize = 0;
            var bytes: u64 = 0;
            for (cache.entries) |opt| {
                const e = opt orelse continue;
                count += 1;
                bytes += e.snap.charged;
            }
            return .{ .count = count, .bytes = bytes };
        }
    };

    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("src/families/qwen4/fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: support.Backend = .{};
    defer b.fail_drain = false;
    var st = try state_mod.State(support.Backend).open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer st.close() catch unreachable;
    const last_buf = try b.allocate(c.vocab * 2);
    defer b.release(last_buf);
    var slot: FakeEngine.Slot = .{ .state = st, .last = last_buf };
    defer st = slot.state;
    var eng: FakeEngine = .{ .c = &c, .backend = &b };

    try Helper.prep(&slot, &.{ 1, 2 }, 0x11, true);
    const entry_cost = try Snap.charge(&slot.state);

    // (1) Eviction: budget = 2 entries; saving 4 entries must never exceed budget or corrupt accounting.
    var cache = RealCache.init(a, entry_cost * 2);
    defer cache.deinit();
    const prompts = [_][2]u32{ .{ 1, 2 }, .{ 3, 4 }, .{ 5, 6 }, .{ 7, 8 } };
    for (prompts, 0..) |pr, idx| {
        try Helper.prep(&slot, &pr, @intCast(0x20 + idx), true);
        cache.save(&eng, &slot, true);
        const r = Helper.retained(&cache);
        try std.testing.expectEqual(r.bytes, cache.used);
        try std.testing.expect(r.bytes <= cache.budget);
        try std.testing.expect(r.count <= 2);
        try std.testing.expectEqual(2 + r.count, b.live);
    }
    try std.testing.expectEqual(@as(usize, 2), Helper.retained(&cache).count);
    @memset(slot.last, 0);
    try slot.state.reset();
    const hit = try cache.restore(&eng, &slot, &.{ 7, 8 });
    try std.testing.expectEqual(Restore{ .matched = 2, .has_logits = true }, hit);
    for (slot.last[0 .. c.vocab * 2]) |byte| try std.testing.expectEqual(@as(u8, 0x23), byte);
    cache.deinit();
    try std.testing.expectEqual(@as(u64, 0), cache.used);
    try std.testing.expectEqual(@as(usize, 2), b.live);

    // (2) Logits-upgrade: upgrading an existing non-logits entry must preserve exact retained byte accounting.
    var up = RealCache.init(a, entry_cost * 2);
    defer up.deinit();
    try Helper.prep(&slot, &.{ 10, 11 }, 0x41, false);
    up.save(&eng, &slot, false);
    try Helper.prep(&slot, &.{ 12, 13 }, 0x42, true);
    up.save(&eng, &slot, true);
    try std.testing.expectEqual(entry_cost * 2, up.used);

    try Helper.prep(&slot, &.{ 10, 11 }, 0x55, true);
    up.save(&eng, &slot, true);
    const after_up = Helper.retained(&up);
    try std.testing.expectEqual(@as(usize, 2), after_up.count);
    try std.testing.expectEqual(after_up.bytes, up.used);
    try std.testing.expectEqual(entry_cost * 2, up.used);
    try std.testing.expectEqual(@as(usize, 4), b.live);

    // Saving a third entry must evict {12, 13} while staying strictly within budget.
    try Helper.prep(&slot, &.{ 14, 15 }, 0x66, true);
    up.save(&eng, &slot, true);
    const after_third = Helper.retained(&up);
    try std.testing.expectEqual(@as(usize, 2), after_third.count);
    try std.testing.expectEqual(after_third.bytes, up.used);
    try std.testing.expect(after_third.bytes <= up.budget);

    @memset(slot.last, 0);
    try slot.state.reset();
    const up_hit = try up.restore(&eng, &slot, &.{ 10, 11 });
    try std.testing.expectEqual(Restore{ .matched = 2, .has_logits = true }, up_hit);
    for (slot.last[0 .. c.vocab * 2]) |byte| try std.testing.expectEqual(@as(u8, 0x55), byte);

    // (3) Failed drain on close during eviction keeps accounting and live buffers intact.
    b.fail_drain = true;
    try Helper.prep(&slot, &.{ 16, 17 }, 0x77, true);
    up.save(&eng, &slot, true);
    try std.testing.expectEqual(entry_cost * 2, up.used);
    try std.testing.expectEqual(@as(usize, 2), Helper.retained(&up).count);
    try std.testing.expectEqual(@as(usize, 4), b.live);
    b.fail_drain = false;
    up.deinit();
    try std.testing.expectEqual(@as(u64, 0), up.used);
    try std.testing.expectEqual(@as(usize, 2), b.live);

    // (4) Failed drain during newly captured snapshot retains owner and reclaims cleanly with zero leaks.
    var rec = RealCache.init(a, entry_cost * 2);
    defer rec.deinit();
    b.fail_drain = true;
    try Helper.prep(&slot, &.{ 21, 22 }, 0x88, true);
    rec.save(&eng, &slot, true);
    try std.testing.expectEqual(@as(usize, 3), b.live);
    try std.testing.expectEqual(entry_cost, rec.used);
    try std.testing.expectEqual(Restore{}, try rec.restore(&eng, &slot, &.{ 21, 22 }));
    rec.deinit();
    try std.testing.expectEqual(@as(usize, 3), b.live);
    try std.testing.expectEqual(entry_cost, rec.used);
    b.fail_drain = false;
    try Helper.prep(&slot, &.{ 23, 24 }, 0x99, true);
    rec.save(&eng, &slot, true);
    try std.testing.expectEqual(@as(usize, 3), b.live);
    try std.testing.expectEqual(entry_cost, rec.used);
    rec.deinit();
    try std.testing.expectEqual(@as(u64, 0), rec.used);
    try std.testing.expectEqual(@as(usize, 2), b.live);
}
