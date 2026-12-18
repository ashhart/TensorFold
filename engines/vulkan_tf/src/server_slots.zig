//! Sequential multi-slot serving: a small table of persistent contexts that
//! take turns on one live KV state. Each parked slot holds a full
//! `PrefixSnapshot` (KV pages, local window, conv history, DSpark drafter
//! state) plus its token history; activating a slot rebinds the live context
//! with zero copies on the paged-KV path.
const ServerEngine = @import("server.zig").ServerEngine;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const gpu = @import("gpu.zig");
const inkling2 = @import("inkling2.zig");
const os = @import("os.zig");
const std = @import("std");

pub const max_slots: usize = 16;

pub const Slot = struct {
    /// Full token history (prompt + generated) while bound or parked. Serves
    /// as the live session's `prev_tokens` while the slot is resident.
    tokens: std.ArrayListUnmanaged(u32) = .empty,
    /// Optional client-supplied session id. Bound slots are never evicted by
    /// anonymous requests; an unknown id refuses when no slot is free.
    session: ?[]u8 = null,
    /// Parked context snapshot (KV + conv + drafter). Null while the slot is
    /// live in the model and after a cold reset.
    snap: ?inkling2.PrefixSnapshot = null,
    last_used: u64 = 0,

    fn occupied(self: *const Slot) bool {
        return self.snap != null or self.session != null or self.tokens.items.len > 0;
    }
};

pub const SelectError = error{SlotsExhausted} || std.mem.Allocator.Error;

/// Worst-case device bytes for one fully-occupied parked slot: global KV
/// content, the sliding-window local KV + conv history copied into each
/// snapshot, and the DSpark drafter state when a drafter is attached.
pub fn slotContextBytes(m: *const inkling2.Inkling2Model) u64 {
    const ctx: u64 = m.max_context;
    const kv_head_bytes: u64 = @as(u64, inkling2.NUM_KV_HEADS) * inkling2.HEAD_DIM * 2;
    var total: u64 = 8 * 2 * kv_head_bytes * ctx;
    const local_toks: u64 = @min(ctx, inkling2.SWA_WINDOW);
    total += (inkling2.NUM_VISITS - 8) * 2 * kv_head_bytes * local_toks;
    const kv_dim: u64 = @as(u64, inkling2.NUM_KV_HEADS) * inkling2.HEAD_DIM;
    total += inkling2.NUM_VISITS * (6 * kv_dim * 4 + 6 * 2304 * 4);
    if (m.dspark_drafter != null) {
        total += 2 * ctx * kv_dim * 2;
        total += 4 * local_toks * kv_dim * 2;
        total += 2304 * 4;
    }
    return total;
}

fn envU32(name: [*:0]const u8) !?u32 {
    const text = os.getEnv(name) orelse return null;
    return try std.fmt.parseInt(u32, std.mem.trim(u8, text, " \t\n"), 10);
}

/// `VULKAN_TF_INK2_SLOTS` selects how many sequential context slots the
/// server keeps (1..max_slots, default 1). main.zig is over the file-length
/// gate, so this is an environment setting like VULKAN_TF_INK2_PAGED_KV.
pub fn slotCountFromEnv() !u32 {
    const n = (try envU32("VULKAN_TF_INK2_SLOTS")) orelse return 1;
    return std.math.clamp(n, 1, @as(u32, @intCast(max_slots)));
}

/// `VULKAN_TF_INK2_PREFIX_CACHE_TOKENS` overrides the shared snapshot
/// checkpoint budget in tokens; unset or 0 keeps the default.
pub fn prefixTokensFromEnv() !?u32 {
    const n = (try envU32("VULKAN_TF_INK2_PREFIX_CACHE_TOKENS")) orelse return null;
    return if (n == 0) null else n;
}

pub const SlotTable = struct {
    a: std.mem.Allocator,
    slots: []Slot,
    live: usize = 0,
    clock: u64 = 0,

    pub fn init(a: std.mem.Allocator, count: usize) !SlotTable {
        if (count == 0 or count > max_slots) return error.InvalidConfig;
        const slots = try a.alloc(Slot, count);
        for (slots) |*s| s.* = .{};
        return .{ .a = a, .slots = slots };
    }

    pub fn deinit(self: *SlotTable, ctx: anytype) void {
        for (self.slots) |*s| {
            s.tokens.deinit(self.a);
            if (s.session) |sid| self.a.free(sid);
            if (s.snap) |*sn| sn.deinit(self.a, ctx);
        }
        self.a.free(self.slots);
        self.slots = &.{};
        self.live = 0;
        self.clock = 0;
    }

    fn prefixLen(prompt: []const u32, tokens: []const u32) usize {
        if (tokens.len == 0 or tokens.len >= prompt.len) return 0;
        for (tokens, 0..) |t, i| {
            if (t != prompt[i]) return 0;
        }
        return tokens.len;
    }

    fn freeIdx(self: *const SlotTable) ?usize {
        var oldest: ?usize = null;
        for (self.slots, 0..) |*s, i| {
            if (s.occupied()) continue;
            if (oldest == null or s.last_used < self.slots[oldest.?].last_used) oldest = i;
        }
        return oldest;
    }

    /// Least-recently-used unbound slot, or null when every slot is pinned to
    /// an explicit session.
    fn lruUnbound(self: *const SlotTable) ?usize {
        var best: ?usize = null;
        for (self.slots, 0..) |*s, i| {
            if (s.session != null) continue;
            if (best == null or s.last_used < self.slots[best.?].last_used) best = i;
        }
        return best;
    }

    fn evict(self: *SlotTable, i: usize, ctx: anytype) void {
        const s = &self.slots[i];
        s.tokens.clearRetainingCapacity();
        if (s.session) |sid| {
            self.a.free(sid);
            s.session = null;
        }
        if (s.snap) |*sn| {
            sn.deinit(self.a, ctx);
            s.snap = null;
        }
    }

    fn bind(self: *SlotTable, i: usize, session_id: []const u8) !void {
        const s = &self.slots[i];
        const duped = try self.a.dupe(u8, session_id);
        if (s.session) |old| self.a.free(old);
        s.session = duped;
    }

    /// Pick the slot for this request. An explicit session id wins and pins
    /// its slot; anonymous prompts land on the longest-prefix match among
    /// unbound slots, else a free slot, else the LRU unbound slot (evicted).
    /// Refuses when every slot is pinned to another session.
    pub fn select(self: *SlotTable, prompt: []const u32, session_id: ?[]const u8, ctx: anytype) SelectError!usize {
        if (session_id) |sid| {
            if (sid.len > 0) {
                for (self.slots, 0..) |*s, i| {
                    if (s.session) |own| {
                        if (std.mem.eql(u8, own, sid)) return i;
                    }
                }
                if (self.freeIdx()) |i| {
                    try self.bind(i, sid);
                    return i;
                }
                if (self.lruUnbound()) |i| {
                    const duped = try self.a.dupe(u8, sid);
                    self.evict(i, ctx);
                    self.slots[i].session = duped;
                    return i;
                }
                return error.SlotsExhausted;
            }
        }
        var best: ?usize = null;
        var best_len: usize = 0;
        for (self.slots, 0..) |*s, i| {
            if (s.session != null) continue;
            const n = prefixLen(prompt, s.tokens.items);
            if (n > best_len or (n == best_len and n > 0 and i == self.live)) {
                best = i;
                best_len = n;
            }
        }
        if (best) |i| return i;
        if (self.freeIdx()) |i| return i;
        if (self.lruUnbound()) |i| {
            self.evict(i, ctx);
            return i;
        }
        return error.SlotsExhausted;
    }

    pub fn releaseSession(self: *SlotTable, session_id: []const u8, ctx: anytype) bool {
        for (self.slots, 0..) |*s, i| {
            if (s.session) |own| {
                if (std.mem.eql(u8, own, session_id)) {
                    self.evict(i, ctx);
                    return true;
                }
            }
        }
        return false;
    }

    fn rollbackToCheckpoint(self: *SlotTable, from: *Slot, ctx: anytype) void {
        if (from.snap) |*sn| {
            from.tokens.clearRetainingCapacity();
            from.tokens.appendSlice(self.a, sn.tokens) catch {
                sn.deinit(self.a, ctx);
                from.snap = null;
                from.tokens.clearRetainingCapacity();
            };
        } else {
            from.tokens.clearRetainingCapacity();
        }
    }

    pub fn activateModel(self: *SlotTable, m: anytype, target: usize) !void {
        if (target >= self.slots.len or self.live >= self.slots.len) return error.InvalidSlot;
        if (target == self.live) {
            const cur = &self.slots[target];
            if (cur.tokens.items.len == 0 and cur.snap == null and m.pos > 0) m.reset();
            cur.last_used = self.clock;
            self.clock +|= 1;
            return;
        }
        const from = &self.slots[self.live];
        if (m.pos > 0 and from.tokens.items.len == @as(usize, m.pos)) {
            if (m.savePrefixSnapshot(self.a, from.tokens.items)) |snap| {
                if (from.snap) |*old| old.deinit(self.a, m.ctx);
                from.snap = snap;
            } else |_| {
                self.rollbackToCheckpoint(from, m.ctx);
            }
        } else {
            self.rollbackToCheckpoint(from, m.ctx);
        }

        const to = &self.slots[target];
        if (to.snap) |*sn| {
            try m.restorePrefixSnapshot(sn);
        } else {
            m.reset();
        }
        self.live = target;
        to.last_used = self.clock;
        self.clock +|= 1;
    }

    /// Swap the resident context to `target`. The outgoing live slot parks its
    /// state in a snapshot when its token history is consistent with `pos`;
    /// on desync it falls back to its earlier checkpoint snapshot instead of
    /// losing the session outright.
    pub fn activate(self: *SlotTable, m: *inkling2.Inkling2Model, target: usize) !void {
        return self.activateModel(m, target);
    }
};

pub const Methods = struct {
    /// Select and activate the slot for this request; returns the slot's live
    /// token list to use as `prev_tokens`.
    pub fn activateSlot(self: *ServerEngine, prompt_ids: []const u32, session_id: ?[]const u8) !*std.ArrayListUnmanaged(u32) {
        const table = &self.slots.?;
        const ink2 = self.backend.inkling2;
        const idx = try table.select(prompt_ids, session_id, ink2.ctx);
        try table.activate(ink2, idx);
        return &table.slots[idx].tokens;
    }

    pub fn releaseSlotSession(self: *ServerEngine, session_id: []const u8) bool {
        if (self.slots) |*table| {
            return table.releaseSession(session_id, self.backend.inkling2.ctx);
        }
        return false;
    }
};

test "slot selection prefers bound sessions, prefix match, then free and LRU" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    var table = try SlotTable.init(a, 4);
    defer table.deinit(&ctx);

    const prompt_a = [_]u32{ 1, 2, 3, 4 };
    const prompt_a2 = [_]u32{ 1, 2, 3, 4, 5 };
    const prompt_b = [_]u32{ 9, 8, 7 };

    // First anonymous session parks on slot 0.
    try std.testing.expectEqual(@as(usize, 0), try table.select(&prompt_a, null, &ctx));
    try table.slots[0].tokens.appendSlice(a, &prompt_a);

    // A continuation matches the same slot by prefix.
    try std.testing.expectEqual(@as(usize, 0), try table.select(&prompt_a2, null, &ctx));

    // A second anonymous session takes a free slot.
    try std.testing.expectEqual(@as(usize, 1), try table.select(&prompt_b, null, &ctx));
    try table.slots[1].tokens.appendSlice(a, &prompt_b);

    // An explicit session binds a free slot and is re-selected.
    try std.testing.expectEqual(@as(usize, 2), try table.select(&prompt_b, "sess-x", &ctx));
    try std.testing.expectEqual(@as(usize, 2), try table.select(&prompt_b, "sess-x", &ctx));

    // Bound slots are invisible to anonymous prefix matching.
    try table.slots[2].tokens.appendSlice(a, &prompt_b);
    const idx = try table.select(&prompt_b, null, &ctx);
    try std.testing.expect(idx != 2);

    // Fill the table, pin everything, refuse the next explicit session.
    try table.bind(3, "sess-y");
    try table.bind(0, "sess-a");
    try table.bind(1, "sess-b");
    try std.testing.expectError(error.SlotsExhausted, table.select(&prompt_b, "sess-z", &ctx));

    // Releasing a pinned session frees its slot.
    try std.testing.expect(table.releaseSession("sess-y", &ctx));
    try std.testing.expectEqual(@as(usize, 3), try table.select(&prompt_b, "sess-z", &ctx));
}

test "anonymous LRU eviction keeps pinned slots" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    var table = try SlotTable.init(a, 2);
    defer table.deinit(&ctx);

    const p1 = [_]u32{ 1, 2 };
    const p2 = [_]u32{ 3, 4 };
    const p3 = [_]u32{ 5, 6 };

    try table.bind(0, "keep-me");
    table.slots[0].last_used = 1;
    try table.slots[1].tokens.appendSlice(a, &p1);
    table.slots[1].last_used = 2;

    // Anonymous requests may not evict the pinned slot; they reuse slot 1.
    try std.testing.expectEqual(@as(usize, 1), try table.select(&p2, null, &ctx));
    try std.testing.expect(table.slots[1].tokens.items.len == 0); // evicted, cold

    // A second pinned session evicts the anonymous slot.
    try std.testing.expectEqual(@as(usize, 1), try table.select(&p3, "other", &ctx));
    try std.testing.expectError(error.SlotsExhausted, table.select(&p3, "third", &ctx));
}

test "server_slots: bind OOM preserves prior session without UAF or double-free" {
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var ctx: gpu.Context = undefined;
    var table = try SlotTable.init(fa.allocator(), 2);
    defer table.deinit(&ctx);

    try table.bind(0, "original-session");
    fa.fail_index = fa.alloc_index;
    try std.testing.expectError(error.OutOfMemory, table.bind(0, "replacement-session"));
    fa.fail_index = std.math.maxInt(usize);

    try std.testing.expectEqualStrings("original-session", table.slots[0].session.?);
}

test "server_slots: select OOM on LRU session bind preserves victim slot" {
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var ctx: gpu.Context = undefined;
    var table = try SlotTable.init(fa.allocator(), 2);
    defer table.deinit(&ctx);

    try table.bind(0, "pinned");
    try table.slots[1].tokens.appendSlice(fa.allocator(), &.{ 10, 20, 30 });
    table.slots[1].last_used = 1;

    fa.fail_index = fa.alloc_index;
    try std.testing.expectError(error.OutOfMemory, table.select(&.{ 9, 8 }, "new-session", &ctx));
    fa.fail_index = std.math.maxInt(usize);

    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, table.slots[1].tokens.items);
    try std.testing.expect(table.slots[1].session == null);
}

test "server_slots: activateModel preserves snapshot consistency on save failure, rollback OOM, and live eviction" {
    const FakeModel = struct {
        ctx: *gpu.Context,
        pos: u32 = 0,
        fail_save: bool = false,
        resets: usize = 0,
        restores: usize = 0,

        fn savePrefixSnapshot(self: *@This(), a: std.mem.Allocator, tokens: []const u32) !inkling2.PrefixSnapshot {
            if (self.fail_save) return error.OutOfMemory;
            return .{ .tokens = try a.dupe(u32, tokens), .pos = @intCast(tokens.len) };
        }

        fn restorePrefixSnapshot(self: *@This(), sn: *const inkling2.PrefixSnapshot) !void {
            self.pos = sn.pos;
            self.restores += 1;
        }

        fn reset(self: *@This()) void {
            self.pos = 0;
            self.resets += 1;
        }
    };

    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const a = fa.allocator();
    var ctx: gpu.Context = undefined;
    var table = try SlotTable.init(a, 2);
    defer table.deinit(&ctx);
    var m = FakeModel{ .ctx = &ctx };

    try table.slots[0].tokens.appendSlice(a, &.{ 1, 2 });
    m.pos = 2;
    try table.activateModel(&m, 1);
    try std.testing.expectEqual(@as(usize, 1), table.live);
    try std.testing.expectEqual(@as(u32, 0), m.pos);
    try std.testing.expect(table.slots[0].snap != null);

    // Return to slot 0, advance to 4 tokens, then fail savePrefixSnapshot while switching away.
    try table.activateModel(&m, 0);
    try std.testing.expectEqual(@as(u32, 2), m.pos);
    try table.slots[0].tokens.appendSlice(a, &.{ 3, 4 });
    m.pos = 4;
    m.fail_save = true;
    try table.activateModel(&m, 1);
    try std.testing.expect(table.slots[0].snap != null);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, table.slots[0].tokens.items);

    // Rollback OOM during mid-turn desync must drop stale snap so the slot becomes honestly cold.
    try table.activateModel(&m, 0);
    table.slots[0].tokens.clearAndFree(a);
    m.pos = 99;
    fa.fail_index = fa.alloc_index;
    try table.activateModel(&m, 1);
    fa.fail_index = std.math.maxInt(usize);
    try std.testing.expect(table.slots[0].snap == null);
    try std.testing.expectEqual(@as(usize, 0), table.slots[0].tokens.items.len);

    // Evicting the live slot and re-activating it must reset stale model KV state.
    try table.slots[1].tokens.appendSlice(a, &.{ 7, 8 });
    m.pos = 2;
    table.evict(1, &ctx);
    const resets_before = m.resets;
    try table.activateModel(&m, 1);
    try std.testing.expectEqual(@as(u32, 0), m.pos);
    try std.testing.expectEqual(resets_before + 1, m.resets);

    // Out-of-bounds target and post-deinit table refuse with error.InvalidSlot.
    try std.testing.expectError(error.InvalidSlot, table.activateModel(&m, 2));
    table.deinit(&ctx);
    try std.testing.expectError(error.InvalidSlot, table.activateModel(&m, 0));
    try std.testing.expectError(error.SlotsExhausted, table.select(&.{1}, null, &ctx));
}
