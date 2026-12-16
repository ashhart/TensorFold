//! Pure host-testable state machine for HybridPrefixCache: LCP reuse, rollback, exact-hit truncation, and eviction.
const std = @import("std");

pub const CheckpointMeta = struct {
    valid: bool = false,
    prefix_len: u32 = 0,
    next_tok: u32 = 0,
    has_next_tok: bool = false,
};

pub const PrefillPlan = struct {
    hit_idx: ?usize,
    hit_len: u32,
    exact_next_tok: ?u32,
    split_rel: ?usize,
};

pub const PrefixCacheState = struct {
    a: std.mem.Allocator,
    checkpoints: []CheckpointMeta,
    live_tokens: std.ArrayList(u32) = .empty,
    im_end_id: u32,

    pub fn init(a: std.mem.Allocator, max_slots: usize, im_end_id: u32) !PrefixCacheState {
        const cap = @max(2, max_slots);
        const cps = try a.alloc(CheckpointMeta, cap);
        @memset(cps, .{});
        return .{
            .a = a,
            .checkpoints = cps,
            .im_end_id = im_end_id,
        };
    }

    pub fn deinit(self: *PrefixCacheState) void {
        self.live_tokens.deinit(self.a);
        self.a.free(self.checkpoints);
    }

    /// Invalidates all live tokens and checkpoints (on miss, out-of-band model reset, or prefill error).
    pub fn invalidate(self: *PrefixCacheState) void {
        self.live_tokens.clearRetainingCapacity();
        for (self.checkpoints) |*cp| cp.valid = false;
    }

    /// Computes longest common prefix, deepest reusable checkpoint, and optional turn-boundary split.
    pub fn planPrefill(self: *const PrefixCacheState, prompt: []const u32, need_logits_buf: bool) !PrefillPlan {
        if (prompt.len == 0) return error.EmptyPrompt;

        var lcp: usize = 0;
        const max_lcp = @min(prompt.len, self.live_tokens.items.len);
        while (lcp < max_lcp and prompt[lcp] == self.live_tokens.items[lcp]) : (lcp += 1) {}

        const max_reusable: usize = if (need_logits_buf and lcp == prompt.len and lcp > 0) lcp - 1 else lcp;

        var hit_idx: ?usize = null;
        var hit_len: u32 = 0;
        for (self.checkpoints, 0..) |cp, i| {
            if (!cp.valid or cp.prefix_len > max_reusable) continue;
            // An exact full-prompt 0-prefill hit requires a recorded greedy next_tok.
            if (cp.prefix_len == prompt.len and !cp.has_next_tok) continue;
            if (cp.prefix_len > hit_len) {
                hit_len = cp.prefix_len;
                hit_idx = i;
            }
        }

        if (hit_idx) |hi| {
            if (hit_len == prompt.len) {
                return .{
                    .hit_idx = hi,
                    .hit_len = hit_len,
                    .exact_next_tok = self.checkpoints[hi].next_tok,
                    .split_rel = null,
                };
            }
        } else {
            hit_len = 0;
        }

        const suffix = prompt[hit_len..];
        var split_rel: ?usize = null;
        if (self.im_end_id != 0 and suffix.len >= 32) {
            for (0..suffix.len - 4) |k| {
                if (suffix[k] == self.im_end_id) {
                    const boundary = k + 1;
                    if (boundary >= 16) {
                        split_rel = boundary;
                        break;
                    }
                }
            }
        }

        return .{
            .hit_idx = hit_idx,
            .hit_len = hit_len,
            .exact_next_tok = null,
            .split_rel = split_rel,
        };
    }

    /// Applies restore bookkeeping: truncates live_tokens to hit_len and drops deeper checkpoints.
    pub fn applyRestore(self: *PrefixCacheState, hit_idx: ?usize) u32 {
        if (hit_idx) |hi| {
            if (hi < self.checkpoints.len) {
                const cp = self.checkpoints[hi];
                if (cp.valid and cp.prefix_len > 0 and cp.prefix_len <= self.live_tokens.items.len) {
                    const hit_len = cp.prefix_len;
                    for (self.checkpoints) |*slot| {
                        if (slot.valid and slot.prefix_len > hit_len) slot.valid = false;
                    }
                    self.live_tokens.items.len = hit_len;
                    return hit_len;
                }
            }
        }
        self.invalidate();
        return 0;
    }

    /// Appends tokens only after GPU prefill has actually populated their KV slots.
    pub fn commitPrefilled(self: *PrefixCacheState, tokens: []const u32) !void {
        if (tokens.len == 0) return;
        errdefer self.invalidate();
        try self.live_tokens.appendSlice(self.a, tokens);
    }

    /// Selects save slot: matching prefix_len, empty slot, or shallowest slot other than global shortest.
    pub fn chooseSaveSlot(self: *const PrefixCacheState, prefix_len: u32) ?usize {
        if (prefix_len == 0 or self.checkpoints.len == 0) return null;
        for (self.checkpoints, 0..) |cp, i| {
            if (cp.valid and cp.prefix_len == prefix_len) return i;
        }
        for (self.checkpoints, 0..) |cp, i| {
            if (!cp.valid) return i;
        }
        // Preserve the globally shortest valid checkpoint (shared system prompt), regardless of slot index.
        var min_idx: usize = 0;
        var min_len: u32 = self.checkpoints[0].prefix_len;
        for (1..self.checkpoints.len) |i| {
            if (self.checkpoints[i].prefix_len < min_len) {
                min_len = self.checkpoints[i].prefix_len;
                min_idx = i;
            }
        }
        var evict_idx: ?usize = null;
        var evict_len: u32 = 0;
        for (0..self.checkpoints.len) |i| {
            if (i == min_idx) continue;
            if (evict_idx == null or self.checkpoints[i].prefix_len < evict_len) {
                evict_len = self.checkpoints[i].prefix_len;
                evict_idx = i;
            }
        }
        return evict_idx orelse 0;
    }

    pub fn recordCheckpoint(self: *PrefixCacheState, slot: usize, prefix_len: u32, next_tok: u32, has_next_tok: bool) void {
        if (slot >= self.checkpoints.len) return;
        if (prefix_len == 0) {
            self.checkpoints[slot] = .{};
            return;
        }
        self.checkpoints[slot] = .{
            .valid = true,
            .prefix_len = prefix_len,
            .next_tok = next_tok,
            .has_next_tok = has_next_tok,
        };
    }

    /// Commits only the prefix of gen_tokens actually stepped into KV (matching model_pos), returning save slot.
    pub fn commitGenerated(
        self: *PrefixCacheState,
        model_pos: u32,
        gen_tokens: []const u32,
        next_tok: ?u32,
    ) !?usize {
        const live_len = self.live_tokens.items.len;
        if (live_len == 0 or model_pos < live_len) {
            self.invalidate();
            return null;
        }
        const stepped: usize = @as(usize, model_pos) - live_len;
        if (stepped > gen_tokens.len) {
            self.invalidate();
            return null;
        }
        if (stepped == 0) return null;
        errdefer self.invalidate();
        try self.live_tokens.appendSlice(self.a, gen_tokens[0..stepped]);
        const slot = self.chooseSaveSlot(model_pos) orelse return null;
        self.recordCheckpoint(slot, model_pos, next_tok orelse 0, next_tok != null);
        return slot;
    }
};

const testing = std.testing;

/// Mock KV/GDN model proving every cache hit matches fresh full-prefill state token-for-token.
const MockModel = struct {
    kv: std.ArrayList(u32) = .empty,
    slots: [8][]u32 = @splat(&.{}),
    a: std.mem.Allocator,
    fail_on_prefill: bool = false,

    fn deinit(m: *MockModel) void {
        m.kv.deinit(m.a);
        for (&m.slots) |*s| if (s.len > 0) m.a.free(s.*);
    }

    fn reset(m: *MockModel) void {
        m.kv.clearRetainingCapacity();
    }

    fn saveSlot(m: *MockModel, slot: usize) !void {
        if (m.slots[slot].len > 0) m.a.free(m.slots[slot]);
        m.slots[slot] = try m.a.dupe(u32, m.kv.items);
    }

    fn restoreSlot(m: *MockModel, slot: usize, hit_len: u32) !void {
        // Real KV buffer keeps [0..hit_len) in place and restores GDN snapshot for hit_len.
        try testing.expectEqualSlices(u32, m.slots[slot], m.kv.items[0..hit_len]);
        m.kv.items.len = hit_len;
    }

    fn prefill(m: *MockModel, tokens: []const u32) !u32 {
        if (m.fail_on_prefill) return error.PrefillFailed;
        try m.kv.appendSlice(m.a, tokens);
        return deterministicNext(m.kv.items);
    }

    fn step(m: *MockModel, tok: u32) !u32 {
        try m.kv.append(m.a, tok);
        return deterministicNext(m.kv.items);
    }

    fn deterministicNext(seq: []const u32) u32 {
        var h: u32 = 2166136261;
        for (seq) |t| h = (h ^ t) *% 16777619;
        return (h % 50000) + 1;
    }

    fn runCached(m: *MockModel, st: *PrefixCacheState, prompt: []const u32, need_logits: bool, buggy_skip_truncate: bool) !u32 {
        const plan = try st.planPrefill(prompt, need_logits);
        if (plan.hit_idx) |hi| {
            try m.restoreSlot(hi, plan.hit_len);
            if (!buggy_skip_truncate) {
                _ = st.applyRestore(hi);
            } else {
                for (st.checkpoints) |*cp| if (cp.valid and cp.prefix_len > plan.hit_len) {
                    cp.valid = false;
                };
            }
        } else {
            _ = st.applyRestore(null);
            m.reset();
        }
        if (plan.exact_next_tok) |nt| return nt;
        errdefer st.invalidate();
        const suffix = prompt[plan.hit_len..];
        var next_tok: u32 = 0;
        if (plan.split_rel) |sr| {
            const mid = try m.prefill(suffix[0..sr]);
            try st.commitPrefilled(suffix[0..sr]);
            if (st.chooseSaveSlot(@intCast(m.kv.items.len))) |s| {
                try m.saveSlot(s);
                st.recordCheckpoint(s, @intCast(m.kv.items.len), mid, true);
            }
            next_tok = try m.prefill(suffix[sr..]);
            try st.commitPrefilled(suffix[sr..]);
        } else {
            next_tok = try m.prefill(suffix);
            try st.commitPrefilled(suffix);
        }
        if (st.chooseSaveSlot(@intCast(m.kv.items.len))) |s| {
            try m.saveSlot(s);
            st.recordCheckpoint(s, @intCast(m.kv.items.len), next_tok, true);
        }
        return next_tok;
    }
};

test "prefix_cache_state: exact hit truncates live_tokens so subsequent generation stays KV-exact (planted fault)" {
    const a = testing.allocator;
    var st = try PrefixCacheState.init(a, 4, 999);
    defer st.deinit();
    var m = MockModel{ .a = a };
    defer m.deinit();

    const p1 = [_]u32{ 10, 20, 30 };
    const t1 = try m.runCached(&st, &p1, false, false);
    const t2 = try m.step(t1);
    const gen1 = [_]u32{ t1, t2 };
    // Final token t2 hit max_tokens before m.step(t2): only t1 (1 token) was stepped into KV!
    const s1 = try st.commitGenerated(@intCast(m.kv.items.len), &gen1, null);
    try testing.expect(s1 != null);
    try m.saveSlot(s1.?);
    try testing.expectEqual(@as(usize, 4), st.live_tokens.items.len);
    try testing.expectEqualSlices(u32, m.kv.items, st.live_tokens.items);

    // Exact repeat of p1 must truncate live_tokens from 4 back to 3.
    const t1_repeat = try m.runCached(&st, &p1, false, false);
    try testing.expectEqual(t1, t1_repeat);
    try testing.expectEqual(@as(usize, 3), st.live_tokens.items.len);

    // Divergent generation after exact repeat must commit cleanly with exact KV match.
    const alt_tok: u32 = t1 + 7;
    _ = try m.step(alt_tok);
    const s2 = try st.commitGenerated(@intCast(m.kv.items.len), &.{alt_tok}, null);
    try testing.expect(s2 != null);
    try m.saveSlot(s2.?);
    try testing.expectEqualSlices(u32, &[_]u32{ 10, 20, 30, alt_tok }, st.live_tokens.items);

    // Planted fault: omitting exact-hit live_tokens truncation desynchronizes live_tokens from m.kv.
    var bad_st = try PrefixCacheState.init(a, 4, 999);
    defer bad_st.deinit();
    var bad_m = MockModel{ .a = a };
    defer bad_m.deinit();
    _ = try bad_m.runCached(&bad_st, &p1, false, true);
    _ = try bad_m.step(t1);
    if (try bad_st.commitGenerated(@intCast(bad_m.kv.items.len), &.{t1}, null)) |bs| try bad_m.saveSlot(bs);
    _ = try bad_m.runCached(&bad_st, &p1, false, true);
    try testing.expect(bad_st.live_tokens.items.len != bad_m.kv.items.len);
}

test "prefix_cache_state: commitGenerated without next_tok never hallucinates token 0 on exact repeat" {
    const a = testing.allocator;
    var st = try PrefixCacheState.init(a, 4, 999);
    defer st.deinit();
    var m = MockModel{ .a = a };
    defer m.deinit();

    const p1 = [_]u32{ 1, 2, 3 };
    const t1 = try m.runCached(&st, &p1, false, false);
    _ = try m.step(t1);
    const slot = (try st.commitGenerated(@intCast(m.kv.items.len), &.{t1}, null)).?;
    try m.saveSlot(slot);

    // Exact repeat of [1, 2, 3, t1] must NOT return bogus token 0; must re-evaluate tail to exact next token.
    const p2 = [_]u32{ 1, 2, 3, t1 };
    const got = try m.runCached(&st, &p2, false, false);
    try testing.expectEqual(MockModel.deterministicNext(&p2), got);
    try testing.expect(got != 0);

    // Multi-turn continuation [1, 2, 3, t1, 44, 55] STILL hits the checkpoint at len 4!
    const p3 = [_]u32{ 1, 2, 3, t1, 44, 55 };
    const plan3 = try st.planPrefill(&p3, false);
    try testing.expectEqual(@as(u32, 4), plan3.hit_len);
}

test "prefix_cache_state: failed prefill invalidates cache and never poisons live_tokens" {
    const a = testing.allocator;
    var st = try PrefixCacheState.init(a, 4, 999);
    defer st.deinit();
    var m = MockModel{ .a = a };
    defer m.deinit();

    const p1 = [_]u32{ 5, 6, 7, 8 };
    _ = try m.runCached(&st, &p1, false, false);

    m.fail_on_prefill = true;
    const p2 = [_]u32{ 5, 6, 7, 8, 9, 10 };
    try testing.expectError(error.PrefillFailed, m.runCached(&st, &p2, false, false));
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);

    // Next request must start cleanly from 0 (no false hit on unprefilled [9, 10]).
    m.fail_on_prefill = false;
    const plan = try st.planPrefill(&p2, false);
    try testing.expectEqual(@as(u32, 0), plan.hit_len);
    const got = try m.runCached(&st, &p2, false, false);
    try testing.expectEqual(MockModel.deterministicNext(&p2), got);
}

test "prefix_cache_state: eviction preserves globally shortest system prompt regardless of slot index" {
    const a = testing.allocator;
    var st = try PrefixCacheState.init(a, 3, 999);
    defer st.deinit();

    // Slot 0 holds a long cold prompt (4096), slot 1 holds the short system prompt (128), slot 2 holds 512.
    st.recordCheckpoint(0, 4096, 11, true);
    st.recordCheckpoint(1, 128, 22, true);
    st.recordCheckpoint(2, 512, 33, true);

    // Next save must preserve slot 1 (128, globally shortest) and evict slot 2 (512), NOT slot 1!
    const victim = st.chooseSaveSlot(1024).?;
    try testing.expectEqual(@as(usize, 2), victim);
    try testing.expect(st.checkpoints[1].valid and st.checkpoints[1].prefix_len == 128);
}

test "prefix_cache.zig delegates state management and guards prefill failure with errdefer invalidate" {
    const src = @embedFile("prefix_cache.zig");
    try testing.expect(std.mem.indexOf(u8, src, "@import(\"prefix_cache_state.zig\")") != null);
    try testing.expect(std.mem.indexOf(u8, src, "errdefer self.invalidate();") != null);
    try testing.expect(std.mem.indexOf(u8, src, "self.state.planPrefill(") != null);
    try testing.expect(std.mem.indexOf(u8, src, "self.state.commitGenerated(") != null);
}

test "FX116R failed generated-token bookkeeping invalidates reusable cache state" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var st = try PrefixCacheState.init(failing.allocator(), 3, 999);
    defer st.deinit();
    const prompt = [_]u32{ 1, 2, 3 };
    try st.commitPrefilled(&prompt);
    st.recordCheckpoint(0, 2, 10, true);
    st.recordCheckpoint(1, 3, 11, true);
    const capacity = st.live_tokens.capacity;
    const ptr = st.live_tokens.items.ptr;
    const generated = try testing.allocator.alloc(u32, capacity + 1);
    defer testing.allocator.free(generated);
    @memset(generated, 17);
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;

    try testing.expectError(error.OutOfMemory, st.commitGenerated(@intCast(prompt.len + generated.len), generated, 19));
    try testing.expect(failing.has_induced_failure);
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);
    try testing.expectEqual(capacity, st.live_tokens.capacity);
    try testing.expectEqual(ptr, st.live_tokens.items.ptr);
    for (st.checkpoints) |cp| try testing.expect(!cp.valid);
    const plan = try st.planPrefill(&prompt, false);
    try testing.expectEqual(@as(?usize, null), plan.hit_idx);
    try testing.expectEqual(@as(u32, 0), plan.hit_len);

    failing.fail_index = std.math.maxInt(usize);
    failing.resize_fail_index = std.math.maxInt(usize);
    try st.commitPrefilled(&prompt);
    const slot = (try st.commitGenerated(4, &.{ 17, 18 }, 19)).?;
    const expected = [_]u32{ 1, 2, 3, 17 };
    try testing.expectEqualSlices(u32, &expected, st.live_tokens.items);
    const hit = try st.planPrefill(&expected, false);
    try testing.expectEqual(@as(?usize, slot), hit.hit_idx);
    try testing.expectEqual(@as(?u32, 19), hit.exact_next_tok);
}

test "FX116R zero-step generation keeps exact cached state without allocating" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var st = try PrefixCacheState.init(failing.allocator(), 2, 999);
    defer st.deinit();
    const prompt = [_]u32{ 4, 5, 6 };
    try st.commitPrefilled(&prompt);
    st.recordCheckpoint(0, 3, 42, true);
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;
    try testing.expectEqual(@as(?usize, null), try st.commitGenerated(3, &.{42}, null));
    try testing.expect(!failing.has_induced_failure);
    try testing.expectEqualSlices(u32, &prompt, st.live_tokens.items);
    const plan = try st.planPrefill(&prompt, false);
    try testing.expectEqual(@as(?u32, 42), plan.exact_next_tok);
}

test "prefix_cache_state: eviction preserves shortest slot even when non-shortest slots hold max u32" {
    var st = try PrefixCacheState.init(testing.allocator, 3, 999);
    defer st.deinit();

    st.recordCheckpoint(0, 128, 11, true);
    st.recordCheckpoint(1, std.math.maxInt(u32), 22, true);
    st.recordCheckpoint(2, std.math.maxInt(u32), 33, true);

    const victim = st.chooseSaveSlot(256).?;
    try testing.expectEqual(@as(usize, 1), victim);
    try testing.expect(st.checkpoints[0].valid and st.checkpoints[0].prefix_len == 128);
}

test "prefix_cache_state: applyRestore invalidates on out-of-bounds, invalid, or stale-length slots" {
    var st = try PrefixCacheState.init(testing.allocator, 3, 999);
    defer st.deinit();

    try st.commitPrefilled(&.{ 1, 2, 3, 4 });
    st.recordCheckpoint(0, 4, 99, true);
    try testing.expectEqual(@as(u32, 0), st.applyRestore(99));
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);
    for (st.checkpoints) |cp| try testing.expect(!cp.valid);

    try st.commitPrefilled(&.{ 1, 2, 3, 4 });
    st.checkpoints[1] = .{ .valid = false, .prefix_len = 4, .next_tok = 7, .has_next_tok = true };
    try testing.expectEqual(@as(u32, 0), st.applyRestore(1));
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);

    try st.commitPrefilled(&.{ 1, 2 });
    st.recordCheckpoint(0, 5, 12, true);
    try testing.expectEqual(@as(u32, 0), st.applyRestore(0));
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);
    for (st.checkpoints) |cp| try testing.expect(!cp.valid);
}

test "prefix_cache_state: recordCheckpoint ignores out-of-bounds slots and clears zero-length slots" {
    var st = try PrefixCacheState.init(testing.allocator, 3, 999);
    defer st.deinit();

    st.recordCheckpoint(99, 128, 1, true);
    st.recordCheckpoint(0, 0, 2, true);
    st.recordCheckpoint(1, 128, 3, true);
    st.recordCheckpoint(2, 512, 4, true);

    try testing.expect(!st.checkpoints[0].valid);
    try testing.expectEqual(@as(?usize, 0), st.chooseSaveSlot(1024));
    try testing.expect(st.checkpoints[1].valid and st.checkpoints[1].prefix_len == 128);
}

test "prefix_cache_state: failed commitPrefilled invalidates stale cache state" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var st = try PrefixCacheState.init(failing.allocator(), 2, 999);
    defer st.deinit();

    const p1 = [_]u32{ 10, 20, 30 };
    try st.commitPrefilled(&p1);
    st.recordCheckpoint(0, 3, 40, true);

    const extra = try testing.allocator.alloc(u32, st.live_tokens.capacity + 1);
    defer testing.allocator.free(extra);
    @memset(extra, 55);
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;

    try testing.expectError(error.OutOfMemory, st.commitPrefilled(extra));
    try testing.expect(failing.has_induced_failure);
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);
    for (st.checkpoints) |cp| try testing.expect(!cp.valid);
}

test "prefix_cache_state: commitGenerated refuses empty or invalidated live state" {
    var st = try PrefixCacheState.init(testing.allocator, 2, 999);
    defer st.deinit();

    const gen = [_]u32{ 100, 101, 102, 103 };
    try testing.expectEqual(@as(?usize, null), try st.commitGenerated(3, &gen, 104));
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);
    for (st.checkpoints) |cp| try testing.expect(!cp.valid);

    const fresh_plan = try st.planPrefill(gen[0..3], false);
    try testing.expectEqual(@as(?usize, null), fresh_plan.hit_idx);
    try testing.expectEqual(@as(u32, 0), fresh_plan.hit_len);

    try st.commitPrefilled(&.{ 1, 2 });
    st.recordCheckpoint(0, 2, 9, true);
    st.invalidate();
    try testing.expectEqual(@as(?usize, null), try st.commitGenerated(2, &.{ 50, 51, 52 }, 53));
    try testing.expectEqual(@as(usize, 0), st.live_tokens.items.len);
    for (st.checkpoints) |cp| try testing.expect(!cp.valid);
}
