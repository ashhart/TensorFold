//! Bit-exact multi-turn prefix cache for standalone Vulkan Day-0 (zero-copy live prefix + budgeted KV/GDN snapshots).
const std = @import("std");
const dm = @import("day0_model.zig");
const dma = @import("gpu_dma_lifetime.zig");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const index_mod = @import("prefix_index.zig");
const vk = @import("vk.zig");

pub const max_slots: usize = 4;
pub const vram_margin_bytes: u64 = 512 << 20;
pub const max_auto_budget_bytes: u64 = 2 << 30;
pub const fallback_budget_bytes: u64 = 512 << 20;

/// Safe automatic VRAM budget for Day-0 snapshot slots (live-prefix reuse still works at 0 VRAM budget).
pub fn autoBudgetBytes(heap_bytes: u64, allocated_bytes: u64) u64 {
    if (heap_bytes == 0) return fallback_budget_bytes;
    const free = heap_bytes -| allocated_bytes;
    if (free <= vram_margin_bytes) return 0;
    return @min((free - vram_margin_bytes) / 4, max_auto_budget_bytes);
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn isLiveBuf(b: gpu.Buffer) bool {
    return b.len > 0 and b.handle != vk.VK_NULL_HANDLE;
}

fn isDrained(ctx: *const gpu.Context) bool {
    return !ctx.uncertain_submission and ctx.waited_tick >= ctx.tick;
}

fn releaseDeviceBuf(ctx: *gpu.Context, buf: gpu.Buffer, drained: bool) bool {
    if (!isLiveBuf(buf)) return true;
    if (drained) {
        ctx.freeBuffer(buf);
        return true;
    }
    if (dma.deferFree(ctx, buf)) return true;
    ctx.reserveTransfer(&.{buf}) catch return false;
    ctx.transferSubmitted(&.{buf});
    ctx.freeBuffer(buf);
    return true;
}

fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

pub const PlanDecision = struct {
    source: enum { cold, live, slot } = .cold,
    matched_len: u32 = 0,
    slot_idx: usize = 0,
    exact_next_tok: ?u32 = null,
};

/// Pure matching planner shared by runtime execution and GPU-free host tests.
pub fn planReuse(
    index: *index_mod.PrefixIndex,
    live_tokens: []const u32,
    live_valid: bool,
    has_recurrent: bool,
    prompt_ids: []const u32,
    need_logits: bool,
) PlanDecision {
    if (prompt_ids.len == 0) return .{};

    var live_hit: usize = 0;
    if (live_valid and live_tokens.len > 0) {
        if (!has_recurrent) {
            live_hit = @min(commonPrefixLen(live_tokens, prompt_ids), prompt_ids.len - 1);
        } else if (live_tokens.len < prompt_ids.len and std.mem.eql(u32, live_tokens, prompt_ids[0..live_tokens.len])) {
            live_hit = live_tokens.len;
        }
    }

    const allow_exact = has_recurrent and !need_logits;
    const allow_partial = !has_recurrent;
    const slot_hit = index.findLongest(prompt_ids, allow_exact, allow_partial);

    if (slot_hit) |h| {
        const meta = &index.slots[h.slot_idx];
        const exact_usable = h.exact_slot and h.matched_len == prompt_ids.len and meta.has_next_tok and allow_exact;
        if (exact_usable) {
            return .{ .source = .slot, .matched_len = h.matched_len, .slot_idx = h.slot_idx, .exact_next_tok = meta.next_tok };
        }
        const effective_slot = if (h.matched_len == prompt_ids.len) prompt_ids.len - 1 else @as(usize, h.matched_len);
        if (effective_slot > live_hit) {
            return .{ .source = .slot, .matched_len = @intCast(effective_slot), .slot_idx = h.slot_idx };
        }
    }

    if (live_hit > 0) {
        return .{ .source = .live, .matched_len = @intCast(live_hit) };
    }
    return .{};
}

const Day0Slot = struct {
    k_buf: gpu.Buffer = .{},
    v_buf: gpu.Buffer = .{},
    conv_host: []u8 = &.{},
    delta_host: []u8 = &.{},
    packed_head_bytes: usize = 0,
    kv_bytes: u64 = 0,

    fn freeBuffers(self: *Day0Slot, a: std.mem.Allocator, ctx: *gpu.Context, drained: bool) bool {
        if (releaseDeviceBuf(ctx, self.k_buf, drained)) self.k_buf = .{};
        if (releaseDeviceBuf(ctx, self.v_buf, drained)) self.v_buf = .{};
        if (self.conv_host.len > 0) {
            a.free(self.conv_host);
            self.conv_host = &.{};
        }
        if (self.delta_host.len > 0) {
            a.free(self.delta_host);
            self.delta_host = &.{};
        }
        const done = !isLiveBuf(self.k_buf) and !isLiveBuf(self.v_buf);
        if (done) {
            self.packed_head_bytes = 0;
            self.kv_bytes = 0;
        }
        return done;
    }
};

pub const PrefillHit = struct {
    start_pos: u32 = 0,
    cached_tokens: u32 = 0,
    exact_next_tok: ?u32 = null,
    restore_ms: f64 = 0.0,
};

/// Multi-turn prefix cache for `Day0Model`: zero-copy live reuse + VRAM-budgeted packed KV/GDN LRU snapshots.
pub const Day0PrefixCache = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    index: index_mod.PrefixIndex,
    slots: [max_slots]Day0Slot = @splat(.{}),
    budget_bytes: u64,
    used_kv_bytes: u64 = 0,
    live_tokens: std.ArrayList(u32) = .empty,
    live_valid: bool = false,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context) !Day0PrefixCache {
        const heap = gpu.deviceLocalHeapBytes(&ctx.mem_props);
        const budget = autoBudgetBytes(heap, ctx.device_bytes_allocated);
        const index = try index_mod.PrefixIndex.init(a, max_slots);
        return .{
            .a = a,
            .ctx = ctx,
            .index = index,
            .budget_bytes = budget,
        };
    }

    pub fn deinit(self: *Day0PrefixCache) void {
        const drained = if (self.ctx.waitIdle()) isDrained(self.ctx) else |_| false;
        for (&self.slots) |*s| {
            const kv = s.kv_bytes;
            if (s.freeBuffers(self.a, self.ctx, drained)) self.used_kv_bytes -|= kv;
        }
        self.live_tokens.deinit(self.a);
        self.live_tokens = .empty;
        self.live_valid = false;
        if (self.index.slots.len > 0) {
            self.index.deinit();
            self.index.slots = &.{};
        }
    }

    pub fn invalidateLive(self: *Day0PrefixCache) void {
        self.live_valid = false;
        self.live_tokens.clearRetainingCapacity();
    }

    /// Prepares `m.kv` from live state or a saved snapshot and returns how many prefix tokens were reused.
    pub fn preparePrefill(self: *Day0PrefixCache, m: *dm.Day0Model, prompt_ids: []const u32, need_logits: bool) !PrefillHit {
        const t0 = os.nowMs();
        const has_recurrent = m.cfg.linear_layers > 0;
        const live_ok = self.live_valid and self.live_tokens.items.len == m.kv.pos;
        const dec = planReuse(&self.index, self.live_tokens.items, live_ok, has_recurrent, prompt_ids, need_logits);

        self.live_valid = false;
        switch (dec.source) {
            .cold => {
                m.reset();
                return .{ .restore_ms = os.nowMs() - t0 };
            },
            .live => {
                m.kv.pos = dec.matched_len;
                return .{ .start_pos = dec.matched_len, .cached_tokens = dec.matched_len, .restore_ms = os.nowMs() - t0 };
            },
            .slot => {
                try self.restoreSlot(m, dec.slot_idx, dec.matched_len);
                m.kv.pos = dec.matched_len;
                if (dec.exact_next_tok != null) {
                    self.live_tokens.clearRetainingCapacity();
                    try self.live_tokens.appendSlice(self.a, prompt_ids);
                    self.live_valid = true;
                }
                return .{
                    .start_pos = dec.matched_len,
                    .cached_tokens = dec.matched_len,
                    .exact_next_tok = dec.exact_next_tok,
                    .restore_ms = os.nowMs() - t0,
                };
            },
        }
    }

    /// Commits a completed prompt prefill to live tracking and best-effort saves a snapshot checkpoint.
    pub fn commitPrompt(self: *Day0PrefixCache, m: *dm.Day0Model, prompt_ids: []const u32, next_tok: u32) void {
        self.live_tokens.clearRetainingCapacity();
        self.live_tokens.appendSlice(self.a, prompt_ids) catch {
            self.live_valid = false;
            return;
        };
        self.live_valid = (m.kv.pos == prompt_ids.len);
        if (self.live_valid) self.saveSlot(m, prompt_ids, next_tok);
    }

    /// Commits fed generated tokens to live tracking and best-effort saves a post-reply snapshot for multi-turn reuse.
    pub fn commitGenerated(self: *Day0PrefixCache, m: *dm.Day0Model, fed_tokens: []const u32) void {
        if (!self.live_valid or fed_tokens.len == 0) return;
        self.live_tokens.appendSlice(self.a, fed_tokens) catch {
            self.live_valid = false;
            return;
        };
        if (self.live_tokens.items.len != m.kv.pos) {
            self.live_valid = false;
            return;
        }
        self.saveSlot(m, self.live_tokens.items, null);
    }

    fn reserveWithLiveSlots(self: *Day0PrefixCache, active: []const gpu.Buffer) !void {
        var ops: [max_slots * 2 + 4]gpu.Buffer = undefined;
        var n: usize = 0;
        for (active) |b| if (isLiveBuf(b)) {
            ops[n] = b;
            n += 1;
        };
        for (self.slots) |s| for ([_]gpu.Buffer{ s.k_buf, s.v_buf }) |b| {
            if (!isLiveBuf(b)) continue;
            var dup = false;
            for (ops[0..n]) |prev| if (prev.handle == b.handle) {
                dup = true;
                break;
            };
            if (!dup) {
                ops[n] = b;
                n += 1;
            }
        };
        try self.ctx.reserveTransfer(ops[0..n]);
    }

    fn restoreSlot(self: *Day0PrefixCache, m: *dm.Day0Model, slot_idx: usize, matched_len: u32) !void {
        const s = &self.slots[slot_idx];
        const attn_layers: usize = m.cfg.attn_layers;
        const kv_heads: usize = m.cfg.kv_heads;
        const row_bytes: usize = @as(usize, m.cfg.head_dim) * m.cfg.kv_dtype.elemBytes();
        const head_stride: usize = @as(usize, m.kv.capacity) * row_bytes;
        const copy_bytes: usize = @as(usize, matched_len) * row_bytes;

        if (attn_layers > 0 and copy_bytes > 0 and isLiveBuf(s.k_buf) and isLiveBuf(s.v_buf)) {
            const dma_ops = [_]gpu.Buffer{ m.kv.k_buf, m.kv.v_buf, s.k_buf, s.v_buf };
            try self.reserveWithLiveSlots(&dma_ops);
            const cb = self.ctx.beginCommandBuffer();
            for (0..attn_layers) |li| {
                const layer_dst = li * m.kv.layer_stride_bytes;
                for (0..kv_heads) |kh| {
                    const src_off = (li * kv_heads + kh) * s.packed_head_bytes;
                    const dst_off = layer_dst + kh * head_stride;
                    cb.copyBuffer(m.kv.k_buf, dst_off, s.k_buf, src_off, copy_bytes);
                    cb.copyBuffer(m.kv.v_buf, dst_off, s.v_buf, src_off, copy_bytes);
                }
            }
            cb.commit() catch |err| {
                if (self.ctx.uncertain_submission) self.ctx.transferSubmitted(&dma_ops);
                return err;
            };
            self.ctx.transferSubmitted(&dma_ops);
            try self.ctx.waitIdle();
        }
        if (m.kv.conv_states) |b| if (b.ptr) |p| if (s.conv_host.len == b.len) {
            @memcpy(p[0..b.len], s.conv_host);
            self.ctx.flushMapped(b, 0, b.len);
        };
        if (m.kv.delta_states) |b| if (b.ptr) |p| if (s.delta_host.len == b.len) {
            @memcpy(p[0..b.len], s.delta_host);
            self.ctx.flushMapped(b, 0, b.len);
        };
    }

    fn saveSlot(self: *Day0PrefixCache, m: *dm.Day0Model, tokens: []const u32, next_tok: ?u32) void {
        if (self.budget_bytes == 0 or tokens.len == 0 or m.kv.pos < tokens.len) return;
        const attn_layers: usize = m.cfg.attn_layers;
        const kv_heads: usize = m.cfg.kv_heads;
        const row_bytes: usize = @as(usize, m.cfg.head_dim) * m.cfg.kv_dtype.elemBytes();
        const copy_bytes: usize = tokens.len * row_bytes;
        const packed_head: usize = if (attn_layers > 0) align256(@max(copy_bytes, 16)) else 0;
        const one_buf_bytes: usize = attn_layers * kv_heads * packed_head;
        const need_kv: u64 = @as(u64, one_buf_bytes) * 2;
        if (need_kv > self.budget_bytes) return;

        const hash = index_mod.hashTokenPrefix(tokens);
        const slot_idx = self.index.selectSlotForSave(tokens, hash);
        if (!self.evictSlot(slot_idx)) return;
        while (self.used_kv_bytes + need_kv > self.budget_bytes) {
            const victim = self.oldestValidSlot(slot_idx) orelse return;
            if (!self.evictSlot(victim)) return;
        }

        var slot = Day0Slot{ .packed_head_bytes = packed_head, .kv_bytes = need_kv };
        var committed = false;
        defer if (!committed) {
            _ = slot.freeBuffers(self.a, self.ctx, isDrained(self.ctx));
        };
        if (one_buf_bytes > 0) {
            slot.k_buf = self.ctx.allocDeviceBuffer(one_buf_bytes) catch return;
            slot.v_buf = self.ctx.allocDeviceBuffer(one_buf_bytes) catch return;
            const dma_ops = [_]gpu.Buffer{ slot.k_buf, slot.v_buf, m.kv.k_buf, m.kv.v_buf };
            self.reserveWithLiveSlots(&dma_ops) catch return;
            const head_stride: usize = @as(usize, m.kv.capacity) * row_bytes;
            const cb = self.ctx.beginCommandBuffer();
            for (0..attn_layers) |li| {
                const layer_src = li * m.kv.layer_stride_bytes;
                for (0..kv_heads) |kh| {
                    const src_off = layer_src + kh * head_stride;
                    const dst_off = (li * kv_heads + kh) * packed_head;
                    cb.copyBuffer(slot.k_buf, dst_off, m.kv.k_buf, src_off, copy_bytes);
                    cb.copyBuffer(slot.v_buf, dst_off, m.kv.v_buf, src_off, copy_bytes);
                }
            }
            cb.commit() catch {
                if (self.ctx.uncertain_submission) self.ctx.transferSubmitted(&dma_ops);
                return;
            };
            self.ctx.transferSubmitted(&dma_ops);
            self.ctx.waitIdle() catch return;
        }
        if (m.kv.conv_states) |b| if (b.ptr) |p| {
            self.ctx.invalidateMapped(b, 0, b.len);
            slot.conv_host = self.a.dupe(u8, p[0..b.len]) catch return;
        };
        if (m.kv.delta_states) |b| if (b.ptr) |p| {
            self.ctx.invalidateMapped(b, 0, b.len);
            slot.delta_host = self.a.dupe(u8, p[0..b.len]) catch return;
        };

        self.index.commitMeta(slot_idx, tokens, hash, m.cfg.linear_layers > 0, next_tok) catch return;
        self.slots[slot_idx] = slot;
        self.used_kv_bytes += need_kv;
        committed = true;
    }

    fn evictSlot(self: *Day0PrefixCache, idx: usize) bool {
        self.index.invalidate(idx);
        const kv = self.slots[idx].kv_bytes;
        const done = self.slots[idx].freeBuffers(self.a, self.ctx, isDrained(self.ctx));
        if (done) self.used_kv_bytes -|= kv;
        return done;
    }

    fn oldestValidSlot(self: *const Day0PrefixCache, skip: usize) ?usize {
        var victim: ?usize = null;
        var oldest: u64 = std.math.maxInt(u64);
        for (self.index.slots, 0..) |s, i| {
            if (i == skip or !s.valid) continue;
            if (victim == null or s.last_used_tick < oldest) {
                victim = i;
                oldest = s.last_used_tick;
            }
        }
        return victim;
    }
};
