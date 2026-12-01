// Cross-platform GPU prefix state cache for KV, GDN, and Mamba-2 with LRU eviction.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const vk = @import("vk.zig");
const model_mod = @import("model.zig");

const Buffer = gpu.Buffer;
const Model = model_mod.Model;

pub const default_max_slots: usize = 4;

pub const KvLayout = struct {
    num_full_layers: usize = 0,
    kv_layer_stride: usize = 0,
    kv_token_bytes: usize = 0,

    pub fn isConfigured(self: KvLayout) bool {
        return self.num_full_layers > 0 and self.kv_layer_stride > 0 and self.kv_token_bytes > 0;
    }
};

pub const StateBuffers = struct {
    k_cache: Buffer = .{},
    v_cache: Buffer = .{},
    kv_layout: KvLayout = .{},
    gdn_conv: Buffer = .{},
    gdn_state: Buffer = .{},
    mamba_conv: Buffer = .{},
    mamba_state: Buffer = .{},

    pub fn hasRecurrent(self: StateBuffers) bool {
        return isLiveBuf(self.gdn_conv) or
            isLiveBuf(self.gdn_state) or
            isLiveBuf(self.mamba_conv) or
            isLiveBuf(self.mamba_state);
    }
};

pub const RestoreResult = struct {
    matched_len: u32 = 0,
    next_tok: u32 = 0,
    has_next_tok: bool = false,
    slot_index: ?usize = null,
    restore_ms: f64 = 0.0,
};

pub const PrefillResult = struct {
    next_tok: u32 = 0,
    cached_tokens: usize = 0,
    prefilled_tokens: usize = 0,
    restore_ms: f64 = 0.0,
    prefill_ms: f64 = 0.0,
};

pub const CacheStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    saves: u64 = 0,
    evictions: u64 = 0,
    saved_tokens_total: u64 = 0,
};

pub const HashPair = struct {
    fnv: u64,
    wy: u64,

    pub fn eql(a: HashPair, b: HashPair) bool {
        return a.fnv == b.fnv and a.wy == b.wy;
    }
};

pub fn fnv1aTokens(tokens: []const u32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (tokens) |tok| {
        const bytes = std.mem.asBytes(&tok);
        for (bytes) |b| {
            h ^= @as(u64, b);
            h *%= 0x100000001b3;
        }
    }
    return h;
}

pub fn wyhashTokens(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0x9E3779B97F4A7C15, std.mem.sliceAsBytes(tokens));
}

pub fn hashTokenPrefix(tokens: []const u32) HashPair {
    return .{
        .fnv = fnv1aTokens(tokens),
        .wy = wyhashTokens(tokens),
    };
}

fn isLiveBuf(b: Buffer) bool {
    return b.len > 0 and b.handle != vk.VK_NULL_HANDLE;
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub const IndexMatch = struct {
    slot_idx: usize,
    matched_len: u32,
    exact_slot: bool,
};

pub const PrefixSlotMeta = struct {
    valid: bool = false,
    has_recurrent: bool = false,
    last_used_tick: u64 = 0,
    hash: HashPair = .{ .fnv = 0, .wy = 0 },
    kv_len: u32 = 0,
    next_tok: u32 = 0,
    has_next_tok: bool = false,
    tokens: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *PrefixSlotMeta, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
    }

    pub fn clear(self: *PrefixSlotMeta) void {
        self.valid = false;
        self.has_recurrent = false;
        self.kv_len = 0;
        self.next_tok = 0;
        self.has_next_tok = false;
        self.tokens.clearRetainingCapacity();
    }
};

// Pure metadata LRU index so matching and eviction logic is testable without a GPU.
pub const PrefixIndex = struct {
    a: std.mem.Allocator,
    slots: []PrefixSlotMeta,
    clock: u64 = 0,
    stats: CacheStats = .{},

    pub fn init(a: std.mem.Allocator, max_slots: usize) !PrefixIndex {
        const cap = @max(@as(usize, 1), max_slots);
        const slots = try a.alloc(PrefixSlotMeta, cap);
        for (slots) |*s| s.* = .{};
        return .{ .a = a, .slots = slots };
    }

    pub fn deinit(self: *PrefixIndex) void {
        for (self.slots) |*s| s.deinit(self.a);
        self.a.free(self.slots);
    }

    pub fn clear(self: *PrefixIndex) void {
        for (self.slots) |*s| s.clear();
    }

    pub fn selectSlotForSave(self: *PrefixIndex, tokens: []const u32, hash: HashPair) usize {
        for (self.slots, 0..) |*s, i| {
            if (s.valid and s.kv_len == tokens.len and s.hash.eql(hash) and std.mem.eql(u32, s.tokens.items, tokens)) {
                return i;
            }
        }
        for (self.slots, 0..) |*s, i| {
            if (!s.valid) return i;
        }
        var victim: usize = 0;
        var oldest: u64 = self.slots[0].last_used_tick;
        for (self.slots[1..], 1..) |*s, i| {
            if (s.last_used_tick < oldest) {
                oldest = s.last_used_tick;
                victim = i;
            }
        }
        self.stats.evictions += 1;
        return victim;
    }

    pub fn commitMeta(
        self: *PrefixIndex,
        slot_idx: usize,
        tokens: []const u32,
        hash: HashPair,
        has_recurrent: bool,
        next_tok: ?u32,
    ) !void {
        const s = &self.slots[slot_idx];
        s.tokens.clearRetainingCapacity();
        try s.tokens.appendSlice(self.a, tokens);
        self.clock += 1;
        s.valid = true;
        s.has_recurrent = has_recurrent;
        s.last_used_tick = self.clock;
        s.hash = hash;
        s.kv_len = @intCast(tokens.len);
        if (next_tok) |nt| {
            s.next_tok = nt;
            s.has_next_tok = true;
        } else {
            s.next_tok = 0;
            s.has_next_tok = false;
        }
        self.stats.saves += 1;
    }

    pub fn findLongest(self: *PrefixIndex, tokens: []const u32, allow_exact: bool, allow_partial_kv: bool) ?IndexMatch {
        if (tokens.len == 0) return null;
        const max_usable: usize = if (!allow_exact) tokens.len - 1 else tokens.len;
        if (max_usable == 0) return null;

        var best: ?IndexMatch = null;
        for (self.slots, 0..) |*s, i| {
            if (!s.valid or s.kv_len == 0) continue;
            const slen: usize = s.kv_len;
            if (slen <= max_usable) {
                const sub = tokens[0..slen];
                if (fnv1aTokens(sub) == s.hash.fnv and wyhashTokens(sub) == s.hash.wy and std.mem.eql(u32, sub, s.tokens.items[0..slen])) {
                    if (best == null or s.kv_len > best.?.matched_len) {
                        best = .{ .slot_idx = i, .matched_len = s.kv_len, .exact_slot = true };
                    }
                    continue;
                }
            }
            if (allow_partial_kv and !s.has_recurrent) {
                var lcp: usize = 0;
                const lim = @min(max_usable, slen);
                while (lcp < lim and tokens[lcp] == s.tokens.items[lcp]) : (lcp += 1) {}
                if (lcp > 0 and (best == null or lcp > best.?.matched_len)) {
                    best = .{ .slot_idx = i, .matched_len = @intCast(lcp), .exact_slot = (lcp == slen) };
                }
            }
        }
        if (best) |m| {
            self.clock += 1;
            self.slots[m.slot_idx].last_used_tick = self.clock;
            self.stats.hits += 1;
            self.stats.saved_tokens_total += m.matched_len;
        } else {
            self.stats.misses += 1;
        }
        return best;
    }
};

const GpuSlot = struct {
    k_buf: Buffer = .{},
    v_buf: Buffer = .{},
    gdn_conv_buf: Buffer = .{},
    gdn_state_buf: Buffer = .{},
    mamba_conv_buf: Buffer = .{},
    mamba_state_buf: Buffer = .{},
    kv_packed_layers: usize = 0,
    kv_packed_layer_bytes: usize = 0,
    kv_packed_token_bytes: usize = 0,
    kv_raw_bytes: usize = 0,
    gdn_conv_bytes: usize = 0,
    gdn_state_bytes: usize = 0,
    mamba_conv_bytes: usize = 0,
    mamba_state_bytes: usize = 0,

    fn freeBuffers(self: *GpuSlot, ctx: *gpu.Context) void {
        if (isLiveBuf(self.k_buf)) ctx.freeBuffer(self.k_buf);
        if (isLiveBuf(self.v_buf)) ctx.freeBuffer(self.v_buf);
        if (isLiveBuf(self.gdn_conv_buf)) ctx.freeBuffer(self.gdn_conv_buf);
        if (isLiveBuf(self.gdn_state_buf)) ctx.freeBuffer(self.gdn_state_buf);
        if (isLiveBuf(self.mamba_conv_buf)) ctx.freeBuffer(self.mamba_conv_buf);
        if (isLiveBuf(self.mamba_state_buf)) ctx.freeBuffer(self.mamba_state_buf);
        self.* = .{};
    }
};

fn ensureDevBuf(ctx: *gpu.Context, buf: *Buffer, need_bytes: usize) !void {
    if (need_bytes == 0) return;
    if (isLiveBuf(buf.*) and buf.len >= need_bytes) return;
    if (isLiveBuf(buf.*)) {
        ctx.freeBuffer(buf.*);
        buf.* = .{};
    }
    buf.* = try ctx.allocDeviceBuffer(need_bytes);
}

pub const PrefixCache = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    index: PrefixIndex,
    gpu_slots: []GpuSlot,
    kv_layout: KvLayout = .{},

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, max_slots: usize) !PrefixCache {
        const cap = if (max_slots == 0) default_max_slots else @min(max_slots, 16);
        var index = try PrefixIndex.init(a, cap);
        errdefer index.deinit();
        const gpu_slots = try a.alloc(GpuSlot, cap);
        for (gpu_slots) |*gs| gs.* = .{};
        return .{
            .a = a,
            .ctx = ctx,
            .index = index,
            .gpu_slots = gpu_slots,
        };
    }

    pub fn deinit(self: *PrefixCache) void {
        self.ctx.waitIdle() catch {};
        for (self.gpu_slots) |*gs| gs.freeBuffers(self.ctx);
        self.a.free(self.gpu_slots);
        self.index.deinit();
    }

    pub fn setKvLayout(self: *PrefixCache, layout: KvLayout) void {
        self.kv_layout = layout;
    }

    pub fn invalidate(self: *PrefixCache) void {
        self.index.clear();
    }

    pub fn stats(self: *const PrefixCache) CacheStats {
        return self.index.stats;
    }

    // Save KV, GDN conv, and GDN recurrent state for a token prefix into an LRU slot.
    pub fn save(
        self: *PrefixCache,
        ctx: *gpu.Context,
        tokens: []const u32,
        k_cache: Buffer,
        v_cache: Buffer,
        gdn_conv: Buffer,
        gdn_state: Buffer,
        kv_len: u32,
    ) !void {
        try self.saveFull(ctx, tokens, .{
            .k_cache = k_cache,
            .v_cache = v_cache,
            .kv_layout = self.kv_layout,
            .gdn_conv = gdn_conv,
            .gdn_state = gdn_state,
        }, kv_len, null);
    }

    // Save KV, GDN, and optional Mamba-2 state with optional greedy next token.
    pub fn saveFull(
        self: *PrefixCache,
        ctx: *gpu.Context,
        tokens: []const u32,
        state: StateBuffers,
        kv_len: u32,
        next_tok: ?u32,
    ) !void {
        const eff_len: usize = @min(tokens.len, @as(usize, kv_len));
        if (eff_len == 0) return;

        const key_tokens = tokens[0..eff_len];
        const hash = hashTokenPrefix(key_tokens);
        const slot_idx = self.index.selectSlotForSave(key_tokens, hash);
        const gs = &self.gpu_slots[slot_idx];

        const layout = if (state.kv_layout.isConfigured()) state.kv_layout else self.kv_layout;
        var kv_packed_bytes: usize = 0;
        var kv_layer_bytes: usize = 0;
        var kv_raw_bytes: usize = 0;

        if (isLiveBuf(state.k_cache) and isLiveBuf(state.v_cache)) {
            if (layout.isConfigured()) {
                const active = @min(eff_len * layout.kv_token_bytes, layout.kv_layer_stride);
                kv_layer_bytes = align256(@max(active, 16));
                kv_packed_bytes = layout.num_full_layers * kv_layer_bytes;
                try ensureDevBuf(ctx, &gs.k_buf, kv_packed_bytes);
                try ensureDevBuf(ctx, &gs.v_buf, kv_packed_bytes);
            } else {
                kv_raw_bytes = @min(state.k_cache.len, state.v_cache.len);
                try ensureDevBuf(ctx, &gs.k_buf, kv_raw_bytes);
                try ensureDevBuf(ctx, &gs.v_buf, kv_raw_bytes);
            }
        }

        const gc_bytes: usize = if (isLiveBuf(state.gdn_conv)) state.gdn_conv.len else 0;
        const gs_bytes: usize = if (isLiveBuf(state.gdn_state)) state.gdn_state.len else 0;
        const mc_bytes: usize = if (isLiveBuf(state.mamba_conv)) state.mamba_conv.len else 0;
        const ms_bytes: usize = if (isLiveBuf(state.mamba_state)) state.mamba_state.len else 0;

        if (gc_bytes > 0) try ensureDevBuf(ctx, &gs.gdn_conv_buf, gc_bytes);
        if (gs_bytes > 0) try ensureDevBuf(ctx, &gs.gdn_state_buf, gs_bytes);
        if (mc_bytes > 0) try ensureDevBuf(ctx, &gs.mamba_conv_buf, mc_bytes);
        if (ms_bytes > 0) try ensureDevBuf(ctx, &gs.mamba_state_buf, ms_bytes);

        const cb = ctx.beginCommandBuffer();
        if (kv_packed_bytes > 0) {
            const copy_len = @min(eff_len * layout.kv_token_bytes, layout.kv_layer_stride);
            for (0..layout.num_full_layers) |li| {
                const src_off = li * layout.kv_layer_stride;
                const dst_off = li * kv_layer_bytes;
                cb.copyBuffer(gs.k_buf, dst_off, state.k_cache, src_off, copy_len);
                cb.copyBuffer(gs.v_buf, dst_off, state.v_cache, src_off, copy_len);
            }
        } else if (kv_raw_bytes > 0) {
            cb.copyBuffer(gs.k_buf, 0, state.k_cache, 0, kv_raw_bytes);
            cb.copyBuffer(gs.v_buf, 0, state.v_cache, 0, kv_raw_bytes);
        }
        if (gc_bytes > 0) cb.copyBuffer(gs.gdn_conv_buf, 0, state.gdn_conv, 0, gc_bytes);
        if (gs_bytes > 0) cb.copyBuffer(gs.gdn_state_buf, 0, state.gdn_state, 0, gs_bytes);
        if (mc_bytes > 0) cb.copyBuffer(gs.mamba_conv_buf, 0, state.mamba_conv, 0, mc_bytes);
        if (ms_bytes > 0) cb.copyBuffer(gs.mamba_state_buf, 0, state.mamba_state, 0, ms_bytes);
        try cb.commit();
        try ctx.waitIdle();

        gs.kv_packed_layers = if (kv_packed_bytes > 0) layout.num_full_layers else 0;
        gs.kv_packed_layer_bytes = kv_layer_bytes;
        gs.kv_packed_token_bytes = if (kv_packed_bytes > 0) layout.kv_token_bytes else 0;
        gs.kv_raw_bytes = kv_raw_bytes;
        gs.gdn_conv_bytes = gc_bytes;
        gs.gdn_state_bytes = gs_bytes;
        gs.mamba_conv_bytes = mc_bytes;
        gs.mamba_state_bytes = ms_bytes;

        try self.index.commitMeta(slot_idx, key_tokens, hash, state.hasRecurrent(), next_tok);
    }

    // Restore the longest cached prefix matching tokens and return matched prefix length.
    pub fn restoreLongest(
        self: *PrefixCache,
        ctx: *gpu.Context,
        tokens: []const u32,
        k_cache: Buffer,
        v_cache: Buffer,
        gdn_conv: Buffer,
        gdn_state: Buffer,
    ) !u32 {
        const res = try self.restoreLongestFull(ctx, tokens, .{
            .k_cache = k_cache,
            .v_cache = v_cache,
            .kv_layout = self.kv_layout,
            .gdn_conv = gdn_conv,
            .gdn_state = gdn_state,
        }, false);
        return res.matched_len;
    }

    // Restore longest prefix across KV, GDN, and optional Mamba-2 state with timing and next_tok.
    pub fn restoreLongestFull(
        self: *PrefixCache,
        ctx: *gpu.Context,
        tokens: []const u32,
        state: StateBuffers,
        allow_exact: bool,
    ) !RestoreResult {
        const t0 = os.nowMs();
        const layout = if (state.kv_layout.isConfigured()) state.kv_layout else self.kv_layout;
        const allow_partial = layout.isConfigured() and !state.hasRecurrent();
        const hit = self.index.findLongest(tokens, allow_exact, allow_partial) orelse {
            return .{ .restore_ms = os.nowMs() - t0 };
        };

        const gs = &self.gpu_slots[hit.slot_idx];
        const meta = &self.index.slots[hit.slot_idx];

        const cb = ctx.beginCommandBuffer();
        if (isLiveBuf(state.k_cache) and isLiveBuf(state.v_cache)) {
            if (gs.kv_packed_layers > 0 and layout.isConfigured() and gs.kv_packed_layers == layout.num_full_layers) {
                const copy_len = @min(@as(usize, hit.matched_len) * gs.kv_packed_token_bytes, layout.kv_layer_stride);
                for (0..layout.num_full_layers) |li| {
                    const src_off = li * gs.kv_packed_layer_bytes;
                    const dst_off = li * layout.kv_layer_stride;
                    cb.copyBuffer(state.k_cache, dst_off, gs.k_buf, src_off, copy_len);
                    cb.copyBuffer(state.v_cache, dst_off, gs.v_buf, src_off, copy_len);
                }
            } else if (gs.kv_raw_bytes > 0) {
                const copy_len = @min(gs.kv_raw_bytes, @min(state.k_cache.len, state.v_cache.len));
                cb.copyBuffer(state.k_cache, 0, gs.k_buf, 0, copy_len);
                cb.copyBuffer(state.v_cache, 0, gs.v_buf, 0, copy_len);
            }
        }
        if (gs.gdn_conv_bytes > 0 and isLiveBuf(state.gdn_conv)) {
            cb.copyBuffer(state.gdn_conv, 0, gs.gdn_conv_buf, 0, @min(gs.gdn_conv_bytes, state.gdn_conv.len));
        }
        if (gs.gdn_state_bytes > 0 and isLiveBuf(state.gdn_state)) {
            cb.copyBuffer(state.gdn_state, 0, gs.gdn_state_buf, 0, @min(gs.gdn_state_bytes, state.gdn_state.len));
        }
        if (gs.mamba_conv_bytes > 0 and isLiveBuf(state.mamba_conv)) {
            cb.copyBuffer(state.mamba_conv, 0, gs.mamba_conv_buf, 0, @min(gs.mamba_conv_bytes, state.mamba_conv.len));
        }
        if (gs.mamba_state_bytes > 0 and isLiveBuf(state.mamba_state)) {
            cb.copyBuffer(state.mamba_state, 0, gs.mamba_state_buf, 0, @min(gs.mamba_state_bytes, state.mamba_state.len));
        }
        try cb.commit();
        try ctx.waitIdle();

        return .{
            .matched_len = hit.matched_len,
            .next_tok = if (hit.exact_slot) meta.next_tok else 0,
            .has_next_tok = hit.exact_slot and meta.has_next_tok,
            .slot_index = hit.slot_idx,
            .restore_ms = os.nowMs() - t0,
        };
    }
};

// High-level model-bound multi-turn prefix cache with automatic system-prompt boundary checkpoints.
pub const HybridPrefixCache = struct {
    a: std.mem.Allocator,
    m: *Model,
    cache: PrefixCache,
    live_tokens: std.ArrayList(u32) = .empty,
    im_end_id: u32,

    pub fn init(a: std.mem.Allocator, m: *Model, max_slots: usize, im_end_id: u32) !HybridPrefixCache {
        var cache = try PrefixCache.init(a, m.ctx, max_slots);
        cache.setKvLayout(.{
            .num_full_layers = m.c.numFullLayers(),
            .kv_layer_stride = m.kv_layer_stride,
            .kv_token_bytes = m.c.maxKvWidth() * 2,
        });
        return .{
            .a = a,
            .m = m,
            .cache = cache,
            .im_end_id = im_end_id,
        };
    }

    pub fn deinit(self: *HybridPrefixCache) void {
        self.live_tokens.deinit(self.a);
        self.cache.deinit();
    }

    pub fn invalidate(self: *HybridPrefixCache) void {
        self.live_tokens.clearRetainingCapacity();
        self.cache.invalidate();
    }

    fn modelState(self: *const HybridPrefixCache) StateBuffers {
        return .{
            .k_cache = self.m.k_cache_buf,
            .v_cache = self.m.v_cache_buf,
            .kv_layout = self.cache.kv_layout,
            .gdn_conv = self.m.gdn_conv_buf,
            .gdn_state = self.m.gdn_state_buf,
            .mamba_conv = self.m.mamba_conv_state_buf,
            .mamba_state = self.m.mamba_ssm_state_buf,
        };
    }

    pub fn commitGenerated(self: *HybridPrefixCache, gen_tokens: []const u32, last_next_tok: u32) !void {
        if (gen_tokens.len == 0) return;
        try self.live_tokens.appendSlice(self.a, gen_tokens);
        if (self.m.pos == self.live_tokens.items.len) {
            try self.cache.saveFull(self.m.ctx, self.live_tokens.items, self.modelState(), self.m.pos, last_next_tok);
        }
    }

    pub fn prefillCached(self: *HybridPrefixCache, prompt: []const u32, need_logits_buf: bool) !PrefillResult {
        if (prompt.len == 0) return error.EmptyPrompt;
        const m = self.m;

        const restored = try self.cache.restoreLongestFull(m.ctx, prompt, self.modelState(), !need_logits_buf);
        const hit_len = restored.matched_len;

        if (hit_len > 0) {
            m.pos = hit_len;
        } else {
            try m.reset();
        }

        if (hit_len == prompt.len and restored.has_next_tok and !need_logits_buf) {
            self.live_tokens.clearRetainingCapacity();
            try self.live_tokens.appendSlice(self.a, prompt);
            return .{
                .next_tok = restored.next_tok,
                .cached_tokens = hit_len,
                .prefilled_tokens = 0,
                .restore_ms = restored.restore_ms,
                .prefill_ms = 0.0,
            };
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

        const t_pp0 = os.nowMs();
        var next_tok: u32 = 0;
        if (split_rel) |sr| {
            const tok_mid = try m.prefill(suffix[0..sr]);
            try self.cache.saveFull(m.ctx, prompt[0 .. hit_len + sr], self.modelState(), m.pos, tok_mid);
            next_tok = try m.prefill(suffix[sr..]);
        } else {
            next_tok = try m.prefill(suffix);
        }
        const prefill_ms = os.nowMs() - t_pp0;

        self.live_tokens.clearRetainingCapacity();
        try self.live_tokens.appendSlice(self.a, prompt);
        try self.cache.saveFull(m.ctx, prompt, self.modelState(), m.pos, next_tok);

        return .{
            .next_tok = next_tok,
            .cached_tokens = hit_len,
            .prefilled_tokens = suffix.len,
            .restore_ms = restored.restore_ms,
            .prefill_ms = prefill_ms,
        };
    }
};

test "prefix index fnv1a wyhash lru eviction and longest match" {
    const a = std.testing.allocator;
    var idx = try PrefixIndex.init(a, 4);
    defer idx.deinit();

    const p1 = [_]u32{ 1, 2, 3, 4 };
    const p2 = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const p3 = [_]u32{ 10, 20, 30 };
    const p4 = [_]u32{ 40, 50, 60 };
    const p5 = [_]u32{ 70, 80, 90 };

    const s1 = idx.selectSlotForSave(&p1, hashTokenPrefix(&p1));
    try idx.commitMeta(s1, &p1, hashTokenPrefix(&p1), true, 99);
    const s2 = idx.selectSlotForSave(&p2, hashTokenPrefix(&p2));
    try idx.commitMeta(s2, &p2, hashTokenPrefix(&p2), true, 100);
    const s3 = idx.selectSlotForSave(&p3, hashTokenPrefix(&p3));
    try idx.commitMeta(s3, &p3, hashTokenPrefix(&p3), false, 101);
    const s4 = idx.selectSlotForSave(&p4, hashTokenPrefix(&p4));
    try idx.commitMeta(s4, &p4, hashTokenPrefix(&p4), false, 102);

    // Query matching both p1 and p2 must select longest prefix p2.
    const q = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const hit = idx.findLongest(&q, false, false).?;
    try std.testing.expectEqual(@as(u32, 7), hit.matched_len);
    try std.testing.expectEqual(s2, hit.slot_idx);

    // Touch p1 so p3 becomes LRU victim.
    const hit1 = idx.findLongest(&p1, true, false).?;
    try std.testing.expectEqual(@as(u32, 4), hit1.matched_len);

    // Inserting p5 must evict p3 (oldest unused).
    const s5 = idx.selectSlotForSave(&p5, hashTokenPrefix(&p5));
    try std.testing.expectEqual(s3, s5);
    try idx.commitMeta(s5, &p5, hashTokenPrefix(&p5), false, 103);
    try std.testing.expectEqual(@as(u64, 1), idx.stats.evictions);

    // Pure attention slot p4 allows partial LCP reuse.
    const q_part = [_]u32{ 40, 50, 999 };
    const hit_part = idx.findLongest(&q_part, false, true).?;
    try std.testing.expectEqual(@as(u32, 2), hit_part.matched_len);
    try std.testing.expect(!hit_part.exact_slot);
}
