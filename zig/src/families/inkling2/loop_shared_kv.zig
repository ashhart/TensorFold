//! Inkling 2 Mini lossless BF16 split global/sliding VMM KV planner, host-RAM swap, and exact block verify (#7697).
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");

const Allocator = std.mem.Allocator;

pub const Error = error{
    BadVmmPlan,
    BadBufferSize,
    OutOfGpuPages,
    HostSwapBudgetExceeded,
    SlotOutOfRange,
    TokenLimitExceeded,
    SlotAlreadyActive,
    SlotNotActive,
    SlotStillActive,
    SlotNotOffloaded,
    CorruptSwapImage,
    InvalidDistribution,
    InvalidDraw,
    DraftOutOfRange,
};

/// One visit inside the lossless BF16 split layout (either GPU-resident sliding ring or paged global visit).
pub const VisitSlice = struct {
    visit: u32,
    is_global: bool,
    offset: u64,
    bytes: u64,
    pages: u32,
    page_bytes: u64,
};

/// Lossless BF16 partition of Inkling 2 Mini's 48 visits: 40 fixed sliding rings + 8 page-backed global visits.
pub const SplitLayout = struct {
    base: loop.CacheLayout,
    context: u32,
    page_tokens: u32,
    sliding_count: u32,
    global_count: u32,
    sliding_bytes: u64,
    global_bytes: u64,
    conv_bytes: u64,
    global_page_bytes: u64,
    pages_per_global: u32,
    visits: [config.max_visits]VisitSlice,

    pub fn init(c: *const config.Text, p: *const plan_.Plan, context: u32, page_tokens: u32) !SplitLayout {
        if (page_tokens == 0 or page_tokens % 64 != 0) return error.BadVmmPlan;
        const base = try loop.CacheLayout.init(c, p, context);
        var out: SplitLayout = undefined;
        out.base = base;
        out.context = context;
        out.page_tokens = page_tokens;
        out.sliding_count = 0;
        out.global_count = 0;
        out.sliding_bytes = 0;
        out.global_bytes = 0;
        out.conv_bytes = 0;
        out.global_page_bytes = 0;
        out.pages_per_global = 0;

        const aligned_ctx: u64 = std.mem.alignForward(u64, @as(u64, context), 64);
        const pages_u64 = std.math.divCeil(u64, aligned_ctx, @as(u64, page_tokens)) catch return error.BadVmmPlan;
        const pages_per_global = std.math.cast(u32, pages_u64) orelse return error.BadVmmPlan;
        for (p.visits[0..p.n_visits], 0..) |visit, i| {
            const layer = p.layers[visit.layer];
            const slot = base.at(@intCast(i));
            out.conv_bytes = std.math.add(u64, out.conv_bytes, slot.conv_bytes) catch return error.BadVmmPlan;
            if (layer.kind == .global) {
                const token_bytes: u64 = 2 * @as(u64, layer.heads.kv) * layer.heads.dim * 2;
                const pbytes = std.math.mul(u64, page_tokens, token_bytes) catch return error.BadVmmPlan;
                if (out.global_count == 0) {
                    out.global_page_bytes = pbytes;
                    out.pages_per_global = pages_per_global;
                } else if (out.global_page_bytes != pbytes) {
                    return error.BadVmmPlan;
                }
                out.visits[i] = .{
                    .visit = @intCast(i),
                    .is_global = true,
                    .offset = out.global_bytes,
                    .bytes = slot.kv_bytes,
                    .pages = pages_per_global,
                    .page_bytes = pbytes,
                };
                out.global_bytes = std.math.add(u64, out.global_bytes, slot.kv_bytes) catch return error.BadVmmPlan;
                out.global_count += 1;
            } else {
                out.visits[i] = .{
                    .visit = @intCast(i),
                    .is_global = false,
                    .offset = out.sliding_bytes,
                    .bytes = slot.kv_bytes,
                    .pages = 0,
                    .page_bytes = 0,
                };
                out.sliding_bytes = std.math.add(u64, out.sliding_bytes, slot.kv_bytes) catch return error.BadVmmPlan;
                out.sliding_count += 1;
            }
        }
        _ = std.math.mul(u32, out.pages_per_global, out.global_count) catch return error.BadVmmPlan;
        if (out.sliding_bytes + out.global_bytes + out.conv_bytes != base.bytes) return error.BadVmmPlan;
        return out;
    }

    /// Global VMM pages required across all global visits for `live_tokens` resident tokens.
    pub fn globalPagesForTokens(self: *const SplitLayout, live_tokens: u32) u32 {
        if (live_tokens == 0) return 0;
        const cap_tokens: u64 = @as(u64, self.pages_per_global) * @as(u64, self.page_tokens);
        const clamped: u64 = @min(@as(u64, live_tokens), cap_tokens);
        const per_visit: u64 = std.math.divCeil(u64, clamped, @as(u64, self.page_tokens)) catch self.pages_per_global;
        return @intCast(@min(per_visit, self.pages_per_global) * @as(u64, self.global_count));
    }

    /// Split a monolithic loop.CacheLayout state buffer into lossless BF16 sliding, global, and conv buffers.
    pub fn packFromMonolithic(
        self: *const SplitLayout,
        mono: []const u8,
        sliding_out: []u8,
        global_out: []u8,
        conv_out: []u8,
    ) Error!void {
        if (mono.len != self.base.bytes or sliding_out.len != self.sliding_bytes or
            global_out.len != self.global_bytes or conv_out.len != self.conv_bytes)
        {
            return error.BadBufferSize;
        }
        var conv_pos: usize = 0;
        for (0..self.base.n) |i| {
            const slot = self.base.at(@intCast(i));
            const v = self.visits[i];
            const src_kv = mono[@intCast(slot.kv_offset)..][0..@intCast(slot.kv_bytes)];
            if (v.is_global) {
                @memcpy(global_out[@intCast(v.offset)..][0..@intCast(v.bytes)], src_kv);
            } else {
                @memcpy(sliding_out[@intCast(v.offset)..][0..@intCast(v.bytes)], src_kv);
            }
            const src_conv = mono[@intCast(slot.conv_offset)..][0..@intCast(slot.conv_bytes)];
            @memcpy(conv_out[conv_pos..][0..src_conv.len], src_conv);
            conv_pos += src_conv.len;
        }
    }

    /// Reassemble a monolithic loop.CacheLayout state buffer bit-for-bit from split sliding, global, and conv buffers.
    pub fn unpackToMonolithic(
        self: *const SplitLayout,
        sliding_in: []const u8,
        global_in: []const u8,
        conv_in: []const u8,
        mono_out: []u8,
    ) Error!void {
        if (mono_out.len != self.base.bytes or sliding_in.len != self.sliding_bytes or
            global_in.len != self.global_bytes or conv_in.len != self.conv_bytes)
        {
            return error.BadBufferSize;
        }
        var conv_pos: usize = 0;
        for (0..self.base.n) |i| {
            const slot = self.base.at(@intCast(i));
            const v = self.visits[i];
            const dst_kv = mono_out[@intCast(slot.kv_offset)..][0..@intCast(slot.kv_bytes)];
            if (v.is_global) {
                @memcpy(dst_kv, global_in[@intCast(v.offset)..][0..@intCast(v.bytes)]);
            } else {
                @memcpy(dst_kv, sliding_in[@intCast(v.offset)..][0..@intCast(v.bytes)]);
            }
            const dst_conv = mono_out[@intCast(slot.conv_offset)..][0..@intCast(slot.conv_bytes)];
            @memcpy(dst_conv, conv_in[conv_pos..][0..dst_conv.len]);
            conv_pos += dst_conv.len;
        }
    }
};

pub const SlotState = enum { free, active, idle, offloaded };

const SlotEntry = struct {
    state: SlotState = .free,
    gpu_pages: u32 = 0,
    live_tokens: u32 = 0,
    host_buf: ?[]u8 = null,
    digest: [32]u8 = @splat(0),
};

/// Lossless shared-KV VMM GPU page pool with bounded host-RAM swap for idle slots.
pub const VmmPool = struct {
    gpa: Allocator,
    layout: SplitLayout,
    max_gpu_pages: u32,
    used_gpu_pages: u32 = 0,
    max_host_bytes: u64,
    used_host_bytes: u64 = 0,
    slots: []SlotEntry,

    pub fn init(gpa: Allocator, layout: SplitLayout, max_slots: usize, max_gpu_pages: u32, max_host_bytes: u64) !VmmPool {
        if (max_slots == 0 or max_gpu_pages == 0) return error.BadVmmPlan;
        const slots = try gpa.alloc(SlotEntry, max_slots);
        @memset(slots, .{});
        return .{
            .gpa = gpa,
            .layout = layout,
            .max_gpu_pages = max_gpu_pages,
            .max_host_bytes = max_host_bytes,
            .slots = slots,
        };
    }

    pub fn deinit(self: *VmmPool) void {
        for (self.slots) |*s| {
            if (s.host_buf) |b| self.gpa.free(b);
        }
        self.gpa.free(self.slots);
        self.* = undefined;
    }

    pub fn activateSlot(self: *VmmPool, slot_id: usize, live_tokens: u32) Error!void {
        if (slot_id >= self.slots.len) return error.SlotOutOfRange;
        if (live_tokens > self.layout.context) return error.TokenLimitExceeded;
        const s = &self.slots[slot_id];
        if (s.state == .active or s.state == .offloaded) return error.SlotAlreadyActive;
        const need = self.layout.globalPagesForTokens(live_tokens);
        if (need > s.gpu_pages) {
            const used = std.math.add(u32, self.used_gpu_pages, need - s.gpu_pages) catch return error.OutOfGpuPages;
            if (used > self.max_gpu_pages) return error.OutOfGpuPages;
            self.used_gpu_pages = used;
        } else {
            self.used_gpu_pages = std.math.sub(u32, self.used_gpu_pages, s.gpu_pages - need) catch return error.BadVmmPlan;
        }
        s.gpu_pages = need;
        s.live_tokens = live_tokens;
        s.state = .active;
    }

    pub fn markIdle(self: *VmmPool, slot_id: usize) Error!void {
        if (slot_id >= self.slots.len) return error.SlotOutOfRange;
        if (self.slots[slot_id].state != .active) return error.SlotNotActive;
        self.slots[slot_id].state = .idle;
    }

    /// Offload an idle slot's lossless BF16 global KV bytes to host RAM, releasing its GPU VMM pages.
    pub fn offloadIdle(self: *VmmPool, slot_id: usize, global_bytes: []const u8) !void {
        if (slot_id >= self.slots.len) return error.SlotOutOfRange;
        const s = &self.slots[slot_id];
        if (s.state != .idle) return error.SlotStillActive;
        if (global_bytes.len != self.layout.global_bytes) return error.BadBufferSize;
        const host = std.math.add(u64, self.used_host_bytes, global_bytes.len) catch return error.HostSwapBudgetExceeded;
        if (host > self.max_host_bytes) return error.HostSwapBudgetExceeded;
        const copy = try self.gpa.dupe(u8, global_bytes);
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(copy, &hash, .{});
        self.used_gpu_pages -= s.gpu_pages;
        s.gpu_pages = 0;
        s.host_buf = copy;
        s.digest = hash;
        s.state = .offloaded;
        self.used_host_bytes += copy.len;
    }

    /// Restore an offloaded slot's exact BF16 global KV bytes back into GPU VMM pages, verifying SHA-256 integrity.
    pub fn restoreOffloaded(self: *VmmPool, slot_id: usize, dst_global: []u8) Error!void {
        if (slot_id >= self.slots.len) return error.SlotOutOfRange;
        const s = &self.slots[slot_id];
        if (s.state != .offloaded) return error.SlotNotOffloaded;
        if (s.live_tokens > self.layout.context) return error.TokenLimitExceeded;
        const buf = s.host_buf orelse return error.CorruptSwapImage;
        if (dst_global.len != buf.len) return error.BadBufferSize;
        var actual: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(buf, &actual, .{});
        if (!std.mem.eql(u8, &actual, &s.digest)) return error.CorruptSwapImage;
        const need = self.layout.globalPagesForTokens(s.live_tokens);
        const used = std.math.add(u32, self.used_gpu_pages, need) catch return error.OutOfGpuPages;
        if (used > self.max_gpu_pages) return error.OutOfGpuPages;
        @memcpy(dst_global, buf);
        self.used_host_bytes -= buf.len;
        self.gpa.free(buf);
        s.host_buf = null;
        s.digest = @splat(0);
        s.gpu_pages = need;
        self.used_gpu_pages = used;
        s.state = .active;
    }

    pub fn releaseSlot(self: *VmmPool, slot_id: usize) Error!void {
        if (slot_id >= self.slots.len) return error.SlotOutOfRange;
        const s = &self.slots[slot_id];
        self.used_gpu_pages -= s.gpu_pages;
        if (s.host_buf) |b| {
            self.used_host_bytes -= b.len;
            self.gpa.free(b);
        }
        s.* = .{};
    }
};

pub const BlockVerifyResult = struct {
    accepted: usize,
    emitted: usize,
    tokens: [17]u32,
};

fn validateProbs(row: []const f64) Error!void {
    if (row.len == 0) return error.InvalidDistribution;
    var sum: f64 = 0.0;
    for (row) |v| {
        if (!std.math.isFinite(v) or v < 0.0) return error.InvalidDistribution;
        sum += v;
    }
    if (!std.math.isFinite(sum) or @abs(sum - 1.0) > 1e-4) return error.InvalidDistribution;
}

fn greedyPick(row: []const f64) Error!u32 {
    if (row.len == 0) return error.InvalidDistribution;
    var best_id: usize = 0;
    var best_val = row[0];
    if (!std.math.isFinite(best_val)) return error.InvalidDistribution;
    for (row[1..], 1..) |v, i| {
        if (!std.math.isFinite(v)) return error.InvalidDistribution;
        if (v > best_val) {
            best_val = v;
            best_id = i;
        }
    }
    return @intCast(best_id);
}

fn sampleCdf(row: []const f64, u: f64) Error!u32 {
    if (!std.math.isFinite(u) or u < 0.0 or u >= 1.0) return error.InvalidDraw;
    var acc: f64 = 0.0;
    var last_pos: usize = 0;
    for (row, 0..) |v, i| {
        if (v > 0.0) last_pos = i;
        acc += v;
        if (u < acc) return @intCast(i);
    }
    return @intCast(last_pos);
}

fn sampleResidual(p_row: []const f64, q_row: []const f64, u: f64) Error!u32 {
    if (!std.math.isFinite(u) or u < 0.0 or u >= 1.0) return error.InvalidDraw;
    var norm: f64 = 0.0;
    for (p_row, q_row) |p, q| {
        if (p > q) norm += (p - q);
    }
    if (!(norm > 0.0) or !std.math.isFinite(norm)) return sampleCdf(p_row, u);
    // Normalize each residual before summing, as the sequential CDF does; `u * norm` rounds at boundaries.
    var acc: f64 = 0.0;
    var last_pos: usize = 0;
    for (p_row, q_row, 0..) |p, q, i| {
        const r = if (p > q) (p - q) / norm else 0.0;
        if (r > 0.0) last_pos = i;
        acc += r;
        if (u < acc) return @intCast(i);
    }
    return @intCast(last_pos);
}

/// Lossless speculative block verification (greedy when `greedy == true`, else exact rejection + residual sampling).
pub fn verifyBlockExact(
    vocab: usize,
    drafts: []const u32,
    p_target: []const f64, // [(drafts.len + 1) * vocab]
    q_draft: []const f64, // [drafts.len * vocab]
    accept_u: []const f64, // [drafts.len]
    resample_u: []const f64, // [drafts.len + 1]
    greedy: bool,
) Error!BlockVerifyResult {
    const k_len = drafts.len;
    if (k_len > 16 or vocab == 0) return error.BadVmmPlan;
    const p_len = std.math.mul(usize, k_len + 1, vocab) catch return error.BadBufferSize;
    const q_len = std.math.mul(usize, k_len, vocab) catch return error.BadBufferSize;
    if (p_target.len != p_len or q_draft.len != q_len or accept_u.len != k_len or resample_u.len != k_len + 1) {
        return error.BadBufferSize;
    }
    var res: BlockVerifyResult = .{ .accepted = 0, .emitted = 0, .tokens = @splat(0) };
    for (0..k_len) |k| {
        const tok = drafts[k];
        if (tok >= vocab) return error.DraftOutOfRange;
        const p_row = p_target[k * vocab ..][0..vocab];
        const q_row = q_draft[k * vocab ..][0..vocab];
        if (greedy) {
            const want = try greedyPick(p_row);
            if (tok == want) {
                res.tokens[res.emitted] = tok;
                res.emitted += 1;
                res.accepted += 1;
                continue;
            }
            res.tokens[res.emitted] = want;
            res.emitted += 1;
            return res;
        }
        try validateProbs(p_row);
        try validateProbs(q_row);
        const u = accept_u[k];
        if (!std.math.isFinite(u) or u < 0.0 or u >= 1.0) return error.InvalidDraw;
        const p_d = p_row[tok];
        const q_d = q_row[tok];
        const accepted = q_d > 0.0 and (p_d >= q_d or u * q_d < p_d);
        if (accepted) {
            res.tokens[res.emitted] = tok;
            res.emitted += 1;
            res.accepted += 1;
        } else {
            res.tokens[res.emitted] = try sampleResidual(p_row, q_row, resample_u[k]);
            res.emitted += 1;
            return res;
        }
    }
    const bonus_row = p_target[k_len * vocab ..][0..vocab];
    if (greedy) {
        res.tokens[res.emitted] = try greedyPick(bonus_row);
    } else {
        try validateProbs(bonus_row);
        res.tokens[res.emitted] = try sampleCdf(bonus_row, resample_u[k_len]);
    }
    res.emitted += 1;
    return res;
}

test "Inkling 2 Mini shared KV: split global/sliding BF16 layout preserves exact bytes and host-RAM swap integrity" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);

    // 40 sliding rings + 8 global visits; 128K context shows sliding stays fixed while global scales O(L).
    const split_128k = try SplitLayout.init(&c.text, &p, 131_072, 256);
    try std.testing.expectEqual(@as(u32, 40), split_128k.sliding_count);
    try std.testing.expectEqual(@as(u32, 8), split_128k.global_count);
    try std.testing.expectEqual(split_128k.base.bytes, split_128k.sliding_bytes + split_128k.global_bytes + split_128k.conv_bytes);
    try std.testing.expectEqual(@as(u32, 8 * 4), split_128k.globalPagesForTokens(1024));
    try std.testing.expectError(error.BadVmmPlan, SplitLayout.init(&c.text, &p, 1024, 30));

    // Bit-for-bit monolithic <-> split <-> host-RAM offload round trip on a 64-token Mini layout.
    const split = try SplitLayout.init(&c.text, &p, 64, 64);
    const mono = try a.alloc(u8, @intCast(split.base.bytes));
    for (mono, 0..) |*b, i| b.* = @truncate(i * 37 + 11);
    const sliding = try a.alloc(u8, @intCast(split.sliding_bytes));
    const global = try a.alloc(u8, @intCast(split.global_bytes));
    const conv = try a.alloc(u8, @intCast(split.conv_bytes));
    try split.packFromMonolithic(mono, sliding, global, conv);

    // Pool holds 1 active slot's global pages on GPU + 1 slot in host RAM.
    const pages_one = split.globalPagesForTokens(64);
    var pool = try VmmPool.init(std.testing.allocator, split, 2, pages_one, split.global_bytes);
    defer pool.deinit();
    try pool.activateSlot(0, 64);
    try std.testing.expectError(error.OutOfGpuPages, pool.activateSlot(1, 64));
    try std.testing.expectError(error.SlotStillActive, pool.offloadIdle(0, global));

    try pool.markIdle(0);
    try pool.offloadIdle(0, global);
    try std.testing.expectEqual(@as(u32, 0), pool.used_gpu_pages);
    try std.testing.expectEqual(split.global_bytes, pool.used_host_bytes);

    // Slot 1 can now acquire the freed GPU pages, then release so slot 0 restores bit-exact bytes.
    try pool.activateSlot(1, 64);
    try pool.releaseSlot(1);

    const restored_global = try a.alloc(u8, @intCast(split.global_bytes));
    @memset(restored_global, 0);
    try pool.restoreOffloaded(0, restored_global);
    try std.testing.expectEqualSlices(u8, global, restored_global);

    const mono_rt = try a.alloc(u8, @intCast(split.base.bytes));
    @memset(mono_rt, 0);
    try split.unpackToMonolithic(sliding, restored_global, conv, mono_rt);
    try std.testing.expectEqualSlices(u8, mono, mono_rt);

    // Tampering with an offloaded host-RAM buffer must fail closed with CorruptSwapImage.
    try pool.markIdle(0);
    try pool.offloadIdle(0, global);
    pool.slots[0].host_buf.?[0] ^= 0x01;
    try std.testing.expectError(error.CorruptSwapImage, pool.restoreOffloaded(0, restored_global));
}

test "Inkling 2 Mini block verify: lossless sampled and greedy verification match sequential acceptance and fail closed" {
    const vocab: usize = 4;
    const p_target = [_]f64{
        0.10, 0.70, 0.15, 0.05, // step 0
        0.25, 0.25, 0.40, 0.10, // step 1
        0.05, 0.15, 0.20, 0.60, // step 2
        0.30, 0.30, 0.30, 0.10, // bonus step 3
    };
    const q_draft = [_]f64{
        0.20, 0.50, 0.20, 0.10, // step 0: p(1)=0.70 >= q(1)=0.50 -> always accept 1
        0.10, 0.60, 0.20, 0.10, // step 1: draft 1 has p/q = 0.25/0.60 = 0.4166...
        0.10, 0.10, 0.20, 0.60, // step 2: p(3)==q(3)==0.60 -> always accept 3
    };
    const drafts = [_]u32{ 1, 1, 3 };

    // Case 1: u[1] = 0.20 < 0.25/0.60 -> all 3 drafts accepted + bonus token from step 3.
    const acc_all = try verifyBlockExact(vocab, &drafts, &p_target, &q_draft, &.{ 0.99, 0.20, 0.99 }, &.{ 0.1, 0.1, 0.1, 0.65 }, false);
    try std.testing.expectEqual(@as(usize, 3), acc_all.accepted);
    try std.testing.expectEqual(@as(usize, 4), acc_all.emitted);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 3, 2 }, acc_all.tokens[0..4]);

    // Case 2: u[1]=0.50 rejects step 1; residual (0.15, 0, 0.20, 0) at resample_u=0.50 picks token 2.
    const rej_mid = try verifyBlockExact(vocab, &drafts, &p_target, &q_draft, &.{ 0.50, 0.50, 0.10 }, &.{ 0.1, 0.50, 0.1, 0.1 }, false);
    try std.testing.expectEqual(@as(usize, 1), rej_mid.accepted);
    try std.testing.expectEqual(@as(usize, 2), rej_mid.emitted);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, rej_mid.tokens[0..2]);

    // Case 3: Greedy mode accepts step 0 (argmax=1), rejects step 1 (draft 1 != argmax 2) and emits 2.
    const gr = try verifyBlockExact(vocab, &drafts, &p_target, &q_draft, &.{ 0.0, 0.0, 0.0 }, &.{ 0.0, 0.0, 0.0, 0.0 }, true);
    try std.testing.expectEqual(@as(usize, 1), gr.accepted);
    try std.testing.expectEqual(@as(usize, 2), gr.emitted);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, gr.tokens[0..2]);

    // Fail-closed negative controls: NaN distribution, out-of-range draw, out-of-range draft token.
    var bad_p = p_target;
    bad_p[1] = std.math.nan(f64);
    try std.testing.expectError(error.InvalidDistribution, verifyBlockExact(vocab, &drafts, &bad_p, &q_draft, &.{ 0.1, 0.1, 0.1 }, &.{ 0.1, 0.1, 0.1, 0.1 }, false));
    try std.testing.expectError(error.InvalidDraw, verifyBlockExact(vocab, &drafts, &p_target, &q_draft, &.{ 1.0, 0.1, 0.1 }, &.{ 0.1, 0.1, 0.1, 0.1 }, false));
    try std.testing.expectError(error.DraftOutOfRange, verifyBlockExact(vocab, &.{ 1, 9, 3 }, &p_target, &q_draft, &.{ 0.1, 0.1, 0.1 }, &.{ 0.1, 0.1, 0.1, 0.1 }, false));
}

fn normalizedResidualCdf(p_row: []const f64, q_row: []const f64, u: f64, buf: []f64) Error!u32 {
    var norm: f64 = 0.0;
    for (p_row, q_row) |p, q| norm += if (p > q) p - q else 0.0;
    for (p_row, q_row, buf[0..p_row.len]) |p, q, *r| r.* = if (p > q) (p - q) / norm else 0.0;
    return sampleCdf(buf[0..p_row.len], u);
}

test "Inkling 2 Mini block verify: residual resample matches the sequential normalized CDF at boundary draws" {
    // Reproducer: residual (5/64, 1/64, 0); u * norm rounds onto 5/64, yet u < 5/6 exactly, so token 0 is emitted.
    const p = [_]f64{ 5.0 / 64.0, 1.0 / 64.0, 58.0 / 64.0, 0.10, 0.25, 0.65, 0.0, 1.0 / 3.0, 2.0 / 3.0 };
    const q = [_]f64{ 0.0, 0.0, 1.0, 0.30, 0.05, 0.65, 0.5, 0.25, 0.25 };
    const u_bad: f64 = 7505999378950826.0 / 9007199254740992.0;
    try std.testing.expect(@as(u128, 7505999378950826) * 6 < @as(u128, 5) << 53);
    try std.testing.expectEqual(@as(u32, 0), try sampleResidual(p[0..3], q[0..3], u_bad));
    const r = try verifyBlockExact(3, &.{2}, &(p[0..3].* ++ p[0..3].*), q[0..3], &.{0.99}, &.{ u_bad, 0.5 }, false);
    try std.testing.expectEqualSlices(u32, &.{0}, r.tokens[0..r.emitted]);
    var buf: [3]f64 = undefined;
    var prng = std.Random.DefaultPrng.init(7697);
    for (0..3) |row| {
        const pr = p[row * 3 ..][0..3];
        const qr = q[row * 3 ..][0..3];
        var norm: f64 = 0.0;
        for (pr, qr) |pv, qv| norm += if (pv > qv) pv - qv else 0.0;
        var acc: f64 = 0.0;
        for (pr, qr) |pv, qv| {
            acc += if (pv > qv) (pv - qv) / norm else 0.0;
            for ([_]f64{ std.math.nextAfter(f64, acc, 0.0), acc, std.math.nextAfter(f64, acc, 1.0) }) |u| {
                if (u >= 1.0) continue;
                try std.testing.expectEqual(try normalizedResidualCdf(pr, qr, u, &buf), try sampleResidual(pr, qr, u));
            }
        }
        for (0..4096) |_| {
            const u = prng.random().float(f64);
            try std.testing.expectEqual(try normalizedResidualCdf(pr, qr, u, &buf), try sampleResidual(pr, qr, u));
        }
    }
}

test {
    _ = @import("loop_shared_kv_test.zig");
}
