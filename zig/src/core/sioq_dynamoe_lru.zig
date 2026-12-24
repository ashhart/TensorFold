//! SiOQ-DynaMoE dual-clock Soft-LRU staleness, slab layout planner, prewarm selector, and hot-pool state machine.

const std = @import("std");

pub const SoftLruConfig = struct {
    tau_steps: f32 = 256.0,
    tau_sec: f32 = 180.0,
    stale_steps: u64 = 512,
    stale_sec: f64 = 300.0,
    step_clock_only: bool = false,

    pub fn stepOnly() SoftLruConfig {
        return .{
            .tau_steps = 256.0,
            .tau_sec = 0.0,
            .stale_steps = 512,
            .stale_sec = 0.0,
            .step_clock_only = true,
        };
    }
};

/// Current monotonic wall-clock timestamp in nanoseconds.
pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (ts.sec <= 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(@max(0, ts.nsec)));
}

/// Dual-clock or step-only soft-LRU attenuation in `(0, 1]`.
pub inline fn staleMult(idle_steps: u64, idle_ns: u64, cfg: SoftLruConfig) f32 {
    const step_decay: f32 = if (cfg.tau_steps > 0.0 and idle_steps > 0)
        @exp(-@as(f32, @floatFromInt(idle_steps)) / cfg.tau_steps)
    else
        1.0;
    if (cfg.step_clock_only) return @max(1e-4, step_decay);
    const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
    const time_decay: f32 = if (cfg.tau_sec > 0.0 and idle_s > 0.0)
        @floatCast(@exp(-idle_s / @as(f64, cfg.tau_sec)))
    else
        1.0;
    return @max(1e-4, step_decay * time_decay);
}

/// True when an active slot crosses the soft-LRU staleness threshold and is eligible for eviction.
pub inline fn isStale(idle_steps: u64, idle_ns: u64, cfg: SoftLruConfig) bool {
    if (cfg.stale_steps > 0 and idle_steps >= cfg.stale_steps) return true;
    if (!cfg.step_clock_only and cfg.stale_sec > 0.0) {
        const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
        if (idle_s >= cfg.stale_sec) return true;
    }
    return false;
}

pub const SLAB_BYTES: usize = 6_275_072;
pub const TRIPLE_SLAB_BYTES: usize = 3 * SLAB_BYTES;

pub const HotSplit = enum {
    triple,
    hybrid21,
    down,
};

pub const SlotKind = enum(u8) {
    triple = 0,
    down = 1,
};

pub const SlabLayout = struct {
    triple_active: u32 = 0,
    down_active: u32 = 0,
    staging: u32 = 0,
    staging_kind: SlotKind = .triple,
    active_slots: u32 = 0,
    total_slots: u32 = 0,
    pool_bytes: usize = 0,

    pub inline fn slotKind(l: SlabLayout, slot: u32) SlotKind {
        if (slot < l.triple_active) return .triple;
        if (slot < l.active_slots) return .down;
        return l.staging_kind;
    }

    pub inline fn slotByteOffset(l: SlabLayout, slot: u32) usize {
        if (slot < l.triple_active) {
            return @as(usize, slot) * TRIPLE_SLAB_BYTES;
        }
        const triple_bytes = @as(usize, l.triple_active) * TRIPLE_SLAB_BYTES;
        if (slot < l.active_slots) {
            return triple_bytes + @as(usize, slot - l.triple_active) * SLAB_BYTES;
        }
        const down_bytes = @as(usize, l.down_active) * SLAB_BYTES;
        const st_stride: usize = if (l.staging_kind == .triple) TRIPLE_SLAB_BYTES else SLAB_BYTES;
        return triple_bytes + down_bytes + @as(usize, slot - l.active_slots) * st_stride;
    }
};

/// Computes a 16 KiB-aligned slab layout for `triple`, `hybrid21`, or `down` within `hot_gib`.
pub fn computeSlabLayout(
    hot_gib: u64,
    n_total: usize,
    num_layers: u32,
    min_layer_floor: u32,
    split: HotSplit,
    adaptive: bool,
    staging_cap: u32,
) SlabLayout {
    if (hot_gib == 0 or num_layers == 0 or n_total == 0) return .{};
    const budget = std.math.mul(u64, hot_gib, 1024 * 1024 * 1024) catch return .{};
    const min_active: usize = std.math.mul(usize, @as(usize, num_layers), min_layer_floor) catch return .{};
    switch (split) {
        .triple => {
            const max_t: u32 = @intCast(@min(budget / TRIPLE_SLAB_BYTES, n_total));
            if (max_t < num_layers) return .{};
            const st: u32 = if (adaptive and max_t > staging_cap +| min_active) staging_cap else 0;
            const act = max_t - st;
            return .{
                .triple_active = act,
                .down_active = 0,
                .staging = st,
                .staging_kind = .triple,
                .active_slots = act,
                .total_slots = max_t,
                .pool_bytes = @as(usize, max_t) * TRIPLE_SLAB_BYTES,
            };
        },
        .down => {
            const max_d: u32 = @intCast(@min(budget / SLAB_BYTES, n_total));
            if (max_d < num_layers) return .{};
            const st: u32 = if (adaptive and max_d > staging_cap +| min_active) staging_cap else 0;
            const act = max_d - st;
            return .{
                .triple_active = 0,
                .down_active = act,
                .staging = st,
                .staging_kind = .down,
                .active_slots = act,
                .total_slots = max_d,
                .pool_bytes = @as(usize, max_d) * SLAB_BYTES,
            };
        },
        .hybrid21 => {
            const st_want: u32 = if (adaptive) staging_cap else 0;
            const st_bytes: u64 = @as(u64, st_want) * SLAB_BYTES;
            const layer_floor_bytes = std.math.mul(u64, @as(u64, num_layers), SLAB_BYTES) catch return .{};
            const reserve = std.math.add(u64, st_bytes, layer_floor_bytes) catch return .{};
            const usable: u64 = if (budget > reserve) budget - st_bytes else budget;
            const st: u32 = if (usable + st_bytes == budget) st_want else 0;
            var t_act: u32 = @intCast(@min((usable / 2) / TRIPLE_SLAB_BYTES, n_total / 4));
            const rem_bytes: u64 = usable - @as(u64, t_act) * TRIPLE_SLAB_BYTES;
            var d_act: u32 = @intCast(@min(rem_bytes / SLAB_BYTES, n_total - t_act));
            if (@as(usize, t_act) + d_act == n_total) {
                const leftover = usable - @as(u64, t_act) * TRIPLE_SLAB_BYTES - @as(u64, d_act) * SLAB_BYTES;
                const extra_t: u32 = @intCast(@min(leftover / (2 * SLAB_BYTES), d_act));
                t_act += extra_t;
                d_act -= extra_t;
            }
            const act = t_act + d_act;
            if (act < num_layers) return .{};
            const final_st: u32 = if (st > 0 and d_act > 0) st else 0;
            const pool_b: usize = @as(usize, t_act) * TRIPLE_SLAB_BYTES + @as(usize, d_act + final_st) * SLAB_BYTES;
            return .{
                .triple_active = t_act,
                .down_active = d_act,
                .staging = final_st,
                .staging_kind = .down,
                .active_slots = act,
                .total_slots = act + final_st,
                .pool_bytes = pool_b,
            };
        },
    }
}

pub const PrewarmPick = struct {
    layer: u16,
    local_slot: u16,
    score: f32,
    pinned: bool = false,
};

/// Selects `min(active_slots, num_layers * ep_len)` experts honoring per-layer floors and global rank order.
pub fn selectGlobalPrewarm(
    gpa: std.mem.Allocator,
    num_layers: u32,
    ep_len: u32,
    active_slots: u32,
    min_layer_floor: u32,
    layer_psi: []const f32,
    sens_score: []const f32,
    pin_pct: u32,
) ![]PrewarmPick {
    if (num_layers == 0 or ep_len == 0 or active_slots == 0) {
        return try gpa.alloc(PrewarmPick, 0);
    }
    const n_total: usize = std.math.mul(usize, @as(usize, num_layers), ep_len) catch return error.Overflow;
    if (sens_score.len < n_total) return error.InvalidArg;
    const want: usize = @min(@as(usize, active_slots), n_total);
    const floor_per: usize = @min(@as(usize, min_layer_floor), @min(@as(usize, ep_len), want / num_layers));

    const taken = try gpa.alloc(bool, n_total);
    defer gpa.free(taken);
    @memset(taken, false);

    var picks = try gpa.alloc(PrewarmPick, want);
    errdefer gpa.free(picks);
    var n_picked: usize = 0;

    const cmpDesc = struct {
        fn gt(_: void, a: PrewarmPick, b: PrewarmPick) bool {
            if (a.score != b.score) return a.score > b.score;
            if (a.local_slot != b.local_slot) return a.local_slot < b.local_slot;
            return a.layer < b.layer;
        }
    }.gt;

    if (floor_per > 0) {
        const row_buf = try gpa.alloc(PrewarmPick, ep_len);
        defer gpa.free(row_buf);
        for (0..num_layers) |li| {
            const psi = if (li < layer_psi.len) layer_psi[li] else 1.0;
            const base = li * ep_len;
            for (0..ep_len) |loc| {
                row_buf[loc] = .{
                    .layer = @intCast(li),
                    .local_slot = @intCast(loc),
                    .score = psi * sens_score[base + loc],
                };
            }
            std.mem.sort(PrewarmPick, row_buf, {}, cmpDesc);
            for (0..floor_per) |k| {
                const p = row_buf[k];
                taken[base + p.local_slot] = true;
                picks[n_picked] = p;
                n_picked += 1;
            }
        }
    }

    if (n_picked < want) {
        const rem_cap = n_total - n_picked;
        const cands = try gpa.alloc(PrewarmPick, rem_cap);
        defer gpa.free(cands);
        var nc: usize = 0;
        for (0..num_layers) |li| {
            const psi = if (li < layer_psi.len) layer_psi[li] else 1.0;
            const base = li * ep_len;
            for (0..ep_len) |loc| {
                if (taken[base + loc]) continue;
                cands[nc] = .{
                    .layer = @intCast(li),
                    .local_slot = @intCast(loc),
                    .score = psi * sens_score[base + loc],
                };
                nc += 1;
            }
        }
        std.mem.sort(PrewarmPick, cands[0..nc], {}, cmpDesc);
        const need = want - n_picked;
        for (0..need) |k| {
            picks[n_picked] = cands[k];
            n_picked += 1;
        }
    }

    std.mem.sort(PrewarmPick, picks[0..n_picked], {}, cmpDesc);
    const clamped_pct: usize = @min(pin_pct, 100);
    const pin_count: usize = (n_picked * clamped_pct) / 100;
    for (picks[0..n_picked], 0..) |*p, i| {
        p.pinned = (i < pin_count);
    }
    return picks;
}

pub const PoolSlot = struct {
    occupied: bool = false,
    pinned: bool = false,
    layer: u16 = 0,
    expert: u16 = 0,
    leases: u32 = 0,
    score: f32 = 0.0,
    last_step: u64 = 0,
    last_ns: u64 = 0,
};

/// Host-only hot-pool eviction state machine honoring pinning, active leases, and dual-clock Soft-LRU staleness.
pub const HotPoolState = struct {
    gpa: std.mem.Allocator,
    slots: []PoolSlot,
    cfg: SoftLruConfig,

    pub fn init(gpa: std.mem.Allocator, capacity: usize, cfg: SoftLruConfig) !HotPoolState {
        const slots = try gpa.alloc(PoolSlot, capacity);
        for (slots) |*s| s.* = .{};
        return .{ .gpa = gpa, .slots = slots, .cfg = cfg };
    }

    pub fn deinit(self: *HotPoolState) void {
        self.gpa.free(self.slots);
        self.slots = &.{};
    }

    pub fn place(
        self: *HotPoolState,
        idx: usize,
        layer: u16,
        expert: u16,
        score: f32,
        pinned: bool,
        step: u64,
        now_ns: u64,
    ) bool {
        if (idx >= self.slots.len) return false;
        const cur = self.slots[idx];
        if (cur.occupied and (cur.pinned or cur.leases > 0)) return false;
        self.slots[idx] = .{
            .occupied = true,
            .pinned = pinned,
            .layer = layer,
            .expert = expert,
            .leases = 0,
            .score = score,
            .last_step = step,
            .last_ns = now_ns,
        };
        return true;
    }

    pub fn touch(self: *HotPoolState, idx: usize, score: f32, step: u64, now_ns: u64) bool {
        if (idx >= self.slots.len or !self.slots[idx].occupied) return false;
        self.slots[idx].score = score;
        self.slots[idx].last_step = step;
        self.slots[idx].last_ns = now_ns;
        return true;
    }

    pub fn acquireLease(self: *HotPoolState, idx: usize) bool {
        if (idx >= self.slots.len or !self.slots[idx].occupied) return false;
        self.slots[idx].leases +|= 1;
        return true;
    }

    pub fn releaseLease(self: *HotPoolState, idx: usize) bool {
        if (idx >= self.slots.len or !self.slots[idx].occupied or self.slots[idx].leases == 0) return false;
        self.slots[idx].leases -= 1;
        return true;
    }

    pub fn isEvictable(self: *const HotPoolState, idx: usize) bool {
        if (idx >= self.slots.len) return false;
        const s = self.slots[idx];
        return !s.occupied or (!s.pinned and s.leases == 0);
    }

    /// Selects a free slot, else the lowest-value stale unleased slot, else the lowest attenuated active slot.
    pub fn pickVictim(self: *const HotPoolState, now_step: u64, now_ns: u64) ?usize {
        for (self.slots, 0..) |s, i| {
            if (!s.occupied) return i;
        }
        var stale_idx: ?usize = null;
        var stale_score: f32 = std.math.inf(f32);
        var best_idx: ?usize = null;
        var best_score: f32 = std.math.inf(f32);
        for (self.slots, 0..) |s, i| {
            if (s.pinned or s.leases > 0) continue;
            const idle_steps = now_step -| s.last_step;
            const idle_ns = now_ns -| s.last_ns;
            const eff = s.score * staleMult(idle_steps, idle_ns, self.cfg);
            if (isStale(idle_steps, idle_ns, self.cfg)) {
                if (stale_idx == null or eff < stale_score) {
                    stale_idx = i;
                    stale_score = eff;
                }
            }
            if (best_idx == null or eff < best_score) {
                best_idx = i;
                best_score = eff;
            }
        }
        return stale_idx orelse best_idx;
    }
};
