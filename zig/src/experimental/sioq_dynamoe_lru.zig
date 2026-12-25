//! SiOQ-DynaMoE Soft-LRU staleness, geometry-driven slab planner, prewarm selector, and hot-pool state machine.

const std = @import("std");
const platform = @import("sys");

pub const SoftLruConfig = struct {
    tau_steps: f32 = 256.0,
    tau_sec: f32 = 180.0,
    stale_steps: u64 = 512,
    stale_sec: f64 = 300.0,
    step_clock_only: bool = true,

    pub fn stepOnly() SoftLruConfig {
        return .{
            .tau_steps = 256.0,
            .tau_sec = 0.0,
            .stale_steps = 512,
            .stale_sec = 0.0,
            .step_clock_only = true,
        };
    }

    pub fn dualClock() SoftLruConfig {
        return .{
            .tau_steps = 256.0,
            .tau_sec = 180.0,
            .stale_steps = 512,
            .stale_sec = 300.0,
            .step_clock_only = false,
        };
    }
};

/// Current monotonic timestamp in nanoseconds via the cross-platform `sys` clock shim.
pub fn monotonicNs() error{ClockUnavailable}!u64 {
    var ts: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts) != 0 or ts.sec < 0 or ts.nsec < 0 or ts.nsec >= std.time.ns_per_s) {
        return error.ClockUnavailable;
    }
    const sec = std.math.cast(u64, ts.sec) orelse return error.ClockUnavailable;
    const nsec = std.math.cast(u64, ts.nsec) orelse return error.ClockUnavailable;
    const sec_ns = std.math.mul(u64, sec, std.time.ns_per_s) catch return error.ClockUnavailable;
    return std.math.add(u64, sec_ns, nsec) catch return error.ClockUnavailable;
}

/// Step-only (default) or opt-in dual-clock soft-LRU attenuation clamped to `[1e-4, 1.0]`.
pub inline fn staleMult(idle_steps: u64, idle_ns: u64, cfg: SoftLruConfig) f32 {
    const step_decay: f32 = if (std.math.isFinite(cfg.tau_steps) and cfg.tau_steps > 0.0 and idle_steps > 0)
        @exp(-@as(f32, @floatFromInt(idle_steps)) / cfg.tau_steps)
    else
        1.0;
    const safe_step: f32 = if (std.math.isFinite(step_decay)) step_decay else 1e-4;
    if (cfg.step_clock_only) return std.math.clamp(safe_step, 1e-4, 1.0);
    const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
    const time_decay: f32 = if (std.math.isFinite(cfg.tau_sec) and cfg.tau_sec > 0.0 and idle_s > 0.0)
        @floatCast(@exp(-idle_s / @as(f64, cfg.tau_sec)))
    else
        1.0;
    const safe_time: f32 = if (std.math.isFinite(time_decay)) time_decay else 1e-4;
    const prod = safe_step * safe_time;
    return if (std.math.isFinite(prod)) std.math.clamp(prod, 1e-4, 1.0) else 1e-4;
}

/// True when an active slot crosses the soft-LRU staleness threshold and is eligible for eviction.
pub inline fn isStale(idle_steps: u64, idle_ns: u64, cfg: SoftLruConfig) bool {
    if (cfg.stale_steps > 0 and idle_steps >= cfg.stale_steps) return true;
    if (!cfg.step_clock_only and std.math.isFinite(cfg.stale_sec) and cfg.stale_sec > 0.0) {
        const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
        if (idle_s >= cfg.stale_sec) return true;
    }
    return false;
}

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
    slab_bytes: u64 = 0,
    triple_active: u32 = 0,
    down_active: u32 = 0,
    staging: u32 = 0,
    staging_kind: SlotKind = .triple,
    active_slots: u32 = 0,
    total_slots: u32 = 0,
    pool_bytes: u64 = 0,

    pub inline fn slotKind(l: SlabLayout, slot: u32) SlotKind {
        if (slot < l.triple_active) return .triple;
        if (slot < l.active_slots) return .down;
        return l.staging_kind;
    }

    pub fn slotByteOffset(l: SlabLayout, slot: u32) error{ InvalidSlot, Overflow }!u64 {
        if (slot >= l.total_slots or l.slab_bytes == 0) return error.InvalidSlot;
        const triple_bytes = std.math.mul(u64, l.slab_bytes, 3) catch return error.Overflow;
        if (slot < l.triple_active) {
            return std.math.mul(u64, slot, triple_bytes) catch return error.Overflow;
        }
        const t_total = std.math.mul(u64, l.triple_active, triple_bytes) catch return error.Overflow;
        if (slot < l.active_slots) {
            const off = std.math.mul(u64, slot - l.triple_active, l.slab_bytes) catch return error.Overflow;
            return std.math.add(u64, t_total, off) catch return error.Overflow;
        }
        const d_total = std.math.mul(u64, l.down_active, l.slab_bytes) catch return error.Overflow;
        const st_stride: u64 = if (l.staging_kind == .triple) triple_bytes else l.slab_bytes;
        const st_off = std.math.mul(u64, slot - l.active_slots, st_stride) catch return error.Overflow;
        const base = std.math.add(u64, t_total, d_total) catch return error.Overflow;
        return std.math.add(u64, base, st_off) catch return error.Overflow;
    }
};

/// Computes a slab layout for `triple`, `hybrid21`, or `down` from caller-supplied `slab_bytes` and `hot_gib`.
pub fn computeSlabLayout(
    slab_bytes: u64,
    hot_gib: u64,
    n_total: usize,
    num_layers: u32,
    min_layer_floor: u32,
    split: HotSplit,
    adaptive: bool,
    staging_cap: u32,
) error{ InvalidArg, Overflow }!SlabLayout {
    if (slab_bytes == 0 or hot_gib == 0 or num_layers == 0 or n_total == 0) return error.InvalidArg;
    const triple_bytes = std.math.mul(u64, slab_bytes, 3) catch return error.Overflow;
    const budget = std.math.mul(u64, hot_gib, 1024 * 1024 * 1024) catch return error.Overflow;
    const min_active = std.math.mul(u64, num_layers, min_layer_floor) catch return error.Overflow;
    const n_total_u64: u64 = std.math.cast(u64, n_total) orelse return error.Overflow;
    switch (split) {
        .triple => {
            const max_t = std.math.cast(u32, @min(budget / triple_bytes, n_total_u64)) orelse return error.Overflow;
            if (max_t < num_layers) return error.InvalidArg;
            const st_thresh = std.math.add(u64, staging_cap, min_active) catch std.math.maxInt(u64);
            const st: u32 = if (adaptive and max_t > st_thresh) staging_cap else 0;
            const act = max_t - st;
            const pool_b = std.math.mul(u64, max_t, triple_bytes) catch return error.Overflow;
            return .{
                .slab_bytes = slab_bytes,
                .triple_active = act,
                .down_active = 0,
                .staging = st,
                .staging_kind = .triple,
                .active_slots = act,
                .total_slots = max_t,
                .pool_bytes = pool_b,
            };
        },
        .down => {
            const max_d = std.math.cast(u32, @min(budget / slab_bytes, n_total_u64)) orelse return error.Overflow;
            if (max_d < num_layers) return error.InvalidArg;
            const st_thresh = std.math.add(u64, staging_cap, min_active) catch std.math.maxInt(u64);
            const st: u32 = if (adaptive and max_d > st_thresh) staging_cap else 0;
            const act = max_d - st;
            const pool_b = std.math.mul(u64, max_d, slab_bytes) catch return error.Overflow;
            return .{
                .slab_bytes = slab_bytes,
                .triple_active = 0,
                .down_active = act,
                .staging = st,
                .staging_kind = .down,
                .active_slots = act,
                .total_slots = max_d,
                .pool_bytes = pool_b,
            };
        },
        .hybrid21 => {
            const st_want: u32 = if (adaptive) staging_cap else 0;
            const st_bytes = std.math.mul(u64, st_want, slab_bytes) catch return error.Overflow;
            const layer_floor_bytes = std.math.mul(u64, num_layers, slab_bytes) catch return error.Overflow;
            const reserve = std.math.add(u64, st_bytes, layer_floor_bytes) catch return error.Overflow;
            const has_st = budget > reserve;
            const usable: u64 = if (has_st) budget - st_bytes else budget;
            const st: u32 = if (has_st) st_want else 0;
            var t_act = std.math.cast(u32, @min((usable / 2) / triple_bytes, n_total_u64 / 4)) orelse return error.Overflow;
            const t_bytes = std.math.mul(u64, t_act, triple_bytes) catch return error.Overflow;
            const rem_bytes: u64 = usable - t_bytes;
            const rem_slots = n_total_u64 - t_act;
            var d_act = std.math.cast(u32, @min(rem_bytes / slab_bytes, rem_slots)) orelse return error.Overflow;
            if (@as(u64, t_act) + d_act == n_total_u64) {
                const used_d = std.math.mul(u64, d_act, slab_bytes) catch return error.Overflow;
                const leftover = usable - t_bytes - used_d;
                const two_slab = std.math.mul(u64, slab_bytes, 2) catch return error.Overflow;
                const extra_t = std.math.cast(u32, @min(leftover / two_slab, d_act)) orelse return error.Overflow;
                t_act = std.math.add(u32, t_act, extra_t) catch return error.Overflow;
                d_act -= extra_t;
            }
            const act = std.math.add(u32, t_act, d_act) catch return error.Overflow;
            if (act < num_layers) return error.InvalidArg;
            const final_st: u32 = if (st > 0 and d_act > 0) st else 0;
            const total_s = std.math.add(u32, act, final_st) catch return error.Overflow;
            const d_st_slots = std.math.add(u64, d_act, final_st) catch return error.Overflow;
            const final_t_b = std.math.mul(u64, t_act, triple_bytes) catch return error.Overflow;
            const final_d_b = std.math.mul(u64, d_st_slots, slab_bytes) catch return error.Overflow;
            const pool_b = std.math.add(u64, final_t_b, final_d_b) catch return error.Overflow;
            return .{
                .slab_bytes = slab_bytes,
                .triple_active = t_act,
                .down_active = d_act,
                .staging = final_st,
                .staging_kind = .down,
                .active_slots = act,
                .total_slots = total_s,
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

fn cmpPrewarmDesc(_: void, a: PrewarmPick, b: PrewarmPick) bool {
    const a_nan = std.math.isNan(a.score);
    const b_nan = std.math.isNan(b.score);
    if (a_nan != b_nan) return !a_nan;
    if (!a_nan and a.score != b.score) return a.score > b.score;
    if (a.local_slot != b.local_slot) return a.local_slot < b.local_slot;
    return a.layer < b.layer;
}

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
    if (num_layers == 0 or ep_len == 0) return error.InvalidArg;
    if (active_slots == 0) return try gpa.alloc(PrewarmPick, 0);
    _ = std.math.cast(u16, num_layers - 1) orelse return error.Overflow;
    _ = std.math.cast(u16, ep_len - 1) orelse return error.Overflow;
    const n_total: usize = std.math.mul(usize, @as(usize, num_layers), ep_len) catch return error.Overflow;
    if (layer_psi.len < num_layers or sens_score.len < n_total) return error.InvalidArg;

    for (layer_psi[0..num_layers]) |psi| {
        if (!std.math.isFinite(psi)) return error.NonFiniteValue;
    }
    for (0..num_layers) |li| {
        const psi = layer_psi[li];
        const base = li * ep_len;
        for (0..ep_len) |loc| {
            const sv = sens_score[base + loc];
            if (!std.math.isFinite(sv) or !std.math.isFinite(psi * sv)) return error.NonFiniteValue;
        }
    }

    const want: usize = @min(@as(usize, active_slots), n_total);
    const floor_per: usize = @min(@as(usize, min_layer_floor), @min(@as(usize, ep_len), want / num_layers));

    const taken = try gpa.alloc(bool, n_total);
    defer gpa.free(taken);
    @memset(taken, false);

    var picks = try gpa.alloc(PrewarmPick, want);
    errdefer gpa.free(picks);
    var n_picked: usize = 0;

    if (floor_per > 0) {
        const row_buf = try gpa.alloc(PrewarmPick, ep_len);
        defer gpa.free(row_buf);
        for (0..num_layers) |li| {
            const l_u16 = std.math.cast(u16, li) orelse return error.Overflow;
            const psi = layer_psi[li];
            const base = li * ep_len;
            for (0..ep_len) |loc| {
                row_buf[loc] = .{
                    .layer = l_u16,
                    .local_slot = std.math.cast(u16, loc) orelse return error.Overflow,
                    .score = psi * sens_score[base + loc],
                };
            }
            std.mem.sort(PrewarmPick, row_buf, {}, cmpPrewarmDesc);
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
            const l_u16 = std.math.cast(u16, li) orelse return error.Overflow;
            const psi = layer_psi[li];
            const base = li * ep_len;
            for (0..ep_len) |loc| {
                if (taken[base + loc]) continue;
                cands[nc] = .{
                    .layer = l_u16,
                    .local_slot = std.math.cast(u16, loc) orelse return error.Overflow,
                    .score = psi * sens_score[base + loc],
                };
                nc += 1;
            }
        }
        std.mem.sort(PrewarmPick, cands[0..nc], {}, cmpPrewarmDesc);
        const need = want - n_picked;
        for (0..need) |k| {
            picks[n_picked] = cands[k];
            n_picked += 1;
        }
    }

    std.mem.sort(PrewarmPick, picks[0..n_picked], {}, cmpPrewarmDesc);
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

fn isBetterVictim(cand_eff: f32, cur_eff: f32, cand_idx: usize, cur_idx: usize) bool {
    const c_nan = std.math.isNan(cand_eff);
    const b_nan = std.math.isNan(cur_eff);
    if (c_nan != b_nan) return c_nan;
    if (!c_nan and cand_eff != cur_eff) return cand_eff < cur_eff;
    return cand_idx < cur_idx;
}

/// Single-owner host-only hot-pool eviction state machine; concurrent callers must hold an external lock.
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
        if (idx >= self.slots.len or !std.math.isFinite(score)) return false;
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
        if (idx >= self.slots.len or !self.slots[idx].occupied or !std.math.isFinite(score)) return false;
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

    /// Finds an occupied slot matching `(layer, expert)`, or null when absent (cold fallback).
    pub fn findSlot(self: *const HotPoolState, layer: u16, expert: u16) ?usize {
        for (self.slots, 0..) |s, i| {
            if (s.occupied and s.layer == layer and s.expert == expert) return i;
        }
        return null;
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
                if (stale_idx == null or isBetterVictim(eff, stale_score, i, stale_idx.?)) {
                    stale_idx = i;
                    stale_score = eff;
                }
            }
            if (best_idx == null or isBetterVictim(eff, best_score, i, best_idx.?)) {
                best_idx = i;
                best_score = eff;
            }
        }
        return stale_idx orelse best_idx;
    }
};
