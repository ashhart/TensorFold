//! 3-gate hysteretic KV slot retirement helper preventing slot thrashing under oscillating load.
const std = @import("std");
const pressure = @import("pressure.zig");

pub const SlotRetireError = error{
    InvalidSlotRetireConfig,
};

/// Configuration for the three anti-thrashing slot retirement gates.
pub const SlotRetireConfig = struct {
    arm_pressure_bps: u16 = 8_000,
    disarm_pressure_bps: u16 = 7_000,
    disarm_dwell_ticks: u32 = 3,
    min_residency_ms: u64 = 10_000,
    min_idle_ms: u64 = 5_000,
    min_resident_slots: u32 = 1,
    confirm_ticks: u32 = 3,
    retire_cooldown_ms: u64 = 15_000,
    max_retire_per_window: u32 = 2,

    pub fn validate(self: SlotRetireConfig) SlotRetireError!void {
        if (self.arm_pressure_bps == 0 or self.arm_pressure_bps > pressure.bps_scale) {
            return error.InvalidSlotRetireConfig;
        }
        if (self.disarm_pressure_bps == 0 or self.disarm_pressure_bps >= self.arm_pressure_bps) {
            return error.InvalidSlotRetireConfig;
        }
        if (self.disarm_dwell_ticks == 0 or self.confirm_ticks == 0) {
            return error.InvalidSlotRetireConfig;
        }
        if (self.retire_cooldown_ms == 0 or self.max_retire_per_window == 0) {
            return error.InvalidSlotRetireConfig;
        }
    }
};

/// Mutable KV slot descriptor evaluated across ticks by `SlotRetireController`.
pub const SlotCandidate = struct {
    slot_id: u64,
    bytes: u64,
    ref_count: u32 = 0,
    pinned: bool = false,
    active_decode: bool = false,
    created_ms: u64 = 0,
    last_used_ms: u64 = 0,
    eligible_streak: u32 = 0,
};

/// Deterministic plan emitted by one 3-gate evaluation pass.
pub const RetireDecision = struct {
    armed: bool,
    retired_count: usize,
    reclaimed_bytes: u64,
    blocked_gate1: u32,
    blocked_gate2: u32,
    blocked_gate3: u32,
};

/// Deterministic, zero-allocation 3-gate hysteretic slot retirement controller.
pub const SlotRetireController = struct {
    cfg: SlotRetireConfig,
    armed: bool = false,
    below_disarm_streak: u32 = 0,
    window_start_ms: u64 = 0,
    window_initialized: bool = false,
    retired_in_window: u32 = 0,
    total_retired: u64 = 0,

    pub fn init(cfg: SlotRetireConfig) SlotRetireError!SlotRetireController {
        try cfg.validate();
        return .{ .cfg = cfg };
    }

    /// Evaluates candidates through Gate 1 (pressure hysteresis), Gate 2 (age/pin), Gate 3 (confirm/rate).
    pub fn evaluate(
        self: *SlotRetireController,
        now_ms: u64,
        pressure_bps: u16,
        candidates: []SlotCandidate,
        out_retire_ids: []u64,
    ) RetireDecision {
        // Gate 1: hysteretic pressure arm/disarm state machine.
        if (!self.armed) {
            if (pressure_bps >= self.cfg.arm_pressure_bps) {
                self.armed = true;
                self.below_disarm_streak = 0;
            }
        } else if (pressure_bps <= self.cfg.disarm_pressure_bps) {
            self.below_disarm_streak +|= 1;
            if (self.below_disarm_streak >= self.cfg.disarm_dwell_ticks) {
                self.armed = false;
                self.below_disarm_streak = 0;
            }
        } else {
            self.below_disarm_streak = 0;
        }

        if (!self.armed) {
            for (candidates) |*c| c.eligible_streak = 0;
            return .{
                .armed = false,
                .retired_count = 0,
                .reclaimed_bytes = 0,
                .blocked_gate1 = @intCast(@min(candidates.len, std.math.maxInt(u32))),
                .blocked_gate2 = 0,
                .blocked_gate3 = 0,
            };
        }

        if (!self.window_initialized or now_ms -| self.window_start_ms >= self.cfg.retire_cooldown_ms) {
            self.window_start_ms = now_ms;
            self.window_initialized = true;
            self.retired_in_window = 0;
        }

        // Gate 2: unpinned, unreferenced, non-decode, past minimum residency and idle floors.
        var blocked_g2: u32 = 0;
        var blocked_g3: u32 = 0;
        for (candidates) |*c| {
            const age_ok = (now_ms -| c.created_ms) >= self.cfg.min_residency_ms and
                (now_ms -| c.last_used_ms) >= self.cfg.min_idle_ms;
            if (c.pinned or c.active_decode or c.ref_count > 0 or !age_ok) {
                c.eligible_streak = 0;
                blocked_g2 +|= 1;
            } else {
                c.eligible_streak +|= 1;
            }
        }

        // Gate 3: sustained confirmation streak, window burst limit, and resident slot floor.
        var retired_count: usize = 0;
        var reclaimed_bytes: u64 = 0;
        var remaining_resident: usize = candidates.len;
        const max_by_window = self.cfg.max_retire_per_window -| self.retired_in_window;
        const budget = @min(out_retire_ids.len, @as(usize, max_by_window));

        while (retired_count < budget and remaining_resident > self.cfg.min_resident_slots) {
            var best_idx: ?usize = null;
            for (candidates, 0..) |c, idx| {
                if (c.eligible_streak < self.cfg.confirm_ticks) continue;
                if (alreadyPicked(out_retire_ids[0..retired_count], c.slot_id)) continue;
                if (best_idx) |cur| {
                    const older = c.last_used_ms < candidates[cur].last_used_ms;
                    const tie = c.last_used_ms == candidates[cur].last_used_ms and
                        c.slot_id < candidates[cur].slot_id;
                    if (older or tie) best_idx = idx;
                } else {
                    best_idx = idx;
                }
            }
            const chosen = best_idx orelse break;
            out_retire_ids[retired_count] = candidates[chosen].slot_id;
            reclaimed_bytes +|= candidates[chosen].bytes;
            retired_count += 1;
            remaining_resident -= 1;
            self.retired_in_window += 1;
            self.total_retired +|= 1;
        }

        for (candidates) |c| {
            if (c.eligible_streak > 0 and !alreadyPicked(out_retire_ids[0..retired_count], c.slot_id)) {
                blocked_g3 +|= 1;
            }
        }

        return .{
            .armed = true,
            .retired_count = retired_count,
            .reclaimed_bytes = reclaimed_bytes,
            .blocked_gate1 = 0,
            .blocked_gate2 = blocked_g2,
            .blocked_gate3 = blocked_g3,
        };
    }
};

fn alreadyPicked(picked: []const u64, slot_id: u64) bool {
    for (picked) |id| {
        if (id == slot_id) return true;
    }
    return false;
}
