//! Hard P0 interactive slot floor with configurable idle-time auto-loan to lower priority classes.
const policy = @import("policy.zig");

/// Effective interactive slot reservation snapshot for one admission step.
pub const FloorSnapshot = struct {
    effective_reserved: usize,
    loaned: bool,
};

/// Tracks P0 interactive idle windows so reserved slots auto-loan when P0 is absent and reclaim immediately.
pub const InteractiveFloorState = struct {
    last_p0_activity_tick: u64 = 0,
    loan_active: bool = false,

    /// Records P0 interactive enqueue, admission, or active residency at `logical_tick`.
    pub fn recordActivity(self: *InteractiveFloorState, logical_tick: u64) void {
        self.last_p0_activity_tick = logical_tick;
        self.loan_active = false;
    }

    /// Evaluates whether the P0 interactive floor is held or auto-loaned at `logical_tick`.
    pub fn evaluate(
        self: *InteractiveFloorState,
        cfg: policy.Config,
        logical_tick: u64,
        running_p0: usize,
        waiting_p0: usize,
    ) FloorSnapshot {
        if (cfg.reserve_interactive_slots == 0) {
            self.loan_active = false;
            return .{ .effective_reserved = 0, .loaned = false };
        }
        if (running_p0 > 0 or waiting_p0 > 0) {
            self.last_p0_activity_tick = logical_tick;
            self.loan_active = false;
            return .{ .effective_reserved = cfg.reserve_interactive_slots, .loaned = false };
        }
        if (cfg.interactive_idle_loan_ticks > 0) {
            const idle = logical_tick -| self.last_p0_activity_tick;
            if (idle >= cfg.interactive_idle_loan_ticks) {
                self.loan_active = true;
                return .{ .effective_reserved = 0, .loaned = true };
            }
        }
        self.loan_active = false;
        return .{ .effective_reserved = cfg.reserve_interactive_slots, .loaned = false };
    }
};

/// Returns true iff admitting one non-interactive request preserves `effective_reserved` slots for P0.
pub fn canAdmitNonInteractive(
    max_running: usize,
    running_count: usize,
    running_p0: usize,
    effective_reserved: usize,
) bool {
    if (running_count >= max_running) return false;
    const free_slots = max_running - running_count;
    const p0_shortfall = effective_reserved -| running_p0;
    return free_slots > p0_shortfall;
}

/// Evaluates floor status and whether a non-interactive slot may enter or borrows a loaned P0 slot.
pub const AdmitFloorGate = struct {
    allow_non_p0: bool,
    uses_loan_if_non_p0: bool,

    pub fn check(
        state: *InteractiveFloorState,
        cfg: policy.Config,
        logical_tick: u64,
        running_count: usize,
        running_p0: usize,
        waiting_p0: usize,
    ) AdmitFloorGate {
        const snap = state.evaluate(cfg, logical_tick, running_p0, waiting_p0);
        const allow = canAdmitNonInteractive(cfg.max_running, running_count, running_p0, snap.effective_reserved);
        const raw = canAdmitNonInteractive(cfg.max_running, running_count, running_p0, cfg.reserve_interactive_slots);
        return .{ .allow_non_p0 = allow, .uses_loan_if_non_p0 = snap.loaned and !raw };
    }
};

/// Deterministically picks a running loaned non-P0 slot to cooperatively preempt for waiting P0 work.
pub fn selectLoanedVictim(slots: anytype, avail_tokens: u64, has_zero_rem_p0: bool) ?u64 {
    var best_idx: ?usize = null;
    for (slots, 0..) |slot, i| {
        if (slot.state != .running or slot.class == .interactive or !slot.loaned_from_p0_floor) continue;
        if (!has_zero_rem_p0 and (avail_tokens +| slot.active_grant_tokens) == 0) continue;
        if (best_idx) |cur| {
            const c = slots[cur];
            const lower_rank = slot.class.rank() < c.class.rank();
            const same_rank = slot.class.rank() == c.class.rank();
            const more_rem = same_rank and slot.progress.remaining() > c.progress.remaining();
            const same_rem = same_rank and slot.progress.remaining() == c.progress.remaining();
            if (lower_rank or more_rem or (same_rem and slot.id > c.id)) best_idx = i;
        } else {
            best_idx = i;
        }
    }
    return if (best_idx) |idx| slots[idx].id else null;
}
