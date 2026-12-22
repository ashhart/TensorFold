//! Whole-step Metal decode command-buffer batch capture and epoch-guarded replay state machine.
const std = @import("std");

/// Minimum steady single-token decode sightings on the same key before activating batch capture.
pub const min_sightings: u8 = 2;

/// Immutable shape and hot-swap key gating whether a Day-0 single-token decode batch stays valid.
pub const StepKey = struct {
    cache_id: usize = 0,
    capacity: u32 = 0,
    compute_logits: bool = false,
    fused: bool = false,
    myelin_epoch: u64 = 0,
    has_linear_attn: bool = false,

    pub fn eql(a: StepKey, b: StepKey) bool {
        return a.cache_id == b.cache_id and
            a.capacity == b.capacity and
            a.compute_logits == b.compute_logits and
            a.fused == b.fused and
            a.myelin_epoch == b.myelin_epoch and
            a.has_linear_attn == b.has_linear_attn;
    }
};

/// Replay decision for one Day-0 single-token decode step.
pub const Decision = enum(u8) {
    eager = 0,
    capture = 1,
    replay = 2,
};

/// Whole-step Metal decode batch replay guard; invalidates on hot-swap, mode/cache switch, or fault.
pub const DecodeBatchReplay = struct {
    enabled: bool = true,
    broken: bool = false,
    captured: bool = false,
    active_key: StepKey = .{},
    sightings: u8 = 0,
    last_pos: u32 = 0,
    has_last_pos: bool = false,
    captures: u64 = 0,
    replays: u64 = 0,
    invalidations: u64 = 0,
    eager_steps: u64 = 0,

    /// Decides whether the current single-token decode step runs eager, captures a batch, or replays.
    pub fn decide(self: *DecodeBatchReplay, key: StepKey, pos: u32, is_decode: bool, profiling: bool) Decision {
        if (!self.enabled or self.broken or !is_decode or profiling or !key.compute_logits or key.capacity == 0 or pos >= key.capacity) {
            if (self.captured) self.invalidate();
            self.eager_steps += 1;
            return .eager;
        }
        if (self.captured) {
            const contiguous = !self.has_last_pos or pos == self.last_pos + 1;
            if (self.active_key.eql(key) and contiguous) {
                self.last_pos = pos;
                self.has_last_pos = true;
                self.replays += 1;
                return .replay;
            }
            self.invalidate();
        }
        if (self.active_key.eql(key)) {
            self.sightings +|= 1;
        } else {
            self.active_key = key;
            self.sightings = 1;
        }
        self.last_pos = pos;
        self.has_last_pos = true;
        if (self.sightings >= min_sightings) {
            self.captured = true;
            self.captures += 1;
            return .capture;
        }
        self.eager_steps += 1;
        return .eager;
    }

    /// Invalidates any captured decode batch (e.g., on prefill interleave, stream release, or epoch change).
    pub fn invalidate(self: *DecodeBatchReplay) void {
        if (self.captured) {
            self.captured = false;
            self.invalidations += 1;
        }
        self.sightings = 0;
        self.has_last_pos = false;
    }

    /// Fail-closed: disables batch replay permanently after any GPU/capture fault so state is never corrupted.
    pub fn markBroken(self: *DecodeBatchReplay) void {
        self.invalidate();
        self.broken = true;
    }
};
