//! Whole-step CUDA Graph capture, in-place Exec.update, and epoch-guarded replay for Day-0 decode.
const std = @import("std");
const graph = @import("../graph.zig");
const Stream = @import("../stream.zig").Stream;

/// Steady decode sightings required before capturing a CUDA Graph (avoids one-off graph churn).
pub const min_sightings: u8 = 2;

/// Topology & hot-swap key gating whether an instantiated CUDA Graph remains structurally valid.
pub const TopologyKey = struct {
    k_ptr: u64 = 0,
    v_ptr: u64 = 0,
    logits_ptr: u64 = 0,
    argmax_ptr: u64 = 0,
    conv_ptr: u64 = 0,
    delta_ptr: u64 = 0,
    cache_gen: u64 = 0,
    capacity: u32 = 0,
    compute_logits: bool = false,
    tuner_epoch: u64 = 0,
    has_linear_attn: bool = false,

    pub fn eql(a: TopologyKey, b: TopologyKey) bool {
        return a.k_ptr == b.k_ptr and
            a.v_ptr == b.v_ptr and
            a.logits_ptr == b.logits_ptr and
            a.argmax_ptr == b.argmax_ptr and
            a.conv_ptr == b.conv_ptr and
            a.delta_ptr == b.delta_ptr and
            a.cache_gen == b.cache_gen and
            a.capacity == b.capacity and
            a.compute_logits == b.compute_logits and
            a.tuner_epoch == b.tuner_epoch and
            a.has_linear_attn == b.has_linear_attn;
    }
};

/// Result of running a single-token Day-0 decode step through the CUDA Graph replay hook.
pub const Outcome = enum(u8) {
    eager = 0,
    captured = 1,
    updated = 2,
    replayed = 3,
    fallback_broken = 4,
};

/// Whole-step CUDA Graph capture/update/replay guard; invalidates on epoch/cache change, fails closed.
pub const DecodeGraphReplay = struct {
    enabled: bool = true,
    broken: bool = false,
    exec: ?graph.Exec = null,
    active_key: TopologyKey = .{},
    captured_pos: u32 = 0,
    has_captured_pos: bool = false,
    sightings: u8 = 0,
    captures: u64 = 0,
    updates: u64 = 0,
    replays: u64 = 0,
    invalidations: u64 = 0,
    eager_steps: u64 = 0,

    pub fn deinit(self: *DecodeGraphReplay) void {
        if (self.exec) |*x| x.deinit();
        self.exec = null;
        self.has_captured_pos = false;
        self.sightings = 0;
    }

    /// Invalidates and destroys any live CUDA Graph (on tuner hot-swap, prefill interleave, or reset).
    pub fn invalidate(self: *DecodeGraphReplay) void {
        if (self.exec) |*x| {
            x.deinit();
            self.exec = null;
            self.invalidations += 1;
        }
        self.has_captured_pos = false;
        self.sightings = 0;
    }

    /// Runs `step.body()` eager or via CUDA Graph capture, in-place Exec.update, or direct replay.
    pub fn runStep(
        self: *DecodeGraphReplay,
        stream: Stream,
        key: TopologyKey,
        pos: u32,
        step: anytype,
    ) !Outcome {
        if (!self.enabled or self.broken or !key.compute_logits or key.capacity == 0 or pos >= key.capacity) {
            self.invalidate();
            try step.body();
            self.eager_steps += 1;
            return .eager;
        }

        // Exact key AND exact position match -> direct zero-overhead CUDA Graph replay.
        if (self.exec) |x| {
            if (self.active_key.eql(key) and self.has_captured_pos and self.captured_pos == pos) {
                try x.launchOn(stream);
                self.replays += 1;
                return .replayed;
            }
            if (!self.active_key.eql(key)) {
                // Topology or tuner epoch changed: drop stale executable graph before recapturing.
                self.invalidate();
            }
        }

        // Warmup sighting gate before first capture on a new topology key.
        if (self.exec == null) {
            if (self.active_key.eql(key)) {
                self.sightings +|= 1;
            } else {
                self.active_key = key;
                self.sightings = 1;
            }
            if (self.sightings < min_sightings) {
                try step.body();
                self.eager_steps += 1;
                return .eager;
            }
        }

        // Capture the step topology on `stream` and either update existing Exec in-place or instantiate.
        const outcome = self.captureAndLaunch(stream, key, pos, step) catch {
            self.invalidate();
            self.broken = true;
            try step.body();
            self.eager_steps += 1;
            return .fallback_broken;
        };
        return outcome;
    }

    fn captureAndLaunch(
        self: *DecodeGraphReplay,
        stream: Stream,
        key: TopologyKey,
        pos: u32,
        step: anytype,
    ) !Outcome {
        try graph.beginCapture(stream, .thread_local);
        step.body() catch |err| {
            if (graph.endCapture(stream)) |g| {
                var discarded = g;
                discarded.deinit();
            } else |_| {}
            return err;
        };
        var captured = try graph.endCapture(stream);
        defer captured.deinit();

        if (self.exec) |x| {
            if ((x.update(captured) catch .@"error") == .success) {
                try x.upload(stream);
                try x.launchOn(stream);
                self.captured_pos = pos;
                self.has_captured_pos = true;
                self.updates += 1;
                return .updated;
            }
            var old = x;
            old.deinit();
            self.exec = null;
            self.invalidations += 1;
        }

        var exec = try captured.instantiate();
        errdefer exec.deinit();
        try exec.upload(stream);
        try exec.launchOn(stream);
        self.exec = exec;
        self.active_key = key;
        self.captured_pos = pos;
        self.has_captured_pos = true;
        self.captures += 1;
        return .captured;
    }
};
