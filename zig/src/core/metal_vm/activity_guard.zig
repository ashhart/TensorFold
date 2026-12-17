//! macOS NSProcessInfo latency-critical activity contract, Apple bitmasks and RAII guard state machine.
const std = @import("std");

/// Apple Foundation NSActivityIdleDisplaySleepDisabled (1ULL << 40).
pub const activity_idle_display_sleep_disabled: u64 = 1 << 40;

/// Apple Foundation NSActivityIdleSystemSleepDisabled (1ULL << 20).
pub const activity_idle_system_sleep_disabled: u64 = 1 << 20;

/// Apple Foundation NSActivitySuddenTerminationDisabled (1ULL << 14).
pub const activity_sudden_termination_disabled: u64 = 1 << 14;

/// Apple Foundation NSActivityAutomaticTerminationDisabled (1ULL << 15).
pub const activity_automatic_termination_disabled: u64 = 1 << 15;

/// Apple Foundation NSActivityUserInitiated (0x00FFFFFFULL | NSActivityIdleSystemSleepDisabled).
pub const activity_user_initiated: u64 = 0x00FFFFFF | activity_idle_system_sleep_disabled;

/// Apple Foundation NSActivityUserInitiatedAllowingIdleSystemSleep (user-initiated without sleep lock).
pub const activity_user_initiated_allowing_idle_sleep: u64 = activity_user_initiated & ~activity_idle_system_sleep_disabled;

/// Apple Foundation NSActivityBackground (0x000000FFULL).
pub const activity_background: u64 = 0x000000FF;

/// Apple Foundation NSActivityLatencyCritical (0xFF00000000ULL) for highest QoS and GPU/timer precision.
pub const activity_latency_critical: u64 = 0xFF00000000;

/// Apple Foundation NSActivityUserInteractive (NSActivityUserInitiated | NSActivityLatencyCritical).
pub const activity_user_interactive: u64 = activity_user_initiated | activity_latency_critical;

/// Default activity bitmask held during active macOS Metal serving to prevent AppNap and CLPC throttling.
pub const default_serve_options: u64 = activity_user_interactive;

/// Default UTF-8 diagnostic reason passed to NSProcessInfo.beginActivityWithOptions:reason:.
pub const default_reason: []const u8 = "TensorFold latency-critical Metal inference";

/// Upper bound on reason byte length to prevent oversized Cocoa NSString allocations.
pub const max_reason_bytes: usize = 256;

/// Typed errors returned when validating activity guard settings or acquiring a Darwin activity token.
pub const Error = error{
    EmptyReason,
    ReasonTooLong,
    ReasonContainsNul,
    InvalidReasonUtf8,
    InvalidOptions,
    BeginFailed,
};

/// Lifecycle state of an activity guard instance.
pub const State = enum {
    inactive,
    active,
    disabled,
    unsupported_os,
};

/// Configuration controlling whether and how a latency-critical OS activity is asserted.
pub const Config = struct {
    enabled: bool = true,
    options: u64 = default_serve_options,
    reason: []const u8 = default_reason,
};

/// Explicit boolean parser (unset or "1" enables, "0" disables, all other text refuses).
pub fn parseToggle(text: ?[]const u8) error{InvalidToggle}!bool {
    const value = text orelse return true;
    if (std.mem.eql(u8, value, "0")) return false;
    if (std.mem.eql(u8, value, "1")) return true;
    return error.InvalidToggle;
}

/// Rejects empty, oversized, NUL-bearing or non-UTF-8 reasons before Cocoa can raise an exception.
pub fn validateReason(reason: []const u8) Error!void {
    if (reason.len == 0) return error.EmptyReason;
    if (reason.len > max_reason_bytes) return error.ReasonTooLong;
    if (std.mem.indexOfScalar(u8, reason, 0) != null) return error.ReasonContainsNul;
    if (!std.unicode.utf8ValidateSlice(reason)) return error.InvalidReasonUtf8;
}

/// Rejects an all-zero activity bitmask when an activity assertion is requested.
pub fn validateOptions(options: u64) Error!void {
    if (options == 0) return error.InvalidOptions;
}

/// Cross-platform no-op backend for hosts without NSProcessInfo activity assertions.
pub const NoopOps = struct {
    pub const supported: bool = false;

    pub fn begin(_: u64, _: []const u8) ?*anyopaque {
        return null;
    }

    pub fn end(_: *anyopaque) void {}
};

/// Parameterized RAII latency-critical activity guard with strictly idempotent deinit semantics.
pub fn LatencyGuardFor(comptime Ops: type) type {
    return struct {
        const Self = @This();

        token: ?*anyopaque = null,
        state: State = .inactive,
        held_options: u64 = 0,

        /// Validates config and begins the OS activity when enabled and supported on the target OS.
        pub fn begin(cfg: Config) Error!Self {
            try validateReason(cfg.reason);
            try validateOptions(cfg.options);
            if (!cfg.enabled) {
                return .{ .token = null, .state = .disabled, .held_options = 0 };
            }
            if (!Ops.supported) {
                return .{ .token = null, .state = .unsupported_os, .held_options = 0 };
            }
            const tok = Ops.begin(cfg.options, cfg.reason) orelse return error.BeginFailed;
            return .{ .token = tok, .state = .active, .held_options = cfg.options };
        }

        /// Ends the held activity exactly once; repeated calls are safe no-ops.
        pub fn deinit(self: *Self) void {
            const tok = self.token orelse {
                self.state = .inactive;
                self.held_options = 0;
                return;
            };
            self.token = null;
            self.state = .inactive;
            self.held_options = 0;
            Ops.end(tok);
        }

        /// True while an OS activity assertion is currently held.
        pub fn isActive(self: *const Self) bool {
            return self.state == .active and self.token != null;
        }

        /// Returns the active NSActivityOptions mask, or zero when inactive, disabled or unsupported.
        pub fn heldOptions(self: *const Self) u64 {
            return if (self.isActive()) self.held_options else 0;
        }
    };
}

/// Platform-neutral no-op guard for non-Darwin core consumers; macOS Metal uses metal.latency_guard.
pub const HostGuard = LatencyGuardFor(NoopOps);
