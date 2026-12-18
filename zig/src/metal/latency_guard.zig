//! macOS NSProcessInfo latency-critical activity guard over TensorFold objc_msgSend, preventing CLPC throttle.
const std = @import("std");
const builtin = @import("builtin");
const objc = @import("objc.zig");

/// Apple Foundation NSActivityIdleDisplaySleepDisabled (1ULL << 40).
pub const activity_idle_display_sleep_disabled: u64 = 1 << 40;

/// Apple Foundation NSActivityIdleSystemSleepDisabled (1ULL << 20).
pub const activity_idle_system_sleep_disabled: u64 = 1 << 20;

/// Apple Foundation NSActivityUserInitiated (0x00FFFFFFULL | NSActivityIdleSystemSleepDisabled).
pub const activity_user_initiated: u64 = 0x00FFFFFF | activity_idle_system_sleep_disabled;

/// Apple Foundation NSActivityUserInitiatedAllowingIdleSystemSleep (user-initiated without sleep lock).
pub const activity_user_initiated_allowing_idle_sleep: u64 = activity_user_initiated & ~activity_idle_system_sleep_disabled;

/// Apple Foundation NSActivityLatencyCritical (0xFF00000000ULL).
pub const activity_latency_critical: u64 = 0xFF00000000;

/// Apple Foundation NSActivityUserInteractive (NSActivityUserInitiated | NSActivityLatencyCritical).
pub const activity_user_interactive: u64 = activity_user_initiated | activity_latency_critical;

/// Default activity mask asserted while Metal inference or residency keepalive is active on macOS.
pub const default_serve_options: u64 = activity_user_interactive;

/// Default UTF-8 diagnostic reason passed to NSProcessInfo.beginActivityWithOptions:reason:.
pub const default_reason: []const u8 = "TensorFold latency-critical Metal inference";

/// Maximum reason byte length allowed before creating an NSString.
pub const max_reason_bytes: usize = 256;

/// Typed errors for guard configuration validation and Cocoa activity acquisition.
pub const Error = error{
    EmptyReason,
    ReasonTooLong,
    ReasonContainsNul,
    InvalidReasonUtf8,
    InvalidOptions,
    BeginFailed,
};

/// Active lifecycle state of a Metal latency guard.
pub const State = enum {
    inactive,
    active,
    disabled,
    unsupported_os,
};

/// Configuration controlling whether and how NSProcessInfo activity is held.
pub const Config = struct {
    enabled: bool = true,
    options: u64 = default_serve_options,
    reason: []const u8 = default_reason,
};

fn validate(cfg: Config) Error!void {
    if (cfg.reason.len == 0) return error.EmptyReason;
    if (cfg.reason.len > max_reason_bytes) return error.ReasonTooLong;
    if (std.mem.indexOfScalar(u8, cfg.reason, 0) != null) return error.ReasonContainsNul;
    if (!std.unicode.utf8ValidateSlice(cfg.reason)) return error.InvalidReasonUtf8;
    if (cfg.options == 0) return error.InvalidOptions;
}

/// Non-macOS no-op backend so callers compile and degrade cleanly on Linux and Windows.
pub const NoopOps = struct {
    pub const supported: bool = false;

    pub fn begin(_: u64, _: []const u8) ?*anyopaque {
        return null;
    }

    pub fn end(_: *anyopaque) void {}
};

/// Real macOS Foundation backend invoking NSProcessInfo beginActivityWithOptions:reason: and endActivity:.
pub const DarwinOps = struct {
    pub const supported: bool = builtin.os.tag == .macos;
    const utf8_encoding: usize = 4;

    extern "c" fn objc_getClass(name: [*:0]const u8) ?objc.Class;

    pub fn begin(options: u64, reason: []const u8) ?*anyopaque {
        if (comptime builtin.os.tag != .macos) return null;
        const pool = objc.Pool.push();
        defer pool.pop();
        const process_cls = objc_getClass("NSProcessInfo") orelse return null;
        const info = objc.msg(?objc.Id, process_cls, "processInfo", .{}) orelse return null;
        const str_cls = objc_getClass("NSString") orelse return null;
        const raw = objc.msg(?objc.Id, str_cls, "alloc", .{}) orelse return null;
        const reason_ns = objc.msg(?objc.Id, raw, "initWithBytes:length:encoding:", .{ reason.ptr, reason.len, utf8_encoding }) orelse return null;
        defer objc.release(reason_ns);
        const token = objc.msg(?objc.Id, info, "beginActivityWithOptions:reason:", .{ options, reason_ns }) orelse return null;
        return @ptrCast(objc.retain(token));
    }

    pub fn end(token: *anyopaque) void {
        if (comptime builtin.os.tag != .macos) return;
        const pool = objc.Pool.push();
        defer pool.pop();
        const id: objc.Id = @ptrCast(token);
        defer objc.release(id);
        const process_cls = objc_getClass("NSProcessInfo") orelse return;
        const info = objc.msg(?objc.Id, process_cls, "processInfo", .{}) orelse return;
        objc.msg(void, info, "endActivity:", .{id});
    }
};

/// Parameterized RAII guard suitable for both live Darwin NSProcessInfo and deterministic host fakes.
pub fn GuardFor(comptime Ops: type) type {
    return struct {
        const Self = @This();

        token: ?*anyopaque = null,
        state: State = .inactive,
        held_options: u64 = 0,

        /// Begins the latency-critical activity when enabled and supported; validates inputs upfront.
        pub fn begin(cfg: Config) Error!Self {
            try validate(cfg);
            if (!cfg.enabled) return .{ .state = .disabled };
            if (!Ops.supported) return .{ .state = .unsupported_os };
            const tok = Ops.begin(cfg.options, cfg.reason) orelse return error.BeginFailed;
            return .{ .token = tok, .state = .active, .held_options = cfg.options };
        }

        /// Releases the held activity token exactly once; repeated deinit calls are idempotent no-ops.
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

        /// True while the process currently holds an active NSProcessInfo token.
        pub fn isActive(self: *const Self) bool {
            return self.state == .active and self.token != null;
        }
    };
}

/// Active platform guard: real Darwin NSProcessInfo on macOS, zero-overhead no-op elsewhere.
pub const Guard = GuardFor(if (builtin.os.tag == .macos) DarwinOps else NoopOps);

test "metal latency guard: Apple NSActivityOptions bitmask and idempotent fake lifecycle" {
    try std.testing.expectEqual(@as(u64, 0x00FFFFFF), activity_user_initiated);
    try std.testing.expectEqual(@as(u64, 0xFF00000000), activity_latency_critical);
    try std.testing.expectEqual(@as(u64, 0x000000FF00FFFFFF), default_serve_options);

    const FakeOps = struct {
        pub const supported: bool = true;
        var sentinel: u8 = 0x5A;
        var begins: usize = 0;
        var ends: usize = 0;
        var last_options: u64 = 0;
        var fail_next: bool = false;

        fn reset() void {
            begins = 0;
            ends = 0;
            last_options = 0;
            fail_next = false;
        }

        pub fn begin(options: u64, _: []const u8) ?*anyopaque {
            begins += 1;
            last_options = options;
            if (fail_next) return null;
            return @ptrCast(&sentinel);
        }

        pub fn end(tok: *anyopaque) void {
            std.debug.assert(tok == @as(*anyopaque, @ptrCast(&sentinel)));
            ends += 1;
        }
    };

    FakeOps.reset();
    const TestGuard = GuardFor(FakeOps);
    var g = try TestGuard.begin(.{});
    try std.testing.expect(g.isActive());
    try std.testing.expectEqual(default_serve_options, FakeOps.last_options);
    try std.testing.expectEqual(@as(usize, 1), FakeOps.begins);
    g.deinit();
    g.deinit();
    try std.testing.expect(!g.isActive());
    try std.testing.expectEqual(@as(usize, 1), FakeOps.ends);

    FakeOps.reset();
    var off = try TestGuard.begin(.{ .enabled = false });
    try std.testing.expectEqual(State.disabled, off.state);
    try std.testing.expectEqual(@as(usize, 0), FakeOps.begins);
    off.deinit();
    try std.testing.expectEqual(@as(usize, 0), FakeOps.ends);

    FakeOps.reset();
    FakeOps.fail_next = true;
    try std.testing.expectError(error.BeginFailed, TestGuard.begin(.{}));
    try std.testing.expectError(error.EmptyReason, TestGuard.begin(.{ .reason = "" }));
    try std.testing.expectError(error.InvalidOptions, TestGuard.begin(.{ .options = 0 }));
}
