const std = @import("std");
const failure = @import("../../core/peer_failure.zig");
const words = @import("fabric").words;
const poll = @import("tp_poll.zig");

pub const State = struct {
    failed: *const std.atomic.Value(bool),
    quitting: *const std.atomic.Value(bool),
    stop: *const std.atomic.Value(bool),
    peer: ?failure.Probe = null,
    cause: ?*const std.atomic.Value(u32) = null,

    pub fn check(s: State) !void {
        try s.checkFlags();
        try s.checkPeer();
    }
    /// The quarantine and a stop: atomic loads only, every poll.
    pub fn checkFlags(s: State) !void {
        try s.checkFailed();
        if (s.quitting.load(.acquire) or s.stop.load(.acquire)) return error.TpStopping;
    }
    pub fn checkFailed(s: State) !void {
        if (s.failed.load(.acquire)) {
            const code = if (s.cause) |cause| cause.load(.acquire) else 0;
            return failure.cause(code, error.TpPeerFailed);
        }
    }
    /// The transport's notice that the peer is down: a waiting rank reads it at most once a millisecond (failure.Gate).
    pub fn checkPeer(s: State) !void {
        if (s.peer) |peer| if (peer.down(peer.ctx)) return error.TpPeerDown;
    }
};

const Real = struct {
    pub const now = words.checkedNowNs;
    pub const pause = words.pause;
};

pub fn wait(word: *const u64, value: u64, state: State, timeout_ns: u64) !void {
    return waitFrom(Real, word, value, state, timeout_ns, .{});
}

/// As wait, from `first`'s spin and sleeps (TF_FLASHNEXT_TP_HOST_NAP's idle request wait).
pub fn waitBacked(word: *const u64, value: u64, state: State, timeout_ns: u64, first: poll.Backoff) !void {
    return waitFrom(Real, word, value, state, timeout_ns, first);
}

pub fn waitWith(comptime Clock: type, word: *const u64, value: u64, state: State, timeout_ns: u64) !void {
    return waitFrom(Clock, word, value, state, timeout_ns, .{});
}

/// Sleeps longer than sleep_ns reach the poll count's bound after the clock's timeout, so the timeout still decides.
pub fn waitFrom(comptime Clock: type, word: *const u64, value: u64, state: State, timeout_ns: u64, first: poll.Backoff) !void {
    const began = try Clock.now();
    var backoff = first;
    var gate: failure.Gate = .{};
    var polls: u64 = 0;
    while (polls <= timeout_ns / poll.sleep_ns + poll.spin_polls + 1) : (polls += 1) {
        try state.checkFlags();
        const got: u32 = @truncate(@atomicLoad(u64, word, .acquire));
        const want: u32 = @truncate(value);
        if (@as(i32, @bitCast(got -% want)) >= 0) {
            try state.checkFlags();
            return;
        }
        const now = try Clock.now();
        if (now < began) return error.TpClockFailed;
        if (gate.due(now - began)) try state.checkPeer();
        if (now - began >= timeout_ns) return error.TpPeerSilent;
        backoff.pause(Clock, now - began);
    }
    return error.TpPeerSilent;
}

test "completed words preserve the wrapping call counter" {
    var failed: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    const state: State = .{ .failed = &failed, .quitting = &quitting, .stop = &stop };
    for ([_][2]u64{ .{ 0, 0 }, .{ 1, 1 }, .{ 0, 0xffff_ffff }, .{ 1, 0 }, .{ 0xffff_ffff, 0xffff_fffe } }) |pair| {
        var word = pair[0];
        try wait(&word, pair[1], state, 0);
    }
    var word: u64 = 0xffff_ffff;
    try std.testing.expectError(error.TpPeerSilent, wait(&word, 0, state, 0));
    word = 0;
    try std.testing.expectError(error.TpPeerSilent, wait(&word, 1, state, 0));
}

test "failure and shutdown stop an absent handoff without claiming it arrived" {
    var failed: std.atomic.Value(bool) = .init(false);
    var quitting: std.atomic.Value(bool) = .init(false);
    var stop: std.atomic.Value(bool) = .init(false);
    const state: State = .{ .failed = &failed, .quitting = &quitting, .stop = &stop };
    var word: u64 = 0;
    failed.store(true, .release);
    try std.testing.expectError(error.TpPeerFailed, wait(&word, 1, state, std.time.ns_per_s));
    failed.store(false, .release);
    quitting.store(true, .release);
    try std.testing.expectError(error.TpStopping, wait(&word, 1, state, std.time.ns_per_s));
    quitting.store(false, .release);
    stop.store(true, .release);
    try std.testing.expectError(error.TpStopping, wait(&word, 1, state, std.time.ns_per_s));
    try std.testing.expectEqual(@as(u64, 0), word);
    word = 1;
    try std.testing.expectError(error.TpStopping, wait(&word, 1, state, std.time.ns_per_s));
}
