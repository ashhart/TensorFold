//! One bounded scratch region reused by every autotune trial, so a long sweep never grows past `max_bytes`.
const std = @import("std");

pub const Error = error{ OversizeTrial, NoTrial, TrialOverrun, BadAlignment, Overflow };

/// Hands out addresses inside `[base, base + max_bytes)`; `base` may be a device pointer, nothing is dereferenced.
pub const Arena = struct {
    base: u64,
    max_bytes: u64,
    offset: u64 = 0,
    trial_bytes: u64 = 0,
    in_trial: bool = false,
    peak_used_bytes: u64 = 0,
    trials_run: u64 = 0,
    rejected_oversize_trials: u64 = 0,

    pub fn init(base: u64, max_bytes: u64) error{Overflow}!Arena {
        _ = try std.math.add(u64, base, max_bytes);
        return .{ .base = base, .max_bytes = max_bytes };
    }

    /// Ends any open trial and starts one of `bytes`, from offset 0. Oversize trials are counted and refused.
    pub fn beginTrial(self: *Arena, bytes: u64) error{OversizeTrial}!void {
        self.offset = 0;
        self.in_trial = false;
        if (bytes > self.max_bytes) {
            self.rejected_oversize_trials += 1;
            return error.OversizeTrial;
        }
        self.trial_bytes = bytes;
        self.in_trial = true;
        self.trials_run += 1;
    }

    /// Address of `len` bytes aligned to `alignment` (a power of two); alignment padding counts against the trial.
    pub fn take(self: *Arena, len: u64, alignment: u64) Error!u64 {
        if (!self.in_trial) return error.NoTrial;
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.BadAlignment;
        const at = self.base + self.offset;
        const aligned = (try std.math.add(u64, at, alignment - 1)) & ~(alignment - 1);
        const end = try std.math.add(u64, aligned, len);
        if (end > self.base + self.trial_bytes) return error.TrialOverrun;
        self.offset = end - self.base;
        self.peak_used_bytes = @max(self.peak_used_bytes, self.offset);
        return aligned;
    }

    pub fn endTrial(self: *Arena) void {
        self.offset = 0;
        self.in_trial = false;
    }

    pub fn used(self: *const Arena) u64 {
        return self.offset;
    }
};

/// An `Arena` over one host buffer allocated once in `init` and freed in `deinit`.
pub const HostArena = struct {
    bytes: []u8,
    arena: Arena,

    pub fn init(gpa: std.mem.Allocator, max_bytes: usize) (std.mem.Allocator.Error || error{Overflow})!HostArena {
        const bytes = try gpa.alloc(u8, max_bytes);
        errdefer gpa.free(bytes);
        return .{ .bytes = bytes, .arena = try Arena.init(@intFromPtr(bytes.ptr), max_bytes) };
    }

    pub fn deinit(self: *HostArena, gpa: std.mem.Allocator) void {
        gpa.free(self.bytes);
        self.* = undefined;
    }

    pub fn beginTrial(self: *HostArena, bytes: usize) error{OversizeTrial}!void {
        return self.arena.beginTrial(bytes);
    }

    pub fn take(self: *HostArena, len: usize, alignment: usize) Error![]u8 {
        const at: usize = @intCast(try self.arena.take(len, alignment) - self.arena.base);
        return self.bytes[at..][0..len];
    }
};

test "a trial restarts at the base" {
    var a = try Arena.init(4096, 256);
    try a.beginTrial(100);
    try std.testing.expectEqual(@as(u64, 4096), try a.take(10, 1));
    try a.beginTrial(100);
    try std.testing.expectEqual(@as(u64, 4096), try a.take(10, 1));
    try std.testing.expectEqual(@as(u64, 2), a.trials_run);
}

test "scratch arena: trials reuse one bounded region" {
    var a = try Arena.init(0x7f00_0000_0000, 1 << 20);
    try a.beginTrial(4096);
    try std.testing.expectEqual(@as(u64, 0x7f00_0000_0000), try a.take(100, 1));
    try std.testing.expectEqual(@as(u64, 0x7f00_0000_0100), try a.take(8, 256));
    try std.testing.expectEqual(@as(u64, 0x108), a.used());
    try std.testing.expectError(error.TrialOverrun, a.take(4096 - 0x108 + 1, 1));
    try std.testing.expectEqual(@as(u64, 0x108), a.used());
    try std.testing.expectEqual(@as(u64, 0x7f00_0000_0108), try a.take(4096 - 0x108, 1));
    try std.testing.expectError(error.TrialOverrun, a.take(1, 1));
    try std.testing.expectEqual(@as(u64, 0x7f00_0000_1000), try a.take(0, 16));
    try std.testing.expectEqual(@as(u64, 4096), a.peak_used_bytes);
    try a.beginTrial(1 << 20);
    try std.testing.expectEqual(@as(u64, 0), a.used());
    try std.testing.expectEqual(@as(u64, 0x7f00_0000_0000), try a.take(1 << 20, 4096));
    try std.testing.expectError(error.OversizeTrial, a.beginTrial((1 << 20) + 1));
    try std.testing.expectError(error.NoTrial, a.take(1, 1));
    try std.testing.expectEqual(@as(u64, 2), a.trials_run);
    try std.testing.expectEqual(@as(u64, 1), a.rejected_oversize_trials);
    try std.testing.expectEqual(@as(u64, 1 << 20), a.peak_used_bytes);
    try a.beginTrial(10);
    _ = try a.take(1, 1);
    try std.testing.expectError(error.TrialOverrun, a.take(0, 16));
    try std.testing.expectEqual(@as(u64, 0x7f00_0000_0002), try a.take(0, 2));
    try a.beginTrial(64);
    try std.testing.expectError(error.BadAlignment, a.take(1, 0));
    try std.testing.expectError(error.BadAlignment, a.take(1, 24));
    a.endTrial();
    try std.testing.expectError(error.NoTrial, a.take(1, 1));
    try std.testing.expectError(error.Overflow, Arena.init(std.math.maxInt(u64), 1));
    var top = try Arena.init(std.math.maxInt(u64) - 15, 15);
    try top.beginTrial(15);
    try std.testing.expectError(error.Overflow, top.take(1, 1 << 63));
    try std.testing.expectEqual(std.math.maxInt(u64) - 15, try top.take(15, 1));
}
