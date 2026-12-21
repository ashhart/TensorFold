//! Inline-first running prefix hash set used by FairScheduler locality scoring.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const RunningPrefixSet = struct {
    inline_buf: [64]u64 = undefined,
    inline_len: usize = 0,
    spilled: bool = false,
    map: std.AutoHashMapUnmanaged(u64, void) = .empty,

    pub fn deinit(self: *RunningPrefixSet, allocator: Allocator) void {
        self.map.deinit(allocator);
    }

    pub fn add(self: *RunningPrefixSet, allocator: Allocator, prefix_hash: u64) Allocator.Error!void {
        if (self.spilled) return self.map.put(allocator, prefix_hash, {});
        if (self.inline_len < self.inline_buf.len) {
            self.inline_buf[self.inline_len] = prefix_hash;
            self.inline_len += 1;
            return;
        }
        try self.map.ensureTotalCapacity(allocator, 2 * self.inline_buf.len);
        for (self.inline_buf) |hash| self.map.putAssumeCapacity(hash, {});
        self.spilled = true;
        self.map.putAssumeCapacity(prefix_hash, {});
    }

    pub fn contains(self: *const RunningPrefixSet, last_admitted: ?u64, prefix_hash: u64) bool {
        if (prefix_hash == 0) return false;
        if (last_admitted == prefix_hash) return true;
        if (self.spilled) return self.map.contains(prefix_hash);
        return std.mem.indexOfScalar(u64, self.inline_buf[0..self.inline_len], prefix_hash) != null;
    }
};
