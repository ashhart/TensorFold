//! Resource caps for the restricted pickle reader, so a hostile checkpoint cannot exhaust host memory or time.

const std = @import("std");

/// The largest data.pkl read, and the most bytes of joined names a nested walk builds.
pub const max_pickle_bytes = 64 << 20;
pub const max_vm_opcodes: usize = 2_000_000;
pub const max_vm_containers: usize = 65_536;
pub const max_vm_stack: usize = 65_536;
pub const max_vm_memo: usize = 131_072;

/// What a nested walk may still visit and name: a dict the memo shares is walked once for every path that reaches it.
pub const Walk = struct {
    entries: usize = max_vm_opcodes,
    name_bytes: usize = max_pickle_bytes,

    /// Charges a dict's `n` entries before any is read; a root that shares no dict holds fewer than its opcodes.
    pub fn enter(w: *Walk, n: usize) error{PickleBudgetExceeded}!void {
        if (n > w.entries) return error.PickleBudgetExceeded;
        w.entries -= n;
    }

    /// `key` itself under an empty prefix, else "prefix/key" allocated in `a` and charged by its length.
    pub fn name(w: *Walk, a: std.mem.Allocator, prefix: []const u8, key: []const u8) ![]const u8 {
        if (prefix.len == 0) return key;
        const n = prefix.len + 1 + key.len;
        if (n > w.name_bytes) return error.PickleBudgetExceeded;
        w.name_bytes -= n;
        return std.mem.concat(a, u8, &.{ prefix, "/", key });
    }
};
