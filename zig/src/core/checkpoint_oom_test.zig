//! Allocation sweeps for parallel shard opens. Workers serialize calls through the shard opener's allocator.
const std = @import("std");
const Failing = std.testing.FailingAllocator;

const vtable = blk: {
    var probe = Failing.init(std.testing.allocator, .{});
    var table = probe.allocator().vtable.*;
    table.alloc = alloc;
    break :blk table;
};

pub fn allocator(failing: *Failing) std.mem.Allocator {
    if (@import("builtin").os.tag != .macos) return failing.allocator();
    return .{ .ptr = failing, .vtable = &vtable };
}

// Zig 0.17's Mach-O unwinder can panic capturing a shard worker's stack on the first injected failure.
fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
    const failing: *Failing = @ptrCast(@alignCast(ctx));
    if (failing.alloc_index == failing.fail_index) {
        failing.has_induced_failure = true;
        return null;
    }
    return failing.allocator().rawAlloc(len, alignment, ra);
}
