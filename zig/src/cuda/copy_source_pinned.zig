//! Cached byte totals for pinned upload sources retained by copy-source custody.
const std = @import("std");
const abi = @import("abi.zig");
const budget = @import("copy_source_budget.zig");
const custody_sync = @import("copy_source_sync.zig");
const durable = std.heap.page_allocator;

const Metric = struct {
    next: ?*Metric = null,
    driver: usize,
    context: abi.Context,
    bytes: usize = 0,
    owners: usize = 0,
    valid: bool = true,
};

pub const Tracking = struct {
    metric: ?*Metric = null,
    untracked: bool = false,
};

var mutex: custody_sync.Mutex = .{};
var metrics: ?*Metric = null;
var untracked_owners: usize = 0;

/// Count retained source nodes while the caller holds the custody lock.
pub fn retainedCount(head: anytype) usize {
    var count: usize = 0;
    var at = head;
    while (at) |node| {
        count += 1;
        at = node.next;
    }
    return count;
}

/// Add a retained source to the cached per-driver/context census.
pub fn track(driver: usize, context: abi.Context, size: usize) Tracking {
    mutex.lock();
    defer mutex.unlock();

    var metric = metrics;
    while (metric) |m| : (metric = m.next) {
        if (m.driver == driver and m.context == context) break;
    }
    if (metric == null) {
        budget.acquire(@sizeOf(Metric), 1) catch return untracked();
        const made = durable.create(Metric) catch {
            budget.release(@sizeOf(Metric), 1);
            return untracked();
        };
        made.* = .{ .next = metrics, .driver = driver, .context = context };
        metrics = made;
        metric = made;
    }

    const m = metric.?;
    m.owners +%= 1;
    m.bytes = std.math.add(usize, m.bytes, size) catch blk: {
        m.valid = false;
        break :blk std.math.maxInt(usize);
    };
    return .{ .metric = m };
}

fn untracked() Tracking {
    untracked_owners +%= 1;
    return .{ .untracked = true };
}

/// Remove a retained source after its owner is safely released or becomes an active stage again.
pub fn untrack(tracking: *Tracking, size: usize) void {
    mutex.lock();
    defer mutex.unlock();

    const held = tracking.*;
    tracking.* = .{};
    if (held.untracked) {
        std.debug.assert(untracked_owners > 0);
        untracked_owners -= 1;
        return;
    }
    const m = held.metric orelse return;
    if (m.valid) {
        std.debug.assert(m.bytes >= size);
        m.bytes -= size;
    }
    std.debug.assert(m.owners > 0);
    m.owners -= 1;
    if (m.owners == 0) {
        var at = &metrics;
        while (at.* != m) at = &at.*.?.next;
        at.* = m.next;
        durable.destroy(m);
        budget.release(@sizeOf(Metric), 1);
    }
}

/// Return the last cached retained-source total; unknown accounting fails closed as null.
pub fn bytes(driver: usize, context: abi.Context) ?usize {
    mutex.lock();
    defer mutex.unlock();
    if (untracked_owners != 0) return null;
    var metric = metrics;
    while (metric) |m| : (metric = m.next) {
        if (m.driver == driver and m.context == context) return if (m.valid) m.bytes else null;
    }
    return 0;
}
