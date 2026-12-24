//! Partitioned Metal 4 residency sets: balance static buffers (#5556) and isolate dynamic and staging buffers.
const std = @import("std");
const objc = @import("objc.zig");

const Id = objc.Id;

pub const static_parts: usize = 6;
pub const dynamic_parts: usize = 4;
pub const dynamic_start: usize = static_parts;
pub const parts: usize = static_parts + dynamic_parts + 1;
pub const small_part: u8 = @intCast(parts - 1);
pub const small_limit: u64 = 1 << 20;
pub const seal_threshold: u64 = 1 << 30;

pub const Dropped = struct { id: Id, part: u8, len: u64 };

/// Picks the small set for buffers <= 1 MiB, or the lightest static/dynamic large set.
pub fn choose(bytes: *const [parts]u64, len: u64, sealed: bool) u8 {
    if (len <= small_limit) return small_part;
    const start: usize = if (sealed) dynamic_start else 0;
    const end: usize = if (sealed) dynamic_start + dynamic_parts else static_parts;
    var best: usize = start;
    for (start + 1..end) |i| if (bytes[i] < bytes[best]) {
        best = i;
    };
    return @intCast(best);
}

pub const Pool = struct {
    sets: [parts]Id,
    bytes: [parts]u64 = @splat(0),
    dirty: [parts]bool = @splat(false),
    grew: [parts]bool = @splat(false),
    sealed: bool = false,

    pub fn init(device: Id, queue: Id) Pool {
        var p: Pool = .{ .sets = undefined };
        for (&p.sets) |*s| {
            s.* = newSet(device);
            objc.msg(void, queue, "addResidencySet:", .{s.*});
        }
        return p;
    }

    fn newSet(device: Id) Id {
        const d = objc.msg(Id, objc.msg(Id, objc.class("MTLResidencySetDescriptor"), "alloc", .{}), "init", .{});
        defer objc.release(d);
        objc.msg(void, d, "setInitialCapacity:", .{@as(usize, 1024)});
        var err: ?Id = null;
        return objc.msg(?Id, device, "newResidencySetWithDescriptor:error:", .{ d, &err }) orelse @panic("metal 4: no residency set");
    }

    pub fn add(p: *Pool, buffer: Id, len: u64) u8 {
        const part = choose(&p.bytes, len, p.sealed);
        objc.msg(void, p.sets[part], "addAllocation:", .{buffer});
        p.bytes[part] +|= len;
        p.dirty[part] = true;
        p.grew[part] = true;
        return part;
    }

    pub fn remove(p: *Pool, buffer: Id, part: u8, len: u64) void {
        objc.msg(void, p.sets[part], "removeAllocation:", .{buffer});
        p.bytes[part] -|= len;
        p.dirty[part] = true;
    }

    pub fn isDirty(p: *const Pool) bool {
        for (p.dirty) |d| if (d) return true;
        return false;
    }

    pub fn commitDirty(p: *Pool) void {
        var committed_static = false;
        for (p.sets, &p.dirty, &p.grew, 0..) |set, *d, *g, i| if (d.*) {
            objc.msg(void, set, "commit", .{});
            if (g.*) objc.msg(void, set, "requestResidency", .{});
            d.* = false;
            g.* = false;
            if (i < static_parts) committed_static = true;
        };
        if (!p.sealed and committed_static) {
            var total: u64 = 0;
            for (p.bytes[0..static_parts]) |b| total +|= b;
            if (total >= seal_threshold) p.sealed = true;
        }
    }

    pub fn deinit(p: *Pool, queue: Id) void {
        for (p.sets) |set| {
            objc.msg(void, set, "removeAllAllocations", .{});
            objc.msg(void, set, "commit", .{});
            objc.msg(void, queue, "removeResidencySet:", .{set});
            objc.release(set);
        }
    }
};

test "metal 4 residency chooser isolates small staging and post-seal dynamic buffers" {
    var bytes: [parts]u64 = @splat(0);
    try std.testing.expectEqual(small_part, choose(&bytes, 32 << 10, false));
    try std.testing.expectEqual(small_part, choose(&bytes, small_limit, true));
    for (0..12) |i| {
        const part = choose(&bytes, 20 << 30, false);
        try std.testing.expectEqual(@as(u8, @intCast(i % static_parts)), part);
        bytes[part] += 20 << 30;
    }
    for (0..static_parts) |i| try std.testing.expectEqual(@as(u64, 40 << 30), bytes[i]);
    for (0..8) |i| {
        const part = choose(&bytes, 1 << 30, true);
        try std.testing.expectEqual(@as(u8, @intCast(dynamic_start + i % dynamic_parts)), part);
        bytes[part] += 1 << 30;
    }
    for (dynamic_start..dynamic_start + dynamic_parts) |i| try std.testing.expectEqual(@as(u64, 2 << 30), bytes[i]);
    try std.testing.expectEqual(@as(u64, 0), bytes[small_part]);
}
