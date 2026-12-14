//! Partitioned Metal 4 residency sets: balances large buffers across sets (#5556) and isolates small staging buffers.
const std = @import("std");
const objc = @import("objc.zig");

const Id = objc.Id;

pub const parts: usize = 6;
pub const large_parts: usize = parts - 1;
pub const small_part: u8 = @intCast(parts - 1);
pub const small_limit: u64 = 1 << 20;

pub const Dropped = struct { id: Id, part: u8, len: u64 };

/// Picks the small-buffer set for buffers <= 1 MiB, or the lightest large set otherwise.
pub fn choose(bytes: *const [parts]u64, len: u64) u8 {
    if (len <= small_limit) return small_part;
    var best: usize = 0;
    for (1..large_parts) |i| if (bytes[i] < bytes[best]) {
        best = i;
    };
    return @intCast(best);
}

pub const Pool = struct {
    sets: [parts]Id,
    bytes: [parts]u64 = @splat(0),
    dirty: [parts]bool = @splat(false),
    grew: [parts]bool = @splat(false),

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
        const part = choose(&p.bytes, len);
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

    pub fn commitDirty(p: *Pool) void {
        for (p.sets, &p.dirty, &p.grew) |set, *d, *g| if (d.*) {
            objc.msg(void, set, "commit", .{});
            if (g.*) objc.msg(void, set, "requestResidency", .{});
            d.* = false;
            g.* = false;
        };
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

test "metal 4 residency chooser isolates small staging buffers and balances large sets" {
    var bytes: [parts]u64 = @splat(0);
    try std.testing.expectEqual(small_part, choose(&bytes, 32 << 10));
    try std.testing.expectEqual(small_part, choose(&bytes, small_limit));
    for (0..10) |i| {
        const part = choose(&bytes, 30 << 30);
        try std.testing.expectEqual(@as(u8, @intCast(i % large_parts)), part);
        bytes[part] += 30 << 30;
    }
    for (0..large_parts) |i| try std.testing.expectEqual(@as(u64, 60 << 30), bytes[i]);
    try std.testing.expectEqual(@as(u64, 0), bytes[small_part]);
}
