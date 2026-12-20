//! A drained idle owner may discard only disposable buffers; recreation publishes all buffers together.
const std = @import("std");

pub fn Parking(comptime M: type) type {
    return struct {
        const Self = @This();
        const Entry = struct { ptr: *M.Buffer, bytes: usize, ones: bool };
        entries: std.ArrayList(Entry) = .empty,
        parked: bool = false,

        pub fn add(p: *Self, a: std.mem.Allocator, buffer: *M.Buffer, ones: bool) !void {
            try p.entries.append(a, .{ .ptr = buffer, .bytes = buffer.length(), .ones = ones });
        }
        pub fn fields(p: *Self, a: std.mem.Allocator, owner: anytype) !void {
            const info = @typeInfo(@TypeOf(owner.*)).@"struct";
            inline for (info.field_names, info.field_types) |name, T| {
                if (T == M.Buffer) try p.add(a, &@field(owner.*, name), comptime std.mem.eql(u8, name, "ones"));
                if (T == ?M.Buffer) if (@field(owner.*, name)) |*buffer| {
                    try p.add(a, buffer, comptime std.mem.eql(u8, name, "ones"));
                };
            }
        }
        /// Inventory collection can fail; until this non-failing commit every original buffer remains owned.
        pub fn releaseDrained(p: *Self, hook: ?M.ResidencySet.Follow) void {
            for (p.entries.items) |entry| {
                if (hook) |f| f.leave(f.ctx, entry.ptr.*);
                entry.ptr.deinit();
                entry.ptr.* = undefined;
            }
            p.parked = true;
        }
        pub fn restore(p: *Self, device: M.Device, hook: ?M.ResidencySet.Follow) !void {
            if (!p.parked) return;
            var made: usize = 0;
            errdefer for (p.entries.items[0..made]) |entry| entry.ptr.deinit();
            for (p.entries.items) |entry| {
                const b = try device.buffer(entry.bytes, M.ResourceOptions.shared | M.ResourceOptions.untracked);
                entry.ptr.* = b;
                made += 1;
                @memset(b.contents()[0..entry.bytes], 0);
                if (entry.ones) @memset(b.slice(f32, entry.bytes / 4), 1.0);
            }
            if (hook) |f| for (p.entries.items) |entry| f.join(f.ctx, entry.ptr.*);
            p.entries.clearRetainingCapacity();
            p.parked = false;
        }
        pub fn deinit(p: *Self, a: std.mem.Allocator) void {
            p.entries.deinit(a);
        }
    };
}
