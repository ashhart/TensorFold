//! Adapter weights on device: one flat buffer, sections laid out in expected()'s visit order.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("looped_config.zig");
const adapter = @import("looped_adapter.zig");
const file = @import("looped_file.zig");

/// Device weights plus their name index; `at` answers a kernel pointer for any expected tensor name.
pub const Weights = struct {
    buf: cuda.DeviceBuffer,
    ptrs: std.StringHashMap(u64),

    pub fn deinit(w: *Weights) void {
        w.ptrs.deinit();
        w.buf.free();
        w.* = undefined;
    }

    /// Device address of `name`'s section (checked-tensor names only).
    pub fn at(w: *const Weights, name: []const u8) u64 {
        return w.ptrs.get(name) orelse unreachable;
    }
};

/// One section per expected tensor, 256-byte aligned; upload order is visit order.
const Layout = struct {
    gpa: std.mem.Allocator,
    names: std.ArrayList([]const u8) = .{},
    off: std.ArrayList(usize) = .{},
    total: usize = 0,

    fn visit(l: *Layout, name: []const u8, shape: []const usize) !void {
        var bytes: usize = 4;
        for (shape) |s| bytes *= s;
        try l.names.append(l.gpa, name);
        try l.off.append(l.gpa, l.total);
        l.total = std.mem.alignForward(usize, l.total + bytes, 256);
    }
};

/// Upload every expected tensor from the opened adapter shard. Duplicated names in the map keep their own storage.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, opened: *const file.Opened, dims: adapter.Dims) !Weights {
    var layout: Layout = .{ .gpa = gpa };
    defer layout.names.deinit(gpa);
    defer layout.off.deinit(gpa);
    try adapter.expected(opened.adapter, dims, &layout);
    var buf = try cuda.DeviceBuffer.alloc(d, layout.total);
    errdefer buf.free();
    var ptrs = std.StringHashMap(u64).init(gpa);
    errdefer ptrs.deinit();
    for (layout.names.items, layout.off.items) |name, off| {
        const tensor = opened.tensors.get(name) orelse return error.MissingAdapterTensor;
        try buf.upload(off, tensor.bytes);
        try ptrs.put(name, buf.ptr + off);
    }
    return .{ .buf = buf, .ptrs = ptrs };
}
