//! Host memory as Metal's shared buffers for the entropy-weight loader checks: no device, no Objective-C.
const std = @import("std");
pub const ResourceOptions = @import("src/metal/types.zig").ResourceOptions;

/// Buffers made and not yet released: a check ends with none.
pub var live: usize = 0;

pub const Buffer = struct {
    bytes: []align(256) u8,

    pub fn contents(b: Buffer) [*]u8 {
        return b.bytes.ptr;
    }

    pub fn length(b: Buffer) usize {
        return b.bytes.len;
    }

    pub fn deinit(b: Buffer) void {
        std.heap.page_allocator.free(b.bytes);
        live -= 1;
    }
};

pub const Device = struct {
    pub fn buffer(_: Device, n: usize, _: usize) !Buffer {
        const bytes = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(256), n);
        live += 1;
        return .{ .bytes = bytes };
    }
};
