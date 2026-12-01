//! Prompt rows for the MTP head, held on the engine stream until the draft cache needs them.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

pub const wide = wt.wide;
pub const row_bytes = wide * 2;
pub const max_rows: usize = 65_536;

pub const Buffer = struct {
    gpa: std.mem.Allocator = std.heap.page_allocator,
    storage: ?cuda.DeviceBuffer = null,
    ids: []u32 = &.{},
    cap: usize = 0,
    n: usize = 0,
    from: usize = 0,
    owner: ?u64 = null,

    pub fn deinit(b: *Buffer) void {
        if (b.storage) |*s| s.free();
        if (b.ids.len != 0) b.gpa.free(b.ids);
        b.* = undefined;
    }

    pub fn discard(b: *Buffer, owner: u64) void {
        if (b.owner == owner) {
            b.owner = null;
            b.n = 0;
        }
    }
};

/// Reserve at most 1.25 GiB. An unavailable reservation keeps the eager path available.
pub fn reserve(gpa: std.mem.Allocator, d: *cuda.Driver) !Buffer {
    var b: Buffer = .{ .gpa = gpa };
    b.storage = cuda.DeviceBuffer.alloc(d, max_rows * row_bytes) catch return b;
    b.ids = gpa.alloc(u32, max_rows) catch {
        b.storage.?.free();
        b.storage = null;
        return b;
    };
    b.cap = max_rows;
    return b;
}
