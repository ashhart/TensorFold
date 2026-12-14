//! The initial draw keeps one core owner until its handle has been read, including error unwind.
const be = @import("backend.zig");

pub const Draw = struct {
    handle: u64,
    consumed: bool = false,
    value: ?u32 = null,

    pub fn read(d: *Draw, backend: be.Backend) !u32 {
        if (d.value) |v| return v;
        if (d.consumed) return error.DrawAlreadyConsumed;
        d.consumed = true;
        const value = try backend.read(d.handle);
        d.value = value;
        return value;
    }

    pub fn discard(d: *Draw, backend: be.Backend) void {
        if (!d.consumed) _ = d.read(backend) catch {};
    }
};
