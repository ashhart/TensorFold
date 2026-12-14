//! Inert Metal handles for host dispatch recording; no device calls exist here.
pub const Pipeline = struct { id: ?*anyopaque };
pub const Buffer = struct { id: ?*anyopaque };
pub const ComputeEncoder = struct {};
pub const Size = struct {
    width: usize,
    height: usize,
    depth: usize,

    pub fn of(width: usize, height: usize, depth: usize) Size {
        return .{ .width = width, .height = height, .depth = depth };
    }
};
