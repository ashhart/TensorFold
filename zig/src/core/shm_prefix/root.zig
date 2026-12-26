//! Prompt prefixes shared by this machine's TensorFold processes: one writes a cut, the others read it in place.
pub const abi = @import("abi.zig");
pub const files = @import("files.zig");
pub const seqlock = @import("seqlock.zig");
const publisher = @import("publisher.zig");
const reader = @import("reader.zig");

pub const Name = abi.Name;
pub const Shape = abi.Shape;
pub const Publisher = publisher.Publisher;
pub const Draft = publisher.Draft;
pub const Reader = reader.Reader;
pub const Lease = reader.Lease;
pub const Path = reader.Path;

test {
    _ = seqlock;
    _ = files;
    _ = @import("shm_prefix_test.zig");
    _ = @import("shm_prefix_damage_test.zig");
}
