//! The consolidated Nano checkpoint on HIP.
pub const host = @import("hip/host.zig");
pub const ops = @import("hip/ops.zig");
pub const native = @import("hip/native.zig");

test {
    _ = host;
    _ = ops;
    _ = native;
    _ = @import("hip/integration_test.zig");
}
