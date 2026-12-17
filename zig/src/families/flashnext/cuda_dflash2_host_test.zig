//! DFlash2 lifecycle checks use the CUDA build's served geometry and matching launch adapter.
const launch = @import("cuda_launch.zig");

comptime {
    _ = @import("cuda_dflash2_test.zig").NS(launch.shape);
    _ = @import("cuda_dflash2_warm_test.zig").NS(launch.shape);
}
