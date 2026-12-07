//! The vulkan_tf benchmarks and op checks, as their importers see them: the parts hold the code.
pub const printDeviceInfo = @import("bench_01.zig").printDeviceInfo;
pub const runHwInteropBench = @import("bench_01.zig").runHwInteropBench;
pub const runBench = @import("bench_01.zig").runBench;
pub const runBenchEx = @import("bench_01.zig").runBenchEx;

// Resolves every re-export above, so a name moved or renamed in a part fails the host tests.
test {
    @import("std").testing.refAllDecls(@This());
    _ = @import("bench_01.zig");
    _ = @import("bench_02.zig");
    _ = @import("bench_03.zig");
    _ = @import("bench_04.zig");
    _ = @import("bench_05.zig");
    _ = @import("bench_06.zig");
    _ = @import("bench_07.zig");
}
