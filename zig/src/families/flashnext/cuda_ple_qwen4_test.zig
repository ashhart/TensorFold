const shape = @import("cuda_shape.zig").qwen4_moe;
test {
    _ = @import("cuda_ple.zig").NS(shape);
    _ = @import("cuda_ple_ahead.zig").NS(shape);
    _ = @import("cuda_ple_next.zig").NS(shape);
    _ = @import("cuda_lane_ple_cache.zig").NS(shape);
    _ = @import("cuda_ple_nvfp4_test.zig").NS(shape);
}
