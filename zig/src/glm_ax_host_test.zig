//! GLM-5.3 on MLX affine weights, host checks: config, weight map, folder admission and their refusals. No GPU.
test {
    _ = @import("families/glm_ax/config_test.zig");
    _ = @import("families/glm_ax/map_test.zig");
    _ = @import("families/glm_ax/pack_test.zig");
}
