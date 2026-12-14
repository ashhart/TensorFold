//! Import the parser from a root that also admits the common quantization module.
test {
    _ = @import("src/families/gemma4/config.zig");
    _ = @import("src/families/gemma4/config_base.zig");
    _ = @import("src/families/gemma4/config_test.zig").Tests(@import("src/families/gemma4/config.zig"));
    _ = @import("src/families/gemma4/plan.zig");
    _ = @import("src/families/gemma4/layer_input.zig");
    _ = @import("src/families/gemma4/layer_input_mlx_test.zig");
    _ = @import("src/families/gemma4/fuse_rows.zig");
}
