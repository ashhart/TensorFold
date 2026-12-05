//! Apple Silicon Metal GPU byte-equality parity runner and planted controls for Inkling 2 Mini EXL3 kernels.
test {
    _ = @import("families/inkling2/metal_exl3/parity_loop_gpu_test.zig");
    _ = @import("families/inkling2/metal_exl3/parity_attn_conv_gpu_test.zig");
    _ = @import("families/inkling2/metal_exl3/parity_slc_gpu_test.zig");
}
