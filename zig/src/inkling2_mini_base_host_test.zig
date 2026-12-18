//! Inkling 2 Mini Base on host: config, EOS, production pre-device admission and Base/Instruct path parity (no Metal).
test {
    _ = @import("families/inkling2/mini_base_test.zig");
    _ = @import("families/inkling2/metal/mini_base_admission_test.zig");
}
