//! ERNIE 5.5's served CUDA family root (`zig/src/families/ernie5_5/`).
pub const native = @import("native.zig");

test {
    _ = native;
}
