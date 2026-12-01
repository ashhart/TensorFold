//! Hy4-flash FP8 (W8A16) served CUDA family root (`zig/src/families/hy4_flash/fp8/`).
pub const fp8 = @import("fp8/root.zig");
pub const native = fp8.native;

test {
    _ = fp8;
}
