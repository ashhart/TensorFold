//! Focused tree admission, recording encoders and state compaction without unrelated family test roots.
test {
    _ = @import("src/families/qwen4/tree_verify_test.zig");
    _ = @import("src/families/qwen4/tree_window.zig");
    _ = @import("src/families/qwen4/tree_meta.zig");
}
