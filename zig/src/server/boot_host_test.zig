//! Boot work a plain serve leaves out, checked without a GPU, a checkpoint or the server's other modules.
test {
    _ = @import("startup.zig");
    _ = @import("hf_post_processor.zig");
}
