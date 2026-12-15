//! Host operation and key fixtures at both the served window and the 340k issue geometry.
const geometry = @import("cuda_shape.zig");

comptime {
    _ = @import("cuda_long_context_test.zig").NS(geometry.flashnext);
    _ = @import("cuda_long_context_test.zig").NS(geometry.qwen4_moe);
    _ = @import("cuda_round_graph.zig").NS(geometry.flashnext);
    _ = @import("cuda_round_graph.zig").NS(geometry.qwen4_moe);
}
