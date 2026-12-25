//! Host tests of decode_os; their root sits here so that the module can import tree_round.zig beside it.
test {
    _ = @import("decode_os/root.zig");
    _ = @import("decode_os/layout_test.zig");
    _ = @import("decode_os/round_test.zig");
    _ = @import("decode_os/states_test.zig");
    _ = @import("decode_os/burst_test.zig");
    _ = @import("decode_os/threads_test.zig");
}
