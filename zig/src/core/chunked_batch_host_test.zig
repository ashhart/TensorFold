//! Host tests of chunked_batch; their root sits here so that the module can import the mixers beside it.
test {
    _ = @import("chunked_batch/root.zig");
    _ = @import("chunked_batch/ledger.zig");
    _ = @import("chunked_batch/turn.zig");
    _ = @import("chunked_batch/cuts.zig");
    _ = @import("chunked_batch/state.zig");
    _ = @import("chunked_batch/plan_test.zig");
    _ = @import("chunked_batch/hybrid_test.zig");
}
