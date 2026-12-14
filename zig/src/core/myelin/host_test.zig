//! Myelin's rules that need no GPU: Day-0 admission, exact-only acceptance, the gate's data and rows, install refusals.
test {
    _ = @import("day0_admit_test.zig");
    _ = @import("exact.zig");
    _ = @import("genome.zig");
    _ = @import("transfer.zig");
    _ = @import("transfer_dispatch_test.zig");
    _ = @import("observe_rows_test.zig");
}
