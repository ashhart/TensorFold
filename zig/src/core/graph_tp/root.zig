//! Slice 1 protocol and planner references; exporting them does not change a serving path.
pub const collective = @import("collective.zig");
pub const c1_pipeline = @import("c1_pipeline.zig");

test {
    _ = @import("graph_tp_test.zig");
}
