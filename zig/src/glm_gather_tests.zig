//! Model-free gather dispatch and actual encoder parameter tests, with no Metal execution.
test {
    _ = @import("families/glm/gather_test.zig");
    _ = @import("families/glm/mixed_nax_test.zig");
    _ = @import("families/glm/mixed_nax_gate.zig");
}
