//! Host test root anchored at core/ so the fluid tuner resolves its sibling core files.
test {
    _ = @import("fluid/instant_tune_test.zig");
}
