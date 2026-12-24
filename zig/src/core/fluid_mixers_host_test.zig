//! Host test root anchored at core/, so the fluid modules reach the pool, the kept image and the certified bound.
test {
    _ = @import("fluid/token_mixers_test.zig");
    _ = @import("fluid/skip_envelope_test.zig");
}
