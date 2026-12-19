//! SoloSpec adapter forge: the training planner and the exactness gate a forged adapter must pass to be published.

pub const plan = @import("plan.zig");
pub const logits = @import("logits.zig");
pub const receipt = @import("receipt.zig");
pub const receipt_parse = @import("receipt_parse.zig");

test {
    _ = plan;
    _ = logits;
    _ = receipt;
    _ = receipt_parse;
    _ = @import("solospec_forge_test.zig");
    _ = @import("plan_digest_test.zig");
    _ = @import("receipt_test.zig");
    _ = @import("logits_test.zig");
    _ = @import("receipt_parse_test.zig");
}
