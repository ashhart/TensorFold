//! TF_X_DECODE_FEEDBACK (off by default): zig/src/cuda/decode_feedback is dormant until a CUDA family is wired to it.
const std = @import("std");

pub const refused = "TF_X_DECODE_FEEDBACK=1: no CUDA family decodes through the device token feedback ring yet; serve without it";

/// The refusal when the switch is 1; unset or 0 serves as without it (startup already refused any other text).
pub fn refusal() !?[]const u8 {
    return refusalFor(try @import("sys").environment.read(bool, "TF_X_DECODE_FEEDBACK", false));
}

/// What `on` refuses: every model type and MOSS-Image alike, since no family decodes through the ring yet.
pub fn refusalFor(on: bool) ?[]const u8 {
    return if (on) refused else null;
}

test "the decode feedback switch is off by default and refused by name when on" {
    try std.testing.expect(refusalFor(false) == null);
    try std.testing.expectEqualStrings(refused, refusalFor(true).?);
}
