//! Runtime draft-weight quantization requires a separate explicit opt-in.
const std = @import("std");
const env = @import("sys").environment;
const default_quant = false;

pub fn draftQuant(raw: ?[]const u8) env.Error!bool {
    return env.value(bool, "TF_GLM_DRAFT_QUANT", raw, default_quant);
}
pub fn read() env.Error!bool {
    return env.read(bool, "TF_GLM_DRAFT_QUANT", default_quant);
}

test "GLM draft precision: checkpoint weights stay unchanged unless quantization is requested" {
    try std.testing.expect(!try draftQuant(null));
    try std.testing.expect(!try draftQuant(""));
    try std.testing.expect(!try draftQuant("0"));
    try std.testing.expect(try draftQuant("1"));
    try std.testing.expectError(error.InvalidEnvironment, draftQuant("yes"));
}
