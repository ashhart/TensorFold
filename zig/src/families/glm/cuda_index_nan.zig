//! Explicit admission of NaN-preserving GLM-Flash index scores; the original symbols remain the default.
const std = @import("std");
const environment = @import("sys").environment;
pub const setting = "TF_GLM_INDEX_NAN";

pub fn parse(text: ?[]const u8) !bool {
    return environment.value(bool, setting, text, false);
}

pub fn enabled() !bool {
    return parse((environment.Process{}).get(setting));
}

pub fn symbol(comptime original: [:0]const u8, on: bool) [:0]const u8 {
    return if (on) original ++ "_nan" else original;
}

test "GLM index: NaN correction is default off and selects only explicit alternate symbols" {
    try std.testing.expect(!(try parse(null)));
    try std.testing.expect(!(try parse("")));
    try std.testing.expect(!(try parse("0")));
    try std.testing.expect(try parse("1"));
    try std.testing.expectError(error.InvalidEnvironment, parse("2"));
    try std.testing.expectEqualStrings("tf_glm_scores", symbol("tf_glm_scores", try parse(null)));
    try std.testing.expectEqualStrings("tf_glm_scores", symbol("tf_glm_scores", try parse("0")));
    try std.testing.expectEqualStrings("tf_glm_scores_nan", symbol("tf_glm_scores", try parse("1")));
    try std.testing.expectEqualStrings("tf_glm_index_scores_nan", symbol("tf_glm_index_scores", try parse("1")));
}
