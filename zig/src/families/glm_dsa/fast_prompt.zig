//! GLM DSA's half-precision prompt kernels are an explicit opt-in; unset or 0 keeps main's BF16-staged prompt path.
const std = @import("std");
const env = @import("sys").environment;
const pick = @import("../../core/exlr8_prompt_pick.zig");
const default_fast = false;

pub fn value(raw: ?[]const u8) env.Error!bool {
    return env.value(bool, "TF_GLM_DSA_FAST_PROMPT", raw, default_fast);
}
pub fn read() env.Error!bool {
    return env.read(bool, "TF_GLM_DSA_FAST_PROMPT", default_fast);
}

test "GLM DSA fast prompt: off unless TF_GLM_DSA_FAST_PROMPT=1, malformed text refused" {
    try std.testing.expect(!try value(null));
    try std.testing.expect(!try value(""));
    try std.testing.expect(!try value("0"));
    try std.testing.expect(try value("1"));
    for ([_][]const u8{ "yes", "2", "on1", "1\n" }) |bad|
        try std.testing.expectError(error.InvalidEnvironment, value(bad));
}

test "GLM DSA fast prompt: the setting reaches dense and router prompt selection on both device classes" {
    for ([_]?[]const u8{ null, "0", "1" }) |raw| for ([_]bool{ false, true }) |units| {
        const fast = pick.compiled(try value(raw), units);
        for ([_]usize{ 31, 32, 33, 63, 64, 65, 128 }) |rows| for ([_]bool{ false, true }) |router| {
            const got = pick.dense(pick.have(try value(raw), units), rows, router);
            if (!fast) try std.testing.expectEqual(pick.Kernel.main, got) else try std.testing.expect(got != .main);
        };
    };
}
