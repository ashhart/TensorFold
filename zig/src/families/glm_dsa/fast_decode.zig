//! GLM DSA's fast decode kernels are an explicit opt-in; unset or 0 keeps main's dense, narrow and add-and-norm decode.
const std = @import("std");
const env = @import("sys").environment;
const pick = @import("../../core/exlr8_decode_pick.zig");
const default_fast = false;

pub fn value(raw: ?[]const u8) env.Error!bool {
    return env.value(bool, "TF_GLM_DSA_FAST_DECODE", raw, default_fast);
}
pub fn read() env.Error!bool {
    return env.read(bool, "TF_GLM_DSA_FAST_DECODE", default_fast);
}

test "GLM DSA fast decode: off unless TF_GLM_DSA_FAST_DECODE=1, malformed text refused" {
    try std.testing.expect(!try value(null));
    try std.testing.expect(!try value(""));
    try std.testing.expect(!try value("0"));
    try std.testing.expect(try value("1"));
    for ([_][]const u8{ "yes", "2", "on1", "1\n" }) |bad|
        try std.testing.expectError(error.InvalidEnvironment, value(bad));
}

test "GLM DSA fast decode: the setting reaches the dense table, kernel and fast-path choices" {
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        const fast = try value(raw);
        try std.testing.expectEqual(fast, pick.fastPaths(fast));
        for (1..17) |rows| {
            const t = pick.table(fast, rows, 4096);
            const got = pick.dense(fast, t.narrow, t.q2, rows);
            if (!fast) try std.testing.expect(got == .narrow or got == .project) else if (rows <= 6) try std.testing.expect(got != .narrow and got != .project);
        }
    }
}
