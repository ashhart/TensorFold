//! How deep a JSON text nests, read before any parse: each level costs std.json a stack entry, and the steps a frame.
const std = @import("std");

/// Past this a tokenizer.json is refused; real ones nest a handful of levels, and the server's JSON stops here too.
pub const max_depth = 900;

/// Whether arrays and objects in `json` nest deeper than `limit`; brackets inside strings and escapes do not count.
pub fn deeperThan(json: []const u8, limit: usize) bool {
    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    for (json) |ch| {
        if (in_string) {
            if (escaped) escaped = false else if (ch == '\\') escaped = true else if (ch == '"') in_string = false;
            continue;
        }
        switch (ch) {
            '"' => in_string = true,
            '[', '{' => {
                depth += 1;
                if (depth > limit) return true;
            },
            ']', '}' => depth -|= 1,
            else => {},
        }
    }
    return false;
}

test "nesting is counted outside strings only, escaped quotes included" {
    try std.testing.expect(!deeperThan("[[[]]]", 3));
    try std.testing.expect(deeperThan("[[[[]]]]", 3));
    try std.testing.expect(!deeperThan("[\"[[[[\\\"[[[[\"]", 1));
    try std.testing.expect(deeperThan("{\"a\":\"\\\\\",\"b\":[[]]}", 2));
}
