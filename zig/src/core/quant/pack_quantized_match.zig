//! Full module-name matching for ignore lists; unsupported regex syntax is refused at config admission.
const std = @import("std");

pub fn valid(pattern: []const u8) bool {
    if (!std.mem.startsWith(u8, pattern, "re:")) return pattern.len > 0;
    var p = pattern[3..];
    if (std.mem.startsWith(u8, p, "^")) p = p[1..];
    if (std.mem.endsWith(u8, p, "$")) p = p[0 .. p.len - 1];
    if (p.len == 0) return false;
    var i: usize = 0;
    while (i < p.len) : (i += 1) {
        if (p[i] == '\\') {
            i += 1;
            if (i == p.len or std.mem.indexOfScalar(u8, ".\\*?+()[]{}|^$", p[i]) == null) return false;
        } else if (p[i] == '.' and i + 1 < p.len and p[i + 1] == '*') {
            i += 1;
        } else if (std.mem.indexOfScalar(u8, "*?+()[]{}|^$", p[i]) != null) return false;
    }
    return true;
}

/// Glob `*`/`?`, or re: literals, escaped punctuation, `.`, `.*`, and optional boundary anchors.
pub fn matches(pattern: []const u8, name: []const u8) bool {
    const regex = std.mem.startsWith(u8, pattern, "re:");
    var p = if (regex) pattern[3..] else pattern;
    if (regex and std.mem.startsWith(u8, p, "^")) p = p[1..];
    if (regex and std.mem.endsWith(u8, p, "$")) p = p[0 .. p.len - 1];
    var at: usize = 0;
    var n: usize = 0;
    var star: ?usize = null;
    var retry: usize = 0;
    while (true) {
        if (at < p.len) {
            const many = if (regex) std.mem.startsWith(u8, p[at..], ".*") else p[at] == '*';
            if (many) {
                at += if (regex) @as(usize, 2) else 1;
                star = at;
                retry = n;
                continue;
            }
            var width: usize = 1;
            var literal = p[at];
            const any = if (regex) literal == '.' else literal == '?';
            if (regex and literal == '\\' and at + 1 < p.len) {
                width = 2;
                literal = p[at + 1];
            }
            if (n < name.len and (any or name[n] == literal)) {
                at += width;
                n += 1;
                continue;
            }
        } else if (n == name.len) return true;
        if (star) |s| {
            if (retry == name.len) return false;
            retry += 1;
            n = retry;
            at = s;
        } else return false;
    }
}

test "pack-quantized: ignore patterns are bounded full-name matches with unsupported syntax refused" {
    const t = std.testing;
    for ([_][]const u8{ "model.layers.*.mlp.gate", "re:^model\\.layers\\..*\\.mlp\\.gate$" }) |p| {
        try t.expect(valid(p));
        try t.expect(matches(p, "model.layers.17.mlp.gate"));
        try t.expect(!matches(p, "model.layers.17.mlp.gate_proj"));
        try t.expect(!matches(p, "prefix.model.layers.17.mlp.gate"));
    }
    try t.expect(matches("re:.*indexer\\..*", "model.layers.3.self_attn.indexer.wq_b"));
    try t.expect(matches("layer.?", "layer.1"));
    try t.expect(!matches("layer.?", "layer.12"));
    for ([_][]const u8{ "re:", "re:a[0-9]", "re:a+", "re:(a|b)", "re:a\\d", "re:a\\", "re:a^b" }) |p|
        try t.expect(!valid(p));
}
