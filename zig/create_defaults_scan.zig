//! Brace scanning for the create-defaults guard: a block's close, and the end of the function holding a site.
const std = @import("std");

/// The index just past the `}` closing the `{` at `open`.
pub fn closing(c: []const u8, open: usize) !usize {
    var depth: usize = 0;
    for (c[open..], open..) |ch, i| switch (ch) {
        '{' => depth += 1,
        '}' => {
            depth -= 1;
            if (depth == 0) return i + 1;
        },
        else => {},
    };
    return error.Unbalanced;
}

/// Whether `word` opens a statement or literal block, so the enclosing `{` is nested, not a function's.
fn blockKeyword(word: []const u8) bool {
    const kws = [_][]const u8{
        "if",     "else",  "for",   "while",  "switch",   "catch",     "orelse",
        "try",    "do",    "defer", "inline", "comptime", "nosuspend", "suspend",
        "resume", "asm",   "and",   "or",     "return",   "const",     "var",
        "struct", "union", "enum",  "opaque", "errdefer", "test",      "unreachable",
    };
    for (kws) |kw| if (std.mem.eql(u8, word, kw)) return true;
    return false;
}

/// The index past the `}` closing the function whose body holds `at`, so field writes after an inner block count.
pub fn functionEnd(c: []const u8, at: usize) usize {
    var p = at;
    while (true) {
        var depth: usize = 0;
        var open: usize = 0;
        var found = false;
        var i = p;
        while (i > 0) {
            i -= 1;
            switch (c[i]) {
                '}' => depth += 1,
                '{' => {
                    if (depth == 0) {
                        open = i;
                        found = true;
                        break;
                    }
                    depth -= 1;
                },
                else => {},
            }
        }
        if (!found) return c.len;
        var j = open;
        while (j > 0 and std.ascii.isWhitespace(c[j - 1])) j -= 1;
        if (j == 0) return c.len;
        var end = j;
        if (c[j - 1] == ')') {
            // The word before the parens decides: a condition's is a nested block, a signature's is the function.
            var parens: usize = 0;
            while (end > 0) {
                end -= 1;
                if (c[end] == ')') parens += 1;
                if (c[end] == '(') {
                    parens -= 1;
                    if (parens == 0) break;
                }
            }
            while (end > 0 and std.ascii.isWhitespace(c[end - 1])) end -= 1;
        } else if (!std.ascii.isAlphanumeric(c[j - 1]) and c[j - 1] != '_') {
            p = open; // a label, payload or literal's `{`: keep looking for the function's
            continue;
        }
        var start = end;
        while (start > 0 and (std.ascii.isAlphanumeric(c[start - 1]) or c[start - 1] == '_')) start -= 1;
        if (!blockKeyword(c[start..end])) return closing(c, open) catch c.len;
        p = open;
    }
}
