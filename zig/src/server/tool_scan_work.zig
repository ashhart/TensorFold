//! Counts searched byte spans in tests; production builds keep no counter or update work.
const std = @import("std");
const testing = @import("builtin").is_test;
const State = if (testing) struct {
    threadlocal var bytes: usize = 0;
} else struct {};

pub fn add(bytes: usize) void {
    if (testing) State.bytes += bytes;
}

pub fn reset() void {
    if (testing) State.bytes = 0;
}

pub fn total() usize {
    return if (testing) State.bytes else 0;
}

pub fn find(text: []const u8, from: usize, tag: []const u8, ci: bool) ?usize {
    if (from > text.len) return null;
    const at = if (ci) std.ascii.findIgnoreCasePos(text, from, tag) else std.mem.indexOfPos(u8, text, from, tag);
    if (testing) add(if (at) |i| i - from + tag.len else text.len - from);
    return at;
}

pub fn scalar(text: []const u8, from: usize, byte: u8) ?usize {
    if (from > text.len) return null; // a stream's rewritten text can end before where its last search stopped
    const at = std.mem.indexOfScalarPos(u8, text, from, byte);
    if (testing) add(if (at) |i| i - from + 1 else text.len - from);
    return at;
}
