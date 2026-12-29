//! Kimi KDA's replay order, checked in the Metal source: kept log rows are read, fenced, then written again.
const std = @import("std");
const kernel = @embedFile("kernels/metal/kimi/kda.metal");

const replay_loop = "for (uint r = 0; r < seg.kept; ++r) {";
const fence = "if (seg.kept > 0) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);";
/// The rows all simdgroups replay and one simdgroup or lane writes; log_x has one thread a channel for both.
const logs = [_][]const u8{ "s.log_a[", "s.log_k[", "s.log_u[" };

/// `src` without its comments, so a fence that is commented out does not count.
fn code(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        try out.appendSlice(a, line[0 .. std.mem.indexOf(u8, line, "//") orelse line.len]);
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}

/// The index past the brace that closes the first one opened at or after `from`.
fn past(text: []const u8, from: usize) !usize {
    var depth: usize = 0;
    for (text[from..], from..) |c, i| {
        if (c == '{') depth += 1;
        if (c != '}') continue;
        if (depth == 0) return error.Unbalanced;
        depth -= 1;
        if (depth == 0) return i + 1;
    }
    return error.Unbalanced;
}

/// The log is read only in the replay and written only after it, past a device fence that every thread reaches.
fn replayOrder(text: []const u8) !void {
    const start = std.mem.indexOf(u8, text, "kernel void k3_kda(") orelse return error.MissingKernel;
    const replay = std.mem.indexOfPos(u8, text, start, replay_loop) orelse return error.MissingReplay;
    const end = try past(text, replay);
    var first = text.len;
    for (logs) |name| {
        var reads: usize = 0;
        var at = start;
        while (std.mem.indexOfPos(u8, text, at, name)) |p| : (at = p + name.len) {
            const stop = std.mem.indexOfScalarPos(u8, text, p, ';') orelse return error.Unbalanced;
            const access = text[p..stop];
            const close = std.mem.indexOfScalar(u8, access, ']') orelse return error.Unbalanced;
            const tail = std.mem.trimStart(u8, access[close + 1 ..], " \t\r\n");
            if (std.mem.startsWith(u8, tail, "=") and !std.mem.startsWith(u8, tail, "==")) {
                if (p < end) return error.EarlyLogWrite;
                first = @min(first, p);
            } else {
                if (p > end) return error.LateLogRead;
                reads += 1;
            }
        }
        if (reads == 0) return error.MissingReplay;
    }
    const gap = text[end..first];
    const fenced = std.mem.indexOf(u8, gap, fence) orelse return error.MissingReplayFence;
    if (std.mem.indexOf(u8, text[start .. end + fenced], "return") != null) return error.PartialFence;
    const before = std.mem.trimEnd(u8, gap[0..fenced], " \n");
    if (before.len > 0 and before[before.len - 1] != ';' and before[before.len - 1] != '}') return error.PartialFence;
    if (std.mem.count(u8, before, "{") != std.mem.count(u8, before, "}")) return error.PartialFence;
}

const Edit = struct { from: []const u8, to: []const u8 };

/// The order check on the kernel with `edits` made, each of which must match exactly once.
fn edited(edits: []const Edit) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: []const u8 = kernel;
    for (edits) |e| {
        if (std.mem.count(u8, text, e.from) != 1) return error.EditNotFound;
        text = try std.mem.replaceOwned(u8, a, text, e.from, e.to);
    }
    return replayOrder(try code(a, text));
}

test "Kimi KDA replay: a device fence stands between the kept rows' reads and the new window's writes" {
    try edited(&.{});
}

test "Kimi KDA replay: a missing, weaker, late or partial fence is refused" {
    const weaker = "if (seg.kept > 0) threadgroup_barrier(mem_flags::mem_";
    try std.testing.expectError(error.MissingReplayFence, edited(&.{.{ .from = fence, .to = "" }}));
    try std.testing.expectError(error.MissingReplayFence, edited(&.{.{ .from = fence, .to = "// " ++ fence }}));
    try std.testing.expectError(error.MissingReplayFence, edited(&.{.{ .from = fence, .to = weaker ++ "threadgroup);" }}));
    try std.testing.expectError(error.MissingReplayFence, edited(&.{.{ .from = fence, .to = weaker ++ "none);" }}));
    const after = "    float ss = 0.0f;\n";
    try std.testing.expectError(error.MissingReplayFence, edited(&.{ .{ .from = fence, .to = "" }, .{ .from = after, .to = fence ++ after } }));
    try std.testing.expectError(error.PartialFence, edited(&.{.{ .from = fence, .to = "if (sg == 0) " ++ fence }}));
    try std.testing.expectError(error.PartialFence, edited(&.{.{ .from = fence, .to = "if (sg == 0) { " ++ fence ++ " }" }}));
    const channels = "  uint ch[2];\n";
    try std.testing.expectError(error.PartialFence, edited(&.{.{ .from = channels, .to = channels ++ "  if (t > 127) return;\n" }}));
}

test "Kimi KDA replay: a log read after the fence or a log write before it is refused" {
    const row = "    const uint row = seg.first + r;\n";
    try std.testing.expectError(error.LateLogRead, edited(&.{.{ .from = row, .to = row ++ "    st[0][0] += s.log_u[r];\n" }}));
    const step = "    k3_kda_update(st, ka, kk, ku);\n";
    try std.testing.expectError(error.EarlyLogWrite, edited(&.{.{ .from = step, .to = step ++ "    s.log_a[r] = ka[0];\n" }}));
    try std.testing.expectError(error.EarlyLogWrite, edited(&.{.{ .from = step, .to = step ++ "    s.log_a[r]=ka[0];\n" }}));
    try edited(&.{.{ .from = step, .to = step ++ "    ka[0] += float(s.log_a[r]==ka[0]);\n" }});
}
