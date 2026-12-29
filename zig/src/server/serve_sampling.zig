//! Sampling defaults displayed on the serving line.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;

/// The serving line's thinking-off defaults when they differ from the sampling defaults: ``; thinking off: ...``.
pub fn shownInstruct(a: Allocator, instruct: ?json.Value) []const u8 {
    const v = instruct orelse return "";
    return std.fmt.allocPrint(a, "; thinking off: {s}", .{shownSampling(a, v)}) catch "";
}
/// The serving line's sampling: greedy, or each default as ``name value``.
pub fn shownSampling(a: Allocator, sampling: ?json.Value) []const u8 {
    const v = sampling orelse return "greedy";
    if (v != .object) return "greedy";
    const t = v.get("temperature") orelse return "greedy";
    const temp: f64 = switch (t) {
        .float => |f| f,
        .int => |i| std.fmt.parseFloat(f64, i) catch 0,
        else => 0,
    };
    if (temp <= 0) return "greedy";
    var parts: std.ArrayList([]const u8) = .empty;
    for (v.object.keys(), v.object.values()) |k, x| {
        var buf: [40]u8 = undefined;
        const text = switch (x) {
            .float => |f| json.floatRepr(&buf, f),
            .int => |i| i,
            else => "?",
        };
        parts.append(a, std.fmt.allocPrint(a, "{s} {s}", .{ k, text }) catch return "greedy") catch return "greedy";
    }
    return std.mem.join(a, ", ", parts.items) catch "greedy";
}
