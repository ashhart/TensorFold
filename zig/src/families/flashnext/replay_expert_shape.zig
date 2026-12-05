//! The recorded expert kernel source specialized by the served shape; the raw text stays in replay_expert_source.zig.
const std = @import("std");
const recorded = @import("replay_expert_source.zig").text;

/// The widths the recorded expert kernels bake into their `constexpr` declarations.
pub const Geometry = struct {
    d: usize,
    expert_width: usize,
    topk: usize,
    experts: usize,
    nl: usize,
};

/// The recorded 125B geometry.
pub const served: Geometry = .{ .d = 2560, .expert_width = 640, .topk = 10, .experts = 512, .nl = 513 };

/// A shape row's geometry; any struct with the served fields works.
pub fn geometry(comptime s: anytype) Geometry {
    return .{ .d = s.d, .expert_width = s.expert_width, .topk = s.topk, .experts = s.experts, .nl = s.nl() };
}

fn rep(comptime t: []const u8, comptime needle: []const u8, comptime replacement: []const u8) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(10_000_000);
        var out: []const u8 = "";
        var rest: []const u8 = t;
        while (std.mem.indexOf(u8, rest, needle)) |i| {
            out = out ++ rest[0..i] ++ replacement;
            rest = rest[i + needle.len ..];
        }
        break :blk out ++ rest;
    };
}

/// The expert kernel source for a geometry; `text` is this rendered for the served row.
pub fn specialized(comptime g: Geometry) []const u8 {
    return comptime blk: {
        var t: []const u8 = recorded;
        t = rep(t, "K = 2560", std.fmt.comptimePrint("K = {d}", .{g.d}));
        t = rep(t, "N = 640", std.fmt.comptimePrint("N = {d}", .{g.expert_width}));
        t = rep(t, "NI = 640", std.fmt.comptimePrint("NI = {d}", .{g.expert_width}));
        t = rep(t, "D = 2560", std.fmt.comptimePrint("D = {d}", .{g.d}));
        t = rep(t, "TOPK = 10", std.fmt.comptimePrint("TOPK = {d}", .{g.topk}));
        t = rep(t, "NE = 512", std.fmt.comptimePrint("NE = {d}", .{g.experts}));
        t = rep(t, "NL = 513", std.fmt.comptimePrint("NL = {d}", .{g.nl}));
        t = rep(t, "NE = 513", std.fmt.comptimePrint("NE = {d}", .{g.nl}));
        t = rep(t, "SLOTS = 11", std.fmt.comptimePrint("SLOTS = {d}", .{g.topk + 1}));
        t = rep(t, " * 11 + 10", std.fmt.comptimePrint(" * {d} + {d}", .{ g.topk + 1, g.topk }));
        break :blk t;
    };
}

pub const text: []const u8 = specialized(served);

test "specialized(served) reproduces the recorded source byte for byte" {
    try std.testing.expectEqualStrings(recorded, text);
}

test "specialized renders the 35B geometry's decls" {
    const g: Geometry = .{ .d = 2048, .expert_width = 512, .topk = 8, .experts = 256, .nl = 257 };
    const t = specialized(g);
    try std.testing.expect(std.mem.indexOf(u8, t, "constexpr int K = 2048, N = 512, D = 2048, TOPK = 8, NE = 256, NL = 257") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "constexpr int NI = 512, D = 2048, TOPK = 8, SLOTS = TOPK + 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "constexpr int D = 2048, NE = 257") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, " * 9 + 8") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "2560") == null);
}
