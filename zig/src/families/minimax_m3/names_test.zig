//! The names map against the release's config: the fixtures fold every name each tree's loader asks for.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");

const t = std.testing;
const real = @embedFile("config_fixture.json");
const mlx_fold = @embedFile("fixtures/names_mlx.txt");
const exl3_fold = @embedFile("fixtures/names_exl3.txt");

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// The map's emitted names across every layer, sorted, plus the pack's per-expert leaves via expertExl3.
fn emitted(arena: std.mem.Allocator, comptime layout: names.Layout, c: *const cfg.Config) ![]const []const u8 {
    const Rec = struct {
        gpa: std.mem.Allocator,
        out: std.ArrayList([]const u8) = .empty,
        experts: bool = false,
        pub fn put(r: *@This(), name: []const u8, role: names.Role, kind: names.Kind) !void {
            if (role == .experts) {
                std.debug.assert(layout == .exl3);
                r.experts = true;
            }
            _ = kind;
            try r.out.append(r.gpa, try r.gpa.dupe(u8, name));
        }
    };
    var r: Rec = .{ .gpa = arena };
    try names.top(layout, &r);
    for (0..c.layers) |i| try names.layer(layout, c, i, &r);
    try t.expectEqual(layout == .exl3, r.experts);
    if (r.experts) for (0..c.layers) |i| {
        std.debug.assert(layout == .exl3);
        if (!c.layer[i].moe) continue;
        for (0..c.experts) |e| inline for ([_][]const u8{ "w1", "w3", "w2" }) |m| {
            var b: [192]u8 = undefined;
            try r.out.append(arena, try arena.dupe(u8, try names.expertExl3(&b, i, e, m)));
        };
    };
    std.mem.sort([]const u8, r.out.items, {}, lessThan);
    return r.out.items;
}

/// A folded fixture's names, sorted; the header pins their count and sha256 (ling's format).
fn unfold(arena: std.mem.Allocator, text: []const u8, tag: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var head = std.mem.tokenizeScalar(u8, lines.next().?, ' ');
    if (!std.mem.eql(u8, head.next().?, tag)) return error.BadFixture;
    const count = try std.fmt.parseInt(usize, head.next().?, 10);
    const digest = head.next().?;
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const pat = f.next().?;
        const layers = f.next() orelse {
            try out.append(arena, pat);
            continue;
        };
        const experts = if (f.next()) |e| try std.fmt.parseInt(u32, e, 10) else 1;
        var spans = std.mem.tokenizeScalar(u8, layers, ',');
        while (spans.next()) |span| {
            const dash = std.mem.indexOfScalar(u8, span, '-');
            const lo = try std.fmt.parseInt(u32, if (dash) |d| span[0..d] else span, 10);
            const hi = if (dash) |d| try std.fmt.parseInt(u32, span[d + 1 ..], 10) else lo;
            for (lo..hi + 1) |l| for (0..experts) |e| {
                var lb: [8]u8 = undefined;
                var eb: [8]u8 = undefined;
                const a = try std.mem.replaceOwned(u8, arena, pat, "{L}", try std.fmt.bufPrint(&lb, "{d}", .{l}));
                try out.append(arena, try std.mem.replaceOwned(u8, arena, a, "{E}", try std.fmt.bufPrint(&eb, "{d}", .{e})));
            };
        }
    }
    std.mem.sort([]const u8, out.items, {}, lessThan);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (out.items, 0..) |n, i| {
        if (i > 0) h.update("\n");
        h.update(n);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    if (out.items.len != count or !std.mem.eql(u8, &std.fmt.bytesToHex(d, .lower), digest)) return error.BadFixture;
    return out.items;
}

fn expectNames(arena: std.mem.Allocator, folded: []const u8, tag: []const u8, comptime layout: names.Layout, c: *const cfg.Config) !void {
    const want = try unfold(arena, folded, tag);
    const got = try emitted(arena, layout, c);
    try t.expectEqual(want.len, got.len);
    for (want, got) |w, g| try t.expectEqualStrings(w, g);
}

test "both trees emit exactly the fixtures' names" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const c = try cfg.parse(arena.allocator(), real);
    try expectNames(arena.allocator(), mlx_fold, "minimax-m3-mlx", .mlx, &c);
    try expectNames(arena.allocator(), exl3_fold, "minimax-m3-exl3", .exl3, &c);
}
