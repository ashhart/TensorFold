//! Checkpoint-sized ABI and complete row coverage for the one-token six-projection launch.
const std = @import("std");
const plan = @import("decode_projection_plan.zig");

fn fixtureArgs(header: []const u8) !plan.Args {
    const names = [_][]const u8{ "wq_du", "wk_dv", "wv_dv", "wr_du", "attn_sink_proj", "gate_attn" };
    var ns: [6]u32 = undefined;
    var ks: [6]u32 = undefined;
    for (names, 0..) |name, i| {
        const suffix = try std.fmt.allocPrint(std.testing.allocator, ".attn.{s}.weight", .{name});
        defer std.testing.allocator.free(suffix);
        var lines = std.mem.tokenizeScalar(u8, header, '\n');
        var found = false;
        while (lines.next()) |line| {
            var fields = std.mem.tokenizeScalar(u8, line, ' ');
            const tensor = fields.next().?;
            if (!std.mem.endsWith(u8, tensor, suffix)) continue;
            try std.testing.expect(!found);
            found = true;
            try std.testing.expectEqualStrings("BF16", fields.next().?);
            var dims = std.mem.splitScalar(u8, fields.next().?, 'x');
            ns[i] = try std.fmt.parseInt(u32, dims.next().?, 10);
            ks[i] = try std.fmt.parseInt(u32, dims.next().?, 10);
            try std.testing.expect(dims.next() == null);
        }
        try std.testing.expect(found);
    }
    return plan.makeArgs(ns, ks);
}

fn expectCoverage(a: plan.Args, ns: [6]u32, starts: [7]u32, k: u32, total: u32, masked: u32) !void {
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(plan.Args, "mv"));
    try std.testing.expectEqual(@as(usize, 124), @sizeOf(plan.Args));
    try std.testing.expectEqual(starts, a.group_starts);
    for (a.mv, ns) |mv, n| {
        try std.testing.expectEqual(@as(u32, 1), mv.rows);
        try std.testing.expectEqual(n, mv.n);
        try std.testing.expectEqual(k, mv.k);
        try std.testing.expectEqual(n, mv.ldy);
    }
    var seen = std.mem.zeroes([6][3072]u8);
    var covered: [6]u32 = @splat(0);
    var tails: u32 = 0;
    // Enumerate the production grid, shader role selection and shared matvec's eight simdgroups.
    for (0..a.group_starts[6]) |tg| {
        var role: usize = 0;
        while (role + 1 < 6 and tg >= a.group_starts[role + 1]) : (role += 1) {}
        const local_group = tg - a.group_starts[role];
        for (0..8) |sg| {
            const row = 8 * local_group + sg;
            if (row >= a.mv[role].n) {
                tails += 1;
                continue;
            }
            try std.testing.expect(row < ns[role]);
            try std.testing.expectEqual(@as(u8, 0), seen[role][row]);
            seen[role][row] += 1;
            covered[role] += 1;
        }
    }
    try std.testing.expectEqual(ns, covered);
    var rows: u32 = 0;
    for (ns, 0..) |n, role| {
        for (seen[role][0..n]) |count| try std.testing.expectEqual(@as(u8, 1), count);
        rows += covered[role];
    }
    try std.testing.expectEqual(total, rows);
    try std.testing.expectEqual(masked, tails);
}

test "Mini checkpoint rows cover every output once in the production decode grid" {
    const a = try fixtureArgs(@embedFile("fixtures/mini_model_header.txt"));
    try expectCoverage(a, .{ 3072, 1024, 1024, 384, 24, 3072 }, .{ 0, 384, 512, 640, 688, 691, 1075 }, 2304, 8600, 0);
}

test "Tiny Mini checkpoint rows cover every output once including the masked sink tail" {
    const a = try fixtureArgs(@embedFile("fixtures/tiny_mini_model_header.txt"));
    try expectCoverage(a, .{ 512, 256, 256, 64, 4, 512 }, .{ 0, 64, 96, 128, 136, 137, 201 }, 256, 1604, 4);
}
