//! weight_names.zig over a recording loader, pinning every tensor name, dtype and shape in load order.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("weight_names.zig");

const pinned_names = @embedFile("fixtures/weight_names.txt");

const Rec = struct {
    gpa: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,
    next: usize = 1,
    zeros: [6 * cfg.hidden]u16 = @splat(0),

    fn deinit(r: *Rec) void {
        r.out.deinit(r.gpa);
    }

    fn record(r: *Rec, dtype: []const u8, name: []const u8, shape: []const usize) !void {
        try r.out.print(r.gpa, "{s} {s} [", .{ dtype, name });
        for (shape, 0..) |dim, i| {
            if (i > 0) try r.out.append(r.gpa, ',');
            try r.out.print(r.gpa, "{d}", .{dim});
        }
        try r.out.appendSlice(r.gpa, "]\n");
    }

    pub fn take(r: *Rec, name: []const u8, shape: []const usize) !usize {
        try r.record("bf16", name, shape);
        const id = r.next;
        r.next += 1;
        return id;
    }

    pub fn bands(r: *Rec, name: []const u8, shape: []const usize) ![cfg.bands]f32 {
        try r.record("f32", name, shape);
        r.next += 1;
        return @splat(0);
    }

    pub fn values(r: *Rec, name: []const u8, shape: []const usize) ![]const u16 {
        try r.record("bf16", name, shape);
        r.next += 1;
        return r.zeros[0..shape[0]];
    }
};

fn runTrace(gpa: std.mem.Allocator) ![]u8 {
    var rec: Rec = .{ .gpa = gpa };
    errdefer rec.deinit();
    const loaded = try names.load(usize, &rec);
    try std.testing.expectEqual(names.expected_tensors, rec.next - 1);
    try std.testing.expectEqual(@as(usize, 1), loaded.blocks[0].q);
    try std.testing.expectEqual(cfg.hidden, loaded.modulation.time_1_b.len);
    const out = try rec.out.toOwnedSlice(gpa);
    rec.deinit();
    return out;
}

test "moss image weight names: every tensor matches pinned load list" {
    const t = std.testing;
    const got = try runTrace(t.allocator);
    defer t.allocator.free(got);
    try t.expectEqualStrings(pinned_names, got);
}
