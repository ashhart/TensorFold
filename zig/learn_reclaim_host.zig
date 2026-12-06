//! The CLI's resolved reclaim policy reaches real disk accounting without a model or GPU.
const std = @import("std");
const cli = @import("cli");
const api = @import("engine_api");
const sys = @import("sys");
const pair = @import("glm_pair");
const pc = api.prompt_cache;
const rows = pc.rows;
const t = std.testing;
const a = t.allocator;
const name = "TENSORFOLD_LEARN_RECLAIM_OTHERS";

const Environment = struct {
    saved: ?[:0]u8,
    fn keep() !Environment {
        return .{ .saved = if (sys.environment.rawText(name)) |s| try a.dupeSentinel(u8, s, 0) else null };
    }
    fn restore(s: Environment) void {
        if (s.saved) |v| {
            _ = sys.env.setenv(name, v, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(name);
    }
    fn set(value: ?[:0]const u8) !void {
        try t.expectEqual(@as(c_int, 0), if (value) |v| sys.env.setenv(name, v, 1) else sys.env.unsetenv(name));
    }
};

// No snapshot operation is needed to open an empty store and exercise its actual cap/reclaim policy.
const Empty = struct {
    var owner: u8 = 0;
    fn snapshots() pc.Snapshots {
        return .{ .ptr = &owner, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &.{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter } } };
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 0;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) !pc.Saved {
        return error.UnexpectedSnapshot;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.UnexpectedSnapshot;
    }
    fn drop(_: *anyopaque, _: pc.Saved) void {}
    fn parts(_: *anyopaque, _: u32, _: *std.ArrayList(rows.image.Part), _: std.mem.Allocator) !void {
        return error.UnexpectedSnapshot;
    }
    fn gather(_: *anyopaque, _: pc.Saved, _: []const rows.image.Range, _: []u8) !void {
        return error.UnexpectedSnapshot;
    }
    fn blank(_: *anyopaque, _: u32) !pc.Saved {
        return error.UnexpectedSnapshot;
    }
    fn scatter(_: *anyopaque, _: pc.Saved, _: []const rows.image.Range, _: []const u8) !void {
        return error.UnexpectedSnapshot;
    }
};

const Path = enum { rows, imprint, paired };
fn policy(kind: Path, reclaim: bool, expected: bool) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    const other = "0000000000000002";
    try tmp.dir.createDirPath(t.io, other);
    const held: [200]u8 = @splat(0);
    try tmp.dir.writeFile(t.io, .{ .sub_path = other ++ "/held.bin", .data = &held });
    switch (kind) {
        .rows => {
            const r = try rows.Rows.open(a, Empty.snapshots(), .{ .root = root, .identity = 1, .cap = 100, .daily = 1000, .floor = 0, .reclaim_others = reclaim });
            defer r.deinit();
            try t.expectEqual(expected, r.reclaim_others);
            try t.expect(r.room(50));
        },
        .imprint => {
            var m = try api.prompt_imprint.Imprint.openReclaiming(a, root, 1, 100, reclaim);
            defer m.deinit();
            try t.expectEqual(expected, m.reclaim_others);
            try t.expect(m.fits(50));
        },
        .paired => {
            try tmp.dir.createDirPath(t.io, "0000000000000001");
            const dir = try std.fmt.allocPrintSentinel(a, "{s}/0000000000000001", .{root}, 0);
            defer a.free(dir);
            const state: pair.State = .{ .admission = .{ .floor = 0 }, .cap = 100, .reclaim_others = reclaim };
            try t.expectEqual(@as(u64, if (expected) 150 else 0), state.need(dir, 50, 0));
        },
    }
    if (kind != .paired) {
        var d = tmp.dir.openDir(t.io, other, .{}) catch |err| {
            try t.expect(expected and err == error.FileNotFound);
            return;
        };
        defer d.close(t.io);
        try t.expect(!expected);
    }
}

fn matrix(kind: Path) !void {
    const environment = try Environment.keep();
    defer environment.restore();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for ([_]?[:0]const u8{ null, "0", "1" }) |value| for ([_]bool{ false, true }) |flag| {
        try Environment.set(value);
        var usage: cli.Usage = .{};
        const args = try cli.parse(arena.allocator(), if (flag) &.{ "m", "--learn", "--learn-reclaim-others" } else &.{ "m", "--learn" }, &usage);
        const open = try cli.request(arena.allocator(), "not-opened", "glm5_next", args);
        const expected = flag or (value != null and std.mem.eql(u8, value.?, "1"));
        try t.expectEqual(expected, open.learn_reclaim_others);
        try policy(kind, open.learn_reclaim_others, expected);
    };
}

test "learn reclaim: Rows uses the effective request policy for sibling accounting and removal" {
    try matrix(.rows);
}
test "learn reclaim: Imprint uses the effective request policy for sibling accounting and removal" {
    try matrix(.imprint);
}
test "learn reclaim: GLM paired admission uses the effective request policy for sibling accounting" {
    try matrix(.paired);
}
test "learn reclaim: malformed registered environment refuses even with the flag set" {
    const environment = try Environment.keep();
    defer environment.restore();
    try Environment.set("invalid");
    for ([_]bool{ false, true }) |flag| {
        try t.expectError(error.InvalidEnvironment, cli.request(a, "not-opened", "glm5_next", .{ .learn_reclaim_others = flag }));
    }
    try t.expectEqualStrings(name, sys.environment.rule(name).name);
}
test "learn reclaim: stores honor their supplied policy without rereading environment" {
    const environment = try Environment.keep();
    defer environment.restore();
    try Environment.set("1");
    inline for (.{ Path.rows, Path.imprint, Path.paired }) |kind| try policy(kind, false, false);
    try Environment.set("0");
    inline for (.{ Path.rows, Path.imprint, Path.paired }) |kind| try policy(kind, true, true);
}
