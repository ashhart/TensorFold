//! Exact split-output comparison and a borrowed scratch attachment used by the Metal regression.
const std = @import("std");

pub fn requireExact(expected: []const u8, actual: []const u8) !void {
    if (!std.mem.eql(u8, expected, actual)) return error.InexactSplitOutput;
}

pub fn Attachment(comptime Pipes: type) type {
    return struct {
        pipes: *Pipes,
        k: u32,
        partials: @FieldType(Pipes, "split_partials"),
        n: u32,

        pub fn init(p: *Pipes, part: @FieldType(Pipes, "split_partials"), n: u32, k: u32) @This() {
            const saved: @This() = .{ .pipes = p, .k = p.split_k, .partials = p.split_partials, .n = p.split_n };
            p.split_k = k;
            p.split_partials = part;
            p.split_n = n;
            return saved;
        }

        pub fn deinit(s: @This()) void {
            s.pipes.split_k = s.k;
            s.pipes.split_partials = s.partials;
            s.pipes.split_n = s.n;
        }
    };
}

test "split exact comparison rejects one ULP, signed zero and changed NaN payloads" {
    const pairs = [_][2]u32{
        .{ 0x3f800000, 0x3f800001 },
        .{ 0, 0x80000000 },
        .{ 0x7fc00000, 0x7fc00001 },
    };
    for (pairs) |pair| {
        var expected: [4]u8 = undefined;
        var actual: [4]u8 = undefined;
        std.mem.writeInt(u32, &expected, pair[0], .little);
        std.mem.writeInt(u32, &actual, pair[1], .little);
        try std.testing.expectError(error.InexactSplitOutput, requireExact(&expected, &actual));
        try requireExact(&expected, &expected);
    }
    try std.testing.expectError(error.InexactSplitOutput, requireExact(&.{0}, &.{}));
}

/// Temporarily removes the one-pass walk pipelines so the two-pass fallback is exercised.
pub fn WalkOff(comptime Pipes: type) type {
    return struct {
        pipes: *Pipes,
        walk: @FieldType(Pipes, "row_walk"),
        walk_mul1: @FieldType(Pipes, "row_walk_mul1"),
        walk_rot: @FieldType(Pipes, "row_walk_rot"),
        walk_rot_mul1: @FieldType(Pipes, "row_walk_rot_mul1"),
        rows_walk: @FieldType(Pipes, "rows_walk"),

        pub fn init(p: *Pipes) @This() {
            const saved: @This() = .{ .pipes = p, .walk = p.row_walk, .walk_mul1 = p.row_walk_mul1, .walk_rot = p.row_walk_rot, .walk_rot_mul1 = p.row_walk_rot_mul1, .rows_walk = p.rows_walk };
            p.row_walk = null;
            p.row_walk_mul1 = null;
            p.row_walk_rot = null;
            p.row_walk_rot_mul1 = null;
            p.rows_walk = null;
            return saved;
        }

        pub fn deinit(s: @This()) void {
            s.pipes.row_walk = s.walk;
            s.pipes.row_walk_mul1 = s.walk_mul1;
            s.pipes.row_walk_rot = s.walk_rot;
            s.pipes.row_walk_rot_mul1 = s.walk_rot_mul1;
            s.pipes.rows_walk = s.rows_walk;
        }
    };
}

const Buffer = struct {
    releases: *usize,
    fn deinit(b: Buffer) void {
        b.releases.* += 1;
    }
};
const FakePipes = struct { split_k: u32 = 1, split_partials: ?Buffer = null, split_n: u32 = 7 };

fn earlyError(p: *FakePipes, releases: *usize) !void {
    const part: Buffer = .{ .releases = releases };
    defer part.deinit();
    const attached = Attachment(FakePipes).init(p, part, 128, 3);
    defer attached.deinit();
    return error.ForcedEarlyError;
}

test "split scratch restores all borrowed state before the sole owner releases on early error" {
    var p: FakePipes = .{};
    var releases: usize = 0;
    try std.testing.expectError(error.ForcedEarlyError, earlyError(&p, &releases));
    try std.testing.expectEqual(@as(u32, 1), p.split_k);
    try std.testing.expect(p.split_partials == null);
    try std.testing.expectEqual(@as(u32, 7), p.split_n);
    if (p.split_partials) |part| part.deinit();
    try std.testing.expectEqual(@as(usize, 1), releases);
}
