//! Inkling 2's prompt projection plan without a GPU: the grid, the arguments and the refusals of ink2_proj_p.
const std = @import("std");
const pp = @import("xpu_proj_prompt.zig");
const proj = @import("xpu_proj.zig");
const t = std.testing;

const Arg = union(enum) { ptr: usize, int: i64 };
const Launch = struct { id: usize, grid: [3]u32, args: [12]Arg = undefined, n: usize = 0 };

/// A device that records what it is asked.
const Mock = struct {
    pub const Context = u8;
    pub const Module = struct { live: bool };
    pub const Kernel = struct { id: usize };
    pub const Stream = u8;
    var name: []const u8 = "";
    var local: [3]u32 = undefined;
    var live: usize = 0;
    var last: Launch = undefined;
    var count: usize = 0;

    pub fn load(_: *const Context, _: []const u8) !Module {
        live += 1;
        return .{ .live = true };
    }

    pub fn unload(_: *Module) void {
        live -= 1;
    }

    pub fn kernel(_: Module, n: [:0]const u8, l: [3]u32) !Kernel {
        name = n;
        local = l;
        live += 1;
        return .{ .id = 1 };
    }

    pub fn deinit(_: *Kernel) void {
        live -= 1;
    }

    pub fn dispatch(kern: Kernel, _: Stream, grid: [3]u32, args: anytype) !void {
        var l: Launch = .{ .id = kern.id, .grid = grid };
        inline for (args) |v| {
            l.args[l.n] = switch (@typeInfo(@TypeOf(v))) {
                .optional, .pointer => .{ .ptr = @intFromPtr(v) },
                else => .{ .int = @intCast(v) },
            };
            l.n += 1;
        }
        last = l;
        count += 1;
    }
};

fn ptr(n: usize) pp.Ptr {
    return @ptrFromInt(n);
}

test "inkling2 xpu proj prompt: any number of rows in one launch, 64 rows and 16 tiles to a work-group" {
    const ctx: u8 = 0;
    var k = try pp.Prompt(Mock).load(&ctx, "image");
    try t.expectEqualStrings("ink2_proj_p", Mock.name);
    try t.expectEqual([3]u32{ 128, 1, 1 }, Mock.local);
    const w: pp.Weight = .{ .w = ptr(0xa), .tiles = ptr(0xb), .n_tiles = 541 };
    Mock.count = 0;
    const one = [_]pp.Run{.{ .t0 = 0, .nt = 541 }};
    try k.project(0, w, .{ ptr(1), ptr(2), ptr(3) }, ptr(4), 2304, 60, &one);
    try t.expectEqual([3]u32{ 1, 34, 1 }, Mock.last.grid); // 541 tiles is 34 groups of 16
    const want = [_]i64{ 0, 541, 2304, 60 };
    for (want, Mock.last.args[6..10]) |a, g| try t.expectEqual(a, g.int);
    try t.expectEqual(@as(usize, 0xa), Mock.last.args[0].ptr);
    try t.expectEqual(@as(usize, 4), Mock.last.args[5].ptr);
    try k.project(0, w, .{ ptr(1), ptr(2), ptr(3) }, ptr(4), 2304, 65, &one);
    try t.expectEqual([3]u32{ 2, 34, 1 }, Mock.last.grid);
    try k.project(0, w, .{ ptr(1), ptr(2), ptr(3) }, ptr(4), 2304, 300, &one);
    try t.expectEqual([3]u32{ 5, 34, 1 }, Mock.last.grid);
    try t.expectEqual(@as(usize, 3), Mock.count);
    k.unload();
    try t.expectEqual(@as(usize, 0), Mock.live);
}

test "inkling2 xpu proj prompt: no rows or too many, a width that is not a multiple of 256, no tiles and no image are refused" {
    const ctx: u8 = 0;
    var k = try pp.Prompt(Mock).load(&ctx, "image");
    defer k.unload();
    const w: pp.Weight = .{ .w = ptr(0xa), .tiles = ptr(0xb), .n_tiles = 16 };
    const one = [_]pp.Run{.{ .t0 = 0, .nt = 16 }};
    const x: [3]pp.Ptr = .{ null, null, null };
    Mock.count = 0;
    try t.expectError(error.Inkling2Rows, k.project(0, w, x, null, 2304, 0, &one));
    try t.expectError(error.Inkling2Rows, k.project(0, w, x, null, 2304, pp.max_rows + 1, &one));
    try t.expectError(error.Inkling2ProjShape, k.project(0, w, x, null, 2300, 4, &one));
    try t.expectError(error.Inkling2ProjShape, k.project(0, .{ .w = null, .tiles = null, .n_tiles = 0 }, x, null, 2304, 4, &one));
    // runs that do not tile the weight from 0 to its end
    try t.expectError(error.Inkling2ProjShape, k.project(0, w, x, null, 2304, 4, &.{.{ .t0 = 0, .nt = 15 }}));
    try t.expectError(error.Inkling2ProjShape, k.project(0, w, x, null, 2304, 4, &.{.{ .t0 = 1, .nt = 15 }}));
    try t.expectError(error.Inkling2ProjShape, k.project(0, w, x, null, 2304, 4, &.{}));
    try t.expectError(error.BuiltWithoutKernels, pp.Prompt(Mock).load(&ctx, ""));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 xpu proj prompt: one launch when every input's run is even, one a run when one is odd" {
    const ctx: u8 = 0;
    var k = try pp.Prompt(Mock).load(&ctx, "image");
    defer k.unload();
    const x: [3]pp.Ptr = .{ ptr(1), ptr(2), ptr(3) };
    // Mini's global layer: 8,664 columns of 542 tiles, each run even
    var buf: [8]proj.Run = undefined;
    var segs: [8]proj.Seg = undefined;
    const mini = proj.runs(proj.attention(24, 8, true, &segs), &buf);
    try t.expectEqual(@as(usize, 3), mini.len);
    Mock.count = 0;
    try k.project(0, .{ .w = ptr(0xa), .tiles = ptr(0xb), .n_tiles = 542 }, x, ptr(4), 2304, 60, mini);
    try t.expectEqual(@as(usize, 1), Mock.count);
    try t.expectEqual([3]u32{ 1, 34, 1 }, Mock.last.grid);
    // Mini-tiny's: 4 heads give a sink of one tile, so the query run is odd and each run launches alone
    const tiny = proj.runs(proj.attention(4, 2, true, &segs), &buf);
    var total: u32 = 0;
    for (tiny) |r| total += r.nt;
    try t.expect(tiny[0].nt % 2 == 1);
    Mock.count = 0;
    try k.project(0, .{ .w = ptr(0xa), .tiles = ptr(0xb), .n_tiles = total }, x, ptr(4), 256, 60, tiny);
    try t.expectEqual(tiny.len, Mock.count);
    try t.expectEqual(@as(i64, tiny[tiny.len - 1].t0), Mock.last.args[6].int);
    try t.expectEqual(@as(i64, tiny[tiny.len - 1].nt), Mock.last.args[7].int);
}
