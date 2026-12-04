//! Inkling 2's XPU loop plan without a GPU: the geometry, the refusals and the recorded launches.
const std = @import("std");
const config = @import("config.zig");
const fixtures = @import("config_test.zig");
const k = @import("xpu_loop.zig");
const t = std.testing;

const mini: k.Geometry = .{ .hidden = k.max_hidden };

fn textOf(a: std.mem.Allocator, json: []const u8) !config.Text {
    var why: config.Why = .{};
    return (try config.parse(a, json, &why)).text;
}

test "inkling2 xpu loop: the geometry comes from the config, rank 64 and a width the tiles cover" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqual(mini, try k.Geometry.fromText(try textOf(a, fixtures.mini)));
    try t.expectEqual(k.Geometry{ .hidden = 256 }, try k.Geometry.fromText(try textOf(a, fixtures.tiny_mini)));
    var text = try textOf(a, fixtures.mini);
    text.loop.?.gate_rank = 32;
    try t.expectError(error.Inkling2Geometry, k.Geometry.fromText(text));
    text = try textOf(a, fixtures.mini);
    text.loop = null;
    try t.expectError(error.Inkling2Geometry, k.Geometry.fromText(text));
    for ([_]u32{ 0, 32, 100, 2 * mini.hidden }) |w| try t.expectError(error.Inkling2Geometry, (k.Geometry{ .hidden = w }).check());
    try mini.check();
}

test "inkling2 xpu loop: sizes at Mini's shapes" {
    try t.expectEqual(@as(u32, 144), mini.downSteps());
    try t.expectEqual(@as(usize, 4 * 64 * 2 * mini.hidden * 2), mini.downBytes());
    try t.expectEqual(@as(usize, 4 * mini.hidden * 64 * 2), mini.upBytes());
    try t.expectEqual(@as(u32, 9), k.max_states);
}

const Arg = union(enum) { ptr: usize, int: i64 };
const Launch = struct { id: usize, grid: [3]u32, args: [16]Arg = undefined, n: usize = 0 };

/// A device that records what it is asked: kernels are numbered in creation order.
const Mock = struct {
    pub const Context = u8;
    pub const Module = struct { live: bool };
    pub const Kernel = struct { id: usize };
    pub const Stream = u8;
    var names: [8][]const u8 = undefined;
    var locals: [8][3]u32 = undefined;
    var made: usize = 0;
    var live_kernels: usize = 0;
    var live_modules: usize = 0;
    var fail_at: usize = 99;
    var launches: [8]Launch = undefined;
    var count: usize = 0;

    fn reset() void {
        made = 0;
        live_kernels = 0;
        live_modules = 0;
        fail_at = 99;
        count = 0;
    }

    pub fn load(_: *const Context, _: []const u8) !Module {
        live_modules += 1;
        return .{ .live = true };
    }

    pub fn unload(_: *Module) void {
        live_modules -= 1;
    }

    pub fn kernel(_: Module, name: [:0]const u8, local: [3]u32) !Kernel {
        if (made == fail_at) return error.Invalid;
        names[made] = name;
        locals[made] = local;
        made += 1;
        live_kernels += 1;
        return .{ .id = made };
    }

    pub fn deinit(_: *Kernel) void {
        live_kernels -= 1;
    }

    pub fn dispatch(kern: Kernel, _: Stream, grid: [3]u32, args: anytype) !void {
        var l: Launch = .{ .id = kern.id, .grid = grid };
        inline for (args) |v| {
            l.args[l.n] = switch (@typeInfo(@TypeOf(v))) {
                .optional, .pointer => .{ .ptr = @intFromPtr(v) },
                .int, .comptime_int => .{ .int = @intCast(v) },
                else => @compileError("argument type"),
            };
            l.n += 1;
        }
        launches[count] = l;
        count += 1;
    }
};
const L = k.Loop(Mock);

fn loaded() !L.Kernels {
    Mock.reset();
    const ctx: u8 = 0;
    return L.Kernels.load(&ctx, "image", mini);
}

fn ptr(n: usize) k.Ptr {
    return @ptrFromInt(n);
}

fn p(n: usize) Arg {
    return .{ .ptr = n };
}

fn i(n: i64) Arg {
    return .{ .int = n };
}

fn expectArgs(want: []const Arg, got: Launch) !void {
    try t.expectEqualSlices(Arg, want, got.args[0..got.n]);
}

test "inkling2 xpu loop: the loader refuses an empty image or a width, names the four kernels with their group sizes" {
    Mock.reset();
    const ctx: u8 = 0;
    try t.expectError(error.BuiltWithoutKernels, L.Kernels.load(&ctx, "", mini));
    try t.expectError(error.Inkling2Geometry, L.Kernels.load(&ctx, "image", .{ .hidden = 100 }));
    var kern = try loaded();
    const want = [_][]const u8{ "ink2_gate_down", "ink2_gate_out", "ink2_gate_out_p", "ink2_message" };
    const group = [_]u32{ 192, 64, 64, 256 };
    for (want, group, 0..) |name, g, n| {
        try t.expectEqualStrings(name, Mock.names[n]);
        try t.expectEqual(g, Mock.locals[n][0]);
    }
    kern.unload();
    try t.expectEqual(@as(usize, 0), Mock.live_kernels);
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
}

test "inkling2 xpu loop: a kernel the module lacks releases what was made" {
    Mock.reset();
    Mock.fail_at = 3;
    const ctx: u8 = 0;
    try t.expectError(error.Invalid, L.Kernels.load(&ctx, "image", mini));
    try t.expectEqual(@as(usize, 0), Mock.live_kernels);
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
}

test "inkling2 xpu loop: the down projection takes 8 gate rows and 16 mixed rows a group, a gate a plane" {
    const kern = try loaded();
    const c: i64 = mini.hidden;
    try L.gateDown(&kern, 0, .{ .rows = 13, .gates = 3, .g0 = 4, .h = ptr(2), .h_stride = 13 * c, .rh = ptr(4), .rh_stride = 13, .m = ptr(6), .rm = ptr(8), .d = ptr(10), .gout = ptr(12) });
    try t.expectEqual(@as(usize, 1), Mock.launches[0].id);
    try t.expectEqual([3]u32{ 8, 1, 3 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(2), i(13 * c), p(4), i(13), p(6), i(13 * c), p(8), p(10), p(12), i(4), i(13), i(c) }, Mock.launches[0]);
    try L.gateDown(&kern, 0, .{ .rows = 64, .gates = 1, .g0 = 3, .h = ptr(2), .h_stride = 0, .rh = ptr(4), .rh_stride = 0, .m = ptr(6), .rm = ptr(8), .d = ptr(10), .gout = ptr(12) });
    try t.expectEqual([3]u32{ 8, 4, 1 }, Mock.launches[1].grid);
    try t.expectError(error.Inkling2Rows, L.gateDown(&kern, 0, .{ .rows = 0, .gates = 1, .g0 = 0, .h = null, .h_stride = 0, .rh = null, .rh_stride = 0, .m = null, .rm = null, .d = null, .gout = null }));
}

test "inkling2 xpu loop: the output kernel follows the rows, and the caller can name the path" {
    const kern = try loaded();
    const c: i64 = mini.hidden;
    var u: k.GateUp = .{ .rows = 8, .gates = 3, .g0 = 0, .gin = ptr(2), .forget = ptr(4), .gain = ptr(6), .h = ptr(8), .h_stride = 0, .m = ptr(10), .out = ptr(12) };
    try L.gateUp(&kern, 0, u);
    try t.expectEqual(@as(usize, 2), Mock.launches[0].id); // ink2_gate_out
    try t.expectEqual([3]u32{ 36, 1, 3 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(2), p(4), p(6), p(8), i(0), p(10), i(8 * c), p(12), i(0), i(8), i(c) }, Mock.launches[0]);
    u.rows = 32;
    try L.gateUp(&kern, 0, u);
    try t.expectEqual(@as(usize, 2), Mock.launches[1].id);
    try t.expectEqual([3]u32{ 36, 4, 3 }, Mock.launches[1].grid); // eight rows a group
    u.rows = 33;
    try L.gateUp(&kern, 0, u);
    try t.expectEqual(@as(usize, 3), Mock.launches[2].id); // ink2_gate_out_p
    try t.expectEqual([3]u32{ 36, 3, 3 }, Mock.launches[2].grid); // sixteen rows a group
    u.path = .decode;
    try L.gateUp(&kern, 0, u);
    try t.expectEqual(@as(usize, 2), Mock.launches[3].id);
    u.rows = 5;
    u.path = .prompt;
    try L.gateUp(&kern, 0, u);
    try t.expectEqual(@as(usize, 3), Mock.launches[4].id);
    try t.expectEqual([3]u32{ 36, 1, 3 }, Mock.launches[4].grid);
    u.rows = 0;
    try t.expectError(error.Inkling2Rows, L.gateUp(&kern, 0, u));
}

test "inkling2 xpu loop: a message is a group a layer, query kind and row; the states are bounded" {
    const kern = try loaded();
    const c: i64 = mini.hidden;
    var m: k.Message = .{ .rows = 5, .layers = 3, .l0 = 7, .blocks = 2, .states = ptr(2), .last = ptr(4), .qa = ptr(6), .qb = ptr(8), .out = ptr(10), .rinv = ptr(12) };
    try L.message(&kern, 0, m);
    try t.expectEqual(@as(usize, 4), Mock.launches[0].id);
    try t.expectEqual([3]u32{ 12, 5, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(2), i(5 * c), p(4), p(6), p(8), p(10), p(12), i(7), i(2), i(5), i(c) }, Mock.launches[0]);
    m.blocks = 8; // eight blocks and the last pass: nine states
    try L.message(&kern, 0, m);
    m.blocks = 9;
    try t.expectError(error.Inkling2Blocks, L.message(&kern, 0, m));
    m.blocks = 0;
    m.states = null;
    try L.message(&kern, 0, m); // the last pass alone
    m.blocks = 1;
    try t.expectError(error.Inkling2Blocks, L.message(&kern, 0, m));
    m.blocks = 0;
    m.layers = 0;
    try t.expectError(error.Inkling2Rows, L.message(&kern, 0, m));
}
