//! Inkling 2's XPU DSpark plan without a GPU: the geometry from the config, sizes, launch order and recorded launches.
const std = @import("std");
const config = @import("config.zig");
const fixtures = @import("config_test.zig");
const k = @import("xpu_dspark.zig");
const t = std.testing;

fn parse(a: std.mem.Allocator, json: []const u8) !config.Config {
    var why: config.Why = .{};
    return config.parse(a, json, &why);
}

test "inkling2 xpu dspark: the geometry is the config's draft head, and what the kernels are not built for is refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try parse(a, fixtures.mini);
    const g = try k.Geometry.fromConfig(&c);
    try t.expectEqual(@as(u32, 2304), g.hidden);
    try t.expectEqual(@as(u32, 3), g.layers);
    try t.expectEqual(@as(u32, 256), g.rank);
    try t.expectEqual(@as(u32, 1024), g.window);
    try t.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, g.tap_ids[0..g.tap_count]);
    try t.expectEqualSlices(bool, &.{ true, false, true }, g.local[0..3]); // the middle layer is global
    try t.expectEqual(@as(u32, 49), g.chunks()); // 200058 real tokens in chunks of 4096
    var bad = c;
    bad.mtp.?.rank = 128;
    try t.expectError(error.Inkling2Drafter, k.Geometry.fromConfig(&bad));
    bad = c;
    bad.mtp.?.block = 16;
    try t.expectError(error.Inkling2Drafter, k.Geometry.fromConfig(&bad));
    bad = c;
    bad.mtp.?.taps[3] = 47; // the last tap must be the final norm (visit 48)
    try t.expectError(error.Inkling2Drafter, k.Geometry.fromConfig(&bad));
    bad = c;
    bad.mtp = null;
    try t.expectError(error.Inkling2Drafter, k.Geometry.fromConfig(&bad));
    // the tiny checkpoints are other widths: not served by this build
    var tiny = try parse(a, fixtures.tiny);
    try t.expectError(error.Inkling2Drafter, k.Geometry.fromConfig(&tiny));
    var tm = try parse(a, fixtures.tiny_mini);
    try t.expectError(error.Inkling2Drafter, k.Geometry.fromConfig(&tm));
}

test "inkling2 xpu dspark: the taps sit before a block's last visit and the window keeps 1024 context keys" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try parse(arena.allocator(), fixtures.mini);
    const g = try k.Geometry.fromConfig(&c);
    // OPEN-1's structure: a tap at visit i is the state before visit i; i = block - 1 mod block is never a block start
    for (g.tap_ids[0..3]) |v| try t.expectEqual(c.text.block - 1, v % c.text.block);
    try t.expectEqual(c.text.visitCount(), g.tap_ids[3]);
    // OPEN-3: a local block at p reads min(p, 1024) context keys, then its 8 own: 1024 and not 1025
    for ([_]u32{ 1022, 1023, 1024, 1025, 1026, 5000 }) |pos| {
        try t.expectEqual(@min(pos, 1024), pos - g.lowKey(0, pos));
        try t.expectEqual(pos, pos - g.lowKey(1, pos));
        try t.expect(pos - g.lowKey(0, pos) + 8 <= g.localRing());
    }
}

test "inkling2 xpu dspark: rings, splits and bytes follow the geometry and the context" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try parse(arena.allocator(), fixtures.mini);
    const g = try k.Geometry.fromConfig(&c);
    try t.expectEqual(@as(u32, 1088), g.localRing());
    try t.expectEqual(@as(u32, 1088), g.ring(0, 8192));
    try t.expectEqual(@as(u32, 8192), g.ring(1, 8192));
    try t.expectEqual(@as(u32, 8192), g.ring(1, 8191)); // a multiple of 64
    try t.expectEqual(@as(u32, 34), k.Geometry.splits(8192)); // (8192 + 8) / 256 rounded up, and one more
    // a slot: f_rnn, the window's four taps, and K and V of the three layers' rings
    const kv = struct {
        fn of(ring: u64) u64 {
            return 2 * 8 * ring * 128 * 2;
        }
    }.of;
    try t.expectEqual(2304 * 2 + 4 * 64 * 2304 * 2 + kv(1088) + kv(8192) + kv(1088), g.slotBytes(8192));
    try t.expectEqual(@as(u64, 8 * 34 * 8 * 3 * (128 * 4 + 8)), k.Geometry.contextBytes(8192));
    // a prompt chunk keeps what a local ring can still be read for; a global layer keeps everything
    try t.expectEqual(@as(u32, 0), g.keepFrom(0, 1056));
    try t.expectEqual(@as(u32, 944), g.keepFrom(0, 2000));
    try t.expectEqual(@as(u32, 0), g.keepFrom(1, 2000));
    try t.expectEqual(@as(u32, 0), g.lowKey(0, 1024));
    try t.expectEqual(@as(u32, 976), g.lowKey(0, 2000));
    try t.expectEqual(@as(u32, 0), g.lowKey(1, 2000));
}

test "inkling2 xpu dspark: the launch order of an absorb and of a draft of seven" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try parse(arena.allocator(), fixtures.mini);
    const g = try k.Geometry.fromConfig(&c);
    var out: [128]k.Launch = undefined;
    const n = k.absorbPlan(g, &out);
    try t.expectEqual(@as(usize, 9), n);
    try t.expectEqualSlices(k.Launch, &.{ .mix, .gemm, .prep, .mix, .gemm, .prep, .mix, .gemm, .prep }, out[0..n]);
    const d = k.draftPlan(g, k.gamma, &out);
    // embed, three layers of ten, the final norm and the head, seven steps of six
    try t.expectEqual(@as(usize, 1 + 30 + 2 + 42), d);
    try t.expectEqual(k.Launch.embed, out[0]);
    try t.expectEqualSlices(k.Launch, &.{ .addnorm, .gemm, .prep, .attn, .merge, .gemm, .addnorm, .gemm, .silu, .gemm }, out[1..11]);
    try t.expectEqualSlices(k.Launch, &.{ .addnorm, .gemm, .rnn_in, .gemm, .gates, .gemm, .step_a, .step_b }, out[31..39]);
    try t.expectEqual(@as(usize, 1 + 30 + 2), k.draftPlan(g, 0, &out));
}

const Arg = union(enum) { ptr: usize, int: i64, float: f32 };
const Launch = struct { id: usize, grid: [3]u32, args: [16]Arg = undefined, n: usize = 0 };

/// A device that records what it is asked: kernels are numbered in creation order.
const Mock = struct {
    pub const Context = u8;
    pub const Module = struct { live: bool };
    pub const Kernel = struct { id: usize };
    pub const Stream = u8;
    var names: [16][]const u8 = undefined;
    var locals: [16][3]u32 = undefined;
    var made: usize = 0;
    var live_kernels: usize = 0;
    var live_modules: usize = 0;
    var fail_at: usize = 99;
    var launches: [16]Launch = undefined;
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
                .float => .{ .float = v },
                else => @compileError("argument type"),
            };
            l.n += 1;
        }
        launches[count] = l;
        count += 1;
    }
};
const D = k.Dspark(Mock);

fn geometry() !k.Geometry {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try parse(arena.allocator(), fixtures.mini);
    return k.Geometry.fromConfig(&c);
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

fn loaded() !D.Kernels {
    Mock.reset();
    const ctx: u8 = 0;
    return D.Kernels.load(&ctx, "image", try geometry());
}

test "inkling2 xpu dspark: the loader names the eleven kernels with their group sizes and releases on a failure" {
    Mock.reset();
    const ctx: u8 = 0;
    try t.expectError(error.BuiltWithoutKernels, D.Kernels.load(&ctx, "", try geometry()));
    var kern = try loaded();
    const want = [_][]const u8{ "dsp_mix", "dsp_addnorm", "dsp_embed", "dsp_prep", "dsp_attn", "dsp_merge", "dsp_silu", "dsp_rnn_in", "dsp_gates", "dsp_step_a", "dsp_step_b" };
    const group = [_]u32{ 256, 256, 256, 64, 128, 128, 256, 256, 256, 256, 16 };
    for (want, group, 0..) |name, g, n| {
        try t.expectEqualStrings(name, Mock.names[n]);
        try t.expectEqual(g, Mock.locals[n][0]);
    }
    kern.unload();
    try t.expectEqual(@as(usize, 0), Mock.live_kernels);
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
    Mock.reset();
    Mock.fail_at = 6;
    try t.expectError(error.Invalid, D.Kernels.load(&ctx, "image", try geometry()));
    try t.expectEqual(@as(usize, 0), Mock.live_kernels);
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
}

test "inkling2 xpu dspark: a row a group for the norms, a head a group for prep, a key chunk a group for attention" {
    const kern = try loaded();
    try D.mix(&kern, 0, .{ .rows = 5, .taps = ptr(2), .tap_stride = 16, .alpha = ptr(4), .w = ptr(6), .out = ptr(8) });
    try t.expectEqual([3]u32{ 5, 1, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(2), i(16), p(4), p(6), p(8), .{ .float = 1e-6 } }, Mock.launches[0]);
    try D.addnorm(&kern, 0, .{ .rows = 8, .x = ptr(2), .resid = ptr(4), .w = ptr(6), .out = ptr(8), .add = true });
    try expectArgs(&.{ p(2), p(4), p(6), p(8), i(1), .{ .float = 1e-6 } }, Mock.launches[1]);
    try D.prep(&kern, 0, .{ .rows = 8, .nq = 24, .q = ptr(2), .k = ptr(4), .v = ptr(6), .qw = ptr(8), .kw = ptr(10), .q_out = ptr(12), .kc = ptr(14), .vc = ptr(16), .pos0 = 100, .ring = 1088, .keep_from = 0 });
    try t.expectEqual([3]u32{ 8, 40, 1 }, Mock.launches[2].grid); // 24 query heads, 8 key heads, 8 value heads
    try D.prep(&kern, 0, .{ .rows = 32, .nq = 0, .q = ptr(2), .k = ptr(4), .v = ptr(6), .qw = ptr(8), .kw = ptr(10), .q_out = ptr(12), .kc = ptr(14), .vc = ptr(16), .pos0 = 0, .ring = 8192, .keep_from = 0 });
    try t.expectEqual([3]u32{ 32, 16, 1 }, Mock.launches[3].grid); // a context pass: K and V only
    try D.attn(&kern, 0, .{ .q = ptr(2), .kc = ptr(4), .vc = ptr(6), .ring = 1088, .lo = 76, .hi = 108, .po = ptr(8), .pml = ptr(10) });
    try t.expectEqual([3]u32{ 8, 1, 1 }, Mock.launches[4].grid);
    try D.attn(&kern, 0, .{ .q = ptr(2), .kc = ptr(4), .vc = ptr(6), .ring = 8192, .lo = 0, .hi = 1033, .po = ptr(8), .pml = ptr(10) });
    try t.expectEqual([3]u32{ 8, 5, 1 }, Mock.launches[5].grid);
    try expectArgs(&.{ p(2), p(4), p(6), i(8192), i(0), i(1033), i(5), p(8), p(10) }, Mock.launches[5]);
    try D.merge(&kern, 0, ptr(2), ptr(4), 5, ptr(6));
    try t.expectEqual([3]u32{ 192, 1, 1 }, Mock.launches[6].grid);
    try D.silu(&kern, 0, ptr(2), ptr(4), ptr(6), 8 * 9216);
    try t.expectEqual([3]u32{ 288, 1, 1 }, Mock.launches[7].grid);
    try t.expectError(error.Inkling2Rows, D.mix(&kern, 0, .{ .rows = 0, .taps = null, .tap_stride = 0, .alpha = null, .w = null, .out = null }));
    try t.expectError(error.Inkling2Keys, D.attn(&kern, 0, .{ .q = null, .kc = null, .vc = null, .ring = 1088, .lo = 10, .hi = 10, .po = null, .pml = null }));
    try t.expectError(error.Inkling2Rows, D.prep(&kern, 0, .{ .rows = 8, .nq = 25, .q = null, .k = null, .v = null, .qw = null, .kw = null, .q_out = null, .kc = null, .vc = null, .pos0 = 0, .ring = 8, .keep_from = 0 }));
}

test "inkling2 xpu dspark: a draft step is two launches over the vocabulary's chunks" {
    const kern = try loaded();
    Mock.count = 0;
    try D.step(&kern, 0, .{ .base = ptr(2), .fold = ptr(4), .fold_b = ptr(6), .pv = ptr(8), .pid = ptr(10), .ps = ptr(12), .tok = ptr(14), .conf = ptr(16) });
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([3]u32{ 49, 1, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(8), p(10), p(12), i(49), p(14), p(16) }, Mock.launches[1]);
    try D.embed(&kern, 0, .{ .tok = ptr(2), .table = ptr(4), .norm = ptr(6), .mask = ptr(8), .out = ptr(10) });
    try t.expectEqual([3]u32{ 8, 1, 1 }, Mock.launches[2].grid);
}
