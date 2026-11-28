//! Inkling 2's XPU glue plan without a GPU: the compiled geometry, the refusals and the recorded launches.
const std = @import("std");
const config = @import("config.zig");
const fixtures = @import("config_test.zig");
const k = @import("xpu_glue.zig");
const t = std.testing;

const mini = k.Geometry.compiled;

fn textOf(a: std.mem.Allocator, json: []const u8) !config.Text {
    var why: config.Why = .{};
    return (try config.parse(a, json, &why)).text;
}

test "inkling2 xpu glue: the geometry is the compiled one, from the config, and nothing else is accepted" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqual(mini, try k.Geometry.fromText(try textOf(a, fixtures.mini)));
    // Mini's tiny (hidden 256, 16 experts) is the second build's
    const tiny = try k.Geometry.fromText(try textOf(a, fixtures.tiny_mini));
    try t.expectEqual(k.Geometry.compiled_tiny, tiny);
    try t.expectEqual(k.Geometry.Variant.tiny, tiny.variant().?);
    try t.expectEqual(k.Geometry.Variant.mini, mini.variant().?);
    try t.expectError(error.Inkling2Geometry, k.Geometry.fromText(try textOf(a, fixtures.real)));
    var text = try textOf(a, fixtures.mini);
    text.eps = 1e-5;
    try t.expectError(error.Inkling2Geometry, k.Geometry.fromText(text));
    var g = k.Geometry.compiled_tiny;
    g.kv_heads = 8; // tiny's width with Mini's key heads: neither build
    try t.expectError(error.Inkling2Geometry, g.check());
    g = mini;
    g.hidden = 256;
    try t.expectError(error.Inkling2Geometry, g.check());
    g = mini;
    g.kv_heads = 4;
    try t.expectError(error.Inkling2Geometry, g.check());
    g = mini;
    g.experts = 129;
    try t.expectError(error.Inkling2Geometry, g.check());
    g = mini;
    g.topk = 17;
    try t.expectError(error.Inkling2Geometry, g.check());
    g = mini;
    g.heads = 25;
    try t.expectError(error.Inkling2Geometry, g.check());
    g = mini;
    g.vocab = 201020;
    try t.expectError(error.Inkling2Geometry, g.check());
    try mini.check();
}

test "inkling2 xpu glue: sizes at Mini's shapes" {
    try t.expectEqual(@as(u32, 9), mini.mixGroups());
    try t.expectEqual(@as(u32, 49), mini.headChunks());
    try t.expectEqual(@as(u32, 3072), mini.queryWidth());
    try t.expectEqual(@as(u32, 1024), mini.kvWidth());
    const s = k.Slices.of(mini, 3);
    try t.expectEqual(@as(usize, 3 * 3072 * 2), s.k);
    try t.expectEqual(@as(usize, 3 * (3072 + 2 * 1024) * 2), s.rel);
    try t.expectEqual(@as(usize, 3 * (2 * 3072 + 2 * 1024 + 384) * 2), s.sink);
    try t.expectEqual(@as(usize, 3 * 8664 * 2), s.end); // a global layer's 8,664 columns a row
    try t.expectEqual(@as(usize, 48 * 4 * 19 * 2304 * 2), mini.logSlotBytes(48));
    try t.expectEqual(@as(usize, (5 * 4 + 1) * 3 * 19 * 2304 * 2), mini.logOffset(5, 1, 3));
    try t.expectEqual(@as(usize, 8), k.max_states - 1);
}

const Arg = union(enum) { ptr: usize, int: i64, float: f32 };
const Launch = struct { id: usize, grid: [3]u32, args: [24]Arg = undefined, n: usize = 0 };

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
        indirect_on = @splat(false);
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

    var indirect_on: [16]bool = @splat(false);

    pub fn indirect(_: *const Context, kern: Kernel) !void {
        indirect_on[kern.id] = true;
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
const G = k.Glue(Mock);

fn loaded() !G.Kernels {
    Mock.reset();
    const ctx: u8 = 0;
    return G.Kernels.load(&ctx, "image", mini);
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

test "inkling2 xpu glue: the loader refuses an empty image or a geometry, names the ten kernels with their group sizes" {
    Mock.reset();
    const ctx: u8 = 0;
    try t.expectError(error.BuiltWithoutKernels, G.Kernels.load(&ctx, "", mini));
    var odd = mini;
    odd.hidden = 512;
    try t.expectError(error.Inkling2Geometry, G.Kernels.load(&ctx, "image", odd));
    var small = try G.Kernels.load(&ctx, "image", k.Geometry.compiled_tiny); // the second build's image
    small.unload();
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
    var kern = try loaded();
    const want = [_][]const u8{ "ink2_embed", "ink2_mix", "ink2_mix_norm", "ink2_conv", "ink2_conv_keep", "ink2_topk", "ink2_softcap", "ink2_top1", "ink2_dense", "ink2_proj" };
    const group = [_]u32{ 256, 256, 256, 128, 128, 16, 256, 16, 96, 128 };
    for (want, group, 0..) |name, g, n| {
        try t.expectEqualStrings(name, Mock.names[n]);
        try t.expectEqual(g, Mock.locals[n][0]);
    }
    for (Mock.indirect_on[1..11], want) |on, name| try t.expectEqual(std.mem.eql(u8, name, "ink2_conv"), on); // the conv alone
    kern.unload();
    try t.expectEqual(@as(usize, 0), Mock.live_kernels);
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
}

test "inkling2 xpu glue: a kernel the module lacks releases what was made" {
    Mock.reset();
    Mock.fail_at = 6;
    const ctx: u8 = 0;
    try t.expectError(error.Invalid, G.Kernels.load(&ctx, "image", mini));
    try t.expectEqual(@as(usize, 0), Mock.live_kernels);
    try t.expectEqual(@as(usize, 0), Mock.live_modules);
}

test "inkling2 xpu glue: embed takes a grid of rows, the row width and eps" {
    const kern = try loaded();
    try G.embed(&kern, 0, 7, ptr(2), ptr(4), ptr(6), ptr(8), 1e-6);
    try t.expectEqual(@as(usize, 1), Mock.launches[0].id);
    try t.expectEqual([3]u32{ 7, 1, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(2), p(4), p(6), p(8), i(2304), .{ .float = 1e-6 } }, Mock.launches[0]);
    try t.expectError(error.Inkling2Rows, G.embed(&kern, 0, 0, ptr(2), ptr(4), ptr(6), ptr(8), 1e-6));
    try t.expectError(error.Inkling2Eps, G.embed(&kern, 0, 7, ptr(2), ptr(4), ptr(6), ptr(8), 1e-5));
    try t.expectEqual(@as(usize, 1), Mock.count); // only the first call launched
}

fn mixOf(rows: u32, blocks: u32) k.Mix {
    return .{ .rows = rows, .blocks = blocks, .states = ptr(0x100), .p16 = ptr(0x200), .query = ptr(0x300), .queries = 3, .h = ptr(0x400), .norm_w = ptr(0x500), .norm_stride = 2304, .out = ptr(0x600), .rinv = ptr(0x700) };
}

test "inkling2 xpu glue: a mix is one group a column slice for few rows, one for many, then the norm" {
    const kern = try loaded();
    Mock.count = 0;
    try G.mix(&kern, 0, mixOf(5, 3));
    try t.expectEqual(@as(usize, 2), Mock.count);
    const m = Mock.launches[0];
    try t.expectEqual(@as(usize, 2), m.id);
    try t.expectEqual([3]u32{ 5, 9, 1 }, m.grid);
    const want = [_]Arg{ p(0x100), i(5 * 2304), p(0x200), p(0), p(0x300), p(0x400), i(3), i(3), i(5), i(2304), i(9), p(0), i(0), i(0), i(8), p(0x500), i(2304) };
    try expectArgs(&want, m);
    const nm = Mock.launches[1];
    try t.expectEqual(@as(usize, 3), nm.id);
    try t.expectEqual([3]u32{ 5, 1, 1 }, nm.grid);
    try expectArgs(&.{ p(0x200), p(0), i(5 * 2304), p(0x400), p(0x500), i(2304), p(0x600), p(0x700), i(3), i(5), i(2304), .{ .float = 1e-6 }, p(0), i(0), i(0), i(8) }, nm);
    Mock.count = 0;
    try G.mix(&kern, 0, mixOf(9, 3));
    try t.expectEqual([3]u32{ 9, 1, 1 }, Mock.launches[0].grid); // 9 rows: no longer few
    try t.expectEqual(Arg{ .int = 1 }, Mock.launches[0].args[10]);
    Mock.count = 0;
    try G.mix(&kern, 0, mixOf(8, 3));
    try t.expectEqual([3]u32{ 8, 9, 1 }, Mock.launches[0].grid); // 8 rows still are
}

test "inkling2 xpu glue: the prefetch asks whole 32-row blocks up to what L2 holds, from the mix and from a norm alone" {
    const kern = try loaded();
    var m = mixOf(4, 2);
    m.next_w = ptr(0x900);
    m.next_rows = 8608;
    Mock.count = 0;
    try G.mix(&kern, 0, m);
    try t.expectEqual([3]u32{ 4, 9 + 8, 1 }, Mock.launches[0].grid);
    try t.expectEqual(Arg{ .int = 1792 }, Mock.launches[0].args[12]); // 8 MiB / 4,608 B = 1,820, in blocks of 32
    try t.expectEqual(Arg{ .int = 8608 }, Mock.launches[0].args[13]);
    try t.expectEqual([3]u32{ 4, 1, 1 }, Mock.launches[1].grid); // the norm after a mix does not prefetch
    m.next_rows = 40; // a short weight: one block of 32
    Mock.count = 0;
    try G.mix(&kern, 0, m);
    try t.expectEqual(Arg{ .int = 32 }, Mock.launches[0].args[12]);
    m.next_rows = 31; // under a block: nothing to ask, no sibling groups
    Mock.count = 0;
    try G.mix(&kern, 0, m);
    try t.expectEqual([3]u32{ 4, 9, 1 }, Mock.launches[0].grid);
    var norm = mixOf(4, 0);
    norm.query = null;
    norm.h = null;
    norm.p16 = null;
    norm.p32 = ptr(0x800);
    norm.next_w = ptr(0x900);
    norm.next_rows = 8608;
    Mock.count = 0;
    try G.mix(&kern, 0, norm);
    try t.expectEqual(@as(usize, 1), Mock.count);
    try t.expectEqual([3]u32{ 4, 9, 1 }, Mock.launches[0].grid); // the norm alone carries the prefetch groups
    try t.expectEqual(Arg{ .ptr = 0x900 }, Mock.launches[0].args[12]);
}

test "inkling2 xpu glue: a mix refuses too many states or queries, no partial, and a buffer that does not fit its mode" {
    const kern = try loaded();
    Mock.count = 0;
    try G.mix(&kern, 0, mixOf(2, 8));
    try t.expectError(error.Inkling2Blocks, G.mix(&kern, 0, mixOf(2, 9)));
    var m = mixOf(2, 2);
    try t.expectError(error.Inkling2Rows, G.mix(&kern, 0, mixOf(0, 2)));
    m.queries = 4;
    try t.expectError(error.Inkling2Queries, G.mix(&kern, 0, m));
    m.queries = 0;
    try t.expectError(error.Inkling2Queries, G.mix(&kern, 0, m));
    m = mixOf(2, 2);
    m.p16 = null;
    try t.expectError(error.Inkling2Partial, G.mix(&kern, 0, m));
    m = mixOf(2, 2);
    m.h = null;
    try t.expectError(error.Inkling2Buffer, G.mix(&kern, 0, m));
    m = mixOf(2, 2);
    m.query = null; // a norm alone reads the partial, it has no h to read
    try t.expectError(error.Inkling2Buffer, G.mix(&kern, 0, m));
    m = mixOf(2, 2);
    m.states = null;
    try t.expectError(error.Inkling2Blocks, G.mix(&kern, 0, m));
    try t.expectEqual(@as(usize, 2), Mock.count); // only the first call launched
}

fn convOf(mode: k.ConvMode, rows: u32) k.Conv {
    return .{ .mode = mode, .width = 2304, .x = ptr(0x10), .w = ptr(0x20), .state = ptr(0x30), .resid = ptr(0x40), .out = ptr(0x50), .eo = ptr(0x60), .ew = ptr(0x70), .segs = ptr(0x80), .n_segs = 3, .max_rows = rows };
}

test "inkling2 xpu glue: a conv launches a group of 32 rows by stream and a tap group, the mlp one with its experts" {
    const kern = try loaded();
    Mock.count = 0;
    var c = convOf(.mlp, 33);
    c.x = null;
    try G.conv(&kern, 0, c);
    const l = Mock.launches[0];
    try t.expectEqual(@as(usize, 4), l.id);
    try t.expectEqual([3]u32{ 18, 3, 2 }, l.grid);
    const z = i(0);
    try expectArgs(&.{ p(0), p(0x20), p(0), p(0x30), p(0x30), p(0), p(0x40), p(0x50), p(0x80), p(0x60), p(0x70), i(8), i(2304), i(2), i(8), i(1), z, z, z, z, z, p(0), z }, l);
    Mock.count = 0;
    try G.conv(&kern, 0, convOf(.attention, 32));
    try t.expectEqual([3]u32{ 18, 3, 1 }, Mock.launches[0].grid);
    try t.expectEqual(Arg{ .int = 1 }, Mock.launches[0].args[13]);
    try t.expectEqual(Arg{ .int = 0 }, Mock.launches[0].args[14]); // only the experts' sum takes K
}

test "inkling2 xpu glue: a conv refuses a log past 16 rows, no stream, and a buffer its mode needs" {
    const kern = try loaded();
    Mock.count = 0;
    var c = convOf(.attention, 16);
    c.log = ptr(0x90);
    try G.conv(&kern, 0, c);
    c.max_rows = 17; // row 17 of the window would be log row 19, the next slot's first
    try t.expectError(error.Inkling2ConvLog, G.conv(&kern, 0, c));
    c.log = null;
    try G.conv(&kern, 0, c);
    c = convOf(.attention, 4);
    c.n_segs = 0;
    try t.expectError(error.Inkling2Conv, G.conv(&kern, 0, c));
    c = convOf(.attention, 4);
    c.resid = null;
    try t.expectError(error.Inkling2Conv, G.conv(&kern, 0, c));
    c = convOf(.kv, 4);
    c.out = null;
    try t.expectError(error.Inkling2Conv, G.conv(&kern, 0, c));
    c = convOf(.mlp, 4);
    c.ew = null;
    try t.expectError(error.Inkling2Conv, G.conv(&kern, 0, c));
    c = convOf(.kv, 4);
    c.x = null;
    try t.expectError(error.Inkling2Conv, G.conv(&kern, 0, c));
    c = convOf(.kv, 4);
    c.width = 3000;
    try t.expectError(error.Inkling2Conv, G.conv(&kern, 0, c));
    try t.expectEqual(@as(usize, 2), Mock.count);
}

fn pairOf(rows: u32) k.ConvPair {
    return .{ .x = .{ ptr(0x1000), ptr(0x1800) }, .w = .{ ptr(0x2000), ptr(0x2400) }, .dyn = .{ ptr(0x3000), ptr(0x3100) }, .state = .{ ptr(0x4000), ptr(0x4600) }, .out = .{ ptr(0x5000), ptr(0x5200) }, .segs = ptr(0x80), .n_segs = 2, .max_rows = rows };
}

test "inkling2 xpu glue: the key and value convs are one launch, the value buffers an element distance from the key ones" {
    const kern = try loaded();
    Mock.count = 0;
    try G.convKV(&kern, 0, pairOf(8));
    const l = Mock.launches[0];
    try t.expectEqual([3]u32{ 8, 4, 1 }, l.grid); // 1,024 / 128 groups, 2 streams x (key, value)
    const z = i(0);
    try expectArgs(&.{ p(0x1000), p(0x2000), p(0x3000), p(0x4000), p(0x4000), p(0), p(0), p(0x5000), p(0x80), p(0), p(0), i(8), i(1024), z, z, i(2), i(0x400), i(0x200), i(0x80), i(0x300), i(0x100), p(0), z }, l);
    var c = pairOf(8);
    c.dyn = .{ null, null }; // a sliding layer's static taps
    Mock.count = 0;
    try G.convKV(&kern, 0, c);
    try t.expectEqual(Arg{ .int = 0 }, Mock.launches[0].args[18]);
    c = pairOf(8);
    c.state[1] = ptr(0x4601);
    try t.expectError(error.Inkling2Pair, G.convKV(&kern, 0, c));
    c = pairOf(8);
    c.x[1] = ptr(0xff0); // before the key buffer: a negative distance a 32-bit argument cannot carry
    try t.expectError(error.Inkling2Pair, G.convKV(&kern, 0, c));
    c = pairOf(8);
    c.out[1] = ptr(0x5000 + (1 << 33)); // 2^32 elements on
    try t.expectError(error.Inkling2Pair, G.convKV(&kern, 0, c));
    c = pairOf(8);
    c.out[1] = ptr(0x5000 + (1 << 33) - 2); // the last distance that fits
    try G.convKV(&kern, 0, c);
    c = pairOf(8);
    c.dyn[1] = null;
    try t.expectError(error.Inkling2Conv, G.convKV(&kern, 0, c));
    c = pairOf(17);
    c.log = .{ ptr(0x9000), ptr(0x9800) };
    try t.expectError(error.Inkling2ConvLog, G.convKV(&kern, 0, c));
    c.max_rows = 16;
    c.log[1] = null;
    try t.expectError(error.Inkling2Conv, G.convKV(&kern, 0, c));
}

test "inkling2 xpu glue: the rewind keeps up to 16 rows of a slot, over every visit and conv" {
    const kern = try loaded();
    Mock.count = 0;
    const st = [4]k.Ptr{ ptr(1), ptr(2), ptr(3), ptr(4) };
    try G.convKeep(&kern, 0, ptr(0x77), st, 2, 4, 48, 16);
    try t.expectEqual(@as(usize, 5), Mock.launches[0].id);
    try t.expectEqual([3]u32{ 18, 192, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(0x77), p(1), p(2), p(3), p(4), i(2), i(4), i(16) }, Mock.launches[0]);
    try t.expectError(error.Inkling2ConvLog, G.convKeep(&kern, 0, ptr(0x77), st, 2, 4, 48, 17));
    try t.expectError(error.Inkling2ConvLog, G.convKeep(&kern, 0, ptr(0x77), st, 4, 4, 48, 3));
}

test "inkling2 xpu glue: the router, the pick, the projections and the head launch with the kernels' arguments" {
    const kern = try loaded();
    Mock.count = 0;
    try G.router(&kern, 0, 17, ptr(1), ptr(2), ptr(3));
    try t.expectEqual(@as(usize, 9), Mock.launches[0].id);
    try t.expectEqual([3]u32{ 128, 3, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(1), p(2), p(3), i(128), i(2304), i(17), i(0), i(1), i(3) }, Mock.launches[0]);
    try G.topk(&kern, 0, 5, ptr(1), ptr(2), ptr(3), ptr(4), 8.0);
    try t.expectEqual([3]u32{ 5, 1, 1 }, Mock.launches[1].grid);
    try expectArgs(&.{ p(1), p(2), p(3), p(4), i(128), i(8), .{ .float = 8.0 } }, Mock.launches[1]);
    const w: k.Weight = .{ .w = ptr(0xa), .tiles = ptr(0xb), .n_tiles = 541 };
    try G.project(&kern, 0, w, .{ ptr(1), ptr(2), ptr(3) }, ptr(4), 2304, 32);
    try t.expectEqual(@as(usize, 10), Mock.launches[2].id);
    try t.expectEqual([3]u32{ 541, 1, 1 }, Mock.launches[2].grid);
    try expectArgs(&.{ p(0xa), p(0xb), p(1), p(2), p(3), p(4), i(0), i(541), i(2304), i(32) }, Mock.launches[2]);
    // a prompt's rows are the nGEN kernel's, not this one's
    try t.expectError(error.Inkling2ProjRows, G.project(&kern, 0, w, .{ ptr(1), ptr(2), ptr(3) }, ptr(4), 2304, 33));
    try t.expectError(error.Inkling2ProjShape, G.project(&kern, 0, w, .{ ptr(1), ptr(2), ptr(3) }, ptr(4), 2300, 4));
    try t.expectEqual(@as(usize, 3), Mock.count);
}

test "inkling2 xpu glue: the head runs the projection in groups of 32 rows, then the cap and the pick" {
    const kern = try loaded();
    const h: k.Head = .{ .rows = 40, .x = ptr(0x10000), .w = .{ .w = ptr(0xa), .tiles = ptr(0xb), .n_tiles = 12564 }, .logits = ptr(0x100000), .capped = ptr(0x200000), .best = ptr(0x300), .best_id = ptr(0x400), .top_v = ptr(0x500), .top_id = ptr(0x600) };
    Mock.count = 0;
    try G.head(&kern, 0, h, 30.0);
    try t.expectEqual(@as(usize, 4), Mock.count);
    const x1 = 0x10000 + 32 * 2304 * 2;
    try t.expectEqual([3]u32{ 12564, 1, 1 }, Mock.launches[0].grid);
    try expectArgs(&.{ p(0xa), p(0xb), p(0x10000), p(0x10000), p(0x10000), p(0x100000), i(0), i(12564), i(2304), i(32) }, Mock.launches[0]);
    try expectArgs(&.{ p(0xa), p(0xb), p(x1), p(x1), p(x1), p(0x100000 + 32 * 201024 * 2), i(0), i(12564), i(2304), i(8) }, Mock.launches[1]);
    try t.expectEqual([3]u32{ 49, 40, 1 }, Mock.launches[2].grid);
    try expectArgs(&.{ p(0x100000), i(201024), p(0x200000), i(200058), i(200058), .{ .float = 30.0 }, p(0x300), p(0x400), i(49) }, Mock.launches[2]);
    try t.expectEqual([3]u32{ 40, 1, 1 }, Mock.launches[3].grid);
    try expectArgs(&.{ p(0x300), p(0x400), i(49), p(0x500), p(0x600) }, Mock.launches[3]);
    var bad = h;
    bad.rows = 65;
    try t.expectError(error.Inkling2Rows, G.head(&kern, 0, bad, 30.0));
    bad = h;
    bad.w.n_tiles = 12563;
    try t.expectError(error.Inkling2ProjShape, G.head(&kern, 0, bad, 30.0));
    bad = h;
    bad.rows = 32; // a full group is one launch
    Mock.count = 0;
    try G.head(&kern, 0, bad, 30.0);
    try t.expectEqual(@as(usize, 3), Mock.count);
}
