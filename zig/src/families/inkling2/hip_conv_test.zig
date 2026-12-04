//! Inkling 2's HIP conv, rewind and router launches without a GPU: geometry, grids, arguments and refusals.
const std = @import("std");
const hip = @import("hip");
const config = @import("inkling2_family").config;
const k = @import("hip_conv.zig");
const t = std.testing;

const Mock = struct {
    /// The byte size of each argument of the next launches, in order.
    var sizes: []const usize = &.{};
    var grids: [16][3]u32 = undefined;
    var blocks: [16]u32 = undefined;
    var which: [16]usize = undefined;
    var args: [16][8][2 * @sizeOf(k.Site)]u8 = undefined;
    var count: usize = 0;
    fn launch(f: hip.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        const p = params.?;
        grids[count] = .{ gx, gy, gz };
        blocks[count] = bx;
        which[count] = @intFromPtr(f);
        for (&args[count]) |*a| a.* = @splat(0);
        for (sizes, 0..) |n, i| {
            const at: [*]const u8 = @ptrCast(p[i].?);
            @memcpy(args[count][i][0..n], at[0..n]);
        }
        count += 1;
        return 0;
    }

    fn int(launch_at: usize, arg: usize) u64 {
        return std.mem.readInt(u64, args[launch_at][arg][0..8], .little);
    }

    fn sites(launch_at: usize) [2]k.Site {
        return std.mem.bytesToValue([2]k.Site, args[launch_at][0][0 .. 2 * @sizeOf(k.Site)]);
    }
};

const conv_args = [_]usize{ 2 * @sizeOf(k.Site), 4, 4 };
const rewind_args = [_]usize{ 8, 8, 8, 4 };
const route_args = [_]usize{ 8, 8, 8, 8, 4, 4, 4, 4 };

fn mocked(r: *hip.Runtime, sizes: []const usize) k.Kernels {
    r.api.hipModuleLaunchKernel = Mock.launch;
    Mock.count = 0;
    Mock.sizes = sizes;
    var kern: k.Kernels = undefined;
    kern.mod = .{ .r = r, .handle = null };
    for (&kern.fns, 0..) |*f, i| f.* = .{ .r = r, .handle = @ptrFromInt(10 + i) };
    return kern;
}

fn stream(r: *const hip.Runtime) hip.Stream {
    return .{ .r = r, .handle = @ptrFromInt(32) };
}

fn parsed(comptime path: []const u8) !config.Text {
    var why: config.Why = .{};
    return (try config.parse(t.allocator, @embedFile(path), &why)).text;
}

fn has(why: *const config.Why, part: []const u8) !void {
    if (std.mem.indexOf(u8, why.text(), part) == null) {
        std.debug.print("\"{s}\" is not in \"{s}\"\n", .{ part, why.text() });
        return error.TestExpectedEqual;
    }
}

test "inkling2 conv hip: Mini's config gives k and v convs of 1,024 channels, 8 key heads, hidden 2,304 and 128 experts, top 8" {
    const text = try parsed("fixtures/mini_config.json");
    var why: config.Why = .{};
    const want: k.Geometry = .{ .hidden = 2304, .local_kv = 1024, .global_kv = 1024, .global_heads = 8, .experts = 128, .topk = 8, .scale = 8, .visits = 48 };
    try t.expectEqual(want, try k.geometry(&text, &why));
}

test "inkling2 conv hip: tiny-inkling2-mini's config gives k and v convs of 256 channels, 2 key heads, hidden 256 and 16 experts, top 4" {
    const text = try parsed("fixtures/tiny_mini_config.json");
    var why: config.Why = .{};
    const want: k.Geometry = .{ .hidden = 256, .local_kv = 256, .global_kv = 256, .global_heads = 2, .experts = 16, .topk = 4, .scale = 8, .visits = 30 };
    try t.expectEqual(want, try k.geometry(&text, &why));
}

test "inkling2 conv hip: the convs follow the sliding and the global layers' own key heads" {
    var text = try parsed("fixtures/tiny_mini_config.json");
    text.local = .{ .q = 4, .kv = 1, .dim = 128 };
    text.global = .{ .q = 4, .kv = 4, .dim = 128 };
    var why: config.Why = .{};
    const g = try k.geometry(&text, &why);
    try t.expectEqual(@as(u32, 128), g.kv(false));
    try t.expectEqual(@as(u32, 512), g.kv(true));
    try t.expectEqual(@as(u32, 4), g.global_heads);
}

test "inkling2 conv hip: more than 512 experts are refused by name, naming the field, its value and the bound" {
    var text = try parsed("fixtures/mini_config.json");
    text.experts = 513;
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedRouterExperts, k.geometry(&text, &why));
    try has(&why, "n_routed_experts 513 ");
    try has(&why, "past 512");
    text.experts = 512; // one wave takes 16 experts a lane
    why = .{};
    try t.expectEqual(@as(u32, 512), (try k.geometry(&text, &why)).experts);
}

test "inkling2 conv hip: more than 16 picks a token are refused by name, naming the field, its value and the bound" {
    var text = try parsed("fixtures/mini_config.json");
    text.topk = 17;
    var why: config.Why = .{};
    try t.expectError(error.UnsupportedRouterTopk, k.geometry(&text, &why));
    try has(&why, "num_experts_per_tok 17 ");
    try has(&why, "past 16");
    text.topk = 16;
    why = .{};
    try t.expectEqual(@as(u32, 16), (try k.geometry(&text, &why)).topk);
}

test "inkling2 conv hip: config.zig already refuses a conv of other than 4 taps and more picks than experts, by name" {
    const base = @embedFile("fixtures/tiny_mini_config.json");
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"sconv_kernel_size\": 4", "\"sconv_kernel_size\": 3", "sconv_kernel_size must be 4: the checkpoint's published short convolutions" },
        .{ "\"num_experts_per_tok\": 4", "\"num_experts_per_tok\": 17", "num_experts_per_tok 17 is past n_routed_experts 16" },
    };
    for (cases) |c| {
        const at = std.mem.indexOf(u8, base, c[0]).?;
        const json = try std.mem.concat(t.allocator, u8, &.{ base[0..at], c[1], base[at + c[0].len ..] });
        defer t.allocator.free(json);
        var why: config.Why = .{};
        try t.expect(std.meta.isError(config.parse(t.allocator, json, &why)));
        try t.expectEqualStrings(c[2], why.text());
    }
}

/// Mini's sliding layer's k and v sites: x, state, weights and out apart, no record.
fn kvSites() [2]k.Site {
    return .{
        .{ .x = 0x1000000, .state = 0x2000000, .w = 0x3000000, .out = 0x4000000, .c = 1024, .mode = @backingInt(k.Mode.y) },
        .{ .x = 0x5000000, .state = 0x6000000, .w = 0x7000000, .out = 0x8000000, .c = 1024, .mode = @backingInt(k.Mode.y) },
    };
}

test "inkling2 conv hip: a conv launches a channel a thread, a site a grid line and 32 rows a block, its sites passed whole" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &conv_args);
    const s = stream(&r);
    const kv = kvSites();
    try k.conv(&kern, s, &kv, 1);
    try k.conv(&kern, s, &kv, k.max_rows);
    const attn = [_]k.Site{.{ .x = 0x10000, .state = 0x20000, .w = 0x30000, .base = 0x40000, .resid = 0x90000, .c = 2304, .mode = @backingInt(k.Mode.t) }};
    try k.conv(&kern, s, &attn, 33);
    const mlp = [_]k.Site{.{ .x = 0x10000, .state = 0x20000, .w = 0x30000, .resid = 0x90000, .out = 0x40000, .hist = 0xa0000, .c = 257, .mode = @backingInt(k.Mode.p) }};
    try k.conv(&kern, s, &mlp, 16);
    try t.expectEqual(@as(usize, 4), Mock.count);
    try t.expectEqual([3]u32{ 4, 2, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 4, 2, 64 }, Mock.grids[1]);
    try t.expectEqual([3]u32{ 9, 1, 2 }, Mock.grids[2]);
    try t.expectEqual([3]u32{ 2, 1, 1 }, Mock.grids[3]);
    for (Mock.blocks[0..4]) |b| try t.expectEqual(@as(u32, k.threads), b);
    try t.expectEqual(kv, Mock.sites(0));
    try t.expectEqual(@as(u64, 2), Mock.int(0, 1));
    try t.expectEqual(@as(u64, 1), Mock.int(0, 2));
    try t.expectEqual(@as(u64, 2048), Mock.int(1, 2));
    const one = Mock.sites(2);
    try t.expectEqual(attn[0], one[0]);
    try t.expectEqual(std.mem.zeroes(k.Site), one[1]); // the unused site is zero
    try t.expectEqual(@as(u64, 1), Mock.int(2, 1));
    try t.expectEqual(@as(u64, 33), Mock.int(2, 2));
    try t.expectEqual(mlp[0], Mock.sites(3)[0]);
}

test "inkling2 conv hip: a global layer's k and v convs take their taps' heads, a whole number of channels each" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &conv_args);
    const s = stream(&r);
    var kv = kvSites();
    for (&kv, [_]u64{ 0xb0000, 0xc0000 }) |*x, d| {
        x.dyn = d;
        x.heads = 8;
    }
    try k.conv(&kern, s, &kv, 16);
    kv[0].heads = 7; // 1,024 channels are not a whole number a head
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &kv, 16));
    kv[0].heads = 0;
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &kv, 16));
    try t.expectEqual(@as(usize, 1), Mock.count);
    try t.expectEqual(@as(u32, 8), Mock.sites(0)[1].heads);
}

test "inkling2 conv hip: each control launches its own kernel: the conv's 0 to 8, the rewind's 9 and 10, the router's 11 to 17" {
    var r: hip.Runtime = undefined;
    var kern = mocked(&r, &conv_args);
    const s = stream(&r);
    const kv = kvSites();
    for (std.enums.values(k.Plant)) |p| try k.convAs(&kern, s, p, &kv, 3);
    try t.expectEqual(@as(usize, 9), Mock.count);
    for (Mock.which[0..9], 0..) |f, i| try t.expectEqual(10 + i, f);
    kern = mocked(&r, &rewind_args);
    const rw: k.Rewind = .{ .sites = 0x10000, .n_sites = 192, .widest = 2304, .backup = 0x20000, .hist = 0x30000, .kept = 3 };
    for (std.enums.values(k.RewindPlant)) |p| try k.rewindAs(&kern, s, p, rw);
    try t.expectEqual(@as(usize, 2), Mock.count);
    for (Mock.which[0..2], 9..) |f, i| try t.expectEqual(10 + i, f);
    kern = mocked(&r, &route_args);
    const ro: k.Route = .{ .scores = 0x10000, .bias = 0x20000, .ids = 0x30000, .weights = 0x40000, .rows = 1, .experts = 128, .topk = 8, .scale = 8 };
    for (std.enums.values(k.RoutePlant)) |p| try k.routeAs(&kern, s, p, ro);
    try t.expectEqual(@as(usize, 7), Mock.count);
    for (Mock.which[0..7], 11..) |f, i| try t.expectEqual(10 + i, f);
}

test "inkling2 conv hip: a conv with no sites or more than two, no rows or more than 2,048, or a site of no channels is refused by shape" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &conv_args);
    const s = stream(&r);
    const kv = kvSites();
    const three = [_]k.Site{ kv[0], kv[1], kv[0] };
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, kv[0..0], 1));
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &three, 1));
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &kv, 0));
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &kv, k.max_rows + 1));
    var bad = kv;
    bad[1].c = 0;
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &bad, 1));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 conv hip: a site without x, state, weights or what its mode writes, or of a mode past p, is refused by shape" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &conv_args);
    const s = stream(&r);
    const y: k.Site = .{ .x = 0x10000, .state = 0x20000, .w = 0x30000, .out = 0x40000, .c = 256, .mode = @backingInt(k.Mode.y) };
    const tt: k.Site = .{ .x = 0x10000, .state = 0x20000, .w = 0x30000, .resid = 0x50000, .c = 256, .mode = @backingInt(k.Mode.t) };
    const p: k.Site = .{ .x = 0x10000, .state = 0x20000, .w = 0x30000, .resid = 0x50000, .out = 0x40000, .c = 256, .mode = @backingInt(k.Mode.p) };
    var bad: [9]k.Site = .{ y, y, y, y, tt, p, p, y, y };
    bad[0].x = 0;
    bad[1].state = 0;
    bad[2].w = 0;
    bad[3].out = 0; // mode y writes out
    bad[4].resid = 0; // mode t writes t
    bad[5].resid = 0; // mode p reads t
    bad[6].out = 0; // and writes out
    bad[7].mode = 3;
    bad[8].c = std.math.maxInt(u32);
    for (bad) |x| try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &.{x}, 1));
    try t.expectEqual(@as(usize, 0), Mock.count);
    for ([_]k.Site{ y, tt, p }) |x| try k.conv(&kern, s, &.{x}, 1); // a boundary's mode t has no base
    try t.expectEqual(@as(usize, 3), Mock.count);
    var aliased = y;
    aliased.out = aliased.x;
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &.{aliased}, k.block_rows + 1));
    var partial = y;
    partial.out = partial.x + 2 * y.c; // overlaps [x, x + 2*rows*c)
    try t.expectError(error.Inkling2ConvShape, k.conv(&kern, s, &.{partial}, k.block_rows + 1));
    try k.conv(&kern, s, &.{aliased}, k.block_rows); // single z-block allows in-place
    try t.expectEqual(@as(usize, 4), Mock.count);
}

test "inkling2 conv hip: a site's bf16 base off 2 bytes, or an f32 base off 4, is refused" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &conv_args);
    const s = stream(&r);
    const all: k.Site = .{ .x = 0x10000, .state = 0x20000, .w = 0x30000, .dyn = 0x60000, .base = 0x70000, .resid = 0x50000, .out = 0x40000, .hist = 0x80000, .c = 256, .heads = 2, .mode = @backingInt(k.Mode.p) };
    const fields = [_][]const u8{ "x", "w", "dyn", "base", "out", "state", "resid", "hist" };
    const offs = [_]u64{ 1, 1, 1, 1, 1, 2, 2, 2 };
    inline for (fields, offs) |name, off| {
        var x = all;
        @field(x, name) += off;
        try t.expectError(error.Inkling2ConvAlign, k.conv(&kern, s, &.{x}, 1));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
    var ok = all;
    ok.x += 2;
    ok.state += 4;
    try k.conv(&kern, s, &.{ok}, 1);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 conv hip: a rewind launches a channel a thread and a site a grid line over the widest site" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &rewind_args);
    const s = stream(&r);
    try k.rewind(&kern, s, .{ .sites = 0x10000, .n_sites = 192, .widest = 2304, .backup = 0x20000, .hist = 0x30000, .kept = 0 });
    try k.rewind(&kern, s, .{ .sites = 0x10000, .n_sites = 120, .widest = 256, .backup = 0x20000, .hist = 0x30000, .kept = k.max_window });
    try t.expectEqual(@as(usize, 2), Mock.count);
    try t.expectEqual([3]u32{ 9, 192, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 1, 120, 1 }, Mock.grids[1]);
    for (Mock.blocks[0..2]) |b| try t.expectEqual(@as(u32, k.threads), b);
    for ([_]u64{ 0x10000, 0x20000, 0x30000, 0 }, 0..) |v, i| try t.expectEqual(v, Mock.int(0, i));
    try t.expectEqual(@as(u64, 16), Mock.int(1, 3));
}

test "inkling2 conv hip: a rewind of no sites, no channels or past the 16-row window is refused by shape, and off its bases by alignment" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &rewind_args);
    const s = stream(&r);
    const rw: k.Rewind = .{ .sites = 0x10000, .n_sites = 192, .widest = 2304, .backup = 0x20000, .hist = 0x30000, .kept = 3 };
    var bad = [_]k.Rewind{ rw, rw, rw };
    bad[0].n_sites = 0;
    bad[1].widest = 0;
    bad[2].kept = k.max_window + 1;
    for (bad) |x| try t.expectError(error.Inkling2ConvShape, k.rewind(&kern, s, x));
    var off = [_]k.Rewind{ rw, rw, rw };
    off[0].sites += 4; // its entries hold 8-byte pointers
    off[1].backup += 2;
    off[2].hist += 2;
    for (off) |x| try t.expectError(error.Inkling2ConvAlign, k.rewind(&kern, s, x));
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 conv hip: a route launches eight rows a block of 256, a wave a row, with its experts, picks and scale" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &route_args);
    const s = stream(&r);
    const ro: k.Route = .{ .scores = 0x10000, .bias = 0x20000, .ids = 0x30000, .weights = 0x40000, .rows = 1, .experts = 128, .topk = 8, .scale = 8 };
    try k.route(&kern, s, ro);
    var big = ro;
    big.rows = k.max_rows;
    big.experts = 16;
    big.topk = 4;
    try k.route(&kern, s, big);
    big.rows = 9;
    try k.route(&kern, s, big);
    try t.expectEqual(@as(usize, 3), Mock.count);
    try t.expectEqual([3]u32{ 1, 1, 1 }, Mock.grids[0]);
    try t.expectEqual([3]u32{ 256, 1, 1 }, Mock.grids[1]);
    try t.expectEqual([3]u32{ 2, 1, 1 }, Mock.grids[2]);
    for (Mock.blocks[0..3]) |b| try t.expectEqual(@as(u32, k.route_threads), b);
    for ([_]u64{ 0x10000, 0x20000, 0x30000, 0x40000, 1, 128, 8, @as(u32, @bitCast(@as(f32, 8))) }, 0..) |v, i| try t.expectEqual(v, Mock.int(0, i));
    try t.expectEqual(@as(u64, 2048), Mock.int(1, 4));
    try t.expectEqual(@as(u64, 4), Mock.int(1, 6));
}

test "inkling2 conv hip: a route of no experts or past 512 is refused by name at launch" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &route_args);
    const s = stream(&r);
    const ro: k.Route = .{ .scores = 0x10000, .bias = 0x20000, .ids = 0x30000, .weights = 0x40000, .rows = 1, .experts = 128, .topk = 8, .scale = 8 };
    for ([_]u32{ 0, k.max_experts + 1 }) |e| {
        var x = ro;
        x.experts = e;
        try t.expectError(error.UnsupportedRouterExperts, k.route(&kern, s, x));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 conv hip: a route of no picks, past 16 or past its experts is refused by name at launch" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &route_args);
    const s = stream(&r);
    const ro: k.Route = .{ .scores = 0x10000, .bias = 0x20000, .ids = 0x30000, .weights = 0x40000, .rows = 1, .experts = 16, .topk = 4, .scale = 8 };
    for ([_]u32{ 0, 17 }) |top| {
        var x = ro;
        x.topk = top;
        x.experts = 128;
        try t.expectError(error.UnsupportedRouterTopk, k.route(&kern, s, x));
    }
    var x = ro;
    x.experts = 3; // fewer experts than picks
    try t.expectError(error.UnsupportedRouterTopk, k.route(&kern, s, x));
    try t.expectEqual(@as(usize, 0), Mock.count);
    x.experts = 4;
    try k.route(&kern, s, x);
    try t.expectEqual(@as(usize, 1), Mock.count);
}

test "inkling2 conv hip: a route of no rows or more than 2,048 is refused by shape, and a base off 4 bytes by alignment" {
    var r: hip.Runtime = undefined;
    const kern = mocked(&r, &route_args);
    const s = stream(&r);
    const ro: k.Route = .{ .scores = 0x10000, .bias = 0x20000, .ids = 0x30000, .weights = 0x40000, .rows = 1, .experts = 128, .topk = 8, .scale = 8 };
    for ([_]u32{ 0, k.max_rows + 1 }) |rows| {
        var x = ro;
        x.rows = rows;
        try t.expectError(error.Inkling2ConvShape, k.route(&kern, s, x));
    }
    inline for ([_][]const u8{ "scores", "bias", "ids", "weights" }) |name| {
        var x = ro;
        @field(x, name) += 2;
        try t.expectError(error.Inkling2ConvAlign, k.route(&kern, s, x));
    }
    try t.expectEqual(@as(usize, 0), Mock.count);
}

test "inkling2 conv hip: its kernel group is appended after the logits', so every group before it keeps its index" {
    const before = [_][]const u8{ "ops", "act", "attention", "gated_delta", "prefill", "decode", "plan", "affine_tiles", "affine_dot2", "flashnext", "mamba", "glm_ocr", "joint_schema", "lighton_ocr", "qwen_vision", "draft", "exl3", "plan_rows", "inkling2", "dsv41", "inkling2_loop", "inkling2_experts", "inkling2_dense", "inkling2_logits" };
    for (before, 0..) |name, i| try t.expectEqualStrings(name, @tagName(@as(hip.kernels.Group, @fromBackingInt(@intCast(i)))));
    try t.expectEqual(before.len, @as(usize, @backingInt(hip.kernels.Group.inkling2_conv)));
    try t.expect(@backingInt(hip.kernels.Group.inkling2_conv) < hip.kernels.group_count);
}
