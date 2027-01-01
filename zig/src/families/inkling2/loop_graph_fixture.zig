//! Pointer-only production fixture: all geometry is Mini's, while every CUDA function is a numbered recorder handle.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("loop_engine.zig");
const weights = @import("loop_weights.zig");
const config = @import("config.zig");
const plan = @import("plan.zig");
const round = @import("loop_round.zig");

fn functions(comptime T: type, p: *T, d: *const cuda.Driver, next: *usize) void {
    if (T == cuda.Function) {
        p.* = .{ .d = d, .handle = @ptrFromInt(next.*) };
        next.* += 1;
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names, s.field_types) |name, FT| functions(FT, &@field(p, name), d, next),
        .array => |a| for (0..a.len) |i| functions(a.child, &p[i], d, next),
        else => {},
    }
}
fn addresses(comptime T: type, p: *T, next: *u64) void {
    if (T == u64) {
        p.* = next.*;
        next.* += 0x100000;
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names, s.field_types) |name, FT| addresses(FT, &@field(p, name), next),
        .array => |a| for (0..a.len) |i| addresses(a.child, &p[i], next),
        else => {},
    }
}
pub const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    weights: weights.Weights = undefined,
    kernels: engine.Kernels = undefined,
    model: engine.Model = undefined,

    pub fn init(f: *Fixture, d: *const cuda.Driver) !void {
        f.arena = .init(std.testing.allocator);
        const a = f.arena.allocator();
        var why: config.Why = .{};
        const c = try config.parse(a, @import("config_test.zig").mini, &why);
        const formats: [24]plan.Precision = @splat(.nvfp4);
        f.weights = .{ .gpa = a, .c = c, .p = try plan.build(&c.text, &formats) };
        f.weights.layers = try a.alloc(weights.Layer, 24);
        f.weights.attn_queries = try a.alloc(u64, 24);
        f.weights.mlp_queries = try a.alloc(u64, 24);
        var ptr: u64 = 0x100000;
        for (f.weights.layers, 0..) |*l, i| {
            l.* = std.mem.zeroes(weights.Layer);
            addresses(weights.Layer, l, &ptr);
            l.experts = .{ .format = if (i < 20) .nvfp4 else .mxfp8, .experts = 128, .w13 = .{ .codes = ptr, .scales = ptr + 8, .amax = ptr + 16, .denominator = ptr + 24, .n = 2304, .k = 2304 }, .w2 = .{ .codes = ptr + 32, .scales = ptr + 40, .amax = ptr + 48, .denominator = ptr + 56, .n = 2304, .k = 1152 } };
            f.weights.attn_queries[i] = ptr + 64;
            f.weights.mlp_queries[i] = ptr + 72;
            ptr += 0x100000;
        }
        f.kernels = undefined;
        f.kernels.tfq3 = null;
        f.kernels.tfq5 = null;
        f.kernels.draft = null;
        var next: usize = 100;
        functions(engine.Kernels, &f.kernels, d, &next);
        f.kernels.glue.prompt_64x16 = null; // optional handles are not plain Functions: functions() leaves them unset
        f.kernels.glue.prompt_64x16_served = false;
        f.kernels.moe.resident = 8;
        f.kernels.attn.sliding_v2 = 0;
        f.kernels.loop.pdl = false;
        @import("loop_graph_recording.zig").conv = f.kernels.glue.conv.handle;
        @import("loop_graph_recording.zig").conv_v2 = f.kernels.glue.conv_v2.handle;
        f.model = .{ .gpa = a, .d = d, .w = &f.weights, .context = 32768, .layout = try @import("loop.zig").CacheLayout.init(&c.text, &f.weights.p, 32768) };
        f.model.s = std.mem.zeroes(@TypeOf(f.model.s));
        addresses(@TypeOf(f.model.s), &f.model.s, &ptr);
        f.model.s.taps = 0;
        f.model.caches = .{ .d = d, .ptr = ptr, .len = 1 << 34 };
        f.model.n_slots = 16;
        for (&f.model.slots) |*slot| {
            slot.* = .{ .sites = .{ .d = d, .ptr = ptr + 8, .len = 1 << 20 }, .backup = .{ .d = d, .ptr = ptr + 16, .len = 1 << 20 }, .hist = .{ .d = d, .ptr = ptr + 24, .len = 1 << 20 } };
            ptr += 0x100000;
        }
    }
    pub fn enableDSpark(f: *Fixture) void {
        var draft: @import("dspark.zig").Kernels = undefined;
        var next: usize = 400;
        functions(@TypeOf(draft), &draft, f.model.d, &next);
        f.kernels.draft = draft;
        f.model.s.taps = 0x400000000;
    }
    pub fn deinit(f: *Fixture) void {
        f.model.graphs.deinit(f.arena.allocator());
        f.arena.deinit();
    }
};

pub fn frame(widths: []const usize, p0: usize) round.Frame {
    var f: round.Frame = undefined;
    f.rows = 0;
    f.streams = widths.len;
    f.n_groups = 0;
    f.n_spans = 0;
    for (widths, 0..) |n, i| {
        f.parts[i] = .{ .slot = i, .p0 = p0 + 7 * i, .row0 = f.rows, .n = n };
        f.rows += n;
    }
    const groups = round.groupsOf(f.parts[0..f.streams], &f.groups);
    f.n_groups = groups.len;
    for (groups) |*g| {
        var tiles: usize = 0;
        for (f.parts[g.first..][0..g.n]) |p| tiles += (p.n * 3 + 63) / 64;
        g.n_tiles = .{ tiles, tiles };
    }
    return f;
}
