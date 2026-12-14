//! Qwen4 graph HC and dense activation over queue-ordered Vulkan storage.
const std = @import("std");
const vk = @import("vulkan");
const arena = @import("arena.zig");
const layout = @import("hc_layout.zig");
const Storage = @import("vulkan_storage.zig").Backend;
const Tensor = arena.Arena(Storage).Tensor;
const Norm = @import("model.zig").Model(Storage).Norm;
const Region = vk.tfq6_a8.Region;

pub const Op = enum { sum, norm, mix, activation, writeback, swiglu };
pub const Shaders = std.enums.EnumArray(Op, []align(4) const u8);

const masks: std.enums.EnumArray(Op, u32) = .init(.{
    .sum = 0b10,
    .norm = 0b1000,
    .mix = 0b1100,
    .activation = 0b10,
    .writeback = 0b001,
    .swiglu = 0b100,
});
const counts: std.enums.EnumArray(Op, u32) = .init(.{
    .sum = 2,
    .norm = 4,
    .mix = 4,
    .activation = 2,
    .writeback = 3,
    .swiglu = 3,
});

const Push = extern struct {
    rows: u32,
    width: u32,
    streams: u32,
    mode: u32 = 0,
    eps: f32 = 1e-6,
    at: [4]u32 = @splat(0),

    fn init(g: layout.Geometry, rows: usize, width: usize) !Push {
        if (rows == 0 or rows > 128 or width == 0 or width > 65535 * 256) return error.Qwen4HcShape;
        return .{ .rows = @intCast(rows), .width = @intCast(width), .streams = @intCast(g.streams) };
    }

    fn groups(p: Push, op: Op) [3]u32 {
        const streams: u32 = switch (op) {
            .sum, .norm, .writeback => p.streams,
            .mix, .activation, .swiglu => 1,
        };
        return .{ (p.width + 255) / 256, p.rows, streams };
    }
};

const View = struct {
    region: Region,
    count: u32,
    elem: u8,

    fn tensor(t: *const Tensor, rows: usize, width: usize, kind: arena.Kind) !View {
        if (t.rows != rows or t.width != width or t.kind != kind) return error.Qwen4HcShape;
        return .{
            .region = .{ .buffer = &t.buffer, .byte_offset = t.offset },
            .count = std.math.cast(u32, try std.math.mul(usize, rows, width)) orelse return error.Qwen4HcShape,
            .elem = @intCast(kind.bytes()),
        };
    }
};

pub const Kernels = struct {
    storage: *Storage,
    geometry: layout.Geometry,
    round_product: bool,
    pipes: [std.enums.values(Op).len]vk.dispatch.Pipeline = undefined,

    pub fn init(storage: *Storage, g: layout.Geometry, round_product: bool, images: Shaders) !Kernels {
        try g.validate();
        const d = storage.dev;
        if (!d.features.storage16 or !d.features.int16) return error.MissingFeature;
        // sum/mix reductions use subgroup shuffles over a guaranteed 32-lane span.
        const subgroup_ops = d.v11.subgroupSupportedOperations;
        const subgroup_want = vk.c.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (d.v11.subgroupSupportedStages & vk.c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return error.MissingFeature;
        if (subgroup_ops & subgroup_want != subgroup_want) return error.MissingFeature;
        if (!vk.subgroup.lanes32(d.features, d.v11, d.v13, .{ 256, 1, 1 })) return error.MissingFeature;
        var k: Kernels = .{ .storage = storage, .geometry = g, .round_product = round_product };
        var built: usize = 0;
        errdefer for (k.pipes[0..built]) |*pipe| pipe.deinit();
        for (std.enums.values(Op), &k.pipes) |op, *pipe| {
            const code = images.get(op);
            const local = try vk.dispatch.localSize(code);
            if (!std.mem.eql(u32, &local, &.{ 256, 1, 1 })) return error.BadWorkgroup;
            pipe.* = try vk.dispatch.Pipeline.init(d, code, .{
                .bindings = counts.get(op),
                .push_bytes = @sizeOf(Push),
                .writes = masks.get(op),
            });
            built += 1;
        }
        return k;
    }

    pub fn deinitDrained(k: *Kernels) void {
        for (&k.pipes) |*pipe| pipe.deinit();
    }

    fn run(k: *Kernels, op: Op, params: Push, views: []const View) !void {
        if (views.len != counts.get(op)) return error.BadBindings;
        var p = params;
        var bindings: [4]vk.dispatch.Binding = undefined;
        for (views, 0..) |view, i| {
            const bound = try view.region.bind(k.storage.dev, view.count, view.elem);
            p.at[i] = bound.element_offset;
            bindings[i] = bound.binding;
        }
        const pipe = &k.pipes[@backingInt(op)];
        try pipe.bind(bindings[0..views.len]);
        try vk.orExit(pipe.run(k.storage.commands, std.mem.asBytes(&p), p.groups(op), k.storage.timeout_ns));
    }

    pub fn hcNorm(k: *Kernels, n: Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
        if (!n.prepared) return error.Qwen4NormNotPrepared;
        const g = k.geometry;
        _ = try layout.sizes(g, .{ .rows = x.rows, .eps = eps }, .norm);
        const wide = g.hidden * g.streams;
        var p = try Push.init(g, x.rows, g.hidden);
        p.eps = eps;
        const data = try View.tensor(&x, x.rows, wide, .bf16);
        const stats = try View.tensor(&sums, x.rows, wide / 256, .f32);
        const gain: View = .{ .region = .{ .buffer = &n.buffer }, .count = @intCast(wide), .elem = 4 };
        const out = try View.tensor(&y, x.rows, wide, .bf16);
        try k.run(.sum, p, &.{ data, stats });
        try k.run(.norm, p, &.{ data, stats, gain, out });
    }

    pub fn hcActivation(k: *Kernels, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
        if (streams != k.geometry.streams) return error.Qwen4HcGeometry;
        var p = try Push.init(k.geometry, x.rows, x.width);
        p.mode = @intFromBool(injection);
        try k.run(.activation, p, &.{
            try View.tensor(&x, x.rows, x.width, .bf16),
            try View.tensor(&y, x.rows, x.width, .bf16),
        });
    }

    pub fn hcMix(k: *Kernels, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
        const g = k.geometry;
        const wide = g.hidden * g.streams;
        try k.run(.mix, try Push.init(g, x.rows, g.hidden), &.{
            try View.tensor(&up, x.rows, wide, .bf16),
            try View.tensor(&x, x.rows, wide, .bf16),
            try View.tensor(&y, x.rows, g.hidden, .bf16),
            try View.tensor(&sums, x.rows, g.hidden / 32, .f32),
        });
    }

    pub fn writeback(k: *Kernels, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
        const g = k.geometry;
        const wide = g.hidden * g.streams;
        const residual = try View.tensor(&x, x.rows, wide, .bf16);
        _ = try View.tensor(&y, x.rows, wide, .bf16);
        // The graph uses the exact in-place residual. A second storage binding may not alias it.
        if (x.buffer.dev != y.buffer.dev or x.buffer.handle != y.buffer.handle or x.offset != y.offset)
            return error.Qwen4HcAlias;
        var p = try Push.init(g, x.rows, g.hidden);
        p.mode = @intFromBool(k.round_product);
        try k.run(.writeback, p, &.{
            residual,
            try View.tensor(&branch, x.rows, g.hidden, .bf16),
            try View.tensor(&injection, x.rows, g.streams, .bf16),
        });
    }

    pub fn swiglu(k: *Kernels, gate: Tensor, up: Tensor, y: Tensor) !void {
        try k.run(.swiglu, try Push.init(k.geometry, gate.rows, gate.width), &.{
            try View.tensor(&gate, gate.rows, gate.width, .bf16),
            try View.tensor(&up, gate.rows, gate.width, .bf16),
            try View.tensor(&y, gate.rows, gate.width, .bf16),
        });
    }
};

test "Vulkan HC derives subgroup-independent work and rejects non-graph residuals" {
    const t = std.testing;
    const g: layout.Geometry = .{ .hidden = 2048, .streams = 4 };
    const p = try Push.init(g, 13, g.hidden);
    try t.expectEqual(@as(usize, 36), @sizeOf(Push));
    try t.expectEqual(@as(usize, 20), @offsetOf(Push, "at"));
    try t.expectEqual([3]u32{ 8, 13, 4 }, p.groups(.sum));
    try t.expectEqual([3]u32{ 8, 13, 1 }, p.groups(.mix));
    try t.expectEqual([3]u32{ 1, 1, 1 }, (try Push.init(g, 1, 4)).groups(.activation));
    try t.expectError(error.Qwen4HcShape, Push.init(g, 129, g.hidden));

    const x: Tensor = .{ .buffer = undefined, .offset = 0, .rows = 1, .width = 8192, .kind = .bf16 };
    var y = x;
    y.width = 8191;
    var k: Kernels = .{ .storage = undefined, .geometry = g, .round_product = true };
    try t.expectError(error.Qwen4HcShape, k.writeback(x, undefined, undefined, y));
    try t.expectError(error.Qwen4HcGeometry, k.hcActivation(x, y, 3, false));
}
