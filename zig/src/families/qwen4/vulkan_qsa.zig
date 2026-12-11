//! Indexed attention for the published Qwen4 35B text geometry and token-major prefix state.
const std = @import("std");
const vk = @import("vulkan");
const cfg = @import("config.zig");
const attention = @import("cuda_attention.zig");
const Plan = @import("attention_plan.zig").Plan;
const Storage = @import("vulkan_storage.zig").Backend;
const Scratch = @import("arena.zig").Arena(Storage);
const Tensor = Scratch.Tensor;
const Weights = @import("model.zig").Model(Storage).Indexed;
const State = @import("state.zig").State(Storage);
const Region = vk.tfq6_a8.Region;

const g: attention.Geometry = .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
const parts = 16;
const head_dim = 256;
const hidden = g.heads * head_dim;
const ids_width = g.top * g.ratio + g.ratio;
pub const rope_bytes = g.rotary * 2;

pub const Op = enum { prepare, pool, score, select, parts, merge };
pub const Shaders = std.enums.EnumArray(Op, []align(4) const u8);

const descriptions = std.enums.EnumArray(Op, struct { u32, u32, u32 }).init(.{
    .prepare = .{ 256, 10, 0b1111100000 },
    .pool = .{ 128, 4, 0b1000 },
    .score = .{ 256, 3, 0b100 },
    .select = .{ 256, 2, 0b10 },
    .parts = .{ 256, 6, 0b110000 },
    .merge = .{ 256, 4, 0b1000 },
});

const Push = extern struct {
    start: u32,
    flags: u32,
    score_stride: u32,
    eps: f32,
    at: [10]u32 = @splat(0),
};

fn geometry(c: *const cfg.Config, p: *cfg.Problem) !void {
    const actual = try attention.Geometry.of(c, p);
    if (!std.meta.eql(g, actual)) return p.reject("Vulkan Qwen4 indexed attention geometry");
}

const View = struct {
    region: Region,
    count: u32,
    elem: u8,

    fn init(b: *const vk.Buffer, offset: usize, rows: usize, cols: usize, elem: u8) !View {
        return .{
            .region = .{ .buffer = b, .byte_offset = offset },
            .count = std.math.cast(u32, try std.math.mul(usize, rows, cols)) orelse return error.Qwen4AttentionBuffer,
            .elem = elem,
        };
    }

    fn weights(b: *const vk.Buffer, cols: usize) !View {
        return init(b, 0, 1, cols, 4);
    }

    fn state(v: *const State.View, rows: usize, cols: usize) !View {
        if (try std.math.mul(usize, try std.math.mul(usize, rows, cols), 2) > v.len) return error.Qwen4AttentionBuffer;
        return init(&v.buffer, v.offset, rows, cols, 2);
    }

    fn tensor(t: *const Tensor) !View {
        return init(&t.buffer, t.offset, t.rows, t.width, @intCast(t.kind.bytes()));
    }
};

pub const Kernels = struct {
    storage: *Storage,
    c: *const cfg.Config,
    round_gate: bool,
    rope: vk.Buffer,
    pipes: std.enums.EnumArray(Op, vk.dispatch.Pipeline) = undefined,

    pub fn init(b: *Storage, c: *const cfg.Config, p: *cfg.Problem, round_gate: bool, shaders: Shaders) !Kernels {
        try geometry(c, p);
        const d = b.dev;
        if (!d.features.storage16 or !d.features.int16) return error.MissingFeature;
        // score and the shared rms reduce inside 32-lane groups by subgroup shuffle.
        const subgroup_ops = d.v11.subgroupSupportedOperations;
        const subgroup_want = vk.c.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (d.v11.subgroupSupportedStages & vk.c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return error.MissingFeature;
        if (subgroup_ops & subgroup_want != subgroup_want) return error.MissingFeature;
        if (!vk.subgroup.lanes32(d.features, d.v11, d.v13, .{ 256, 1, 1 })) return error.MissingFeature;
        var table: [3 + g.rotary / 2]f32 = undefined;
        try @import("rotary_table.zig").fill(c.theta, g.rotary, &table);
        const rope = try b.upload(std.mem.sliceAsBytes(table[3..]));
        errdefer b.release(rope);
        var k: Kernels = .{ .storage = b, .c = c, .round_gate = round_gate, .rope = rope };
        var n: usize = 0;
        errdefer for (k.pipes.values[0..n]) |*pipe| pipe.deinit();
        for (std.enums.values(Op), &k.pipes.values) |op, *pipe| {
            const image = shaders.get(op);
            const desc = descriptions.get(op);
            const local = try vk.dispatch.localSize(image);
            if (!std.mem.eql(u32, &local, &.{ desc[0], 1, 1 })) return error.BadWorkgroup;
            pipe.* = try vk.dispatch.Pipeline.init(d, image, .{ .bindings = desc[1], .push_bytes = @sizeOf(Push), .writes = desc[2] });
            n += 1;
        }
        return k;
    }

    pub fn deinitDrained(k: *Kernels) void {
        for (&k.pipes.values) |*pipe| pipe.deinit();
        k.storage.release(k.rope);
    }

    fn run(k: *Kernels, op: Op, parameters: Push, groups: [3]u32, views: []const View) !void {
        var p = parameters;
        var bindings: [10]vk.dispatch.Binding = undefined;
        for (views, 0..) |v, i| {
            const bound = try v.region.bind(k.storage.dev, v.count, v.elem);
            bindings[i] = bound.binding;
            p.at[i] = bound.element_offset;
        }
        const pipe = k.pipes.getPtr(op);
        try pipe.bind(bindings[0..views.len]);
        try vk.orExit(pipe.run(k.storage.commands, std.mem.asBytes(&p), groups, k.storage.timeout_ns));
    }

    pub fn indexed(k: *Kernels, scratch: *Scratch, weights: Weights, state: *State, layer: usize, x: Tensor, y: Tensor) !void {
        if (layer >= state.layout.count or layer >= k.c.layers or k.c.kinds[layer] != .indexed_attention)
            return error.Qwen4LayerKind;
        if (!weights.qn.prepared or !weights.kn.prepared or !weights.iqn.prepared or !weights.ikn.prepared) return error.Qwen4NormNotPrepared;
        if (x.kind != .bf16 or x.width != g.projectionWidth() or y.kind != .bf16 or y.width != hidden or x.rows != y.rows)
            return error.Qwen4AttentionShape;
        const plan = try Plan.init(g, .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = k.c.eps });
        const end = @as(usize, @intCast(plan.ends[x.rows - 1]));
        const complete = end / g.ratio;
        const p: Push = .{
            .start = @intCast(plan.start),
            .flags = @intFromBool(k.round_gate),
            .score_stride = @intCast(@max(complete, 1)),
            .eps = k.c.eps,
        };
        const slots = state.layout.layers[layer];
        const keys = try state.kv(slots.key);
        const vals = try state.kv(slots.value);
        const index_keys = try state.kv(slots.index);
        const pools = try state.kv(slots.pooled);
        const projection = try View.tensor(&x);
        const inv = try View.weights(&k.rope, g.rotary / 2);
        const mark = scratch.used;
        defer scratch.rewind(mark) catch unreachable;

        const q = try scratch.take(x.rows, hidden, .bf16);
        const iq = try scratch.take(x.rows, g.index_heads * g.index_dim, .bf16);
        const pick = try scratch.take(x.rows, ids_width, .i32);
        const out = try scratch.take(x.rows, g.heads * head_dim * parts, .f32);
        const stats = try scratch.take(x.rows, g.heads * parts * 2, .f32);
        const key_view = try View.state(&keys, end, g.kv * head_dim);
        const value_view = try View.state(&vals, end, g.kv * head_dim);
        const index_view = try View.state(&index_keys, end, g.index_dim);
        const query_view = try View.tensor(&q);
        const index_query = try View.tensor(&iq);
        const picked = try View.tensor(&pick);
        const part_out = try View.tensor(&out);
        const part_stats = try View.tensor(&stats);
        const rows = @as(u32, @intCast(x.rows));
        try k.run(.prepare, p, .{ g.heads + g.kv + g.index_heads + 1, rows, 1 }, &.{
            projection,
            try View.weights(&weights.qn.buffer, head_dim),
            try View.weights(&weights.kn.buffer, head_dim),
            try View.weights(&weights.iqn.buffer, g.index_dim),
            inv,
            query_view,
            key_view,
            value_view,
            index_query,
            index_view,
        });
        if (plan.pool_count > 0) {
            try k.run(.pool, p, .{ @intCast(plan.pool_count), 1, 1 }, &.{
                index_view,
                try View.weights(&weights.ikn.buffer, g.index_dim),
                inv,
                try View.state(&pools, complete, g.index_dim),
            });
        }
        if (complete > g.top) {
            const sc = try scratch.take(x.rows, p.score_stride, .f32);
            const score_view = try View.tensor(&sc);
            try k.run(.score, p, .{ (p.score_stride + 7) / 8, rows, 1 }, &.{ index_query, try View.state(&pools, complete, g.index_dim), score_view });
            try k.run(.select, p, .{ 1, rows, 1 }, &.{ score_view, picked });
        }
        try k.run(.parts, p, .{ g.heads, rows, parts }, &.{ query_view, key_view, value_view, picked, part_out, part_stats });
        try k.run(.merge, p, .{ g.heads, rows, 1 }, &.{ part_out, part_stats, projection, try View.tensor(&y) });
    }
};

test "Qwen4 Ultra Vulkan QSA respects the first sparse row and the incomplete block tail" {
    const t = std.testing;
    const plan = try Plan.init(g, .{ .rows = 7, .start = 2047, .capacity = 8192, .eps = 1e-6 });
    try t.expectEqual(@as(usize, 511), plan.first_pool);
    try t.expectEqual(@as(usize, 2), plan.pool_count);
    try t.expectEqualSlices(i32, &.{ 0, 0, 0, 0, 1, 1, 1 }, plan.sparse[0..7]);
    try t.expectEqualSlices(i32, &.{ 2048, 2049, 2050, 2051, 2048, 2049, 2050 }, plan.keys[0..7]);
    try t.expectEqual(@as(usize, 9856), g.projectionWidth());
    try t.expectEqual(@as(usize, 56), @sizeOf(Push));
    try t.expectEqual(@as(usize, 16), @offsetOf(Push, "at"));
}
