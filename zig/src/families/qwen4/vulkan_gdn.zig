//! The published Qwen4 35B's 16-key/32-value GDN with one recorded state snapshot per token.
const std = @import("std");
const vk = @import("vulkan");
const cfg = @import("config.zig");
const contract = @import("cuda_gdn.zig");
const Storage = @import("vulkan_storage.zig").Backend;
const Tensor = @import("arena.zig").Arena(Storage).Tensor;
const Weights = @import("model.zig").Model(Storage).Linear;
const State = @import("state.zig").State(Storage);
const Region = vk.tfq6_a8.Region;

const keys = 16;
const values = 32;
const dim = 128;
const width = values * dim;
const conv_width = (keys * 2 + values) * dim;
const projection_width = conv_width + values * (dim + 2);
const scratch_bytes = [3]usize{ 3 * width * 4, 2 * values * 4, width * 2 };
pub const device_bytes = scratch_bytes[0] + scratch_bytes[1] + scratch_bytes[2];

pub const Shaders = struct {
    prepare: []align(4) const u8,
    recurrence: []align(4) const u8,
    output: []align(4) const u8,
};

const Push = extern struct {
    row: u32 = 0,
    flags: u32,
    eps: f32,
    at: [7]u32 = @splat(0),

    fn init(c: *const cfg.Config, conv_bf16: bool, norm_mid_bf16: bool) Push {
        return .{
            .flags = @as(u32, @intFromBool(conv_bf16)) |
                (@as(u32, @intFromBool(norm_mid_bf16)) << 1) |
                (@as(u32, @intFromBool(c.gate == .sigmoid)) << 2),
            .eps = c.eps,
        };
    }
};

fn geometry(c: *const cfg.Config) !void {
    if (c.key_heads != keys or c.value_heads != values or c.key_dim != dim or c.value_dim != dim or c.conv != 4)
        return error.Qwen4VulkanGdnGeometry;
}

const View = struct {
    region: Region,
    count: u32,
    elem: u8,

    fn init(b: *const vk.Buffer, offset: usize, bytes: usize, elem: u8) !View {
        if (bytes == 0 or bytes % elem != 0) return error.Qwen4GdnBuffer;
        return .{
            .region = .{ .buffer = b, .byte_offset = offset },
            .count = std.math.cast(u32, bytes / elem) orelse return error.Qwen4GdnBuffer,
            .elem = elem,
        };
    }

    fn state(v: *const State.View, bytes: usize, elem: u8) !View {
        if (v.len < bytes) return error.Qwen4GdnBuffer;
        return init(&v.buffer, v.offset, bytes, elem);
    }

    fn tensor(t: *const Tensor, rows: usize, cols: usize, kind: @import("arena.zig").Kind) !View {
        if (t.rows != rows or t.width != cols or t.kind != kind) return error.Qwen4GdnShape;
        return init(&t.buffer, t.offset, try t.bytes(), @intCast(kind.bytes()));
    }
};

pub const Kernels = struct {
    storage: *Storage,
    c: *const cfg.Config,
    prepare: vk.dispatch.Pipeline,
    recurrence: vk.dispatch.Pipeline,
    output: vk.dispatch.Pipeline,
    scratch: [scratch_bytes.len]vk.Buffer,

    pub fn init(b: *Storage, c: *const cfg.Config, images: Shaders, budget: u64) !Kernels {
        try geometry(c);
        if (budget < device_bytes) return error.Qwen4VulkanGdnBudget;
        const d = b.dev;
        if (!d.features.storage16 or !d.features.int16) return error.MissingFeature;
        const subgroup_ops = d.v11.subgroupSupportedOperations;
        const subgroup_want = vk.c.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (d.v11.subgroupSupportedStages & vk.c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return error.MissingFeature;
        if (subgroup_ops & subgroup_want != subgroup_want) return error.MissingFeature;
        if (!vk.subgroup.lanes32(d.features, d.v11, d.v13, .{ 32, 1, 1 }) or
            !vk.subgroup.lanes32(d.features, d.v11, d.v13, .{ 128, 1, 1 })) return error.MissingFeature;
        var prepare = try pipeline(d, images.prepare, 128, .{ .bindings = 7, .push_bytes = @sizeOf(Push), .writes = 0b1100000 });
        errdefer prepare.deinit();
        var recur = try pipeline(d, images.recurrence, 32, .{ .bindings = 5, .push_bytes = @sizeOf(Push), .writes = 0b11000 });
        errdefer recur.deinit();
        var output = try pipeline(d, images.output, 32, .{ .bindings = 5, .push_bytes = @sizeOf(Push), .writes = 0b11000 });
        errdefer output.deinit();
        var scratch: [scratch_bytes.len]vk.Buffer = undefined;
        var n: usize = 0;
        errdefer for (scratch[0..n]) |*buffer| buffer.deinit();
        for (&scratch, scratch_bytes) |*buffer, bytes| {
            buffer.* = try b.allocate(bytes);
            n += 1;
        }
        return .{ .storage = b, .c = c, .prepare = prepare, .recurrence = recur, .output = output, .scratch = scratch };
    }

    fn pipeline(d: *const vk.Device, code: []align(4) const u8, size: u32, spec: vk.dispatch.Layout) !vk.dispatch.Pipeline {
        const local = try vk.dispatch.localSize(code);
        if (!std.mem.eql(u32, &local, &.{ size, 1, 1 })) return error.BadWorkgroup;
        return vk.dispatch.Pipeline.init(d, code, spec);
    }

    pub fn deinitDrained(k: *Kernels) void {
        for (&k.scratch) |*b| b.deinit();
        k.output.deinit();
        k.recurrence.deinit();
        k.prepare.deinit();
    }

    fn run(k: *Kernels, pipe: *vk.dispatch.Pipeline, params: Push, groups: [3]u32, views: []const View) !void {
        var p = params;
        var bindings: [7]vk.dispatch.Binding = undefined;
        for (views, 0..) |v, i| {
            const bound = try v.region.bind(k.storage.dev, v.count, v.elem);
            bindings[i] = bound.binding;
            p.at[i] = bound.element_offset;
        }
        try pipe.bind(bindings[0..views.len]);
        try vk.orExit(pipe.run(k.storage.commands, std.mem.asBytes(&p), groups, k.storage.timeout_ns));
    }

    pub fn delta(k: *Kernels, w: Weights, state: *State, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
        if (layer >= state.layout.count or layer >= k.c.layers or k.c.kinds[layer] != .linear_attention)
            return error.Qwen4LayerKind;
        if (!w.norm.prepared) return error.Qwen4NormNotPrepared;
        var push = Push.init(k.c, w.conv_bf16, w.norm.mid_bf16);
        const p: contract.Params = .{
            .rows = x.rows,
            .keys = keys,
            .values = values,
            .eps = push.eps,
            .row_stride = state.layout.state_bytes,
        };
        const z = try contract.sizes(p);
        const projected = try View.tensor(&x, x.rows, projection_width, .bf16);
        _ = try View.tensor(&y, x.rows, width, .bf16);
        _ = try View.tensor(&sums, x.rows, width / 32, .f32);
        const slots = state.layout.layers[layer];
        const prior_conv = try state.current(slots.conv);
        const next_conv = try state.rowSpan(slots.conv);
        var prior_recur = try state.current(slots.recurrent);
        if (prior_conv.len != z.conv_state or prior_recur.len != z.state or slots.recurrent.bytes != z.state)
            return error.Qwen4GdnShape;
        if (next_conv.len != try contract.extent(p, z.conv_state)) return error.Qwen4GdnShape;

        const qkv = try View.init(&k.scratch[0], 0, scratch_bytes[0], 4);
        const gates = try View.init(&k.scratch[1], 0, scratch_bytes[1], 4);
        const raw = try View.init(&k.scratch[2], 0, scratch_bytes[2], 2);
        const conv_weights = try View.init(&w.conv, 0, z.conv_weight, 4);
        const alog = try View.init(&w.alog, 0, z.scalar, 4);
        const dt = try View.init(&w.dt, 0, z.scalar, 4);
        const norm = try View.init(&w.norm.buffer, 0, z.norm, 4);
        const conv = try View.state(&prior_conv, z.conv_state, 2);
        // Bind each recurrent prefix separately to stay within maxStorageBufferRange.
        for (0..x.rows) |r| {
            push.row = @intCast(r);
            const next = try state.row(r, slots.recurrent);
            const output_row = try y.row(r);
            const sum_row = try sums.row(r);
            try k.run(&k.prepare, push, .{ values, 1, 1 }, &.{ projected, conv, conv_weights, alog, dt, qkv, gates });
            try k.run(&k.recurrence, push, .{ values, dim, 1 }, &.{
                qkv,
                gates,
                try View.state(&prior_recur, z.state, 4),
                try View.state(&next, z.state, 4),
                raw,
            });
            try k.run(&k.output, push, .{ values, 1, 1 }, &.{
                projected,
                norm,
                raw,
                try View.tensor(&output_row, 1, width, .bf16),
                try View.tensor(&sum_row, 1, width / 32, .f32),
            });
            prior_recur = next;
        }
        const source: State.View = .{ .buffer = x.buffer, .offset = x.offset, .len = z.projection };
        try contract.saveConv(k.storage, p, next_conv, source, prior_conv);
    }
};

test "Qwen4 Ultra Vulkan GDN uses the packed 16/32 projections and independently bounded frames" {
    var c: cfg.Config = undefined;
    c.key_heads = 16;
    c.value_heads = 32;
    c.key_dim = 128;
    c.value_dim = 128;
    c.conv = 4;
    c.gate = .sigmoid;
    c.eps = 1e-6;
    try geometry(&c);
    const p = Push.init(&c, true, true);
    try std.testing.expectEqual(@as(u32, 7), p.flags);
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Push));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(Push, "at"));
    const plan = try contract.sizes(.{ .rows = 8, .keys = keys, .values = values, .eps = c.eps, .row_stride = 32 * 1024 * 1024 });
    try std.testing.expectEqual(@as(usize, 12352 * 2 * 8), plan.projection);
    try std.testing.expectEqual(@as(usize, 2 * 1024 * 1024), plan.state);
    try std.testing.expectEqual(@as(usize, (7 * 32 + 2) * 1024 * 1024), plan.snapshots);
    c.value_heads = 16;
    try std.testing.expectError(error.Qwen4VulkanGdnGeometry, geometry(&c));
}
