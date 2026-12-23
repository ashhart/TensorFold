//! Host safety tests for Day-0 Vulkan forward linear-attention resource guards.
const std = @import("std");
const df = @import("day0_forward.zig");
const dm = @import("day0_model.zig");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");

fn beginFailure(_: vk.VkCommandBuffer, _: *const vk.VkCommandBufferBeginInfo) callconv(vk.VKAPI_CALL) vk.VkResult {
    return vk.VK_ERROR_DEVICE_LOST;
}

fn testContext(a: std.mem.Allocator) gpu.Context {
    var ctx: gpu.Context = .{
        .a = a,
        .loader = undefined,
        .instance = @ptrFromInt(1),
        .inst = undefined,
        .phys = @ptrFromInt(2),
        .device = @ptrFromInt(3),
        .dev = undefined,
        .compute_queue = @ptrFromInt(4),
    };
    for (&ctx.cmd_buffers, 0..) |*cb, i| cb.* = @ptrFromInt(100 + i);
    ctx.dev.beginCommandBuffer = &beginFailure;
    return ctx;
}

const LinearCase = struct {
    conv_states: ?gpu.Buffer = .{ .gpu_addr = 0x1000, .len = 256 },
    delta_states: ?gpu.Buffer = .{ .gpu_addr = 0x2000, .len = 512 },
    gdn_conv: ?gpu.Pipeline = .{ .handle = 1 },
    gdn_step: ?gpu.Pipeline = .{ .handle = 2 },
    gdn_norm_gate: ?gpu.Pipeline = .{ .handle = 3 },
    linear_layers: u32 = 1,
    linear_slot: u32 = 0,
};

fn linearModel(ctx: *gpu.Context, case: LinearCase, layers: []dm.LayerWeights) dm.Day0Model {
    return .{
        .a = ctx.a,
        .ctx = ctx,
        .cfg = .{
            .hidden = 8,
            .intermediate = 16,
            .layers = 1,
            .attn_layers = 0,
            .linear_layers = case.linear_layers,
            .heads = 2,
            .kv_heads = 1,
            .head_dim = 4,
            .vocab = 32,
            .max_pos = 16,
            .eps = 1e-5,
            .rope_theta = 10000.0,
            .linear_attn = .{
                .conv_kernel = 4,
                .key_heads = 1,
                .val_heads = 1,
                .key_dim = 4,
                .val_dim = 4,
            },
        },
        .max_context = 16,
        .tuner = .{ .caps = .{}, .cache = .{} },
        .pipes = .{
            .gdn_conv = case.gdn_conv,
            .gdn_step = case.gdn_step,
            .gdn_norm_gate = case.gdn_norm_gate,
        },
        .kv = .{
            .conv_states = case.conv_states,
            .delta_states = case.delta_states,
            .conv_stride_bytes = 16,
            .delta_stride_bytes = 32,
        },
        .scratch = .{},
        .layers = layers,
    };
}

fn linearLayer(case: LinearCase) dm.LayerWeights {
    return .{
        .kind = .linear_attention,
        .linear_slot = case.linear_slot,
        .gate_w = .{ .dense = .{} },
        .linear_attn = .{
            .in_proj_qkv = .{ .dense = .{} },
            .in_proj_z = .{ .dense = .{} },
            .in_proj_a = .{ .dense = .{} },
            .in_proj_b = .{ .dense = .{} },
            .out_proj = .{ .dense = .{} },
            .conv_w = .{},
            .a_log = .{},
            .dt_bias = .{},
            .norm_w = .{},
        },
    };
}

fn expectLinearRefusal(case: LinearCase) !void {
    var ctx = testContext(std.testing.allocator);
    var layers = [_]dm.LayerWeights{linearLayer(case)};
    var m = linearModel(&ctx, case, &layers);
    try std.testing.expectError(error.UnsupportedDay0Model, df.forwardToken(&m, 1, 0, false));
}

test "day0 forward: linear attention refuses absent recurrent state buffers" {
    try expectLinearRefusal(.{ .conv_states = null });
    try expectLinearRefusal(.{ .delta_states = null });
}

test "day0 forward: linear attention refuses absent GDN pipelines" {
    try expectLinearRefusal(.{ .gdn_conv = null });
    try expectLinearRefusal(.{ .gdn_step = null });
    try expectLinearRefusal(.{ .gdn_norm_gate = null });
}

test "day0 forward: linear attention refuses out-of-range layer slots" {
    try expectLinearRefusal(.{ .linear_layers = 1, .linear_slot = 1 });
    try expectLinearRefusal(.{ .linear_layers = 0, .linear_slot = 0 });
}

test "day0 forward: linear attention valid slot still reaches the encoder commit path" {
    var ctx = testContext(std.testing.allocator);
    const case: LinearCase = .{};
    var layers = [_]dm.LayerWeights{linearLayer(case)};
    var m = linearModel(&ctx, case, &layers);
    try std.testing.expectError(error.SubmitFailed, df.forwardToken(&m, 1, 0, false));
}

test "day0 forward: readArgmax refuses an unmapped host output buffer" {
    var ctx = testContext(std.testing.allocator);
    var m: dm.Day0Model = undefined;
    m.ctx = &ctx;
    m.scratch = .{};
    try std.testing.expectError(error.UnsupportedDay0Model, df.readArgmax(&m));
}
