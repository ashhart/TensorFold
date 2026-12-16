const std = @import("std");
const gpu = @import("gpu.zig");
const st = @import("safetensors.zig");
const vision = @import("vision.zig");
const vision_load = @import("vision_load.zig");
const VisionConfig = @import("vision_config.zig").VisionConfig;

const MockPipelineCtx = struct {
    fail_on_create: ?usize = null,
    created: usize = 0,
    live: [16]bool = @splat(false),
    destroyed: [16]usize = @splat(0),
    double_destroy: bool = false,

    fn create(self: *MockPipelineCtx, _: []const u32, _: []const u8, prefer_wave32: bool) !gpu.Pipeline {
        if (self.fail_on_create) |target| {
            if (self.created == target) return error.MockCreateFailed;
        }
        const id = self.created;
        self.created += 1;
        self.live[id] = true;
        return .{ .handle = @intCast(id + 1), .wave32 = prefer_wave32 };
    }

    fn destroy(self: *MockPipelineCtx, p: gpu.Pipeline) void {
        const id: usize = @intCast(p.handle - 1);
        if (!self.live[id]) {
            self.double_destroy = true;
            return;
        }
        self.live[id] = false;
        self.destroyed[id] += 1;
    }
};

fn simulateEncoderInit(a: std.mem.Allocator, mock: *MockPipelineCtx, fail_load: bool) !void {
    const caps: gpu.DeviceCaps = .{ .subgroup_size = 32, .min_subgroup_size = 32, .max_subgroup_size = 32 };
    var pipes = try vision_load.createPipelinesWith(a, mock, MockPipelineCtx.create, MockPipelineCtx.destroy, caps, true);
    var pipes_owned = true;
    errdefer if (pipes_owned) pipes.destroyWith(mock, MockPipelineCtx.destroy);

    const blocks = try a.alloc(u8, 16);
    pipes_owned = false;
    errdefer {
        a.free(blocks);
        pipes.destroyWith(mock, MockPipelineCtx.destroy);
    }

    if (fail_load) return error.InvalidCheckpoint;
    a.free(blocks);
    pipes.destroyWith(mock, MockPipelineCtx.destroy);
}

test "vision safety: pipeline creation and encoder handoff destroy every handle exactly once" {
    const a = std.testing.allocator;
    for (0..6) |fail_idx| {
        var mock: MockPipelineCtx = .{ .fail_on_create = fail_idx };
        try std.testing.expectError(error.MockCreateFailed, simulateEncoderInit(a, &mock, false));
        try std.testing.expect(!mock.double_destroy);
        for (0..mock.created) |i| {
            try std.testing.expect(!mock.live[i]);
            try std.testing.expectEqual(@as(usize, 1), mock.destroyed[i]);
        }
    }

    var mock_load_fail: MockPipelineCtx = .{};
    try std.testing.expectError(error.InvalidCheckpoint, simulateEncoderInit(a, &mock_load_fail, true));
    try std.testing.expect(!mock_load_fail.double_destroy);
    try std.testing.expectEqual(@as(usize, 6), mock_load_fail.created);
    for (0..6) |i| {
        try std.testing.expect(!mock_load_fail.live[i]);
        try std.testing.expectEqual(@as(usize, 1), mock_load_fail.destroyed[i]);
    }

    const oom_check = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var m: MockPipelineCtx = .{};
            defer {
                std.debug.assert(!m.double_destroy);
                for (0..m.created) |i| {
                    std.debug.assert(!m.live[i] and m.destroyed[i] == 1);
                }
            }
            try simulateEncoderInit(alloc, &m, false);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(a, oom_check, .{});
}

test "vision safety: computeQwenRopeTables handles head_dim > 256 without stack overflow" {
    const a = std.testing.allocator;
    const vc: VisionConfig = .{
        .kind = .qwen35_vl,
        .hidden_size = 320,
        .num_heads = 1,
        .spatial_merge_size = 2,
    };
    const half_d = vc.headDim() / 2;
    const q_d = vc.headDim() / 4;
    const cos_dst = try a.alloc(f32, 4 * half_d);
    defer a.free(cos_dst);
    const sin_dst = try a.alloc(f32, 4 * half_d);
    defer a.free(sin_dst);

    vision_load.computeQwenRopeTables(vc, cos_dst, sin_dst, 2, 2);
    try std.testing.expectEqual(@as(f32, 1.0), cos_dst[0]);
    try std.testing.expectEqual(@as(f32, 0.0), sin_dst[0]);

    const py: f64 = 1.0;
    const px: f64 = 1.0;
    const row3_off = 3 * half_d;
    for ([_]usize{ 0, 63, 64, q_d - 1 }) |i| {
        const freq = 1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half_d)));
        try std.testing.expectEqual(@as(f32, @floatCast(@cos(py * freq))), cos_dst[row3_off + i]);
        try std.testing.expectEqual(@as(f32, @floatCast(@sin(py * freq))), sin_dst[row3_off + i]);
        try std.testing.expectEqual(@as(f32, @floatCast(@cos(px * freq))), cos_dst[row3_off + q_d + i]);
        try std.testing.expectEqual(@as(f32, @floatCast(@sin(px * freq))), sin_dst[row3_off + q_d + i]);
    }
}

test "vision safety: dequantOrConvertToBf16 refuses malformed quantized shapes and preserves exact values" {
    const a = std.testing.allocator;
    var ckpt = st.Checkpoint{ .a = a };
    defer ckpt.tensors.deinit(a);

    var w_words: [8]u32 = @splat(0);
    w_words[0] = 0x0000_0052;
    const sc_vals = [_]u16{vision.f32ToBf16(2.0)};
    const bi_vals = [_]u16{vision.f32ToBf16(-1.0)};

    const w_ok = st.Tensor{ .bytes = std.mem.sliceAsBytes(&w_words), .dtype = .u32, .shape = .{ 1, 8, 0, 0, 0, 0 }, .rank = 2 };
    const sc_ok = st.Tensor{ .bytes = std.mem.sliceAsBytes(&sc_vals), .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    const bi_ok = st.Tensor{ .bytes = std.mem.sliceAsBytes(&bi_vals), .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    try ckpt.tensors.put(a, "v.scales", sc_ok);
    try ckpt.tensors.put(a, "v.biases", bi_ok);

    const dec = try vision_load.dequantOrConvertToBf16(a, &ckpt, "v.weight", w_ok);
    defer a.free(dec);
    try std.testing.expectEqual(@as(usize, 64), dec.len);
    try std.testing.expectEqual(vision.f32ToBf16(3.0), dec[0]);
    try std.testing.expectEqual(vision.f32ToBf16(9.0), dec[1]);

    // Unmatched packed_cols (1 word cannot pack g_cols=2 for any supported gs/bits).
    const sc_two = st.Tensor{ .bytes = std.mem.sliceAsBytes(&[_]u16{ 0, 0 }), .dtype = .bf16, .shape = .{ 1, 2, 0, 0, 0, 0 }, .rank = 2 };
    try ckpt.tensors.put(a, "bad_pack.scales", sc_two);
    try ckpt.tensors.put(a, "bad_pack.biases", sc_two);
    const w_bad_pack = st.Tensor{ .bytes = std.mem.sliceAsBytes(w_words[0..1]), .dtype = .u32, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, vision_load.dequantOrConvertToBf16(a, &ckpt, "bad_pack.weight", w_bad_pack));

    // Unsupported scale dtype and truncated word payload must refuse cleanly.
    const sc_bad_dt = st.Tensor{ .bytes = std.mem.sliceAsBytes(w_words[0..1]), .dtype = .u32, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
    try ckpt.tensors.put(a, "bad_dt.scales", sc_bad_dt);
    try ckpt.tensors.put(a, "bad_dt.biases", bi_ok);
    try std.testing.expectError(error.InvalidCheckpoint, vision_load.dequantOrConvertToBf16(a, &ckpt, "bad_dt.weight", w_ok));

    const w_short = st.Tensor{ .bytes = std.mem.sliceAsBytes(w_words[0..4]), .dtype = .u32, .shape = .{ 1, 8, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, vision_load.dequantOrConvertToBf16(a, &ckpt, "v.weight", w_short));

    const odd_bf16 = st.Tensor{ .bytes = &[_]u8{ 1, 2, 3 }, .dtype = .bf16, .shape = .{ 1, 0, 0, 0, 0, 0 }, .rank = 1 };
    try std.testing.expectError(error.InvalidCheckpoint, vision_load.dequantOrConvertToBf16(a, &ckpt, "odd", odd_bf16));
}

test "vision safety: Qwen and Gemma patch weight loaders refuse short or mis-shaped tensors" {
    const a = std.testing.allocator;
    const qcfg: VisionConfig = .{
        .kind = .qwen35_vl,
        .hidden_size = 2,
        .patch_size = 2,
        .temporal_patch_size = 2,
    };
    var q_raw: [2 * 3 * 2 * 2 * 2]u16 = @splat(vision.f32ToBf16(1.5));
    const q_ok = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ 2, 3, 2, 2, 2, 0 }, .rank = 5 };
    const collapsed = try vision_load.collapseQwenPatchWeight(a, qcfg, q_ok, &q_raw);
    defer a.free(collapsed);
    try std.testing.expectEqual(@as(usize, 2 * 3 * 4), collapsed.len);
    try std.testing.expectEqual(vision.f32ToBf16(3.0), collapsed[0]);

    try std.testing.expectError(error.InvalidCheckpoint, vision_load.collapseQwenPatchWeight(a, qcfg, q_ok, q_raw[0..10]));
    const q_bad_shape = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ 2, 4, 2, 2, 2, 0 }, .rank = 5 };
    try std.testing.expectError(error.InvalidCheckpoint, vision_load.collapseQwenPatchWeight(a, qcfg, q_bad_shape, &q_raw));

    const gcfg: VisionConfig = .{
        .kind = .gemma3_siglip,
        .hidden_size = 2,
        .patch_size = 2,
    };
    var g_raw: [2 * 3 * 2 * 2]u16 = @splat(vision.f32ToBf16(2.0));
    const g_ok = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ 2, 3, 2, 2, 0, 0 }, .rank = 4 };
    const unpacked = try vision_load.unpackGemmaPatchWeight(a, gcfg, g_ok, &g_raw);
    defer a.free(unpacked);
    try std.testing.expectEqual(@as(usize, 2 * 3 * 4), unpacked.len);
    try std.testing.expectEqual(vision.f32ToBf16(2.0), unpacked[0]);

    try std.testing.expectError(error.InvalidCheckpoint, vision_load.unpackGemmaPatchWeight(a, gcfg, g_ok, g_raw[0..8]));
    const g_bad_rank = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ 2, 12, 1, 0, 0, 0 }, .rank = 3 };
    try std.testing.expectError(error.InvalidCheckpoint, vision_load.unpackGemmaPatchWeight(a, gcfg, g_bad_rank, &g_raw));
}
