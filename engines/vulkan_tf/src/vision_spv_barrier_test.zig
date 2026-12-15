// Host tests proving bound full-wave32 admission, 0-ULP inter-subgroup parity, and fallback safety.
const std = @import("std");
const gpu = @import("gpu.zig");
const gpu_pipeline = @import("gpu_pipeline.zig");
const spv = @import("spv.zig");
const vk = @import("vk.zig");
const vision = @import("vision.zig");
const vspv = @import("vision_spirv.zig");
const verifyKernelModule = @import("kernels_ops_verify.zig").verifyKernelModule;

fn countWorkgroupBarriers(a: std.mem.Allocator, words: []const u32) !usize {
    var consts = std.AutoHashMap(u32, u32).init(a);
    defer consts.deinit();
    var wg: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos] & 0xffff);
        if (wc == 0 or pos + wc > words.len) return error.InvalidSpirv;
        if (op == spv.Op.constant and wc == 4) {
            try consts.put(words[pos + 2], words[pos + 3]);
        } else if (op == spv.Op.control_barrier and wc == 4) {
            if (consts.get(words[pos + 1])) |scope| {
                if (scope == spv.Scope.workgroup) wg += 1;
            }
        }
        pos += wc;
    }
    return wg;
}

const IntraOrder = enum { serial, balanced_tree, reversed };

fn subgroupReduce32(lanes: *const [32]f32, order: IntraOrder) f32 {
    return switch (order) {
        .serial => blk: {
            var acc = lanes[0];
            for (lanes[1..]) |v| acc += v;
            break :blk acc;
        },
        .reversed => blk: {
            var acc = lanes[31];
            var i: usize = 31;
            while (i > 0) {
                i -= 1;
                acc += lanes[i];
            }
            break :blk acc;
        },
        .balanced_tree => blk: {
            var buf = lanes.*;
            inline for (.{ 16, 8, 4, 2, 1 }) |step| {
                for (0..step) |k| buf[k] = buf[k] + buf[k + step];
            }
            break :blk buf[0];
        },
    };
}

// Legacy wave32 inter-subgroup ascending sum: 0.0 + sg[0] + ... + sg[7] (matches emitWgSum).
fn legacyInterSubgroupSum8(sg_sums: *const [8]f32) f32 {
    var acc: f32 = 0.0;
    for (sg_sums) |s| acc += s;
    return acc;
}

// Admitted full-wave32 inter-subgroup sum: identical unrolled 0.0 + sg[0] + ... + sg[7].
fn wave32InterSubgroupSum8(sg_sums: *const [8]f32) f32 {
    var acc: f32 = 0.0;
    inline for (0..8) |s| acc += sg_sums[s];
    return acc;
}

test "vision full-wave32 admission binds VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT" {
    if (!@hasDecl(vision, "canAdmitFullWave32")) return error.MissingAdmissionHelper;

    const full_w32 = gpu.DeviceCaps{
        .has_subgroup_size_ctrl = true,
        .subgroup_size = 32,
        .min_subgroup_size = 32,
        .max_subgroup_size = 32,
    };
    try std.testing.expect(vision.canAdmitFullWave32(full_w32, true));
    const cfg = gpu_pipeline.computeStageSubgroupConfig(full_w32, true, true);
    try std.testing.expect(cfg.attach_required_wave32);
    try std.testing.expect((cfg.flags & vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) != 0);

    // Must refuse when full-subgroups feature is absent, size-control is absent, or 32 is out of range.
    try std.testing.expect(!vision.canAdmitFullWave32(full_w32, false));
    try std.testing.expect(!vision.canAdmitFullWave32(.{ .has_subgroup_size_ctrl = false, .min_subgroup_size = 32, .max_subgroup_size = 32 }, true));
    try std.testing.expect(!vision.canAdmitFullWave32(.{ .has_subgroup_size_ctrl = true, .min_subgroup_size = 64, .max_subgroup_size = 64 }, true));
    try std.testing.expect(!vision.canAdmitFullWave32(.{ .has_subgroup_size_ctrl = true, .min_subgroup_size = 8, .max_subgroup_size = 16 }, true));
}

test "vision pipeline admission helper falls back cleanly when wave32 is unavailable or rejected" {
    if (!@hasDecl(vision, "createVisionNormPipelineWith")) return error.MissingPipelineAdmission;
    const a = std.testing.allocator;

    const MockCreator = struct {
        accept_wave32: bool,
        created_wave32: usize = 0,
        created_legacy: usize = 0,
        destroyed: usize = 0,

        fn create(self: *@This(), spv_words: []const u32, _: []const u8, req_w32: bool) gpu.Error!gpu.Pipeline {
            if (spv_words.len == 0) return error.ShaderFailed;
            if (req_w32) {
                self.created_wave32 += 1;
                return .{ .handle = @intCast(0x1000 + self.created_wave32), .wave32 = self.accept_wave32 };
            }
            self.created_legacy += 1;
            return .{ .handle = @intCast(0x2000 + self.created_legacy), .wave32 = false };
        }

        fn destroy(self: *@This(), p: gpu.Pipeline) void {
            if (p.handle != vk.VK_NULL_HANDLE) self.destroyed += 1;
        }
    };

    const ok_caps = gpu.DeviceCaps{ .has_subgroup_size_ctrl = true, .subgroup_size = 32, .min_subgroup_size = 32, .max_subgroup_size = 32 };

    // Case 1: admitted full-wave32 succeeds and keeps fast pipeline with 0 destroys.
    var m1 = MockCreator{ .accept_wave32 = true };
    const p1 = try vision.createVisionNormPipelineWith(a, &m1, MockCreator.create, MockCreator.destroy, ok_caps, true, vspv.buildVitLayerNormWave32, vspv.buildVitLayerNorm, "vit_ln");
    try std.testing.expect(p1.wave32);
    try std.testing.expectEqual(@as(usize, 1), m1.created_wave32);
    try std.testing.expectEqual(@as(usize, 0), m1.created_legacy);
    try std.testing.expectEqual(@as(usize, 0), m1.destroyed);

    // Case 2: driver returns wave32=false despite request -> destroys rejected pipeline and builds legacy.
    var m2 = MockCreator{ .accept_wave32 = false };
    const p2 = try vision.createVisionNormPipelineWith(a, &m2, MockCreator.create, MockCreator.destroy, ok_caps, true, vspv.buildVitLayerNormWave32, vspv.buildVitLayerNorm, "vit_ln");
    try std.testing.expect(!p2.wave32);
    try std.testing.expectEqual(@as(usize, 1), m2.created_wave32);
    try std.testing.expectEqual(@as(usize, 1), m2.destroyed);
    try std.testing.expectEqual(@as(usize, 1), m2.created_legacy);

    // Case 3: device lacks full_subgroups -> skips wave32 builder and creates legacy directly.
    var m3 = MockCreator{ .accept_wave32 = true };
    const p3 = try vision.createVisionNormPipelineWith(a, &m3, MockCreator.create, MockCreator.destroy, ok_caps, false, vspv.buildVitGemma3PoolRmsNormWave32, vspv.buildVitGemma3PoolRmsNorm, "vit_pool");
    try std.testing.expect(!p3.wave32);
    try std.testing.expectEqual(@as(usize, 0), m3.created_wave32);
    try std.testing.expectEqual(@as(usize, 0), m3.destroyed);
    try std.testing.expectEqual(@as(usize, 1), m3.created_legacy);
}

test "vision norm selection preserves native64 baseline despite wave32 size control" {
    const Mock = struct {
        expected_barriers: usize,
        wave32_calls: usize = 0,
        legacy_calls: usize = 0,

        fn create(self: *@This(), words: []const u32, _: []const u8, wave32: bool) gpu.Error!gpu.Pipeline {
            const barriers = countWorkgroupBarriers(std.testing.allocator, words) catch return error.ShaderFailed;
            if (barriers != self.expected_barriers) return error.ShaderFailed;
            if (wave32) self.wave32_calls += 1 else self.legacy_calls += 1;
            return .{ .handle = 1, .wave32 = wave32 };
        }

        fn destroy(_: *@This(), _: gpu.Pipeline) void {}
    };
    const native64 = gpu.DeviceCaps{
        .has_subgroup_size_ctrl = true,
        .subgroup_size = 64,
        .min_subgroup_size = 32,
        .max_subgroup_size = 64,
    };
    try std.testing.expect(gpu_pipeline.computeStageSubgroupConfig(native64, true, true).attach_required_wave32);
    try std.testing.expect(!vision.canAdmitFullWave32(native64, true));
    var flexible32 = native64;
    flexible32.subgroup_size = 32;
    try std.testing.expect(!vision.canAdmitFullWave32(flexible32, true));
    var inconsistent64 = native64;
    inconsistent64.max_subgroup_size = 32;
    try std.testing.expect(!vision.canAdmitFullWave32(inconsistent64, true));
    const native32 = gpu.DeviceCaps{
        .has_subgroup_size_ctrl = true,
        .subgroup_size = 32,
        .min_subgroup_size = 32,
        .max_subgroup_size = 32,
    };
    inline for (.{
        .{ vspv.buildVitLayerNormWave32, vspv.buildVitLayerNorm, 2, 4 },
        .{ vspv.buildVitGemma3PoolRmsNormWave32, vspv.buildVitGemma3PoolRmsNorm, 1, 2 },
    }) |kernel| {
        var baseline = Mock{ .expected_barriers = kernel[3] };
        const legacy = try vision.createVisionNormPipelineWith(std.testing.allocator, &baseline, Mock.create, Mock.destroy, native64, true, kernel[0], kernel[1], "native64");
        try std.testing.expect(!legacy.wave32);
        try std.testing.expectEqual(@as(usize, 0), baseline.wave32_calls);
        try std.testing.expectEqual(@as(usize, 1), baseline.legacy_calls);
        var exact = Mock{ .expected_barriers = kernel[2] };
        const wave32 = try vision.createVisionNormPipelineWith(std.testing.allocator, &exact, Mock.create, Mock.destroy, native32, true, kernel[0], kernel[1], "native32");
        try std.testing.expect(wave32.wave32);
        try std.testing.expectEqual(@as(usize, 1), exact.wave32_calls);
        try std.testing.expectEqual(@as(usize, 0), exact.legacy_calls);
    }
}

test "vision SPIR-V wave32 and legacy shaders validate deeply and meet exact barrier budgets" {
    if (!@hasDecl(vspv, "buildVitLayerNormWave32")) return error.MissingWave32Builder;
    const a = std.testing.allocator;

    const k_ln_leg = try vspv.buildVitLayerNorm(a);
    defer a.free(k_ln_leg);
    try spv.validateModule(k_ln_leg);
    try verifyKernelModule(k_ln_leg);
    try std.testing.expectEqual(@as(usize, 4), try countWorkgroupBarriers(a, k_ln_leg));

    const k_ln_w32 = try vspv.buildVitLayerNormWave32(a);
    defer a.free(k_ln_w32);
    try spv.validateModule(k_ln_w32);
    try verifyKernelModule(k_ln_w32);
    try std.testing.expectEqual(@as(usize, 2), try countWorkgroupBarriers(a, k_ln_w32));

    const k_pool_leg = try vspv.buildVitGemma3PoolRmsNorm(a);
    defer a.free(k_pool_leg);
    try spv.validateModule(k_pool_leg);
    try verifyKernelModule(k_pool_leg);
    try std.testing.expectEqual(@as(usize, 2), try countWorkgroupBarriers(a, k_pool_leg));

    const k_pool_w32 = try vspv.buildVitGemma3PoolRmsNormWave32(a);
    defer a.free(k_pool_w32);
    try spv.validateModule(k_pool_w32);
    try verifyKernelModule(k_pool_w32);
    try std.testing.expectEqual(@as(usize, 1), try countWorkgroupBarriers(a, k_pool_w32));

    for ([_]*const fn (std.mem.Allocator) anyerror![]u32{
        vspv.buildVitLinearAct,
        vspv.buildVitAddBf16,
        vspv.buildVitApplyRopeQk,
        vspv.buildVitBidirAttn,
    }) |builder| {
        const words = try builder(a);
        defer a.free(words);
        try spv.validateModule(words);
        try verifyKernelModule(words);
    }
}

test "wave32 inter-subgroup fold matches legacy exact FP32 bits across subgroup topologies and catches faults" {
    var prng = std.Random.DefaultPrng.init(0x7151_0B02);
    const rnd = prng.random();
    const qnan_payload: f32 = @bitCast(@as(u32, 0x7FC0_1234));

    for ([_]IntraOrder{ .serial, .balanced_tree, .reversed }) |order| {
        for (0..24) |trial| {
            var sg_sums: [8]f32 = undefined;
            for (0..8) |sg| {
                var lanes: [32]f32 = undefined;
                for (&lanes, 0..) |*slot, l| {
                    const idx = sg * 32 + l;
                    slot.* = switch (trial) {
                        0 => if (idx == 0) 1.0e7 else if (idx == 64) -1.0e7 else @as(f32, @floatFromInt(idx)) * 1.0e-3,
                        1 => if (idx % 2 == 0) -0.0 else 0.0,
                        2 => if (idx == 37) qnan_payload else 1.0,
                        3 => if (idx == 5) std.math.inf(f32) else -2.0,
                        4 => if (idx == 9) -std.math.inf(f32) else 3.0,
                        else => (@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -64, 64)))) * 0.125,
                    };
                }
                sg_sums[sg] = subgroupReduce32(&lanes, order);
            }
            const ref = legacyInterSubgroupSum8(&sg_sums);
            const opt = wave32InterSubgroupSum8(&sg_sums);
            // Exact u32 bit equality including sign of zero and exact NaN payload bits.
            try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(opt)));
        }
    }

    // Planted negative control 1: pairwise reassociation over sg_sums diverges on cancellation.
    const cancel = [8]f32{ 1.0e8, 0.25, -1.0e8, 0.125, 0.0, 0.0, 0.0, 0.0 };
    const asc = legacyInterSubgroupSum8(&cancel);
    const tree = (cancel[0] + cancel[2]) + (cancel[1] + cancel[3]);
    try std.testing.expect(@as(u32, @bitCast(asc)) != @as(u32, @bitCast(tree)));

    // Planted negative control 2: running an 8-slot wave32 fold on 16 partial subgroups of width 16 drops upper half.
    var sg16: [16]f32 = @splat(1.0);
    sg16[12] = 100.0;
    var true_total: f32 = 0.0;
    for (sg16) |v| true_total += v;
    const truncated_w32 = wave32InterSubgroupSum8(sg16[0..8]);
    try std.testing.expectEqual(@as(f32, 115.0), true_total);
    try std.testing.expectEqual(@as(f32, 8.0), truncated_w32);
    try std.testing.expect(@as(u32, @bitCast(truncated_w32)) != @as(u32, @bitCast(true_total)));
}

/// Workgroup arrays stored into before and after the `split`-th workgroup barrier of a kernel's SPIR-V.
const Stores = struct { before: [8]u32 = undefined, nb: usize = 0, after: [8]u32 = undefined, na: usize = 0 };

fn note(ids: *[8]u32, n: *usize, id: u32) !void {
    if (std.mem.indexOfScalar(u32, ids[0..n.*], id) != null) return;
    if (n.* == ids.len) return error.TooManyArrays;
    ids[n.*] = id;
    n.* += 1;
}

fn workgroupStores(a: std.mem.Allocator, words: []const u32, split: usize) !Stores {
    var consts = std.AutoHashMap(u32, u32).init(a);
    defer consts.deinit();
    var arrays = std.AutoHashMap(u32, void).init(a);
    defer arrays.deinit();
    var chains = std.AutoHashMap(u32, u32).init(a);
    defer chains.deinit();
    var out: Stores = .{};
    var barriers: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos] & 0xffff);
        if (wc == 0 or pos + wc > words.len) return error.InvalidSpirv;
        if (op == spv.Op.constant and wc == 4) {
            try consts.put(words[pos + 2], words[pos + 3]);
        } else if (op == spv.Op.variable and wc >= 4 and words[pos + 3] == spv.StorageClass.workgroup) {
            try arrays.put(words[pos + 2], {});
        } else if (op == spv.Op.access_chain and wc >= 4 and arrays.contains(words[pos + 3])) {
            try chains.put(words[pos + 2], words[pos + 3]);
        } else if (op == spv.Op.store and wc >= 3) {
            if (chains.get(words[pos + 1])) |array| {
                if (barriers < split) try note(&out.before, &out.nb, array) else try note(&out.after, &out.na, array);
            }
        } else if (op == spv.Op.control_barrier and wc == 4) {
            if (consts.get(words[pos + 1]) == spv.Scope.workgroup) barriers += 1;
        }
        pos += wc;
    }
    return out;
}

test "vision LayerNorm: the variance sum never stores into the array the mean is still read from" {
    const a = std.testing.allocator;
    inline for (.{ vspv.buildVitLayerNorm, vspv.buildVitLayerNormWave32 }) |build| {
        const words = try build(a);
        defer a.free(words);
        // The mean's reduction ends at half of the kernel's barriers; no barrier follows its broadcast read.
        const s = try workgroupStores(a, words, try countWorkgroupBarriers(a, words) / 2);
        try std.testing.expect(s.nb > 0 and s.na > 0);
        for (s.before[0..s.nb]) |mean_array| {
            try std.testing.expect(std.mem.indexOfScalar(u32, s.after[0..s.na], mean_array) == null);
        }
    }
}
