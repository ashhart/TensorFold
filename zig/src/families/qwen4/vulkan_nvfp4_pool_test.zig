//! Host-only (zero GPU) verification for Qwen4's Vulkan bounded NVFP4 expert pool sizing, admission, and features.
const std = @import("std");
const vk = @import("vulkan");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const pool_mod = @import("vulkan_nvfp4_pool.zig");
const host = @import("expert_pool.zig");
const catalog = @import("expert_catalog.zig");
const core = @import("core");
const fsr = @import("fsr");
const t = std.testing;

pub fn qwen4UltraConfig() cfg.Config {
    var c: cfg.Config = .{
        .doc = undefined,
        .root = undefined,
        .text = undefined,
        .hidden = 2048,
        .vocab = 248320,
        .layers = 40,
        .intermediate = 512,
        .experts = 256,
        .top_k = 8,
        .context = 32768,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 256,
        .rotary = 64,
        .theta = 10_000_000.0,
        .key_heads = 16,
        .value_heads = 32,
        .key_dim = 128,
        .value_dim = 128,
        .conv = 4,
        .streams = 4,
        .lowrank = 256,
        .eps = 1e-6,
        .gate = .silu,
        .index_heads = 4,
        .index_dim = 128,
        .index_budget = 2048,
        .index_ratio = 4,
        .ple_count = 1,
        .ple_dim = 2048,
        .ple_conv = 4,
        .ngram = 3,
        .ngram_heads = 8,
        .ngram_vocab = 248320,
        .ngram_parts = 128,
        .ngram_divisor = 1,
        .seed = 1234,
        .tie_embeddings = false,
        .quant = .{},
    };
    c.ple[1] = true;
    for (c.kinds[0..c.layers], 0..) |*kind, layer| {
        kind.* = if (layer % 4 == 3) .indexed_attention else .linear_attention;
    }
    return c;
}

pub fn fakeNvfp4Device(max_buf: u64) vk.Device {
    var dev: vk.Device = undefined;
    dev.features = .{ .storage16 = true, .int16 = true };
    dev.properties = std.mem.zeroes(vk.c.VkPhysicalDeviceProperties);
    dev.properties.limits.maxStorageBufferRange = @intCast(@min(max_buf, std.math.maxInt(u32)));
    dev.v11 = std.mem.zeroes(vk.c.VkPhysicalDeviceVulkan11Properties);
    dev.v11.maxMemoryAllocationSize = max_buf;
    dev.v11.subgroupSize = 32;
    dev.v11.subgroupSupportedStages = vk.c.VK_SHADER_STAGE_COMPUTE_BIT;
    dev.v11.subgroupSupportedOperations = vk.c.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    dev.v13 = std.mem.zeroes(vk.c.VkPhysicalDeviceVulkan13Properties);
    dev.v13.maxBufferSize = max_buf;
    return dev;
}

test "Vulkan NVFP4 pool sizing enforces least, charges exact bytes, and respects Adreno 1 GiB slab cap" {
    const c = qwen4UltraConfig();
    var p: cfg.Problem = .{};

    // One expert = 3 * 2048 * 512 = 3,145,728 weights -> 1,572,864 B codes + 196,608 B scales = 1,769,472 B.
    const one_expert: u64 = 1_572_864 + 196_608;
    try t.expectEqual(8 * one_expert, try pool_mod.least(&c, 1));
    try t.expectEqual(64 * one_expert, try pool_mod.least(&c, 8));

    // One byte below `least` is refused with an actionable problem message.
    try t.expectError(error.ExpertPoolTooSmall, pool_mod.bytes(&c, 1, 8 * one_expert - 1, &p));
    try t.expectEqualStrings("expert_cache_bytes: below the experts one pass can route to", p.name());

    // Adreno 1 GiB allocation limit admits 682 experts (~1.21 GB total) and refuses 683 experts (slab 0 > 1 GiB).
    const adreno_limit = pool_mod.deviceBufferLimit(1 << 30, 1 << 30, 1 << 30);
    try t.expectEqual(@as(u64, 1 << 30), adreno_limit);

    const shape = try pool_mod.shapeOf(&c, 8);
    const plan_682 = try host.Plan.of(shape, 682 * one_expert);
    try t.expectEqual(@as(usize, 682), plan_682.pool.slots);
    p = .{};
    try pool_mod.checkDeviceLimit(shape, plan_682, adreno_limit, &p);

    const plan_683 = try host.Plan.of(shape, 683 * one_expert);
    try t.expectEqual(@as(usize, 683), plan_683.pool.slots);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.checkDeviceLimit(shape, plan_683, adreno_limit, &p));
    try t.expectEqualStrings("expert_cache_bytes: above this Vulkan device's buffer limit", p.name());

    // Smaller maxStorageBufferRange (e.g. 128 MiB on Adreno 750) caps slab 0 tightly too.
    const a750_limit = pool_mod.deviceBufferLimit(1 << 30, 1 << 30, 128 << 20);
    try t.expectEqual(@as(u64, 128 << 20), a750_limit);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.checkDeviceLimit(shape, plan_682, a750_limit, &p));
}

test "Vulkan NVFP4 pool 3-projection strided slabs fit exact descriptor windows for gate, up, and down" {
    const c = qwen4UltraConfig();
    const shape = try pool_mod.shapeOf(&c, 8);
    const strides = try shape.strides();
    const plan = try host.Plan.of(shape, 64 * (strides[0] + strides[1]));
    const sizes = try pool_mod.bufferSizes(shape, plan);
    const proj_w_bytes: u64 = @as(u64, c.hidden) * c.intermediate / 2;
    const proj_s_bytes: u64 = @as(u64, c.hidden) * c.intermediate / 16;
    const w_offsets = [3]u64{ 0, proj_w_bytes, 2 * proj_w_bytes };
    const s_offsets = [3]u64{ 0, proj_s_bytes, 2 * proj_s_bytes };

    for ([_]u64{ 64, 256 }) |align_bytes| {
        for (0..3) |which| {
            const down = which == 2;
            const params: vk.qwen4_nvfp4.Params = .{
                .slots = @intCast(8 * c.top_k),
                .n = @intCast(if (down) c.hidden else c.intermediate),
                .k = @intCast(if (down) c.intermediate else c.hidden),
                .group = 64,
                .repeat = if (down) 1 else @intCast(c.top_k),
                .flags = vk.qwen4_nvfp4.flag_use_map | vk.qwen4_nvfp4.flag_use_gs_buf,
                .w_stride_words = @intCast(strides[0] / 4),
                .s_stride_halfs = @intCast(strides[1] / 2),
            };
            const planned = try params.plan(.{
                .pool_slots = @intCast(plan.pool.slots),
                .map_len = @intCast(c.experts),
            });
            const w_first = std.mem.alignBackward(u64, w_offsets[which], align_bytes);
            const w_bytes = std.mem.alignForward(u64, (w_offsets[which] - w_first) + @as(u64, planned.weights) * 4, 4);
            const s_first = std.mem.alignBackward(u64, s_offsets[which], align_bytes);
            const s_bytes = std.mem.alignForward(u64, (s_offsets[which] - s_first) + @as(u64, planned.scales) * 2, 4);
            try t.expect(w_first + w_bytes <= sizes[0]);
            try t.expect(s_first + s_bytes <= sizes[1]);
        }
    }
}

test "Vulkan NVFP4 pool auto limit caps at device buffer limit while oversize fixed values stay refused" {
    const c = qwen4UltraConfig();
    var p: cfg.Problem = .{};
    const one_expert: u64 = 1_572_864 + 196_608;
    const base_weights: u64 = 5_600_000_000;
    const adreno_limit: u64 = 1 << 30;
    const shape_w1 = try pool_mod.shapeOf(&c, 1);

    // Without a device cap, auto takes the full remaining Vulkan budget slack (> 682 experts on 8 GiB).
    const o_auto_8g: admission.Options = .{
        .capacity = 4096,
        .window = 1,
        .budget = 8 * (1 << 30),
        .expert_cache_bytes = std.math.maxInt(u64),
    };
    const uncapped = try pool_mod.resolveLimit(&c, base_weights, o_auto_8g, .{}, &p);
    try t.expect(uncapped > 682 * one_expert);
    try t.expect(uncapped < o_auto_8g.budget - base_weights);

    // With Adreno's 1 GiB single-buffer cap, auto caps cleanly at 682 experts and passes checkDeviceLimit.
    const capped = try pool_mod.resolveLimitForDevice(&c, base_weights, o_auto_8g, .{}, adreno_limit, &p);
    try t.expectEqual(682 * one_expert, capped);
    const plan_capped = try host.Plan.of(shape_w1, capped);
    try t.expectEqual(@as(usize, 682), plan_capped.pool.slots);
    try pool_mod.checkDeviceLimit(shape_w1, plan_capped, adreno_limit, &p);

    // With a 128 MiB cap (e.g. Adreno 750), auto caps at 85 experts and passes checkDeviceLimit.
    const capped_128 = try pool_mod.resolveLimitForDevice(&c, base_weights, o_auto_8g, .{}, 128 << 20, &p);
    try t.expectEqual(85 * one_expert, capped_128);
    try pool_mod.checkDeviceLimit(shape_w1, try host.Plan.of(shape_w1, capped_128), 128 << 20, &p);

    // When RAM slack is smaller than the device buffer cap, auto stays bounded by RAM slack.
    const o_tight_ram: admission.Options = .{
        .capacity = 4096,
        .window = 1,
        .budget = base_weights + (700 << 20),
        .expert_cache_bytes = std.math.maxInt(u64),
    };
    const ram_capped = try pool_mod.resolveLimitForDevice(&c, base_weights, o_tight_ram, .{}, adreno_limit, &p);
    try t.expect(ram_capped >= try pool_mod.least(&c, 1));
    try t.expect(ram_capped < 682 * one_expert);

    // Explicit fixed oversize value is NEVER silently shrunk and still fails checkDeviceLimit.
    const o_fixed_big: admission.Options = .{
        .capacity = 4096,
        .window = 1,
        .budget = 12 * (1 << 30),
        .expert_cache_bytes = 683 * one_expert,
    };
    const fixed_res = try pool_mod.resolveLimitForDevice(&c, base_weights, o_fixed_big, .{}, adreno_limit, &p);
    try t.expectEqual(683 * one_expert, fixed_res);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.checkDeviceLimit(shape_w1, try host.Plan.of(shape_w1, fixed_res), adreno_limit, &p));
    try t.expectEqualStrings("expert_cache_bytes: above this Vulkan device's buffer limit", p.name());

    // Device buffer cap too small for even one pass's least experts still fails checkDeviceLimit.
    const tiny_limit = try pool_mod.resolveLimitForDevice(&c, base_weights, o_auto_8g, .{}, 10 << 20, &p);
    try t.expectEqual(8 * one_expert, tiny_limit);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.checkDeviceLimit(shape_w1, try host.Plan.of(shape_w1, tiny_limit), 10 << 20, &p));
}

test "Vulkan NVFP4 pool demand publishes nothing when a read fails mid-miss" {
    const FailReader = struct {
        fail: bool = false,
        reads: usize = 0,
        pub fn fileSize(_: *@This(), _: usize) !u64 {
            return 4096;
        }
        pub fn readAt(self: *@This(), _: usize, dst: []u8, offset: u64) !usize {
            self.reads += 1;
            if (self.fail) return error.InputOutput;
            @memset(dst, @truncate(offset ^ 0x5a));
            return dst.len;
        }
    };

    const a = t.allocator;
    const keys: usize = 4;
    const slots: usize = 2;
    const strides = [catalog.components]u64{ 64, 16 };
    const spans = try a.alloc([catalog.components]fsr.reader.Span, keys);
    defer a.free(spans);
    for (spans, 0..) |*sp, k| {
        sp.*[0] = .{ .file = 0, .offset = k * 64, .length = 64 };
        sp.*[1] = .{ .file = 0, .offset = 256 + k * 16, .length = 16 };
    }
    const slab0 = try a.alloc(u8, slots * 64);
    defer a.free(slab0);
    const slab1 = try a.alloc(u8, slots * 16);
    defer a.free(slab1);
    const map = try a.alloc(i32, keys);
    defer a.free(map);

    var reader: FailReader = .{};
    const Arena = fsr.arena.ArenaOf(*FailReader, catalog.components);
    var ar = try Arena.initMapped(a, &reader, spans, strides, .{ slab0, slab1 }, map);
    defer ar.deinit();

    // First demand succeeds and maps expert 0.
    try ar.demand(&.{0});
    try t.expect(map[0] >= 0);
    try t.expectEqual(@as(i32, -1), map[1]);

    // Second demand fails on I/O: expert 1 must stay unmapped (-1).
    reader.fail = true;
    try t.expectError(error.InputOutput, ar.demand(&.{ 0, 1 }));
    try t.expectEqual(@as(i32, -1), map[1]);
    try t.expect(map[0] >= 0);
}

test "Vulkan NVFP4 pool admission accepts ModelOpt NVFP4 and BF16 while refusing other formats" {
    var c = qwen4UltraConfig();
    var p: cfg.Problem = .{};

    // BF16 (TFP6 checkpoints) stays admitted.
    _ = try admission.check(&c, .vulkan, &p);

    // ModelOpt MIXED_PRECISION (default bf16 + NVFP4 routed experts + FP8 PLE) is admitted.
    c.quant = .{ .mode = .modelopt, .default = .{ .format = .bf16, .group = 0 } };
    _ = try admission.check(&c, .vulkan, &p);

    // ModelOpt NVFP4 (default nvfp4 with dense layers excluded) is admitted.
    c.quant = .{ .mode = .modelopt, .default = .{ .format = .nvfp4, .group = 16 } };
    _ = try admission.check(&c, .vulkan, &p);

    // ModelOpt FP8, MLX, FP8-block, EXL3, and UTQ stay refused on Vulkan.
    c.quant = .{ .mode = .modelopt, .default = .{ .format = .fp8, .group = 0 } };
    try t.expectError(error.UnsupportedQwen4, admission.check(&c, .vulkan, &p));
    for ([_]@TypeOf(c.quant.mode){ .mlx, .fp8_block, .exl3, .utq }) |mode| {
        c.quant = .{ .mode = mode };
        try t.expectError(error.UnsupportedQwen4, admission.check(&c, .vulkan, &p));
    }

    // Plan sizes on Vulkan at context=4096 and windows 1, 4, 8 fit well below Adreno's 1 GiB allocation cap.
    c.quant = .{ .mode = .modelopt, .default = .{ .format = .bf16, .group = 0 } };
    const adreno_limit: u64 = 1 << 30;
    const base_weights: u64 = 5_600_000_000;
    for ([_]usize{ 1, 4, 8 }) |window| {
        const plan = try admission.Plan.make(&c, .vulkan, base_weights, .{
            .capacity = 4096,
            .window = window,
            .budget = 12 * (1 << 30),
        }, &p);
        try t.expect(plan.state < adreno_limit);
        try t.expect(plan.scratch < adreno_limit);
    }
}

test "Vulkan NVFP4 pool usesTfp6 distinguishes packed TFP6 folders from safetensors folders" {
    const Gpu = @import("vulkan_gpu.zig").Gpu;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);

    try t.expect(!Gpu.usesTfp6(t.allocator, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp6", .data = "pack" });
    try t.expect(Gpu.usesTfp6(t.allocator, t.io, dir));
}

test "Vulkan NVFP4 pool expertPoolLimit and Loader.checkExpertPool enforce caps, features, and Metal parity" {
    const Reader = @import("reader.zig").Reader;
    const Gpu = @import("vulkan_gpu.zig").Gpu;
    const VkStorage = @import("vulkan_storage.zig").Backend;
    comptime {
        std.debug.assert(@hasDecl(Gpu, "expertPoolLimit"));
        std.debug.assert(@hasDecl(VkStorage, "longestBuffer"));
        std.debug.assert(@hasDecl(Gpu.Loader, "checkExpertPool"));
    }

    const c = qwen4UltraConfig();
    const one_expert: u64 = 1_572_864 + 196_608;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);

    var r_nvfp4: Reader = undefined;
    r_nvfp4.stats = .{ .routed = .nvfp4 };
    var r_none: Reader = undefined;
    r_none.stats = .{ .routed = .none };

    var dev = fakeNvfp4Device(1 << 30);
    var storage: VkStorage = undefined;
    storage.dev = &dev;
    try t.expectEqual(@as(u64, 1 << 30), storage.longestBuffer());

    const good_words align(4) = [_]u32{
        0x07230203,     0x00010500,     0, 5,          0,
        (6 << 16) | 15, 5,              4, 0x6e69616d, 0,
        0,              (6 << 16) | 16, 4, 17,         128,
        1,              1,
    };
    var loader: Gpu.Loader = .{ .images = undefined };
    loader.images.nvfp4_experts = std.mem.sliceAsBytes(&good_words);

    var p: cfg.Problem = .{};
    const base: u64 = 5_600_000_000;
    const o_zero: admission.Options = .{ .capacity = 4096, .window = 1, .budget = 12 * (1 << 30), .expert_cache_bytes = 0 };
    const o_fixed_64: admission.Options = .{ .capacity = 4096, .window = 1, .budget = 12 * (1 << 30), .expert_cache_bytes = 64 * one_expert };
    const o_fixed_683: admission.Options = .{ .capacity = 4096, .window = 1, .budget = 12 * (1 << 30), .expert_cache_bytes = 683 * one_expert };
    const o_auto: admission.Options = .{ .capacity = 4096, .window = 1, .budget = 12 * (1 << 30), .expert_cache_bytes = std.math.maxInt(u64) };

    // Non-NVFP4 folders return 0 even when expert_cache_bytes is set (matching Metal's engine option).
    try t.expectEqual(@as(u64, 0), try pool_mod.expertPoolLimit(&r_none, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_zero, .{}, &p));
    try t.expectEqual(@as(u64, 0), try pool_mod.expertPoolLimit(&r_none, &c, t.io, dir, true, false, base, storage.longestBuffer(), o_zero, .{}, &p));
    try t.expectEqual(@as(u64, 0), try pool_mod.expertPoolLimit(&r_none, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_fixed_64, .{}, &p));
    try t.expectEqual(@as(u64, 0), try pool_mod.expertPoolLimit(&r_none, &c, t.io, dir, true, false, base, storage.longestBuffer(), o_fixed_64, .{}, &p));
    try t.expectEqual(@as(u64, 0), try pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, true, false, base, storage.longestBuffer(), o_zero, .{}, &p));

    // NVFP4 checkpoints paired with packed experts refuse expert_cache_bytes by name.
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, true, false, base, storage.longestBuffer(), o_fixed_64, .{}, &p));
    try t.expectEqualStrings("expert_cache_bytes: this folder serves packed experts, which have no byte limit", p.name());

    // NVFP4-only folder with expert_cache_bytes == 0 refuses cleanly.
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_zero, .{}, &p));
    try t.expectEqualStrings("expert_cache_bytes: Vulkan NVFP4 requires a bounded expert pool", p.name());

    // 64-lane, 128-lane, and 16-lane-default devices pinnable to 32 lanes are all admitted by Loader.checkExpertPool.
    for ([_]u32{ 32, 64, 128 }) |lanes| {
        var wide = fakeNvfp4Device(1 << 30);
        wide.v11.subgroupSize = lanes;
        storage.dev = &wide;
        try loader.checkExpertPool(&storage, &p);
    }
    {
        var pinned = fakeNvfp4Device(1 << 30);
        pinned.v11.subgroupSize = 16;
        pinned.features.subgroup_size_control = true;
        pinned.features.compute_full_subgroups = true;
        pinned.v13.requiredSubgroupSizeStages = vk.c.VK_SHADER_STAGE_COMPUTE_BIT;
        pinned.v13.minSubgroupSize = 16;
        pinned.v13.maxSubgroupSize = 64;
        pinned.v13.maxComputeWorkgroupSubgroups = 32;
        storage.dev = &pinned;
        try loader.checkExpertPool(&storage, &p);
    }

    // Missing device features (storage16, int16, compute subgroups, shuffle, 32-lane) refuse by name before upload.
    {
        var bad = fakeNvfp4Device(1 << 30);
        bad.features.storage16 = false;
        storage.dev = &bad;
        p = .{};
        try t.expectError(error.UnsupportedQwen4, loader.checkExpertPool(&storage, &p));
        try t.expectEqualStrings("vulkan: NVFP4 experts require 16-bit storage (storage16)", p.name());

        bad = fakeNvfp4Device(1 << 30);
        bad.features.int16 = false;
        p = .{};
        try t.expectError(error.UnsupportedQwen4, loader.checkExpertPool(&storage, &p));
        try t.expectEqualStrings("vulkan: NVFP4 experts require 16-bit integers (int16)", p.name());

        bad = fakeNvfp4Device(1 << 30);
        bad.v11.subgroupSupportedStages = vk.c.VK_SHADER_STAGE_FRAGMENT_BIT;
        p = .{};
        try t.expectError(error.UnsupportedQwen4, loader.checkExpertPool(&storage, &p));
        try t.expectEqualStrings("vulkan: NVFP4 experts require compute-stage subgroup operations", p.name());

        bad = fakeNvfp4Device(1 << 30);
        bad.v11.subgroupSupportedOperations = vk.c.VK_SUBGROUP_FEATURE_BASIC_BIT;
        p = .{};
        try t.expectError(error.UnsupportedQwen4, loader.checkExpertPool(&storage, &p));
        try t.expectEqualStrings("vulkan: NVFP4 experts require subgroup basic and shuffle operations", p.name());

        bad = fakeNvfp4Device(1 << 30);
        bad.v11.subgroupSize = 16;
        p = .{};
        try t.expectError(error.UnsupportedQwen4, loader.checkExpertPool(&storage, &p));
        try t.expectEqualStrings("vulkan: NVFP4 experts require 32-lane compute subgroups", p.name());
        storage.dev = &dev;
    }

    // Fixed limit within Adreno 1 GiB cap succeeds; fixed oversize 683 is refused directly inside expertPoolLimit.
    try t.expectEqual(64 * one_expert, try pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_fixed_64, .{}, &p));
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_fixed_683, .{}, &p));
    try t.expectEqualStrings("expert_cache_bytes: above this Vulkan device's buffer limit", p.name());

    // Auto caps at 682 experts on 1 GiB Adreno and 85 on 128 MiB Adreno 750; exact base subtracts from RAM slack.
    try t.expectEqual(682 * one_expert, try pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_auto, .{}, &p));
    dev.properties.limits.maxStorageBufferRange = 128 << 20;
    try t.expectEqual(@as(u64, 128 << 20), storage.longestBuffer());
    try t.expectEqual(85 * one_expert, try pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_auto, .{}, &p));
    dev = fakeNvfp4Device(4 << 30);
    const o_slack: admission.Options = .{ .capacity = 4096, .window = 1, .budget = base + (800 << 20), .expert_cache_bytes = std.math.maxInt(u64) };
    const slack_a = try pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base, storage.longestBuffer(), o_slack, .{}, &p);
    const slack_b = try pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, false, base + (64 << 20), storage.longestBuffer(), o_slack, .{}, &p);
    try t.expectEqual(slack_a - (64 << 20), slack_b);

    // Cascade is refused by name.
    p = .{};
    try t.expectError(error.UnsupportedQwen4, pool_mod.expertPoolLimit(&r_nvfp4, &c, t.io, dir, false, true, base, storage.longestBuffer(), o_fixed_64, .{}, &p));
    try t.expectEqualStrings("expert_cache_bytes: hc_cascade routes outside the NVFP4 expert pool", p.name());
}
