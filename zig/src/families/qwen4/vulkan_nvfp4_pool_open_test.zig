//! Host-only `Engine.open` and shader admission tests for Qwen4's Vulkan bounded NVFP4 expert pool.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const pool_mod = @import("vulkan_nvfp4_pool.zig");
const base_test = @import("vulkan_nvfp4_pool_test.zig");
const t = std.testing;

test "Vulkan NVFP4 pool Engine.open refuses bad shader, features, or limits before upload and threads hooks" {
    const Gpu = @import("vulkan_gpu.zig").Gpu;
    const VkStorage = @import("vulkan_storage.zig").Backend;
    const Reader = @import("reader.zig").Reader;
    const Placed = @import("device_weights.zig").Placed(@import("engine_test.zig").B);
    const fixture = @import("expert_pool_fixture.zig");
    const FakeB = @import("engine_test.zig").B;

    // 1. Direct Loader.checkExpertPool checks: empty, corrupt, wrong workgroup size, and valid 128x1x1 SPIR-V.
    var p: cfg.Problem = .{};
    var ok_dev = base_test.fakeNvfp4Device(1 << 30);
    var ok_storage: VkStorage = undefined;
    ok_storage.dev = &ok_dev;
    var empty_loader: Gpu.Loader = .{ .images = undefined };
    empty_loader.images.nvfp4_experts = &.{};
    try t.expectError(error.UnsupportedQwen4, empty_loader.checkExpertPool(&ok_storage, &p));
    try t.expectEqualStrings("nvfp4_experts.spv: missing Vulkan NVFP4 expert shader image", p.name());

    const bad_words align(4) = [_]u32{ 1, 2, 3, 4 };
    empty_loader.images.nvfp4_experts = std.mem.sliceAsBytes(&bad_words);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, empty_loader.checkExpertPool(&ok_storage, &p));
    try t.expectEqualStrings("nvfp4_experts.spv: invalid Vulkan NVFP4 expert shader image", p.name());

    const bad_wg align(4) = [_]u32{
        0x07230203,     0x00010500,     0, 5,          0,
        (6 << 16) | 15, 5,              4, 0x6e69616d, 0,
        0,              (6 << 16) | 16, 4, 17,         64,
        1,              1,
    };
    empty_loader.images.nvfp4_experts = std.mem.sliceAsBytes(&bad_wg);
    p = .{};
    try t.expectError(error.UnsupportedQwen4, empty_loader.checkExpertPool(&ok_storage, &p));
    try t.expectEqualStrings("nvfp4_experts.spv: invalid Vulkan NVFP4 expert workgroup size", p.name());

    const good_words align(4) = [_]u32{
        0x07230203,     0x00010500,     0, 5,          0,
        (6 << 16) | 15, 5,              4, 0x6e69616d, 0,
        0,              (6 << 16) | 16, 4, 17,         128,
        1,              1,
    };
    empty_loader.images.nvfp4_experts = std.mem.sliceAsBytes(&good_words);
    try empty_loader.checkExpertPool(&ok_storage, &p);

    // 2. End-to-end Engine.open proving zero dense uploads on refusal and exact base/longest/limit forwarding.
    const HarnessGpu = struct {
        pub const Storage = FakeB;
        pub const kind: admission.Backend = .metal;
        pub const expertPoolBytes = pool_mod.bytes;
        var simulate_tfp6: bool = false;
        var cap_auto_for_fixture: bool = false;
        var saw_base_bytes: u64 = 0;
        var saw_longest_bytes: u64 = 0;
        var saw_other_experts: bool = false;
        asked_limit: u64 = 0,
        loaded_tfp6: bool = false,

        pub fn usesTfp6(_: std.mem.Allocator, _: std.Io, _: []const u8) bool {
            return simulate_tfp6;
        }
        pub fn tfp6Bytes(_: anytype, _: std.mem.Allocator, _: std.Io, _: []const u8, _: *const cfg.Config, _: usize, _: *cfg.Problem) !usize {
            return 4096;
        }
        pub fn loadTfp6(g: *@This(), _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: usize, _: *cfg.Problem) !void {
            g.loaded_tfp6 = true;
        }
        pub fn expertPoolLimit(reader: *const Reader, c: *const cfg.Config, io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, base: u64, longest: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, prob: *cfg.Problem) !u64 {
            saw_base_bytes = base;
            saw_longest_bytes = longest;
            saw_other_experts = other_experts;
            if (cap_auto_for_fixture and o.expert_cache_bytes == std.math.maxInt(u64)) {
                const shape = try pool_mod.shapeOf(c, try admission.maxBatchRows(o));
                const cap = try pool_mod.maxDeviceExpertBytes(shape, longest);
                var fixed = o;
                fixed.expert_cache_bytes = cap;
                return pool_mod.expertPoolLimit(reader, c, io, dir, other_experts, cascade, base, longest, fixed, embedding, prob);
            }
            return pool_mod.expertPoolLimit(reader, c, io, dir, other_experts, cascade, base, longest, o, embedding, prob);
        }
        pub fn loadExpertPool(g: *@This(), _: std.mem.Allocator, _: *Reader, _: usize, limit: u64, _: *cfg.Problem) !void {
            g.asked_limit = limit;
        }
        pub fn deinitDrained(_: *@This()) void {}
    };
    const HarnessLoader = struct {
        shader: []align(4) const u8,
        subgroup_size: u32 = 32,
        pub fn checkExpertPool(l: @This(), b: *const FakeB, prob: *cfg.Problem) !void {
            var dev = base_test.fakeNvfp4Device(b.longestBuffer());
            dev.v11.subgroupSize = l.subgroup_size;
            var s: VkStorage = undefined;
            s.dev = &dev;
            var inner: Gpu.Loader = .{ .images = undefined };
            inner.images.nvfp4_experts = l.shader;
            return inner.checkExpertPool(&s, prob);
        }
        pub fn load(_: @This(), _: std.mem.Allocator, _: *FakeB, _: *const cfg.Config, _: *cfg.Problem) !HarnessGpu {
            return .{};
        }
    };
    const E = @import("engine.zig").Engine(HarnessGpu);

    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.write(tmp.dir, t.io, arena.allocator(), "", .hole);
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());

    // Compute exact expected dense base bytes from the fixture so Engine.open forwarding is pinned to the byte.
    const expected_base: u64 = blk: {
        var fc = try cfg.parse(arena.allocator(), fixture.config, &p);
        defer fc.deinit();
        var fr = try Reader.openMaps(t.allocator, t.io, dir, &fc, .safetensors, false, &p);
        defer fr.close();
        break :blk (try Placed.measureFor(t.allocator, &fr, &fc, .auto, &p)).device;
    };
    const fix_expert: u64 = fixture.expert_bytes;
    const fix_slab0_per_expert: u64 = 3 * (fixture.hidden * fixture.inter / 2);

    // 2a. Missing nvfp4_experts.spv refuses before any dense weights are allocated (allocs == 0).
    var b: FakeB = .{ .longest = 64 << 20 };
    HarnessGpu.simulate_tfp6 = false;
    HarnessGpu.cap_auto_for_fixture = false;
    HarnessGpu.saw_longest_bytes = 0;
    p = .{};
    try t.expectError(error.UnsupportedQwen4, E.open(t.allocator, t.io, dir, &b, .{
        .capacity = 32,
        .window = 1,
        .budget = 256 << 20,
        .expert_cache_bytes = 16 * fix_expert,
    }, &p, HarnessLoader{ .shader = &.{} }));
    try t.expectEqualStrings("nvfp4_experts.spv: missing Vulkan NVFP4 expert shader image", p.name());
    try t.expectEqual(@as(usize, 0), b.allocs);
    try t.expectEqual(@as(u64, 64 << 20), HarnessGpu.saw_longest_bytes);

    // 2b. Missing 32-lane subgroup support refuses before any dense weights are allocated (allocs == 0).
    b = .{ .longest = 64 << 20 };
    p = .{};
    try t.expectError(error.UnsupportedQwen4, E.open(t.allocator, t.io, dir, &b, .{
        .capacity = 32,
        .window = 1,
        .budget = 256 << 20,
        .expert_cache_bytes = 16 * fix_expert,
    }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words), .subgroup_size = 16 }));
    try t.expectEqualStrings("vulkan: NVFP4 experts require 32-lane compute subgroups", p.name());
    try t.expectEqual(@as(usize, 0), b.allocs);

    // 2c. Oversize fixed limit refuses inside expertPoolLimit before any allocation (allocs == 0).
    b = .{ .longest = 10 * fix_slab0_per_expert };
    p = .{};
    try t.expectError(error.UnsupportedQwen4, E.open(t.allocator, t.io, dir, &b, .{
        .capacity = 32,
        .window = 1,
        .budget = 256 << 20,
        .expert_cache_bytes = 11 * fix_expert,
    }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words) }));
    try t.expectEqualStrings("expert_cache_bytes: above this Vulkan device's buffer limit", p.name());
    try t.expectEqual(@as(usize, 0), b.allocs);

    // 2c-bis. Missing limit (0) on NVFP4-only folder refuses with zero allocations.
    b = .{ .longest = 64 << 20 };
    p = .{};
    try t.expectError(error.UnsupportedQwen4, E.open(t.allocator, t.io, dir, &b, .{
        .capacity = 32,
        .window = 1,
        .budget = 256 << 20,
        .expert_cache_bytes = 0,
    }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words) }));
    try t.expectEqualStrings("expert_cache_bytes: Vulkan NVFP4 requires a bounded expert pool", p.name());
    try t.expectEqual(@as(usize, 0), b.allocs);

    // 2d. Valid fixed limit and capped auto limit forward exact base, longest, and limit into loadExpertPool.
    {
        var b_open: FakeB = .{ .longest = 10 * fix_slab0_per_expert };
        HarnessGpu.saw_base_bytes = 0;
        HarnessGpu.saw_longest_bytes = 0;
        p = .{};
        const eng = try E.open(t.allocator, t.io, dir, &b_open, .{
            .capacity = 32,
            .window = 1,
            .budget = 256 << 20,
            .expert_cache_bytes = 10 * fix_expert,
        }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words) });
        defer eng.close() catch {};
        try t.expectEqual(expected_base, HarnessGpu.saw_base_bytes);
        try t.expectEqual(10 * fix_slab0_per_expert, HarnessGpu.saw_longest_bytes);
        try t.expectEqual(10 * fix_expert, eng.gpu.asked_limit);
    }
    {
        var b_cap: FakeB = .{ .longest = 10 * fix_slab0_per_expert };
        HarnessGpu.cap_auto_for_fixture = true;
        HarnessGpu.saw_base_bytes = 0;
        p = .{};
        const eng = try E.open(t.allocator, t.io, dir, &b_cap, .{
            .capacity = 32,
            .window = 1,
            .budget = 256 << 20,
            .expert_cache_bytes = std.math.maxInt(u64),
        }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words) });
        defer eng.close() catch {};
        try t.expectEqual(expected_base, HarnessGpu.saw_base_bytes);
        try t.expectEqual(10 * fix_expert, eng.gpu.asked_limit);
        HarnessGpu.cap_auto_for_fixture = false;
    }
    {
        var b_auto: FakeB = .{ .longest = 10 * fix_slab0_per_expert };
        HarnessGpu.saw_base_bytes = 0;
        p = .{};
        try t.expectError(error.UnsupportedQwen4, E.open(t.allocator, t.io, dir, &b_auto, .{
            .capacity = 32,
            .window = 1,
            .budget = 256 << 20,
            .expert_cache_bytes = std.math.maxInt(u64),
        }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words) }));
        try t.expectEqual(expected_base, HarnessGpu.saw_base_bytes);
        try t.expectEqualStrings("Vulkan Qwen4 Ultra layer geometry", p.name());
        try t.expectEqual(@as(usize, 0), b_auto.allocs);
    }

    // 2e. Non-NVFP4 TFP6 folder ignores expert_cache_bytes in the engine hook (matching Metal) and loads TFP6.
    {
        const rf = @import("reader_fixture.zig");
        var tmp_tfp6 = t.tmpDir(.{});
        defer tmp_tfp6.cleanup();
        const q_cut = std.mem.indexOf(u8, fixture.config, ",\"quantization_config\"").?;
        const tfp6_cfg = try std.fmt.allocPrint(arena.allocator(), "{s}}}", .{fixture.config[0..q_cut]});
        try tmp_tfp6.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = tfp6_cfg });
        var tc = try cfg.parse(arena.allocator(), tfp6_cfg, &p);
        defer tc.deinit();
        try rf.writeTfp6(tmp_tfp6, arena.allocator(), &tc);
        const tfp6_dir = try tmp_tfp6.dir.realPathFileAlloc(t.io, ".", arena.allocator());
        b = .{ .longest = 64 << 20 };
        HarnessGpu.simulate_tfp6 = true;
        HarnessGpu.saw_other_experts = false;
        p = .{};
        const eng = try E.open(t.allocator, t.io, tfp6_dir, &b, .{
            .capacity = 32,
            .window = 1,
            .budget = 256 << 20,
            .expert_cache_bytes = 10 * fix_expert,
        }, &p, HarnessLoader{ .shader = &.{} });
        defer eng.close() catch {};
        try t.expect(HarnessGpu.saw_other_experts);
        try t.expect(eng.gpu.loaded_tfp6);
        try t.expectEqual(@as(u64, 0), eng.gpu.asked_limit);
        HarnessGpu.simulate_tfp6 = false;
    }

    // 2f. Packed folder (moe_L00.tffp5) beside NVFP4 safetensors refuses expert_cache_bytes with zero allocations.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "pack" });
    b = .{ .longest = 64 << 20 };
    p = .{};
    try t.expectError(error.UnsupportedQwen4, E.open(t.allocator, t.io, dir, &b, .{
        .capacity = 32,
        .window = 1,
        .budget = 256 << 20,
        .expert_cache_bytes = 10 * fix_expert,
    }, &p, HarnessLoader{ .shader = std.mem.sliceAsBytes(&good_words) }));
    try t.expectEqualStrings("expert_cache_bytes: this folder serves packed experts, which have no byte limit", p.name());
    try t.expectEqual(@as(usize, 0), b.allocs);
}
