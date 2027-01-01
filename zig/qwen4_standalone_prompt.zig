//! The prompt passes of the standalone Qwen4 sessions (Metal and Vulkan), stoppable between two of them.
const std = @import("std");

/// Reads `tokens[from..]` one engine window a pass; false once `downstream.keepReading`, if it has one, says stop.
pub fn read(engine: anytype, slot: anytype, tokens: []const u32, from: usize, p: anytype, downstream: anytype) !bool {
    const E = @TypeOf(engine.*);
    var used = from;
    while (used < tokens.len) {
        if (comptime std.meta.hasMethod(@TypeOf(downstream), "keepReading"))
            if (used > from and !try downstream.keepReading()) return false;
        const n = @min(engine.o.window, tokens.len - used);
        try engine.forward(&.{.{ .state = &slot.state, .tokens = tokens[used..][0..n] }}, E.NoDraw{}, p);
        try engine.keep(slot, n);
        if (comptime E.Gpu.kind == .metal) engine.backend.drain() catch |err| {
            engine.fail();
            return err;
        };
        used += n;
    }
    return true;
}

const t = std.testing;
const cfg = @import("src/families/qwen4/config.zig");
const admission = @import("src/families/qwen4/native_admission.zig");
const Metal = @import("mlx_qwen4_standalone.zig").Options;
const Vulkan = @import("vulkan_qwen4_standalone.zig").Options;

test "qwen4 standalone prompt: default options give the engine options as before, and set ones reach them" {
    var p: cfg.Problem = .{};
    var metal: Metal = .{ .context = 8192 };
    try t.expectEqual(admission.Options{ .capacity = 8192, .window = 16, .budget = 7 }, metal.engine(7));
    metal.window = 4;
    metal.expert_cache_bytes = 9;
    try t.expectEqual(admission.Options{ .capacity = 8192, .window = 4, .budget = 7, .expert_cache_bytes = 9 }, metal.engine(7));

    var vulkan: Vulkan = .{ .context = 8192, .max_tokens = 0, .device = null, .budget = null };
    try t.expectEqual(admission.Options{ .capacity = 8192, .window = 8, .budget = 7 }, try vulkan.engine(7, &p));
    vulkan.context = 5;
    try t.expectEqual(admission.Options{ .capacity = 5, .window = 5, .budget = 7 }, try vulkan.engine(7, &p));
    vulkan.window = 1;
    try t.expectEqual(admission.Options{ .capacity = 5, .window = 1, .budget = 7 }, try vulkan.engine(7, &p));
    vulkan.expert_cache_bytes = 9;
    try t.expectEqual(admission.Options{ .capacity = 5, .window = 1, .budget = 7, .expert_cache_bytes = 9 }, try vulkan.engine(7, &p));
}

test "qwen4 standalone prompt: Vulkan validates requested windows before short-context clamping" {
    var p: cfg.Problem = .{};
    for ([_]usize{ 1, 5, 16, 32 }) |context| {
        for ([_]usize{ 0, 17, std.math.maxInt(usize) }) |window| {
            const o: Vulkan = .{ .context = context, .max_tokens = 1, .device = null, .budget = null, .window = window };
            try t.expectError(error.UnsupportedQwen4, o.check(&p));
            try t.expectEqualStrings("--window", p.name());
            try t.expectError(error.UnsupportedQwen4, o.engine(7, &p));
            try t.expectEqualStrings("--window", p.name());
        }
        for ([_]usize{ 1, 16 }) |window| {
            const o: Vulkan = .{ .context = context, .max_tokens = 1, .device = null, .budget = null, .window = window };
            try o.check(&p);
            try t.expectEqual(@min(window, context), (try o.engine(7, &p)).window);
        }
    }
}

test "qwen4 standalone prompt: each window is admitted at its own plan's bytes and refused one byte below" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("src/families/qwen4/fixtures/native-dense.json"), &p);
    defer c.deinit();
    var least: u64 = 0;
    for ([_]usize{ 1, 4, 8, 16 }) |window| {
        const o: Metal = .{ .context = 32, .window = window };
        const plan = try admission.Plan.make(&c, .metal, 4096, o.engine(std.math.maxInt(u64)), &p);
        try t.expect(plan.device > least);
        least = plan.device;
        try t.expectEqual(plan, try admission.Plan.make(&c, .metal, 4096, o.engine(least), &p));
        try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .metal, 4096, o.engine(least - 1), &p));
    }
    for ([_]usize{ 0, 17 }) |window| {
        const o: Metal = .{ .context = 32, .window = window };
        try t.expectError(error.UnsupportedQwen4, admission.Plan.make(&c, .metal, 4096, o.engine(least), &p));
        try t.expectEqualStrings("--window", p.name());
        p = .{};
        try t.expectError(error.UnsupportedQwen4, o.check(&c, &p));
        try t.expectEqualStrings("--window", p.name());
    }
}

test "qwen4 standalone prompt: Metal takes an expert limit only for EXL3 outside 256/8 routing" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("src/families/qwen4/fixtures/native-dense.json"), &p);
    defer c.deinit();
    const limited: Metal = .{ .context = 32, .expert_cache_bytes = 9 };
    for (std.enums.values(@TypeOf(c.quant.mode))) |mode| for ([_][2]usize{ .{ 0, 0 }, .{ 256, 8 }, .{ 512, 8 } }) |routed| {
        c.quant.mode = mode;
        c.experts, c.top_k = routed;
        try (Metal{ .context = 32 }).check(&c, &p);
        if (mode == .exl3 and c.experts == 512) {
            try limited.check(&c, &p);
            continue;
        }
        p = .{};
        try t.expectError(error.UnsupportedQwen4, limited.check(&c, &p));
        try t.expectEqualStrings("expert_cache_bytes", p.name());
    };
}

test "qwen4 standalone prompt: after a stop between any two passes the next prompt equals a fresh run" {
    const Reader = struct {
        asked: usize = 0,
        stop: usize,
        pub fn keepReading(r: *@This()) !bool {
            r.asked += 1;
            return r.asked != r.stop;
        }
    };
    var f = try @import("src/families/qwen4/numeric_engine_test.zig").Fixture.open();
    defer f.deinit();
    const e = f.e;
    const tokens = f.doc.value.tokens;
    var p: cfg.Problem = .{};
    const fresh = try e.lease();
    try t.expect(try read(e, fresh, tokens, 0, &p, {}));
    const want = try t.allocator.dupe(u8, fresh.last);
    defer t.allocator.free(want);
    try e.release(fresh);
    for ([_]usize{ 1, 4, 8 }) |window| {
        e.o.window = window;
        const passes = try std.math.divCeil(usize, tokens.len, window);
        for (1..passes) |stop| {
            const slot = try e.lease();
            var reader: Reader = .{ .stop = stop };
            try t.expect(!try read(e, slot, tokens, 0, &p, &reader));
            try t.expectEqual(stop * window, slot.state.pos);
            try e.release(slot);
            const next = try e.lease();
            reader = .{ .stop = passes };
            try t.expect(try read(e, next, tokens, 0, &p, &reader));
            try t.expectEqual(passes - 1, reader.asked);
            try t.expectEqualSlices(u8, want, next.last);
            try e.release(next);
        }
    }
    try t.expect(e.healthy());
}

const standalone = @import("vulkan_qwen4_standalone.zig");

test "qwen4 standalone prompt: matcher admits TFP6 and ModelOpt NVFP4 while leaving other formats alone" {
    const a = t.allocator;
    const tfp6_cfg = "{\"model_type\":\"qwen4_moe\"}";
    const modelopt_mixed = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\"}}";
    const modelopt_wrapped = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}}}";
    const modelopt_w4a16 = "{\"model_type\":\"qwen4_moe_text\",\"quantization\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"W4A16_NVFP4\"}}";
    const modelopt_fp8 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"FP8\"}}";
    const mlx4_cfg = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"bits\":4,\"group_size\":64}}";
    const other_cfg = "{\"model_type\":\"qwen3_5_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}}";

    // TFP6 folders still match only when moe_L00.tffp6 is present.
    try t.expect(standalone.matchesConfig(a, tfp6_cfg, true));
    try t.expect(!standalone.matchesConfig(a, tfp6_cfg, false));

    // ModelOpt NVFP4 checkpoints match without moe_L00.tffp6.
    try t.expect(standalone.matchesConfig(a, modelopt_mixed, false));
    try t.expect(standalone.matchesConfig(a, modelopt_wrapped, false));
    try t.expect(standalone.matchesConfig(a, modelopt_w4a16, false));

    // Non-NVFP4 / MLX / other models do not match without TFP6.
    try t.expect(!standalone.matchesConfig(a, modelopt_fp8, false));
    try t.expect(!standalone.matchesConfig(a, mlx4_cfg, false));
    try t.expect(!standalone.matchesConfig(a, other_cfg, false));
    try t.expect(!standalone.matchesConfig(a, "{bad json", true));

    // Filesystem check via matches().
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    try t.expect(!standalone.matches(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = tfp6_cfg });
    try t.expect(!standalone.matches(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = modelopt_mixed });
    try t.expect(standalone.matches(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = tfp6_cfg });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp6", .data = "pack" });
    try t.expect(standalone.matches(a, t.io, dir));

    // Options.engine forwards window and expert_cache_bytes cleanly.
    var p: standalone.Problem = .{};
    const opts: standalone.Options = .{
        .context = 4096,
        .max_tokens = 32,
        .device = null,
        .budget = null,
        .window = 4,
        .expert_cache_bytes = 256 << 20,
    };
    const eng = try opts.engine(10 << 30, &p);
    try t.expectEqual(@as(usize, 4096), eng.capacity);
    try t.expectEqual(@as(usize, 4), eng.window);
    try t.expectEqual(@as(u64, 10 << 30), eng.budget);
    try t.expectEqual(@as(u64, 256 << 20), eng.expert_cache_bytes);
}
