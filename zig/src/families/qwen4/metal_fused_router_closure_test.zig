//! Cancellation witnesses, real serving adapter dispatch, and expert-loader ownership regressions.
const std = @import("std");
const t = std.testing;
const r = @import("metal_fused_router.zig");
const order = @import("metal_router_order.zig");
const bf = @import("metal_bf16.zig");
const M = @import("metal_fused_router_mock.zig");
const wo = @import("core").weight_only;
const A = @import("core").weight_only_wide.Adapter(wo, M);

const env = @import("sys").env;

test "Qwen4 fused closure: K-split cancellation reverses the serial router and shared gate" {
    var x: [17 * 2048]u16 align(16) = @splat(r.f32ToBf16(1));
    var w: [3 * 2048]u16 align(16) = @splat(0);
    w[0] = r.f32ToBf16(16777216);
    w[8] = r.f32ToBf16(1);
    w[1024] = r.f32ToBf16(-16777216);
    w[1032] = r.f32ToBf16(1);
    w[2048] = r.f32ToBf16(1.5);
    const shared = w[0..2048];
    var serial: f32 = 0;
    for (0..256) |v| serial += r.dot8(x[v * 8 ..][0..8], w[v * 8 ..][0..8]);
    try t.expectEqual(@as(f32, 1), serial);
    try t.expectEqual(@as(f32, 2), order.unfused(x[0..2048], shared));
    try t.expectEqual(@as(f32, 2), order.fused(x[0..2048], shared));
    for ([_]usize{ 1, 2, 4, 5, 8, 9, 16, 17 }) |rows| {
        var picks: [17 * 2]i32 = undefined;
        var weights: [17 * 2]u16 = undefined;
        var gate: [17]u16 = undefined;
        try r.simFusedRouter(t.allocator, x[0 .. rows * 2048], &w, shared, rows, 2048, 3, 2, picks[0 .. rows * 2], weights[0 .. rows * 2], gate[0..rows]);
        for (0..rows) |row| {
            try t.expectEqual(@as(i32, 0), picks[row * 2]);
            try t.expectEqual(@as(i32, 1), picks[row * 2 + 1]);
            try t.expectEqual(r.f32ToBf16(2), gate[row]);
        }
    }
}

test "Qwen4 fused closure: projection lane and group order match at every admitted width" {
    var rng = std.Random.DefaultPrng.init(71904);
    var x: [2048]u16 = undefined;
    var w: [2048]u16 = undefined;
    for (0..256) |width| {
        const k = (width + 1) * 8;
        for (x[0..k], w[0..k]) |*a, *b| {
            a.* = (rng.random().int(u16) & 0x807f) | 0x3f00;
            b.* = (rng.random().int(u16) & 0x807f) | 0x4700;
        }
        try t.expectEqual(@as(u32, @bitCast(order.unfused(x[0..k], w[0..k]))), @as(u32, @bitCast(order.fused(x[0..k], w[0..k]))));
    }
    try t.expectError(error.Qwen4RouterShape, r.plan(32, 2048, 256, 8, true, 0, 0, 0));
}

test "Qwen4 fused closure: actual projection entry selects p2, defaults off, and preserves raw format refusal" {
    _ = env.unsetenv("TF_QWEN4_FUSED_ARGMAX");
    defer _ = env.unsetenv("TF_QWEN4_FUSED_ARGMAX");
    const Raw = @import("core").weight_only_metal_adapter(wo, M);
    var k: A.Kernels = .{ .scalar = .{ .device = .{} } };
    defer k.deinit();
    for (Raw.argmax_names, 0..) |name, i| {
        k.scalar.argmax_pipes[i] = try M.Pipeline.init(.{}, .{}, name, false);
        k.scalar.argmax_count += 1;
    }
    const G = struct {
        pub const Metal = M;
        projection: ?A.Kernels,
        attention: ?struct { flash_nax: ?M.Pipeline, sparse_nax: ?M.Pipeline, idx_scores_nax: ?M.Pipeline } = null,
        gdn: ?struct { chunk_nax: ?M.Pipeline } = null,
    };
    var gpu: G = .{ .projection = k };
    try @import("prefill_invariant.zig").apply(&gpu);
    try t.expect(gpu.projection.?.scalar.argmax_extra == null);
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_QWEN4_FUSED_ARGMAX", "1", 1));
    try bf.configureArgmax(&gpu);
    k = gpu.projection.?;
    try t.expect(k.scalar.argmax_extra != null);
    const x = try M.Device.buffer(.{}, 3 * 2048 * 2, 0);
    defer x.deinit();
    const w = try M.Device.buffer(.{}, 513 * 2048 * 2, 0);
    defer w.deinit();
    const parts = try M.Device.buffer(.{}, 3 * 3 * 8, 0);
    defer parts.deinit();
    const out = try M.Device.buffer(.{}, 12, 0);
    defer out.deinit();
    const xv: A.View = .{ .buffer = x, .len = x.length() };
    const wv: A.View = .{ .buffer = w, .len = w.length() };
    const pv: A.View = .{ .buffer = parts, .len = parts.length() };
    const ov: A.View = .{ .buffer = out, .len = out.length() };
    var p: wo.Params = .{ .rows = 3, .n = 513, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    M.dispatches = 0;
    try k.encodeArgmax(.{}, p, xv, wv, pv, ov);
    try t.expectEqual(@as(usize, 2), M.dispatches);
    try t.expectEqualStrings(@import("metal_lm_head_argmax.zig").kernel_part, M.first_pipe);
    try t.expectEqualStrings(@import("metal_lm_head_argmax.zig").kernel_join, M.last_pipe);
    M.dispatches = 0;
    try t.expectError(error.WeightOnlyBuffer, k.encodeArgmax(.{}, p, xv, wv, .{ .buffer = parts, .len = parts.length() - 1 }, ov));
    try t.expectEqual(@as(usize, 0), M.dispatches);
    for (std.enums.values(wo.Format)) |format| {
        if (format == .bf16) continue;
        p.format = format;
        try t.expect(!k.supportsFusedArgmax(p));
        try t.expectError(error.WeightOnlyArgmaxFormat, k.encodeArgmax(.{}, p, xv, wv, pv, ov));
        try t.expectEqual(@as(usize, 0), M.dispatches);
    }
    const Formats = enum { bf16, f16, f32 };
    try t.expect(!bf.usePipelinedArgmax(true, Formats.f32));
    try t.expect(!bf.usePipelinedArgmax(true, Formats.f16));
    try t.expect(!bf.usePipelinedArgmax(false, Formats.bf16));
    p.format = .bf16;
    k.scalar.argmax_override = null;
    try k.encodeArgmax(.{}, p, xv, wv, pv, ov);
    try t.expectEqualStrings("tf_wo_bf16_argmax_part_m4", M.first_pipe);
    try t.expectEqualStrings("tf_wo_bf16_argmax_join", M.last_pipe);
}

test "Qwen4 fused closure: expert loader releases all NAX pipelines on router failure" {
    const cfg = @import("config.zig");
    const Reader = @import("reader.zig").Reader;
    const Experts = @import("metal_exl3_nax.zig").Experts(M);
    var c: cfg.Config = undefined;
    c.hidden = 2048;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    c.layers = 0;
    var backend: M.Backend = .{};
    var g = .{ .backend = &backend, .c = &c };
    var reader: Reader = undefined;
    var problem: cfg.Problem = .{};
    defer _ = env.unsetenv("TF_QWEN4_FUSED_ROUTER");
    const fail_names = [_]?[]const u8{ null, null, r.kernel_r1, r.kernel_m };
    for (fail_names, 0..) |name, i| {
        try t.expectEqual(@as(c_int, 0), env.setenv("TF_QWEN4_FUSED_ROUTER", if (i == 0) "invalid" else "1", 1));
        M.fail_name = name;
        M.fail_library = i == 1;
        defer {
            M.fail_name = null;
            M.fail_library = false;
        }
        M.acquired_nax = 0;
        const want = if (i == 0) error.InvalidEnvironment else if (i == 1) error.RouterLibrary else error.RouterPipeline;
        try t.expectError(want, Experts.load(t.allocator, &reader, &g, 1, &problem));
        try t.expectEqual(@as(usize, 56), M.acquired_nax);
        try t.expectEqual(@as(usize, 0), M.live_nax);
        try t.expectEqual(@as(usize, 0), M.live_pipes);
        try t.expectEqual(@as(usize, 0), M.live_libs);
        try t.expectEqual(@as(usize, 0), M.live_buffers);
    }
}

test "Qwen4 EXL3 loader selects 8-slot route_rot_gu_r1 for <=256 experts and _512 above 256" {
    const cfg = @import("config.zig");
    const Reader = @import("reader.zig").Reader;
    const Experts = @import("metal_exl3_nax.zig").Experts(M);
    _ = env.unsetenv("TF_QWEN4_FUSED_ROUTER");
    const cases = [_]struct { experts: usize, top_k: usize, want: []const u8 }{
        .{ .experts = 256, .top_k = 8, .want = "qwen4_moe_exl3_route_rot_gu_r1" },
        .{ .experts = 512, .top_k = 10, .want = "qwen4_moe_exl3_route_rot_gu_r1_512" },
    };
    for (cases) |tc| {
        var c: cfg.Config = undefined;
        c.hidden = 2560;
        c.intermediate = 640;
        c.experts = tc.experts;
        c.top_k = tc.top_k;
        c.layers = 0;
        c.quant = .{ .mode = .exl3 };
        var backend: M.Backend = .{};
        var g = .{ .backend = &backend, .c = &c };
        var reader: Reader = undefined;
        reader.namespace = .causal;
        reader.lazy = false;
        var problem: cfg.Problem = .{};
        var ex = try Experts.load(t.allocator, &reader, &g, 1, &problem);
        defer ex.deinit(&backend);
        try t.expectEqualStrings(tc.want, ex.route_rot_gu_r1.name);
    }
    try t.expectEqual(@as(usize, 0), M.live_pipes);
    try t.expectEqual(@as(usize, 0), M.live_libs);
    try t.expectEqual(@as(usize, 0), M.live_buffers);
}
