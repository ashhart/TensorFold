//! Dense target parity with Q4 fused helpers and attached DFlash-2 taps, including discarded chunks.
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("cuda_kernels.zig");
const q4 = @import("cuda_q4_kernels.zig");
const dflash = @import("cuda_dflash2.zig");
const weights = @import("cuda_weights.zig");
const linear = @import("cuda_linear.zig");
const kv_mod = @import("cuda_kv.zig");
const forward = @import("cuda_forward.zig");
const fake = @import("cuda_fake_gpu_test.zig");
const fx = @import("cuda_e2e_fixture_test.zig");
const t = std.testing;

test "dense turbo drafter: suppressing stores preserves residual, norm, later KV and logits bytes" {
    const image align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const tokens = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29 };
    for ([_]@import("cuda_config.zig").Dtype{ .bf16, .fp16 }) |dt| {
        const hw = fx.HostWeights.build(dt);
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try fx.writeCheckpoint(t.allocator, t.io, tmp.dir, &hw, dt, false, false);
        const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer t.allocator.free(dir);
        const gpu = try fake.FakeGpu.init(t.allocator);
        defer {
            gpu.expectClean() catch @panic("dense tap fixture leaked");
            gpu.deinit();
        }
        var ops = try kernels.Ops.loadImages(&gpu.drv, &image, &image);
        defer ops.unload();
        var stream = try cuda.Stream.init(&gpu.drv, false);
        defer stream.deinit();
        var w = try weights.load(t.allocator, t.io, &gpu.drv, dir, false);
        defer w.deinit();
        var lin = try linear.LinearRunner.initWithLibrary(t.allocator, &gpu.drv, gpu.lt(), dt, 4096);
        defer lin.deinit();
        var kv = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w.config, fx.Micro.max_pos, 1, tokens.len);
        defer kv.deinit();
        var eng = try forward.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w, &kv, &lin, tokens.len);
        defer eng.deinit();
        var helpers: q4.Q4Ops = undefined;
        helpers.post_norm_residual_fused = try ops.ops_mod.function("tf_mg_post_norm_residual_fused");
        eng.q4_ops = &helpers;
        var taps: [tokens.len * 3 * fx.Micro.hidden]u16 = @splat(0xdead);
        var dr: dflash.Drafter = undefined;
        dr.c = .{ .hidden = fx.Micro.hidden, .ntaps = 3, .taps = .{ 0, 1, 2, 0, 0, 0, 0, 0 } };
        dr.taps_buf = @intFromPtr(&taps);
        dr.max_ctx_rows = tokens.len;
        eng.drafter = &dr;
        const expected_kv = try t.allocator.alloc(u8, @intCast(kv.plan.stream_bytes));
        defer t.allocator.free(expected_kv);
        const got_kv = try t.allocator.alloc(u8, expected_kv.len);
        defer t.allocator.free(got_kv);
        var residual: [tokens.len * fx.Micro.hidden]f32 = undefined;
        var norm: [tokens.len * fx.Micro.hidden]u16 = undefined;
        var logits: [fx.Micro.vocab]f32 = undefined;
        for ([_]usize{ 1, 4, 8 }) |rows| {
            for ([_]bool{ false, true }) |kv_only| {
                try kv.resetSlot(stream, 0);
                try eng.forwardChains(&.{.{ .slot = 0, .p0 = 0, .tokens = tokens[0..rows] }}, 0, 0);
                try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, expected_kv);
                if (!kv_only) {
                    try cuda.memory.download(&gpu.drv, eng.sc.residual, std.mem.sliceAsBytes(residual[0 .. rows * fx.Micro.hidden]));
                    try cuda.memory.download(&gpu.drv, eng.sc.normed, std.mem.sliceAsBytes(norm[0 .. rows * fx.Micro.hidden]));
                }
                try eng.forwardChains(&.{.{ .slot = 0, .p0 = rows, .tokens = &.{3} }}, 0, 1);
                try eng.readLogits(1, &logits);
                try kv.resetSlot(stream, 0);
                @memset(&taps, 0xdead);
                const fused_before = gpu.fused_count;
                const taps_before = gpu.tap_count;
                try eng.forwardChainsWithOptions(&.{.{ .slot = 0, .p0 = 0, .tokens = tokens[0..rows] }}, 0, 0, .{
                    .write_taps = false,
                    .kv_only_final_layer = kv_only,
                });
                try t.expectEqual(taps_before, gpu.tap_count);
                for (taps) |v| try t.expectEqual(@as(u16, 0xdead), v);
                if (!kv_only) {
                    var got_res: [tokens.len * fx.Micro.hidden]f32 = undefined;
                    var got_norm: [tokens.len * fx.Micro.hidden]u16 = undefined;
                    try cuda.memory.download(&gpu.drv, eng.sc.residual, std.mem.sliceAsBytes(got_res[0 .. rows * fx.Micro.hidden]));
                    try cuda.memory.download(&gpu.drv, eng.sc.normed, std.mem.sliceAsBytes(got_norm[0 .. rows * fx.Micro.hidden]));
                    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(residual[0 .. rows * fx.Micro.hidden]), std.mem.sliceAsBytes(got_res[0 .. rows * fx.Micro.hidden]));
                    try t.expectEqualSlices(u16, norm[0 .. rows * fx.Micro.hidden], got_norm[0 .. rows * fx.Micro.hidden]);
                }
                try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, got_kv);
                try t.expectEqualSlices(u8, expected_kv, got_kv);
                try t.expectEqual(@as(usize, 3), gpu.fused_count - fused_before);
                try eng.forwardChains(&.{.{ .slot = 0, .p0 = rows, .tokens = &.{3} }}, 0, 1);
                var got_logits: [fx.Micro.vocab]f32 = undefined;
                try eng.readLogits(1, &got_logits);
                try t.expectEqualSlices(u8, std.mem.asBytes(&logits), std.mem.asBytes(&got_logits));
            }
        }
    }
}

test "muse_glimmer drafter parity: attaching drafter keeps residual, norm, KV and logits 0-ULP identical" {
    const image align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const tokens = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29 };
    for ([_]@import("cuda_config.zig").Dtype{ .bf16, .fp16 }) |dt| {
        const hw = fx.HostWeights.build(dt);
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try fx.writeCheckpoint(t.allocator, t.io, tmp.dir, &hw, dt, false, false);
        const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer t.allocator.free(dir);
        const gpu = try fake.FakeGpu.init(t.allocator);
        defer {
            gpu.expectClean() catch @panic("drafter parity fixture leaked");
            gpu.deinit();
        }
        var ops = try kernels.Ops.loadImages(&gpu.drv, &image, &image);
        defer ops.unload();
        var stream = try cuda.Stream.init(&gpu.drv, false);
        defer stream.deinit();
        var w = try weights.load(t.allocator, t.io, &gpu.drv, dir, false);
        defer w.deinit();
        var lin = try linear.LinearRunner.initWithLibrary(t.allocator, &gpu.drv, gpu.lt(), dt, 4096);
        defer lin.deinit();
        var kv = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w.config, fx.Micro.max_pos, 1, tokens.len);
        defer kv.deinit();
        var eng = try forward.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w, &kv, &lin, tokens.len);
        defer eng.deinit();
        var helpers: q4.Q4Ops = undefined;
        helpers.post_norm_residual_fused = try ops.ops_mod.function("tf_mg_post_norm_residual_fused");
        eng.q4_ops = &helpers;

        const plain_kv = try t.allocator.alloc(u8, @intCast(kv.plan.stream_bytes));
        defer t.allocator.free(plain_kv);
        const drafted_kv = try t.allocator.alloc(u8, plain_kv.len);
        defer t.allocator.free(drafted_kv);
        var plain_res: [tokens.len * fx.Micro.hidden]f32 = undefined;
        var drafted_res: [tokens.len * fx.Micro.hidden]f32 = undefined;
        var plain_norm: [tokens.len * fx.Micro.hidden]u16 = undefined;
        var drafted_norm: [tokens.len * fx.Micro.hidden]u16 = undefined;
        var plain_logits: [fx.Micro.vocab]f32 = undefined;
        var drafted_logits: [fx.Micro.vocab]f32 = undefined;

        var taps: [tokens.len * 3 * fx.Micro.hidden]u16 = @splat(0xdead);
        var dr: dflash.Drafter = undefined;
        dr.c = .{ .hidden = fx.Micro.hidden, .ntaps = 3, .taps = .{ 0, 1, 2, 0, 0, 0, 0, 0 } };
        dr.taps_buf = @intFromPtr(&taps);
        dr.max_ctx_rows = tokens.len;

        for ([_]usize{ 1, 4, 8 }) |rows| {
            // Plain run: no drafter attached (uses launchPostNormResidual on every layer).
            eng.drafter = null;
            try kv.resetSlot(stream, 0);
            try eng.forwardChains(&.{.{ .slot = 0, .p0 = 0, .tokens = tokens[0..rows] }}, 0, 0);
            try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, plain_kv);
            try cuda.memory.download(&gpu.drv, eng.sc.residual, std.mem.sliceAsBytes(plain_res[0 .. rows * fx.Micro.hidden]));
            try cuda.memory.download(&gpu.drv, eng.sc.normed, std.mem.sliceAsBytes(plain_norm[0 .. rows * fx.Micro.hidden]));
            try eng.forwardChains(&.{.{ .slot = 0, .p0 = rows, .tokens = &.{3} }}, 0, 1);
            try eng.readLogits(1, &plain_logits);

            // Drafted run: drafter attached with taps written via launchPostNormResidualFused.
            eng.drafter = &dr;
            try kv.resetSlot(stream, 0);
            @memset(&taps, 0xdead);
            try eng.forwardChains(&.{.{ .slot = 0, .p0 = 0, .tokens = tokens[0..rows] }}, 0, 0);
            try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, drafted_kv);
            try cuda.memory.download(&gpu.drv, eng.sc.residual, std.mem.sliceAsBytes(drafted_res[0 .. rows * fx.Micro.hidden]));
            try cuda.memory.download(&gpu.drv, eng.sc.normed, std.mem.sliceAsBytes(drafted_norm[0 .. rows * fx.Micro.hidden]));
            try eng.forwardChains(&.{.{ .slot = 0, .p0 = rows, .tokens = &.{3} }}, 0, 1);
            try eng.readLogits(1, &drafted_logits);

            try t.expectEqualSlices(u8, plain_kv, drafted_kv);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(plain_res[0 .. rows * fx.Micro.hidden]), std.mem.sliceAsBytes(drafted_res[0 .. rows * fx.Micro.hidden]));
            try t.expectEqualSlices(u16, plain_norm[0 .. rows * fx.Micro.hidden], drafted_norm[0 .. rows * fx.Micro.hidden]);
            try t.expectEqualSlices(u8, std.mem.asBytes(&plain_logits), std.mem.asBytes(&drafted_logits));
        }
    }

    // Kernel source contract: plain and fused post-norm kernels share one 512-thread body.
    const ops_src = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/kernels/cuda/muse_glimmer/ops.cu", t.allocator, .limited(256 * 1024));
    defer t.allocator.free(ops_src);
    const fused_src = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/kernels/cuda/muse_glimmer/ops_fused.cuh", t.allocator, .limited(256 * 1024));
    defer t.allocator.free(fused_src);
    const plain_fn = ops_src[std.mem.indexOf(u8, ops_src, "tf_mg_post_norm_residual(").?..];
    try t.expect(std.mem.indexOf(u8, plain_fn, "mg_cuda::post_norm_residual_body(") != null);
    const fused_fn = fused_src[std.mem.indexOf(u8, fused_src, "tf_mg_post_norm_residual_fused(").?..];
    try t.expect(std.mem.indexOf(u8, fused_fn, "mg_cuda::post_norm_residual_body(") != null);
    try t.expect(std.mem.indexOf(u8, ops_src, "__launch_bounds__(512)\ntf_mg_post_norm_residual(") != null);
}
