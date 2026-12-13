const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Host invariants for Flash Next's external DFlash2 drafter: buffers, bounds, state sync, and CLI gates.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const state_mod = @import("cuda_dflash2_state.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const fixtures = @import("cuda_lanes_restore_test.zig").NS(S);

        test "Flash Next DFlash2 stream, scratch, and non-cluster qmmf reduction accounting" {
            try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
            try std.testing.expectEqual(@as(usize, 17), state_mod.max_chunks);
            try std.testing.expectEqual(@as(usize, 11_141_120), dflash2.ringBytes());
            try std.testing.expectEqual(@as(usize, 11_141_120 + 512 * 20_480), dflash2.laneBytes(512));
            // Small TF_FLASHNEXT_CHUNK values still allocate enough tap rows for verify/copy windows.
            for ([_]usize{ 1, 4, 8, 15, 16 }) |chunk| {
                try std.testing.expect(dflash2.tapRows(chunk) >= mtp.window());
                try std.testing.expect(dflash2.tapRows(chunk) >= mtp.bufferRows());
                try std.testing.expect(dflash2.tapRows(chunk) >= cfg.block_size);
            }
            var expected_scratch: u64 = 0;
            for (state_mod.scratchSizes()) |size| expected_scratch += size;
            try std.testing.expectEqual(expected_scratch, dflash2.scratchBytes());
            try std.testing.expect(dflash2.fixedBytes() > dflash2.weights.Weights.deviceBytes() + expected_scratch);
            // Non-cluster SMs (sm_80/86/89): qmmPartBytes covers every DFlash2 linear shape at its max non-fused m.
            var lane_no_cluster: cuda.qmmf.Lane = undefined;
            lane_no_cluster.clusters = false;
            const shapes = [_]struct { n: u32, k: u32, m: usize }{
                .{ .n = cfg.hidden, .k = cfg.taps_n * cfg.hidden, .m = state_mod.absorb_rows - 1 },
                .{ .n = cfg.query_width, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.kv_width, .k = cfg.hidden, .m = state_mod.absorb_rows - 1 },
                .{ .n = cfg.hidden, .k = cfg.query_width, .m = cfg.block_size },
                .{ .n = cfg.intermediate, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.hidden, .k = cfg.intermediate, .m = cfg.block_size },
                .{ .n = cfg.dyn_width, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.vocab, .k = cfg.hidden, .m = cfg.draft_rows },
                .{ .n = cfg.rank, .k = cfg.hidden, .m = cfg.draft_rows },
            };
            for (shapes) |sh| {
                const w: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = sh.n, .k = sh.k, .npad = sh.n };
                try std.testing.expect(lane_no_cluster.partBytes(sh.m, w) <= dflash2.qmmPartBytes());
            }
        }

        test "Flash Next DFlash2 Lane.init sizes taps_cap for small chunks and ring snapshot copies all 10 rings" {
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var lane = try dflash2.Lane.init(&driver, 4);
            defer lane.deinit();
            try std.testing.expect(lane.taps_cap >= mtp.bufferRows());
            try std.testing.expectEqual(lane.taps_cap * state_mod.tap_row_bytes, lane.taps.len);
            try lane.saveRings(stream, 0x9000_0000);
            try lane.restoreRings(stream, 0x9000_0000, 12, 48);
            try std.testing.expectEqual(@as(u64, 12), lane.from);
            try std.testing.expectEqual(@as(u64, 48), lane.end);
        }

        test "Flash Next DFlash2 absorbKept is idempotent and guards against gaps" {
            var df: dflash2.Drafter = undefined;
            var e: @import("cuda_prompt.zig").NS(S).Engine = undefined;
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var d: mtp.Draft = undefined;
            d.fed0 = 32;
            d.rows = 8;
            var dl: dflash2.Lane = undefined;
            dl.from = 0;
            dl.end = 36;
            // Already absorbed to 32 + 4 = 36: idempotent no-op without touching GPU kernels.
            try df.absorbKept(&e, stream, &d, &dl, 4);
            try std.testing.expectEqual(@as(u64, 36), dl.end);
            // Requesting fewer than already absorbed reports DraftContextGap.
            try std.testing.expectError(error.DraftContextGap, df.absorbKept(&e, stream, &d, &dl, 2));
            // Out-of-bounds keep count reports CannotRewind.
            try std.testing.expectError(error.CannotRewind, df.absorbKept(&e, stream, &d, &dl, 0));
            try std.testing.expectError(error.CannotRewind, df.absorbKept(&e, stream, &d, &dl, 9));
        }

        test "Flash Next DFlash2 takes_drafter matches shape and refuses slide/bad drafter_bits before driver access" {
            const Tri = @import("cuda_launch.zig").Tri;
            const F = @import("cuda_lanes.zig").Namespace(S, Tri);
            try std.testing.expectEqual(flashnext_geom.isQwen4Moe(S), F.takes_drafter);
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            if (flashnext_geom.isQwen4Moe(S)) {
                try std.testing.expectError(error.FlashNextDrafterSlideUnsupported, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2", .slide = true }));
                try std.testing.expectError(error.FlashNextDrafterBitsUnsupported, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2", .drafter_bits = 8 }));
            } else {
                try std.testing.expectError(error.UnsupportedDFlash2Target, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2" }));
            }
        }

        test "Flash Next DFlash2 GPU SampleParam, AbsorbRow/AbsorbKey ABI, and negative controls" {
            const ops = @import("cuda_dflash2_ops.zig");
            const lanes = @import("lanes");
            try std.testing.expectEqual(@as(usize, 24), @sizeOf(ops.SampleParam));
            try std.testing.expectEqual(@as(usize, 16), @sizeOf(ops.AbsorbRow));
            try std.testing.expectEqual(@as(usize, 80), @sizeOf(ops.AbsorbRings));

            // Greedy and temperature<=0 disable GPU Gumbel sampling (active == 0)
            const g0 = ops.sampleParam(null, 42);
            try std.testing.expectEqual(@as(u32, 0), g0.active);
            const g1 = ops.sampleParam(.{ .temperature = 0, .seed = 99 }, 42);
            try std.testing.expectEqual(@as(u32, 0), g1.active);

            // Sampled requests populate seed, position, and floored inv_temp matching draft_tree.drawn
            const s1 = ops.sampleParam(.{ .temperature = 0.8, .seed = 12345 }, 100);
            try std.testing.expectEqual(@as(u32, 1), s1.active);
            try std.testing.expectEqual(@as(u64, 12345), s1.seed);
            try std.testing.expectEqual(@as(u64, 100), s1.position);
            try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 0.8)), s1.inv_temp);
            const s_tiny = ops.sampleParam(.{ .temperature = 1e-9, .seed = 7 }, 5);
            try std.testing.expectEqual(@as(u32, 1), s_tiny.active);
            try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 1e-6)), s_tiny.inv_temp);

            // SplitMix64 uniform24 parity between flashnext_dflash2.cu formula and core/lanes/gpu_rule.uniform24
            const sm64 = struct {
                fn mix(x0: u64) u64 {
                    var x = x0;
                    x ^= x >> 30;
                    x *%= 0xBF58476D1CE4E5B9;
                    x ^= x >> 27;
                    x *%= 0x94D049BB133111EB;
                    return x ^ (x >> 31);
                }
                fn uniform24(seed: u64, pos: u32, id: u32) f32 {
                    const base = mix(mix(seed +% 0x9E3779B97F4A7C15) ^ (@as(u64, pos) *% 0xD1B54A32D192ED03));
                    const bits = mix(base ^ @as(u64, id));
                    const top: u32 = @intCast(bits >> 40);
                    return @min((@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
                }
            };
            for ([_]u64{ 0, 1, 0xDEADBEEF_CAFEBABE }) |seed| {
                for ([_]u32{ 0, 17, 4096 }) |pos| {
                    for ([_]u32{ 0, 42, 248319 }) |tok| {
                        const ref = @min(lanes.gpu_rule.uniform24(seed, pos, tok), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
                        try std.testing.expectEqual(ref, sm64.uniform24(seed, pos, tok));
                    }
                }
            }

            // AbsorbKey separates single-stream vs batched graphs and keeps moving=0 for batched
            const k_single: dflash2.AbsorbKey = .{ .rows = 8, .batch = false, .moving = 123 };
            const k_batch: dflash2.AbsorbKey = .{ .rows = 8, .batch = true };
            try std.testing.expect(!std.meta.eql(k_single, k_batch));
            try std.testing.expectEqual(@as(u64, 0), k_batch.moving);

            // Negative controls on absorbBatch / gatherTaps / ctxKvBatch bounds
            var df: dflash2.Drafter = undefined;
            var e: @import("cuda_prompt.zig").NS(S).Engine = undefined;
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            const one_row = [_]ops.AbsorbRow{.{}};
            try std.testing.expectError(error.DFlash2Shape, df.absorbBatch(&e, stream, &one_row, &.{}));
            var too_many_rings: [ops.max_absorb_lanes + 1]ops.AbsorbRings = @splat(.{});
            try std.testing.expectError(error.DFlash2Shape, df.absorbBatch(&e, stream, &one_row, &too_many_rings));
            var fake_k: ops.Kernels = undefined;
            try std.testing.expectError(error.DFlash2Shape, ops.gatherTaps(&fake_k, stream, 0, 0, 0));
            try std.testing.expectError(error.DFlash2Shape, ops.gatherTaps(&fake_k, stream, 0, 257, 0));
            const c: cfg.Config = .{};
            try std.testing.expectError(error.DFlash2Shape, ops.ctxKvBatch(&fake_k, stream, 0, 0, 0, 0, 0, 0, 0, &c));
            try std.testing.expectError(error.DFlash2Shape, ops.ctxKvBatch(&fake_k, stream, 0, 0, 0, 0, 0, 4, cfg.layers_n, &c));
        }
    };
}
