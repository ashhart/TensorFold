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

        test "lane prices: Flash Next DFlash2 drafts shared rounds only after warming the target" {
            var head: dflash2.Drafter = undefined;
            head.chunk_cap = 16;
            head.step_ms = 0;
            head.timed_windows = 0;
            const lanes = @import("lanes");
            var cold = try lanes.Config.init(std.testing.allocator, head.facts(8, 16, 4), 8, 7);
            defer cold.deinit(std.testing.allocator);
            try std.testing.expect(!cold.shared_heads and cold.shared_costs.empty());
            try cold.checkSharedPrices();
            head.window_costs[0] = .{ .width = 1, .ms = 1 };
            head.timed_windows = 1;
            var warm = try lanes.Config.init(std.testing.allocator, head.facts(8, 16, 4), 8, 7);
            defer warm.deinit(std.testing.allocator);
            try std.testing.expect(warm.shared_heads and !warm.shared_costs.empty());
            try warm.checkSharedPrices();
        }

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
    };
}
